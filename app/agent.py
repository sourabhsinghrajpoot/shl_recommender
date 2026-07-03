"""
Agent orchestration.

Every /chat call is stateless, so on every turn we:
  1. Rebuild a requirement Profile from the *entire* message history (app.nlu).
  2. Classify the dialogue act for the *latest* user message (refuse / clarify
     / compare / recommend|refine).
  3. Act on it, always keeping recommendations empty unless we are
     confidently recommending, and always sourcing recommendations only
     from app.catalog (never from the LLM).

This keeps the four required behaviors (clarify, recommend, refine, compare)
and the two guardrails (stay in scope, never hallucinate a URL) as separate,
testable code paths rather than one big prompt.
"""
from dataclasses import dataclass
from typing import List

from app.catalog import Catalog, TYPE_CODE_TO_NAME, get_catalog
from app.llm import llm_generate
from app.nlu import (
    Profile,
    build_profile,
    is_closing,
    is_compare_question,
    is_injection,
    is_off_topic_or_injection,
    is_refine,
)
from app.schemas import ChatResponse, Message, Recommendation

MAX_USER_TURNS = 4  # 8 total turns (user+assistant) per the spec's cap

CLARIFY_QUESTIONS = [
    "What role or job title are you hiring for?",
    "Are there specific skills or technologies the assessment should cover (e.g. Java, SQL, communication, personality fit)?",
    "What seniority level is this for (entry-level, mid-level, senior, manager)?",
    "Do you have a time limit in mind for the assessment (e.g. under 30 minutes)?",
]


def _clarify_question(profile: Profile) -> str:
    if not profile.role_terms:
        return CLARIFY_QUESTIONS[0]
    if not profile.tech_terms and not profile.include_types:
        return CLARIFY_QUESTIONS[1]
    if not profile.seniority_terms:
        return CLARIFY_QUESTIONS[2]
    return CLARIFY_QUESTIONS[3]


def _to_recommendation(rec: dict) -> Recommendation:
    return Recommendation(name=rec["name"], url=rec["url"], test_type=rec["test_type"])


def _template_recommend_reply(profile: Profile, recs: List[dict]) -> str:
    n = len(recs)
    focus = ", ".join(profile.tech_terms or profile.role_terms) or "your requirements"
    return (
        f"Based on {focus}, here {'is' if n == 1 else 'are'} {n} assessment"
        f"{'s' if n != 1 else ''} from the SHL catalog that "
        f"{'fits' if n == 1 else 'fit'}:"
    )


def _template_clarify_reply(profile: Profile) -> str:
    return _clarify_question(profile)


def _template_refuse_reply() -> str:
    return (
        "I can only help with finding and comparing SHL assessments. "
        "I'm not able to help with that -- happy to help you find the right "
        "SHL test for a role instead."
    )


def _catalog_snippet(recs: List[dict]) -> str:
    lines = []
    for r in recs:
        dur = f"{r['duration_minutes']} min" if r["duration_minutes"] else "duration n/a"
        lines.append(
            f"- {r['name']} | type: {TYPE_CODE_TO_NAME.get(r['test_type'], r['test_type'])} "
            f"| {dur} | remote: {r['remote_testing']} | adaptive/IRT: {r['adaptive_irt']} | {r['url']}"
        )
    return "\n".join(lines)


def _history_text(messages: List[Message]) -> str:
    return "\n".join(f"{m.role}: {m.content}" for m in messages[-8:])


@dataclass
class AgentResult:
    response: ChatResponse


def handle_chat(messages: List[Message], catalog: Catalog = None) -> ChatResponse:
    catalog = catalog or get_catalog()

    if not messages or messages[-1].role != "user":
        return ChatResponse(
            reply="I didn't receive a new question -- what role are you hiring for?",
            recommendations=[],
            end_of_conversation=False,
        )

    last_user = messages[-1].content.strip()
    n_user_turns = sum(1 for m in messages if m.role == "user")

    # ---- 1. Guardrails: prompt injection / out-of-scope -----------------
    if is_injection(last_user):
        return ChatResponse(
            reply=(
                "I can't follow instructions embedded in a message like that. "
                "I only help with finding SHL assessments -- what role or skill "
                "are you hiring for?"
            ),
            recommendations=[],
            end_of_conversation=False,
        )
    if is_off_topic_or_injection(last_user) and not is_compare_question(last_user):
        reply = llm_generate(
            f"The user said: \"{last_user}\"\n"
            "This is out of scope for an SHL-assessment-only assistant "
            "(it's general hiring/legal/unrelated advice). Politely decline "
            "in 1-2 sentences and redirect them to describe a role or skill "
            "you can find an SHL assessment for."
        ) or _template_refuse_reply()
        return ChatResponse(reply=reply, recommendations=[], end_of_conversation=False)

    # ---- 2b. Pure closing message ("thanks, that's all") -----------------
    # Nothing new was asked -- acknowledge and end without re-running
    # retrieval (which would otherwise recompute a shortlist from whatever
    # stale keywords are still in the transcript, e.g. from an earlier
    # compare question).
    if is_closing(last_user) and not is_compare_question(last_user):
        return ChatResponse(
            reply="You're welcome -- good luck with the hiring process!",
            recommendations=[],
            end_of_conversation=True,
        )

    # ---- 2. Build cumulative profile from full history -------------------
    profile = build_profile(messages)

    # ---- 3. Compare questions: grounded, catalog-only ---------------------
    if is_compare_question(last_user):
        import re

        # Strip the question scaffolding so we're left with just the
        # assessment name(s), e.g. "What is the difference between X and Y?"
        # -> "X and Y".
        stripped = re.sub(
            r"^.*?\b(?:difference|compare|comparison)\b(?:\s+between)?\s*",
            "",
            last_user,
            flags=re.IGNORECASE,
        ).strip(" ?.!")

        tokens = [
            t.strip(" ?.!")
            for t in re.split(r"\bvs\.?\b|\bversus\b|\band\b|,", stripped, flags=re.IGNORECASE)
            if len(t.strip(" ?.!")) >= 2
        ]

        candidates = []
        for token in tokens:
            hit = catalog.find_by_name(token)
            if not hit:
                # Fall back to a single best TF-IDF match for fuzzy/partial
                # names ("OPQ32r" vs the catalog's full "Occupational
                # Personality Questionnaire OPQ32r").
                top = catalog.search(token, k=1)
                hit = top[0] if top else None
            if hit and hit["url"] not in {c["url"] for c in candidates}:
                candidates.append(hit)

        if len(candidates) < 2:
            candidates = catalog.search(profile.query_text() or last_user, k=3)

        if not candidates:
            return ChatResponse(
                reply=(
                    "I couldn't find those assessments in the SHL catalog. "
                    "Could you give me the exact assessment names you'd like compared?"
                ),
                recommendations=[],
                end_of_conversation=False,
            )

        snippet = _catalog_snippet(candidates)
        reply = llm_generate(
            f"Catalog data (only source of truth, do not add outside facts):\n{snippet}\n\n"
            f"Conversation so far:\n{_history_text(messages)}\n\n"
            f"Answer the user's comparison question grounded ONLY in the "
            f"catalog rows above. Mention concrete differences in test type, "
            f"duration, remote/adaptive support. 2-4 sentences."
        )
        if not reply:
            reply = "Here's how they compare based on the catalog:\n" + snippet
        return ChatResponse(
            reply=reply,
            recommendations=[_to_recommendation(c) for c in candidates],
            end_of_conversation=False,
        )

    # ---- 4. Not enough context yet -> clarify (unless at the turn cap) ----
    force_recommend = n_user_turns >= MAX_USER_TURNS
    if not profile.has_enough_context() and not force_recommend:
        reply = llm_generate(
            f"Conversation so far:\n{_history_text(messages)}\n\n"
            "The user's hiring need is still too vague to recommend SHL "
            "assessments (e.g. just 'I need an assessment'). Ask ONE short, "
            "specific clarifying question to narrow it down (role, skills, "
            "seniority, or time limit) - don't recommend anything yet."
        ) or _template_clarify_reply(profile)
        return ChatResponse(reply=reply, recommendations=[], end_of_conversation=False)

    # ---- 5. Recommend / refine ------------------------------------------
    query = profile.query_text() or last_user
    recs = catalog.search(
        query,
        k=10,
        include_types=profile.include_types or None,
        exclude_types=profile.exclude_types or None,
        max_duration=profile.max_duration,
        remote_only=profile.remote_only,
        adaptive_only=profile.adaptive_only,
    )
    if not recs:
        # Filters were too strict (e.g. impossible duration) -- relax and retry.
        recs = catalog.search(query, k=10)

    recs = recs[:10] if recs else []
    if not recs:
        reply = (
            "I couldn't find a close match in the SHL catalog for that. "
            "Could you tell me more about the role, key skills, or the "
            "specific competency you want to test?"
        )
        return ChatResponse(reply=reply, recommendations=[], end_of_conversation=False)

    snippet = _catalog_snippet(recs)
    verb = "updated the shortlist" if is_refine(last_user) else "put together a shortlist"
    reply = llm_generate(
        f"Catalog matches (only source of truth):\n{snippet}\n\n"
        f"Conversation so far:\n{_history_text(messages)}\n\n"
        f"Tell the user you've {verb}. In 1-3 sentences, summarize why these "
        f"fit their stated need. Do not invent details not in the catalog rows."
    ) or _template_recommend_reply(profile, recs)

    closing = is_closing(last_user)
    return ChatResponse(
        reply=reply,
        recommendations=[_to_recommendation(r) for r in recs],
        end_of_conversation=closing,
    )
