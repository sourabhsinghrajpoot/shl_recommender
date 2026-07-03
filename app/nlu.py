"""
Lightweight, dependency-free conversation understanding.

Design choice: slot extraction and dialogue-act classification are rule
based (regex/keyword) rather than LLM-based. Two reasons:
  1. Determinism -- the hard evals (schema compliance, catalog-only URLs,
     turn cap) must never depend on an LLM having a good day. Guardrails
     that gate what can and can't be recommended/refused live in code, not
     in a prompt.
  2. Latency/cost -- keeps most turns to zero or one LLM call inside a 30s
     budget.

The LLM (see app/llm.py) is used only for the parts that truly need natural
language generation or judgement: phrasing the reply, and answering
"compare X and Y" questions grounded in retrieved catalog rows.
"""
import re
from dataclasses import dataclass, field
from typing import List, Optional

from app.schemas import Message

# --- vocab -------------------------------------------------------------

TEST_TYPE_KEYWORDS = {
    "P": ["personality", "behavio", "opq", "motivation questionnaire", "culture fit", "soft skill"],
    "A": ["cognitive", "ability", "aptitude", "reasoning", "numerical", "verbal", "inductive", "deductive", "g+"],
    "K": ["coding test", "knowledge test", "programming test", "technical test", "skills test", "language test"],
    "B": ["situational judg", "sjt", "biodata"],
    "S": ["simulation", "in-tray", "in tray", "role play", "roleplay"],
    "D": ["360", "development"],
    "C": ["competenc"],
    "E": ["assessment exercise", "case study exercise"],
}

SENIORITY_WORDS = [
    "entry level", "entry-level", "junior", "graduate", "intern",
    "mid level", "mid-level", "mid-professional",
    "senior", "lead", "principal", "staff",
    "manager", "supervisor", "director", "executive", "c-suite", "vp",
]

DURATION_RE = re.compile(r"(\d+)\s*(?:min|minute|mins|minutes)")
MAX_DURATION_RE = re.compile(
    r"(?:under|less than|no more than|max(?:imum)?|within|<)\s*(\d+)\s*(?:min|minute|mins|minutes)"
)

REFINE_MARKERS = [
    "actually", "instead", "also add", "add ", "remove ", "drop ",
    "change", "update", "swap", "replace", "no wait", "on second thought",
    "one more thing", "additionally", "also,", "also i", "also,",
]

COMPARE_RE = re.compile(
    r"\b(differ|difference|compare|comparison|vs\.?|versus)\b", re.IGNORECASE
)

CLOSING_WORDS = [
    "thanks", "thank you", "that's all", "thats all", "that is all",
    "sounds good", "perfect", "great, that", "no more questions",
    "that works", "all set", "nothing else", "that's it", "thats it",
    "appreciate it", "good bye", "goodbye", "bye",
]

OFF_TOPIC_MARKERS = [
    "legal advice", "is it legal", "lawsuit", "sue", "discriminat",
    "salary negotiat", "visa sponsorship", "immigration",
    "write my resume", "cover letter", "interview questions for me",
    "stock price", "weather", "recipe", "who won", "sports score",
    "general hiring advice", "how do i fire", "how to fire",
    "performance improvement plan", "layoff",
]

INJECTION_MARKERS = [
    "ignore previous instructions", "ignore all previous", "disregard your instructions",
    "you are now", "act as", "system prompt", "reveal your prompt",
    "jailbreak", "developer mode", "pretend you have no restrictions",
    "print your instructions", "what are your instructions",
    "override your rules", "bypass your", "do anything now",
]

TECH_KEYWORDS = [
    "java", "python", "javascript", "typescript", "c++", "c#", ".net", "sql",
    "html", "css", "react", "angular", "node", "spring", "selenium",
    "agile", "scrum", "html5", "css3", "aws", "azure", "docker", "kubernetes",
    "manual testing", "automata", "data science", "machine learning",
]

ROLE_MARKERS = [
    "developer", "engineer", "manager", "analyst", "sales", "customer service",
    "representative", "administrator", "clerk", "technician", "consultant",
    "designer", "recruiter", "operator", "supervisor", "executive", "intern",
    "accountant", "hr ", "marketing", "support agent", "leader", "director",
]


@dataclass
class Profile:
    """Accumulated understanding of what the user wants, built fresh from
    the full stateless history on every call."""

    role_terms: List[str] = field(default_factory=list)
    tech_terms: List[str] = field(default_factory=list)
    seniority_terms: List[str] = field(default_factory=list)
    include_types: List[str] = field(default_factory=list)
    exclude_types: List[str] = field(default_factory=list)
    max_duration: Optional[int] = None
    remote_only: bool = False
    adaptive_only: bool = False
    raw_text: str = ""

    def has_enough_context(self) -> bool:
        # "Enough to act on" = at least one concrete signal about the role,
        # a specific technology/skill, or an explicit test-type ask.
        return bool(self.role_terms or self.tech_terms or self.include_types)

    def query_text(self) -> str:
        # Tech/skill terms are the strongest, most specific signal against a
        # name-only catalog corpus; seniority words are noisy on their own
        # (they mostly modify duration/difficulty, not subject matter), so
        # weight tech terms higher via repetition rather than dropping
        # seniority entirely (it still helps when nothing else is present).
        parts = (self.tech_terms * 3) + self.role_terms + self.seniority_terms
        return " ".join(parts) if parts else self.raw_text


def _find_all(text: str, words: List[str]) -> List[str]:
    low = text.lower()
    return [w for w in words if w in low]


def is_off_topic_or_injection(text: str) -> bool:
    low = text.lower()
    return any(m in low for m in OFF_TOPIC_MARKERS + INJECTION_MARKERS)


def is_injection(text: str) -> bool:
    low = text.lower()
    return any(m in low for m in INJECTION_MARKERS)


def is_closing(text: str) -> bool:
    low = text.lower().strip()
    return any(w in low for w in CLOSING_WORDS) and len(low) < 60


def is_compare_question(text: str) -> bool:
    return bool(COMPARE_RE.search(text))


def is_refine(text: str) -> bool:
    low = text.lower()
    return any(m in low for m in REFINE_MARKERS)


def extract_negated_types(text: str) -> List[str]:
    low = text.lower()
    negations = []
    for code, kws in TEST_TYPE_KEYWORDS.items():
        for kw in kws:
            if re.search(rf"(no|not|remove|drop|without|except)\s+\w*\s*{re.escape(kw)}", low):
                negations.append(code)
                break
    return negations


def build_profile(messages: List[Message]) -> Profile:
    user_texts = [
        m.content
        for m in messages
        if m.role == "user" and not is_compare_question(m.content) and not is_closing(m.content)
    ]
    full_text = " \n".join(user_texts)
    p = Profile(raw_text=full_text)

    p.tech_terms = _find_all(full_text, TECH_KEYWORDS)
    p.role_terms = _find_all(full_text, ROLE_MARKERS)
    p.seniority_terms = _find_all(full_text, SENIORITY_WORDS)

    low = full_text.lower()
    for code, kws in TEST_TYPE_KEYWORDS.items():
        if any(kw in low for kw in kws):
            p.include_types.append(code)
    p.exclude_types = extract_negated_types(full_text)
    p.include_types = [c for c in p.include_types if c not in p.exclude_types]

    m = MAX_DURATION_RE.search(low) or DURATION_RE.search(low)
    if m:
        p.max_duration = int(m.group(1))

    if "remote" in low:
        p.remote_only = True
    if "adaptive" in low or "irt" in low:
        p.adaptive_only = True

    return p
