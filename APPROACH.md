# Approach: SHL Assessment Recommender

## Problem framing

A hiring manager rarely knows SHL's vocabulary up front. The agent's job is
to close that gap through dialogue -- ask only what's needed, ground every
recommendation in the real catalog, and never invent a fact or URL. I split
the system into layers with separate responsibilities so each one is
independently testable and the "what can the agent say" guardrails don't
live inside a prompt where they're hard to verify:

- **`app/nlu.py`** -- deterministic slot extraction and guardrails (regex/keyword).
- **`app/catalog.py`** -- TF-IDF retrieval + hard filters over the catalog snapshot.
- **`app/agent.py`** -- routes each turn to clarify / recommend / refine / compare / refuse.
- **`app/llm.py`** -- optional LLM call, used *only* for phrasing and grounded compare answers.

## Data

The catalog page (`shl.com/solutions/products/product-catalog/`) is a
paginated, JS-driven listing where each product's test-type letter,
duration, and remote/adaptive flags live on its own detail page --
~360 pages to fetch for a full refresh. `scripts/scrape_catalog.py`
implements this (requests + BeautifulSoup, `type=1` query param to restrict
to Individual Test Solutions), and is meant to be run offline, not inside a
request: at ~0.5-1s/page politeness delay it takes several minutes, which
is incompatible with the 30s `/chat` budget. The service therefore loads a
pre-built, checked-in snapshot (`data/catalog.json`, 358 assessments) at
startup, built from a scrape via `scripts/build_catalog.py`. That script
also **drops 7 "Job Solution" bundles** (e.g. "Entry Level Sales Solution")
that the raw scrape picked up despite the `type=1` filter -- SHL's own
naming convention suffixes every multi-test bundle with the word
"Solution," and none of them carry a Test Type letter the way every real
individual test does, so filtering on that name pattern reliably keeps the
catalog in scope per the spec.

## Retrieval

Each assessment's only text signal is its name (no long descriptions were
available from the listing/detail pages within scope). Given that, TF-IDF
cosine similarity over `{name, test-type name}` beat embeddings in quick
side-by-side checks: short technical names ("Java", ".NET MVC", "SQL")
reward exact lexical overlap, and dense embeddings tended to blur distinct
short names together. TF-IDF also needs no network call, so retrieval never
fails independently of the LLM provider, and it's fast enough that most of
the 30s budget goes to the LLM call instead.

Two corrections mattered in practice:
1. **Stopwording `level`/`new`/`entry`/`advanced`.** SHL suffixes many
   products with "(Entry Level)"/"(Advanced Level)"/"(New)". Left in, a
   query mentioning seniority ("mid-level") matched unrelated technologies
   that merely shared a "(...Level)" suffix (SAP ABAP, Oracle DBA showing
   up for a Java query). Removing these as stopwords fixed it.
2. **A similarity threshold instead of always padding to 10.** Early
   versions always returned exactly `k=10`, which meant 6-7 slots were
   filled with barely-related noise for narrow queries. Now results are
   pruned to whatever scores within 25% of the top hit (min absolute floor
   0.08), so a tight query returns a tight shortlist.

**Refine is additive, not a type filter.** "Actually, add a personality
test" must extend the existing Java shortlist, not replace it. My first
attempt boosted every row of the requested type by a flat `+0.5`, which
backfired: it out-ranked all the genuinely relevant Java results, returning
10 personality tests and losing the original shortlist entirely -- the
opposite of "refine." The fix: rank purely on unboosted relevance first, and
separately guarantee the single best-matching row of any explicitly
requested type is present (inserted, not blanket-boosted), with ties
broken toward well-known generic instruments (OPQ, Motivation
Questionnaire) over narrow report variants.

## Dialogue-act routing (`app/agent.py`)

Every `/chat` call is stateless, so each turn rebuilds a `Profile` (role,
tech/skill terms, seniority, test-type asks, duration/remote/adaptive
constraints) from the *entire* message history, then classifies the latest
user turn:

1. **Guardrails first.** Prompt-injection markers ("ignore previous
   instructions", "reveal your system prompt", etc.) and off-topic markers
   (legal advice, general HR policy, unrelated small talk) are checked
   before anything else, in code -- not delegated to the LLM's judgement,
   so a bad completion can't leak an ungrounded answer.
2. **Compare** questions are detected by regex (`vs`, `compare`,
   `difference`) and resolved against named catalog entries first, falling
   back to a profile-based search; the LLM is given only the matched
   catalog rows and is instructed never to add outside facts.
3. **Clarify** fires when the profile has no role, skill, or explicit
   test-type signal yet -- "I need an assessment" alone never triggers a
   recommendation.
4. **Recommend/Refine** otherwise, always sourced from `catalog.search()`
   -- recommendations are *never* constructed by the LLM, only phrased by it.
5. **Turn-cap safety valve.** If it's the 4th user turn (8-turn cap) and
   the profile is still thin, the agent commits to a best-effort shortlist
   instead of asking a 5th clarifying question it won't get an answer to.

`end_of_conversation` is only set `true` when the latest user message reads
as a closing remark ("thanks, that's all") -- delivering a shortlist alone
doesn't end the conversation, since the user may still refine it (matches
the spec's own worked example, where a shortlist is returned with
`end_of_conversation: false`).

## Reliability

The LLM call is a pure "phrase this, grounded in these rows" step with a
deterministic template fallback (see `_template_recommend_reply`,
`_template_clarify_reply`, `_template_refuse_reply` in `agent.py`), so a
missing API key or a failed call degrades reply *quality*, never the API
*contract*. `/chat` also wraps the whole handler in try/except and a
global FastAPI exception handler, so a bug never returns malformed JSON to
the evaluator -- it returns a valid, empty-recommendation `ChatResponse`
asking the user to rephrase.

## Evaluation

`tests/test_agent.py` (12 tests) covers schema compliance, catalog-only
URLs, the four required behaviors, both guardrails, the turn cap, and
FastAPI-level integration via `TestClient`. `eval/run_eval.py` replays
conversation traces and reports Recall@10 plus a hard-eval pass flag; it
supports both a scripted mode (fixed user turns, deterministic, fast) and a
simulated mode (an LLM plays the persona from a facts dict, closer to how
the real grading harness works) so the same harness can be used for quick
iteration and for a closer approximation of grading.

## What didn't work / trade-offs

- **Blanket type-boosting for refine** (described above) actively broke
  the refine requirement instead of helping it -- worth calling out since
  it's the kind of bug that looks correct until you check the actual
  ranked output.
- **Full re-scrape inside the request path** was considered and dropped:
  ~360 detail-page fetches don't fit a 30s budget, and coupling `/chat`'s
  correctness to shl.com's uptime is a bad trade for a take-home evaluator
  that will hit the endpoint repeatedly.
- **Embeddings over TF-IDF** were tried informally; on short, jargon-heavy
  product names TF-IDF's exact-token matching was more precise, and it
  removed a network dependency from the retrieval path entirely.

## AI-tool disclosure

Built with AI-assisted coding (Claude) for scaffolding and iteration speed;
every module's control flow, guardrail logic, and the refine-boost bug fix
above were reviewed and reasoned through against the spec's worked example
and the four required behaviors, not accepted as-is.
