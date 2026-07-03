# SHL Assessment Recommender

A conversational agent that takes a hiring manager from a vague need
("I'm hiring a Java developer") to a grounded shortlist of **SHL Individual
Test Solutions**, through dialogue -- clarifying, recommending, refining,
and comparing, entirely from a real, scraped catalog snapshot (358
assessments, Job Solution bundles excluded per the spec).

## Project layout

```
app/
  main.py       FastAPI app: GET /health, POST /chat
  agent.py      Dialogue-act routing: clarify / recommend / refine / compare / refuse
  nlu.py        Rule-based slot extraction & guardrails (deterministic, no LLM)
  catalog.py    TF-IDF retrieval over the catalog snapshot
  llm.py        Optional Anthropic call for reply phrasing + grounded compare answers
  schemas.py    Pydantic request/response models (matches the spec exactly)
data/
  catalog_raw.csv   Raw scraped columns (name, url, remote, adaptive, type, duration)
  catalog.json      Cleaned/normalized catalog the service actually loads
scripts/
  scrape_catalog.py  Re-scrapes shl.com to refresh catalog_raw.csv
  build_catalog.py   Cleans catalog_raw.csv -> catalog.json (drops Job Solution bundles)
tests/
  test_agent.py   Unit + API tests (schema compliance, guardrails, flows)
eval/
  run_eval.py     Replays conversation traces, reports Recall@10 + hard-eval pass rate
  traces/         Drop the 10 provided public trace JSON files here
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Optional (recommended): set an Anthropic API key so replies are generated
naturally and comparison answers are LLM-synthesized (still strictly
grounded in retrieved catalog rows, never invented). Without a key, the
service falls back to deterministic templates -- the API contract and all
guardrails hold either way.

```bash
export ANTHROPIC_API_KEY=sk-ant-...
export ANTHROPIC_MODEL=claude-haiku-4-5-20251001   # optional override
```

## Run locally

```bash
uvicorn app.main:app --reload --port 8000
curl localhost:8000/health
curl -X POST localhost:8000/chat -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hiring a Java developer who works with stakeholders"}]}'
```

## Test

```bash
pytest tests/ -v
```

## Refresh the catalog (optional)

The service ships with a checked-in snapshot so it never depends on
shl.com being reachable at request time. To refresh it:

```bash
python scripts/scrape_catalog.py   # writes data/catalog_raw.csv
python scripts/build_catalog.py    # writes data/catalog.json
pytest tests/ -v                   # sanity check nothing broke
```

## Evaluate against conversation traces

Drop the 10 provided public trace JSONs (one per persona, see
`eval/traces/sample_java_stakeholder_manager.json` for the expected shape)
into `eval/traces/`, then:

```bash
python eval/run_eval.py --traces-dir eval/traces --mode scripted
# or, to have an LLM play the persona like the real grading harness:
python eval/run_eval.py --traces-dir eval/traces --mode simulated
```

## Deploy

**Render / Railway / Fly / Modal** all build directly from the `Dockerfile`:

```bash
docker build -t shl-recommender .
docker run -p 8000:8000 -e ANTHROPIC_API_KEY=sk-ant-... shl-recommender
```

On Render: New -> Web Service -> connect this repo -> it detects the
Dockerfile automatically -> set `ANTHROPIC_API_KEY` as an environment
variable -> deploy. Cold starts on the free tier can take up to ~1-2
minutes, which is why `/health` is checked first by the grading harness.

## Design notes

See `APPROACH.md` for the 2-page design writeup (retrieval choice, prompt
design, evaluation approach, and what didn't work).
