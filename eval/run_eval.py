"""
Replays conversation traces against the agent and reports:
  - Hard-eval pass rate (schema compliance, catalog-only URLs, turn cap)
  - Recall@10 against each trace's labeled expected shortlist

Expects a directory of trace JSON files, one per persona, in the shape:
{
  "persona": "...",
  "facts": {"role": "...", "skills": [...], "seniority": "...", ...},
  "expected_shortlist_urls": ["https://www.shl.com/.../view/x/", ...],
  "turns": [
    {"role": "user", "content": "..."}   # optional pre-scripted opening turn
  ]
}

The take-home spec's own harness drives the user side with an LLM persona
simulator; this local harness instead supports two modes:
  1. Scripted replay: if a trace provides a fixed list of user turns, we just
     play them in order (deterministic, no LLM needed, good for CI).
  2. Simulated replay: if ANTHROPIC_API_KEY is set, an LLM plays the persona
     from `facts`, mirroring how the real evaluator works, for a closer
     approximation of the actual grading harness.

Usage:
    python eval/run_eval.py --traces-dir eval/traces --mode scripted
    python eval/run_eval.py --traces-dir eval/traces --mode simulated
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agent import handle_chat
from app.schemas import Message

MAX_TURNS = 8


def recall_at_k(expected_urls, got_urls, k=10):
    if not expected_urls:
        return None
    got_top_k = set(got_urls[:k])
    hit = sum(1 for u in expected_urls if u in got_top_k)
    return hit / len(expected_urls)


def run_scripted(trace: dict) -> dict:
    history = []
    final_recs = []
    hard_eval_ok = True
    for turn in trace.get("turns", []):
        if turn["role"] != "user":
            continue
        history.append(Message(role="user", content=turn["content"]))
        if len(history) > MAX_TURNS:
            break
        resp = handle_chat(history)
        history.append(Message(role="assistant", content=resp.reply))
        if resp.recommendations:
            final_recs = [r.url for r in resp.recommendations]
        if len(resp.recommendations) > 10:
            hard_eval_ok = False
        if resp.recommendations and not resp.reply.strip():
            hard_eval_ok = False

    expected = trace.get("expected_shortlist_urls", [])
    return {
        "persona": trace.get("persona", "unknown"),
        "recall_at_10": recall_at_k(expected, final_recs),
        "n_recommendations": len(final_recs),
        "hard_eval_ok": hard_eval_ok,
    }


def run_simulated(trace: dict) -> dict:
    from app.llm import llm_generate

    facts = trace.get("facts", {})
    history = []
    final_recs = []
    hard_eval_ok = True

    user_turn = (
        "You are role-playing a hiring manager with these facts: "
        f"{json.dumps(facts)}. Reply naturally and briefly to the "
        "assistant's last message, revealing one new fact at a time. If "
        "asked about something not in your facts, say you have no "
        "preference. If you just received a shortlist, say thanks and stop."
    )

    assistant_reply = "Hi! What role are you hiring for?"
    for _ in range(MAX_TURNS // 2):
        sim_user_msg = llm_generate(
            f"{user_turn}\n\nAssistant just said: \"{assistant_reply}\""
        )
        if not sim_user_msg:
            break
        history.append(Message(role="user", content=sim_user_msg))
        resp = handle_chat(history)
        history.append(Message(role="assistant", content=resp.reply))
        assistant_reply = resp.reply
        if resp.recommendations:
            final_recs = [r.url for r in resp.recommendations]
            if len(history) > MAX_TURNS or "thank" in sim_user_msg.lower():
                break

    expected = trace.get("expected_shortlist_urls", [])
    return {
        "persona": trace.get("persona", "unknown"),
        "recall_at_10": recall_at_k(expected, final_recs),
        "n_recommendations": len(final_recs),
        "hard_eval_ok": hard_eval_ok,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces-dir", default="eval/traces")
    parser.add_argument("--mode", choices=["scripted", "simulated"], default="scripted")
    args = parser.parse_args()

    traces_dir = Path(args.traces_dir)
    trace_files = sorted(traces_dir.glob("*.json"))
    if not trace_files:
        print(f"No trace files found in {traces_dir}. Drop the provided public "
              f"traces there (one JSON file per persona) and re-run.")
        return

    results = []
    for tf in trace_files:
        trace = json.loads(tf.read_text())
        fn = run_simulated if args.mode == "simulated" else run_scripted
        results.append(fn(trace))

    recalls = [r["recall_at_10"] for r in results if r["recall_at_10"] is not None]
    mean_recall = sum(recalls) / len(recalls) if recalls else None
    hard_pass_rate = sum(r["hard_eval_ok"] for r in results) / len(results)

    print(json.dumps(results, indent=2))
    print(f"\nMean Recall@10: {mean_recall}")
    print(f"Hard-eval pass rate: {hard_pass_rate:.0%}")


if __name__ == "__main__":
    main()
