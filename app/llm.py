"""
Thin LLM wrapper. Used only for:
  1. Phrasing the final reply text in natural language.
  2. Answering "compare X and Y" questions, grounded strictly in catalog
     rows we pass into the prompt (never the model's prior knowledge).

Everything that decides *what* the agent is allowed to say (clarify vs
recommend vs refuse) happens in app/agent.py before this module is called,
so if ANTHROPIC_API_KEY is missing or the call fails, we fall back to a
deterministic template and the API contract still holds.
"""
import os
from typing import List, Optional

SYSTEM_PROMPT = """You are the SHL Assessment Recommender, a scoped assistant \
that ONLY discusses SHL's individual test/assessment products from the \
catalog data provided to you in each request. Rules:
- Never invent an assessment, URL, or fact that is not in the provided catalog data.
- Never give general hiring, legal, HR-policy, or compensation advice.
- Keep replies short (2-4 sentences), concrete, and free of filler.
- If asked to compare assessments, use ONLY the fields given (name, test type, \
duration, remote/adaptive support) -- do not describe question content you were not given.
"""

_client = None


def _get_client():
    global _client
    if _client is not None:
        return _client
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return None
    try:
        import anthropic

        _client = anthropic.Anthropic(api_key=api_key)
        return _client
    except Exception:
        return None


def llm_generate(user_prompt: str, max_tokens: int = 300) -> Optional[str]:
    client = _get_client()
    if client is None:
        return None
    try:
        resp = client.messages.create(
            model=os.environ.get("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001"),
            max_tokens=max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_prompt}],
        )
        chunks = [b.text for b in resp.content if getattr(b, "type", None) == "text"]
        return "".join(chunks).strip() or None
    except Exception:
        return None
