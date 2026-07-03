"""
Catalog loading and retrieval.

Retrieval is TF-IDF cosine similarity over each assessment's short text
(name + type + synonyms) re-ranked with hard filters (test type, duration,
remote/adaptive) derived from the conversation. TF-IDF is used instead of a
hosted embedding API for three reasons:
  1. It's deterministic and needs no external API key/network call, so
     retrieval never fails or times out independently of the LLM provider.
  2. The catalog's only text signal is short product names (no long
     descriptions were available from the scrape), where lexical overlap
     -- "Java", "Python", ".NET" -- is actually a *better* signal than dense
     embeddings, which tend to blur short technical names together.
  3. It keeps the 30s per-call budget almost entirely for the LLM.
"""
import json
import re
from pathlib import Path
from typing import List, Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CATALOG_PATH = Path(__file__).resolve().parent.parent / "data" / "catalog.json"

# "(Entry Level)" / "(New)" / "(Advanced Level)" suffixes are everywhere in
# SHL's naming convention and would otherwise dominate cosine similarity
# for any query that mentions seniority (e.g. "mid-level"), pulling in
# unrelated technologies that happen to share a "(...Level)" suffix.
EXTRA_STOPWORDS = ["new", "level", "entry", "advanced", "intermediate", "basic"]

# Expand common tech / role abbreviations so short queries retrieve well
# against short catalog names (e.g. "js" -> "javascript").
SYNONYMS = {
    "js": "javascript",
    "ts": "typescript",
    "py": "python",
    "sql": "sql database",
    "oop": "object oriented programming",
    "sde": "software developer engineer",
    "swe": "software developer engineer",
    "qa": "quality assurance testing",
    "ml": "machine learning",
    "ai": "artificial intelligence",
    "cs": "customer service",
    "csr": "customer service representative",
    "hr": "human resources",
    "biz dev": "business development",
    "bdm": "business development manager",
    "pm": "project manager product manager",
}

TYPE_CODE_TO_NAME = {
    "A": "Ability & Aptitude",
    "B": "Biodata & Situational Judgement",
    "C": "Competencies",
    "D": "Development & 360",
    "E": "Assessment Exercises",
    "K": "Knowledge & Skills",
    "P": "Personality & Behavior",
    "S": "Simulations",
    "U": "Unclassified",
}


def _expand_synonyms(text: str) -> str:
    words = re.findall(r"[a-zA-Z0-9+#.]+", text.lower())
    extra = [SYNONYMS[w] for w in words if w in SYNONYMS]
    return text + " " + " ".join(extra)


class Catalog:
    def __init__(self, path: Path = CATALOG_PATH):
        self.records = json.loads(path.read_text(encoding="utf-8"))
        self._by_url = {r["url"]: r for r in self.records}
        corpus = [_expand_synonyms(r["search_text"]) for r in self.records]
        stop_words = list(TfidfVectorizer(stop_words="english").get_stop_words()) + EXTRA_STOPWORDS
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), min_df=1, stop_words=stop_words
        )
        self.matrix = self.vectorizer.fit_transform(corpus)

    def __len__(self):
        return len(self.records)

    def get(self, url: str) -> Optional[dict]:
        return self._by_url.get(url)

    def find_by_name(self, name: str) -> Optional[dict]:
        name_low = name.strip().lower()
        for r in self.records:
            if r["name"].strip().lower() == name_low:
                return r
        # Safe direction only: the given token literally appears inside a
        # catalog name (e.g. "OPQ32r" -> "Occupational Personality
        # Questionnaire OPQ32r"). We deliberately don't match the reverse
        # direction (catalog name contained in an arbitrary token/phrase),
        # since that matches short catalog names against unrelated free text.
        for r in self.records:
            if name_low and name_low in r["name"].lower():
                return r
        return None

    def search(
        self,
        query: str,
        k: int = 10,
        include_types: Optional[List[str]] = None,
        exclude_types: Optional[List[str]] = None,
        max_duration: Optional[int] = None,
        remote_only: bool = False,
        adaptive_only: bool = False,
    ) -> List[dict]:
        if not query.strip():
            return []
        q = _expand_synonyms(query)
        q_vec = self.vectorizer.transform([q])
        sims = cosine_similarity(q_vec, self.matrix)[0]

        # exclude_types / duration / remote / adaptive are hard filters.
        # include_types is handled separately below as a *guarantee*, not a
        # filter or a blanket score boost: boosting every row of a type
        # used to drown out the real (unboosted, lower-scoring) matches
        # entirely. Instead we rank purely on textual relevance first, then
        # top up with the single best match per requested type that's
        # missing -- so "add a personality test" extends the Java shortlist
        # instead of replacing it with ten unrelated personality products.
        pool = []
        for idx, rec in enumerate(self.records):
            if exclude_types and rec["test_type"] in exclude_types:
                continue
            if max_duration and rec["duration_minutes"] and rec["duration_minutes"] > max_duration:
                continue
            if remote_only and not rec["remote_testing"]:
                continue
            if adaptive_only and not rec["adaptive_irt"]:
                continue
            pool.append((float(sims[idx]), rec))

        pool.sort(key=lambda x: x[0], reverse=True)
        relevant = [(s, r) for s, r in pool if s > 0]
        if relevant:
            # Don't pad a shortlist out to k with noise: a query about one
            # narrow skill should return a handful of tight matches, not 10
            # loosely-related ones. Keep anything reasonably close to the
            # best match, always keeping at least the top hit.
            top_score = relevant[0][0]
            threshold = max(0.08, top_score * 0.25)
            relevant = [(s, r) for s, r in relevant if s >= threshold] or relevant[:1]
        results = [r for _, r in relevant[:k]]

        if include_types:
            have = {r["test_type"] for r in results}
            missing = [t for t in include_types if t not in have]
            if missing:
                # Best (highest-sim) row per missing type, from the full
                # (unthresholded) filtered pool -- e.g. a personality test's
                # name legitimately won't score well against "Java". Ties at
                # zero similarity are broken toward well-known, general
                # instruments (e.g. "Motivation Questionnaire", "OPQ") over
                # narrow report/report-add-on variants.
                GENERIC_HINTS = ("questionnaire", "opq", "personality", "verify", "inventory")

                def sort_key(item):
                    sim, rec = item
                    generic_bonus = 0.01 if any(h in rec["name"].lower() for h in GENERIC_HINTS) else 0.0
                    return sim + generic_bonus

                by_type = {}
                for s, r in sorted(pool, key=sort_key, reverse=True):
                    t = r["test_type"]
                    if t in missing and t not in by_type:
                        by_type[t] = r
                for t in missing:
                    if t in by_type:
                        if len(results) >= k:
                            results = results[:-1]
                        results.append(by_type[t])

        return results[:k]


_catalog_singleton: Optional[Catalog] = None


def get_catalog() -> Catalog:
    global _catalog_singleton
    if _catalog_singleton is None:
        _catalog_singleton = Catalog()
    return _catalog_singleton
