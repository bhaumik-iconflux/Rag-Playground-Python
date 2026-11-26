"""
Reranker — re-scores vector-search candidates with a cross-encoder (Qwen3-Reranker-4B on DeepInfra).

The embedding model compares question and chunk vectors made separately; the reranker reads the
question and each chunk together, so it judges "does this chunk answer the question?" much more
precisely. It is too slow to run on every chunk, so it only re-orders the top N candidates.

The DeepInfra API key is reused from any embedding model that points at DeepInfra.
"""

import time

import httpx

from . import database as db

RERANKER_MODEL = "Qwen/Qwen3-Reranker-4B"
RERANKER_URL = f"https://api.deepinfra.com/v1/inference/{RERANKER_MODEL}"
INSTRUCTION = "Given a question, retrieve passages from company documents that answer the question"
CANDIDATE_OPTIONS = (20, 30, 50)
DEFAULT_CANDIDATES = 30


def _api_key():
    for m in db.get_models():
        if m.get("api_key") and "deepinfra" in (m.get("base_url") or ""):
            return db.get_model(m["id"])["api_key"]
    return None


def is_available() -> bool:
    return _api_key() is not None


def info() -> dict:
    return {"model": RERANKER_MODEL, "available": is_available(),
            "candidates": list(CANDIDATE_OPTIONS), "default_candidates": DEFAULT_CANDIDATES}


def score(question: str, texts: list) -> list:
    """One relevance score (0–1) per text, in the same order."""
    if not texts:
        return []
    key = _api_key()
    if not key:
        raise RuntimeError("No DeepInfra API key found — add a DeepInfra model in the Models tab first")
    resp = httpx.post(RERANKER_URL, timeout=120, headers={"Authorization": f"Bearer {key}"},
                      json={"queries": [question], "documents": texts, "instruction": INSTRUCTION})
    if resp.status_code != 200:
        raise RuntimeError(f"Reranker error {resp.status_code}: {resp.text[:200]}")
    scores = resp.json().get("scores") or []
    if len(scores) != len(texts):
        raise RuntimeError("Reranker returned an unexpected number of scores")
    return scores


def rerank(question: str, hits: list) -> tuple:
    """Re-order vector-search hits. Returns (reranked hits, milliseconds).
    Each hit gets rerank_score and vector_rank (its position before reranking)."""
    start = time.time()
    texts = [h.get("text") or h.get("leaf_text") or "" for h in hits]
    scores = score(question, texts)
    ranked = [{**h, "rerank_score": s, "vector_rank": i + 1}
              for i, (h, s) in enumerate(zip(hits, scores))]
    ranked.sort(key=lambda h: -h["rerank_score"])
    return ranked, round((time.time() - start) * 1000)
