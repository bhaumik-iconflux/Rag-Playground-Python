"""
Embedding Model Comparison — which model retrieves the right chunk most often?

All models search the SAME chunks (SentenceSplitter, 256 tokens / 30 overlap)
pooled from 5 documents, so the embedding model is the only thing that changes.

A retrieved chunk counts as correct when it comes from the expected document
and contains the question's evidence text.

Run from the rag_playground folder:
    python3 eval/embedding_compare.py
    python3 eval/embedding_compare.py --models bge qwen     # subset
"""

import os
import re
import sys
import json
import time
import argparse

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from backend.file_parser import extract_text
from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter

ROOT = os.path.join(os.path.dirname(__file__), "..")
UPLOAD_DIR = os.path.join(ROOT, "data", "uploads")
QUESTIONS_FILE = os.path.join(os.path.dirname(__file__), "eval_questions.json")
RESULTS_FILE = os.path.join(os.path.dirname(__file__), "results.json")
TOP_K = 10

# Each model gets the query/document format its authors recommend
MODELS = {
    "bge": {
        "name": "BAAI/bge-base-en-v1.5",
        "type": "local",
        "query_prompt": "Represent this sentence for searching relevant passages: ",
        "doc_prompt": "",
    },
    "gemma": {
        "name": "google/embeddinggemma-300m",
        "type": "local",
        "query_prompt": "task: search result | query: ",
        "doc_prompt": "title: none | text: ",
    },
    "qwen": {
        "name": "Qwen/Qwen3-Embedding-0.6B",
        "type": "local",
        "query_prompt": "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:",
        "doc_prompt": "",
    },
    "openai": {
        "name": "text-embedding-3-small",
        "type": "openai",
        "query_prompt": "",
        "doc_prompt": "",
    },
}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def normalize(text: str) -> str:
    """Collapse whitespace + lowercase so PDF line breaks don't break matching."""
    return re.sub(r"\s+", " ", text).strip().lower()


def build_corpus(doc_names: list) -> list:
    """Chunk every document with SentenceSplitter and pool all chunks together."""
    splitter = SentenceSplitter(chunk_size=256, chunk_overlap=30)
    corpus = []
    for name in doc_names:
        text = extract_text(os.path.join(UPLOAD_DIR, name))
        nodes = splitter.get_nodes_from_documents([Document(text=text)])
        for node in nodes:
            corpus.append({"doc": name, "text": node.text, "norm": normalize(node.text)})
        print(f"  {name}: {len(nodes)} chunks")
    return corpus


def correct_chunk_ids(question: dict, corpus: list) -> set:
    evidence = normalize(question["evidence"])
    return {
        i for i, c in enumerate(corpus)
        if c["doc"] == question["doc"] and evidence in c["norm"]
    }


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------

def get_openai_key() -> str | None:
    """Use OPENAI_API_KEY from the environment, else read it from backend/main.py."""
    key = os.environ.get("OPENAI_API_KEY")
    if key:
        return key
    with open(os.path.join(ROOT, "backend", "main.py")) as f:
        match = re.search(r'OPENAI_API_KEY\s*=\s*["\']([^"\']+)["\']', f.read())
    return match.group(1) if match else None


def embed_local(cfg: dict, queries: list, docs: list):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(cfg["name"])
    t0 = time.time()
    doc_emb = model.encode(docs, prompt=cfg["doc_prompt"], batch_size=16,
                           normalize_embeddings=True, show_progress_bar=True)
    doc_time = time.time() - t0

    t0 = time.time()
    query_emb = model.encode(queries, prompt=cfg["query_prompt"],
                             normalize_embeddings=True, show_progress_bar=False)
    query_time = time.time() - t0
    return query_emb, doc_emb, doc_time, query_time


def embed_openai(cfg: dict, queries: list, docs: list):
    from openai import OpenAI

    key = get_openai_key()
    if not key:
        raise RuntimeError("No OPENAI_API_KEY found (env or backend/main.py)")
    client = OpenAI(api_key=key)

    def encode(texts):
        vectors = []
        for i in range(0, len(texts), 100):
            resp = client.embeddings.create(model=cfg["name"], input=texts[i:i + 100])
            vectors.extend(d.embedding for d in resp.data)
        arr = np.array(vectors, dtype=np.float32)
        return arr / np.linalg.norm(arr, axis=1, keepdims=True)

    t0 = time.time()
    doc_emb = encode(docs)
    doc_time = time.time() - t0
    t0 = time.time()
    query_emb = encode(queries)
    query_time = time.time() - t0
    return query_emb, doc_emb, doc_time, query_time


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(key: str, questions: list, corpus: list, gold: list) -> dict:
    cfg = MODELS[key]
    print(f"\n▶ {cfg['name']}")

    queries = [q["question"] for q in questions]
    docs = [c["text"] for c in corpus]
    embed = embed_openai if cfg["type"] == "openai" else embed_local
    query_emb, doc_emb, doc_time, query_time = embed(cfg, queries, docs)

    # Embeddings are normalized, so dot product == cosine similarity
    scores = np.asarray(query_emb) @ np.asarray(doc_emb).T

    hits = {1: 0, 3: 0, 5: 0}
    doc_hit1 = 0
    mrr = 0.0
    per_question = []

    for qi, q in enumerate(questions):
        ranked = np.argsort(-scores[qi])[:TOP_K]
        rank = next((r + 1 for r, idx in enumerate(ranked) if idx in gold[qi]), None)

        for k in hits:
            if rank and rank <= k:
                hits[k] += 1
        if rank:
            mrr += 1 / rank
        if corpus[ranked[0]]["doc"] == q["doc"]:
            doc_hit1 += 1

        per_question.append({
            "id": q["id"],
            "rank": rank,
            "top1_doc": corpus[ranked[0]]["doc"],
            "top1_score": float(scores[qi][ranked[0]]),
        })

    n = len(questions)
    return {
        "model": cfg["name"],
        "dimensions": int(np.asarray(doc_emb).shape[1]),
        "hit@1": hits[1] / n,
        "hit@3": hits[3] / n,
        "hit@5": hits[5] / n,
        "mrr@10": mrr / n,
        "doc_hit@1": doc_hit1 / n,
        "corpus_embed_sec": round(doc_time, 1),
        "query_embed_sec": round(query_time, 2),
        "per_question": per_question,
    }


def print_table(results: list):
    print("\n" + "=" * 96)
    print(f"{'Model':<32}{'Dim':>6}{'Hit@1':>8}{'Hit@3':>8}{'Hit@5':>8}"
          f"{'MRR':>8}{'Doc@1':>8}{'Corpus s':>10}{'Query s':>9}")
    print("-" * 96)
    for r in sorted(results, key=lambda r: -r["mrr@10"]):
        print(f"{r['model']:<32}{r['dimensions']:>6}{r['hit@1']:>8.0%}{r['hit@3']:>8.0%}"
              f"{r['hit@5']:>8.0%}{r['mrr@10']:>8.3f}{r['doc_hit@1']:>8.0%}"
              f"{r['corpus_embed_sec']:>10}{r['query_embed_sec']:>9}")
    print("=" * 96)
    print("Hit@k = correct chunk in top k · MRR = 1/rank averaged · Doc@1 = top result from right document")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    args = parser.parse_args()

    with open(QUESTIONS_FILE) as f:
        questions = json.load(f)

    print("Building corpus...")
    corpus = build_corpus(sorted({q["doc"] for q in questions}))
    print(f"  Total: {len(corpus)} chunks")

    # Every question needs at least one chunk containing its evidence
    gold = [correct_chunk_ids(q, corpus) for q in questions]
    missing = [q["id"] for q, g in zip(questions, gold) if not g]
    if missing:
        print(f"\n⚠ Skipping questions with evidence not found in any chunk: {missing}")
        keep = [i for i, g in enumerate(gold) if g]
        questions = [questions[i] for i in keep]
        gold = [gold[i] for i in keep]
    print(f"  Evaluating {len(questions)} questions")

    results = []
    for key in args.models:
        try:
            results.append(evaluate(key, questions, corpus, gold))
        except Exception as e:
            print(f"  ✗ {MODELS[key]['name']} failed: {e}")

    if results:
        print_table(results)
        with open(RESULTS_FILE, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Per-question details saved to {RESULTS_FILE}")


if __name__ == "__main__":
    main()
