"""
RAG Playground — FastAPI backend.
Multi-file upload, dynamic embedding models, model comparison + strategy comparison,
relevance marking, history, analytics.
"""

import os
import time
import uuid
import queue
import threading
import traceback
from typing import List, Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from backend.file_parser import extract_text, SUPPORTED_EXTENSIONS
from backend.chunking import run_all_strategies
from backend import database as db
from backend import embedders
from backend import reranker
from backend import supermemory_strategy as sm

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "uploads")

# SemanticSplitter needs an embedding model to find topic shifts. It stays fixed,
# so every embedding model is compared on exactly the same chunks.
CHUNKING_MODEL_NAME = "BAAI/bge-base-en-v1.5"

# Models created the first time the database is set up. More can be added in the Models tab.
SEED_MODELS = [
    {"display_name": "bge-base", "model_name": "BAAI/bge-base-en-v1.5", "provider": "local",
     "query_prompt": "Represent this sentence for searching relevant passages: ", "is_default": True},
    {"display_name": "EmbeddingGemma", "model_name": "google/embeddinggemma-300m", "provider": "local",
     "query_prompt": "task: search result | query: ", "doc_prompt": "title: none | text: "},
    {"display_name": "Qwen3-0.6B", "model_name": "Qwen/Qwen3-Embedding-0.6B", "provider": "local",
     "query_prompt": "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"},
    {"display_name": "OpenAI 3-small", "model_name": "text-embedding-3-small", "provider": "openai",
     "api_key": os.environ.get("OPENAI_API_KEY"),
     "active": bool(os.environ.get("OPENAI_API_KEY"))},
]

STRATEGY_INFO = {
    "sentence_splitter": ("SentenceSplitter", "Splits on sentence boundaries (256 tokens, 30 overlap)"),
    "semantic_splitter": ("SemanticSplitter", "AI-based, detects topic shifts (max 1024 tokens per chunk)"),
    "hierarchical_splitter": ("HierarchicalNodeParser", "3 levels — search leaf, return parent for context"),
}

app = FastAPI(title="RAG Chunking Playground")

embed_model_ll: HuggingFaceEmbedding = None


@app.on_event("startup")
def startup():
    global embed_model_ll

    print("Initializing database...")
    db.init_db(SEED_MODELS)

    print(f"Loading chunking model: {CHUNKING_MODEL_NAME}...")
    embed_model_ll = HuggingFaceEmbedding(model_name=CHUNKING_MODEL_NAME)
    default = db.get_default_model()
    if default:
        print(f"Loading default embedding model: {default['model_name']}...")
        try:
            embedders.embed_query(default, "warm up")
        except Exception as e:
            # Don't block startup — the model can be fixed from the Models tab
            print(f"⚠️  Default model \"{default['display_name']}\" failed: {str(e)[:200]} "
                  f"— fix it in the Models tab")
    print("Models loaded!")

    threading.Thread(target=_sync_worker, daemon=True).start()

    sm_ok = sm.health_check()
    print(f"Supermemory ({sm.SUPERMEMORY_BASE_URL}): {'✅ connected' if sm_ok else '⚠️  unreachable — uploads/search will skip Supermemory'}")

    print("Server ready.")
    os.makedirs(UPLOAD_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Embedding a document with one model (used by upload and background sync)
# ---------------------------------------------------------------------------

EMBED_BATCH = 8  # small batches keep progress fresh and let searches interleave


def embed_document(doc_id: str, model: dict) -> bool:
    items = db.get_chunks_to_embed(doc_id)
    total = len(items)
    db.set_model_status(doc_id, model["id"], "embedding", done=0, total=total, error=None)
    try:
        start = time.time()
        for i in range(0, total, EMBED_BATCH):
            batch = items[i:i + EMBED_BATCH]
            vectors = embedders.embed(model, [t for _, _, t in batch], kind="doc")
            db.insert_embeddings(doc_id, model["id"],
                                 [(s, cid, v) for (s, cid, _), v in zip(batch, vectors)])
            db.set_model_status(doc_id, model["id"], "embedding", done=i + len(batch))
            if not model.get("dimensions") and vectors:
                model["dimensions"] = len(vectors[0])
                db.update_model(model["id"], {"dimensions": model["dimensions"]})
        db.set_model_status(doc_id, model["id"], "done", done=total,
                            seconds=time.time() - start, error=None)
        return True
    except Exception as e:
        traceback.print_exc()
        db.set_model_status(doc_id, model["id"], "failed", error=str(e)[:500])
        return False


# Background sync — one worker so large local models are never loaded twice at once
_sync_queue: "queue.Queue[tuple]" = queue.Queue()


def _sync_worker():
    while True:
        doc_id, model_id = _sync_queue.get()
        try:
            model = db.get_model(model_id)
            if model and model["active"] and db.get_document(doc_id):
                embed_document(doc_id, model)
        except Exception:
            traceback.print_exc()
        finally:
            _sync_queue.task_done()


def queue_sync(doc_id: str = None) -> int:
    jobs = db.get_jobs_to_sync(doc_id)
    for d, m in jobs:
        db.set_model_status(d, m, "queued", error=None)
        _sync_queue.put((d, m))
    return len(jobs)


# ---------------------------------------------------------------------------
# Serve frontend
# ---------------------------------------------------------------------------

@app.get("/")
def serve_frontend():
    return FileResponse(
        os.path.join(os.path.dirname(__file__), "..", "frontend", "index.html")
    )


# ---------------------------------------------------------------------------
# API: Upload documents (multi-file)
# ---------------------------------------------------------------------------

@app.post("/api/upload")
def upload_documents(files: List[UploadFile] = File(...), embed_all: bool = Form(True)):
    """embed_all=True  → wait until every active model has embedded the document.
       embed_all=False → wait for the default model only; others stay pending until Sync."""
    results = []
    errors = []

    for file in files:
        ext = os.path.splitext(file.filename)[1].lower()
        if ext not in SUPPORTED_EXTENSIONS:
            errors.append({"filename": file.filename, "error": f"Unsupported type: {ext}"})
            continue

        # Duplicate check by original filename
        if db.filename_exists(file.filename):
            errors.append({"filename": file.filename, "error": "File already uploaded"})
            continue

        doc_id = uuid.uuid4().hex[:12]
        # Keep original filename (no prefix)
        file_path = os.path.join(UPLOAD_DIR, file.filename)

        content = file.file.read()
        with open(file_path, "wb") as f:
            f.write(content)

        try:
            text = extract_text(file_path)
            if not text.strip():
                errors.append({"filename": file.filename, "error": "No text extracted"})
                if os.path.exists(file_path):
                    os.remove(file_path)
                continue

            db.save_document(doc_id, file.filename, file_path, len(content), len(text))

            strategies = run_all_strategies(text, embed_model_ll)

            conn = db.get_connection()
            chunk_counts = {}
            for strategy_key, data in strategies.items():
                if strategy_key == "hierarchical_splitter":
                    h_nodes = data["hierarchical_nodes"]
                    db.insert_hierarchical_chunks(conn, doc_id, h_nodes)
                    levels = {}
                    for n in h_nodes:
                        levels[n["level"]] = levels.get(n["level"], 0) + 1
                    chunk_counts[strategy_key] = {"total": len(h_nodes), "levels": levels}
                else:
                    db.insert_standard_chunks(conn, strategy_key, doc_id, data["chunks"])
                    chunk_counts[strategy_key] = {"total": len(data["chunks"])}
            conn.close()

            # Every active model starts as pending; the ones we run now become done/failed
            models = db.get_models(active_only=True)
            for m in models:
                db.set_model_status(doc_id, m["id"], "pending")
            to_run = models if embed_all else [m for m in models if m["is_default"]]
            model_results = {m["display_name"]: embed_document(doc_id, m) for m in to_run}

            # 4th strategy: send extracted text to Supermemory
            try:
                sm_resp = sm.add_document(doc_id, text, file.filename)
                sm_id = sm_resp.get("id", "")
                print(f"Supermemory OK: {sm_resp}")
                chunk_counts["supermemory"] = {"total": "managed"}
                if sm_id:
                    db.update_supermemory_id(doc_id, sm_id)
            except Exception as sm_err:
                print(f"Supermemory failed for {file.filename}: {sm_err}")
                chunk_counts["supermemory"] = {"total": "failed"}

            db.update_document_status(doc_id, "ready", chunk_counts)

            results.append({
                "doc_id": doc_id,
                "filename": file.filename,
                "char_count": len(text),
                "chunk_counts": chunk_counts,
                "models": model_results,
                "status": "ready",
            })

        except Exception as e:
            db.update_document_status(doc_id, "error")
            traceback.print_exc()
            errors.append({"filename": file.filename, "error": str(e)})

    return {"uploaded": results, "errors": errors}


# ---------------------------------------------------------------------------
# API: Sync (embed pending/failed models in the background)
# ---------------------------------------------------------------------------

@app.post("/api/documents/{doc_id}/sync")
def sync_document(doc_id: str):
    if not db.get_document(doc_id):
        raise HTTPException(404, "Document not found")
    return {"queued": queue_sync(doc_id)}


@app.post("/api/sync-all")
def sync_all():
    return {"queued": queue_sync()}


# ---------------------------------------------------------------------------
# API: Embedding models
# ---------------------------------------------------------------------------

def _public_model(m: dict) -> dict:
    """Never send the API key back to the browser — only a masked hint."""
    key = m.pop("api_key", None)
    m["api_key_hint"] = f"{key[:3]}…{key[-4:]}" if key and len(key) > 8 else ("set" if key else None)
    m["missing_docs"] = db.count_missing_docs(m["id"])
    return m


@app.get("/api/models")
def list_models():
    return [_public_model(m) for m in db.get_models()]


class ModelCreate(BaseModel):
    model_name: str
    provider: str = "local"
    display_name: Optional[str] = None
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    query_prompt: str = ""
    doc_prompt: str = ""
    max_input_tokens: Optional[int] = None
    output_dimensions: Optional[int] = None   # only for Matryoshka (MRL) models


@app.post("/api/models")
def create_model(req: ModelCreate):
    name = req.model_name.strip()
    if req.provider not in ("local", "openai"):
        raise HTTPException(400, "Provider must be 'local' or 'openai'")
    if not name:
        raise HTTPException(400, "Model name is required")
    if req.provider == "openai" and not req.api_key:
        raise HTTPException(400, "API key is required for API models")
    out_dims = req.output_dimensions or None
    if db.model_exists(req.provider, name, out_dims):
        raise HTTPException(400, "This model is already added" + (f" at {out_dims} dimensions" if out_dims else ""))

    candidate = {
        "model_name": name, "provider": req.provider, "api_key": req.api_key,
        "base_url": req.base_url or None, "query_prompt": req.query_prompt,
        "doc_prompt": req.doc_prompt, "max_input_tokens": req.max_input_tokens or None,
        "output_dimensions": out_dims,
    }
    try:
        dims = embedders.test_model(candidate)  # downloads local models on first use
    except Exception as e:
        raise HTTPException(400, f"Could not load model: {e}")

    if out_dims and dims < out_dims:
        raise HTTPException(400, f"Model only outputs {dims} dimensions — choose a smaller size")
    default_name = name.split("/")[-1] + (f" @{out_dims}" if out_dims else "")
    model_id = db.add_model(req.display_name or default_name, name, req.provider,
                            req.api_key, req.base_url or None, req.query_prompt,
                            req.doc_prompt, dims, req.max_input_tokens or None, out_dims)
    return _public_model(db.get_model(model_id))


class ModelUpdate(BaseModel):
    display_name: Optional[str] = None
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    query_prompt: Optional[str] = None
    max_input_tokens: Optional[int] = None   # 0 clears the limit
    active: Optional[bool] = None
    is_default: Optional[bool] = None


@app.patch("/api/models/{model_id}")
def edit_model(model_id: int, req: ModelUpdate):
    model = db.get_model(model_id)
    if not model:
        raise HTTPException(404, "Model not found")
    fields = req.model_dump(exclude_none=True)
    if fields.get("active") is False and model["is_default"]:
        raise HTTPException(400, "The default model can't be deactivated")
    if fields.get("api_key") == "":
        fields.pop("api_key")
    if fields.get("max_input_tokens") == 0:
        fields["max_input_tokens"] = None
    db.update_model(model_id, fields)
    return _public_model(db.get_model(model_id))


@app.post("/api/models/{model_id}/test")
def test_model(model_id: int):
    model = db.get_model(model_id)
    if not model:
        raise HTTPException(404, "Model not found")
    try:
        start = time.time()
        dims = embedders.test_model(model)
        db.update_model(model_id, {"dimensions": dims})
        return {"ok": True, "dimensions": dims, "ms": round((time.time() - start) * 1000)}
    except Exception as e:
        return {"ok": False, "error": str(e)[:300]}


@app.delete("/api/models/{model_id}")
def remove_model(model_id: int):
    model = db.get_model(model_id)
    if not model:
        raise HTTPException(404, "Model not found")
    if model["is_default"]:
        raise HTTPException(400, "The default model can't be deleted")
    db.delete_model(model_id)
    return {"status": "deleted"}


@app.post("/api/models/{model_id}/retest")
def retest_model(model_id: int):
    """Run this model on every rated question it hasn't answered yet.
    The correct chunks are already marked, so it gets scored instantly."""
    model = db.get_model(model_id)
    if not model:
        raise HTTPException(404, "Model not found")
    added = 0
    for s in db.get_rated_searches():
        res = s["results"]
        if any(e["model_id"] == model_id for e in res.get("models", [])):
            continue
        res.setdefault("models", []).append(
            _run_model_search(model, s["query"], res["strategy"], res.get("top_k", 3)))
        db.update_search_results(s["id"], res)
        added += 1
    return {"retested": added}


# ---------------------------------------------------------------------------
# API: Search — Embedding Model Comparison
# ---------------------------------------------------------------------------

def _ranking(hits: list) -> list:
    return [{"key": h["chunk_key"], "filename": h["filename"]} for h in hits[:db.RANKING_DEPTH]]


def _run_model_search(model: dict, query: str, strategy: str, top_k: int,
                      rerank: bool = False, candidates: int = reranker.DEFAULT_CANDIDATES) -> dict:
    start = time.time()
    query_embedding = embedders.embed_query(model, query)
    query_ms = round((time.time() - start) * 1000)

    depth = max(top_k, db.RANKING_DEPTH, candidates if rerank else 0)
    hits = db.search_strategy(strategy, model["id"], query_embedding, depth)
    entry = {
        "model_id": model["id"],
        "name": model["display_name"],
        "model_name": model["model_name"],
        "dimensions": model["dimensions"] or len(query_embedding),
        "query_ms": query_ms,
        "missing_docs": db.count_missing_docs(model["id"]),
        "results": hits[:top_k],
        # Top 10 of plain vector search — always kept, so the embedding-model
        # leaderboard is never mixed with reranked results
        "ranking": _ranking(hits),
    }
    if rerank:
        reranked, rerank_ms = reranker.rerank(query, hits[:candidates])
        entry.update({"reranked": True, "rerank_ms": rerank_ms, "candidates": candidates,
                      "results": reranked[:top_k], "ranking_reranked": _ranking(reranked)})
    return entry


class ModelSearchRequest(BaseModel):
    query: str
    top_k: int = 3
    strategy: str = "sentence_splitter"
    model_ids: List[int]
    rerank: bool = False
    candidates: int = reranker.DEFAULT_CANDIDATES


@app.post("/api/search/models")
def search_models(req: ModelSearchRequest):
    if req.strategy not in STRATEGY_INFO:
        raise HTTPException(400, "Unknown chunking strategy")
    if not req.model_ids:
        raise HTTPException(400, "Select at least one model")

    if req.rerank and not 1 <= req.candidates <= 100:
        raise HTTPException(400, "Candidates must be between 1 and 100")
    if req.rerank and not reranker.is_available():
        raise HTTPException(400, "Reranker needs a DeepInfra API key — add a DeepInfra model first")

    entries = []
    for model_id in req.model_ids:
        model = db.get_model(model_id)
        if not model:
            continue
        try:
            entries.append(_run_model_search(model, req.query, req.strategy, req.top_k,
                                             req.rerank, req.candidates))
        except Exception as e:
            traceback.print_exc()
            entries.append({"model_id": model_id, "name": model["display_name"],
                            "model_name": model["model_name"], "dimensions": model["dimensions"],
                            "results": [], "ranking": [], "error": str(e)[:300]})

    results = {"strategy": req.strategy, "strategy_name": STRATEGY_INFO[req.strategy][0],
               "top_k": req.top_k, "models": entries}
    if req.rerank:
        results["rerank"] = {"model": reranker.RERANKER_MODEL, "candidates": req.candidates}
    search_id = db.save_search(req.query, "models", results)
    return {"query": req.query, "search_id": search_id, "mode": "models", "results": results,
            "marks": {}, "vote": None, "none_correct": False}


# ---------------------------------------------------------------------------
# API: Search — Strategy Comparison (one model, all strategies + Supermemory)
# ---------------------------------------------------------------------------

class SearchRequest(BaseModel):
    query: str
    top_k: int = 3
    model_id: Optional[int] = None


@app.post("/api/search")
def search_all(req: SearchRequest):
    model = db.get_model(req.model_id) if req.model_id else db.get_default_model()
    if not model:
        raise HTTPException(404, "Model not found")
    query_embedding = embedders.embed_query(model, req.query)

    strategies = {}
    for key, (name, description) in STRATEGY_INFO.items():
        strategies[key] = {
            "name": name,
            "description": description,
            "results": db.search_strategy(key, model["id"], query_embedding, req.top_k),
        }

    # 4th strategy: Supermemory (uses its own embedding)
    try:
        sm_results = sm.search(req.query, req.top_k)
        strategies["supermemory"] = {
            "name": "Supermemory",
            "description": "Graph memory engine — own parser, chunking, and hybrid search",
            "results": sm_results,
        }
    except Exception as sm_err:
        print(f"Supermemory search error: {sm_err}")
        strategies["supermemory"] = {
            "name": "Supermemory",
            "description": "Graph memory engine — own parser, chunking, and hybrid search",
            "results": [],
            "error": str(sm_err),
        }

    results = {"model_id": model["id"], "model_name": model["display_name"],
               "missing_docs": db.count_missing_docs(model["id"]), "strategies": strategies}
    search_id = db.save_search(req.query, "strategies", results)
    return {"query": req.query, "search_id": search_id, "mode": "strategies", "results": results}


# ---------------------------------------------------------------------------
# API: Relevance marks + votes
# ---------------------------------------------------------------------------

class MarkRequest(BaseModel):
    chunk_key: str
    relevant: Optional[bool] = None   # null clears the mark


@app.post("/api/searches/{search_id}/mark")
def mark_chunk(search_id: int, req: MarkRequest):
    if not db.get_search_detail(search_id):
        raise HTTPException(404, "Search not found")
    db.set_mark(search_id, req.chunk_key, req.relevant)
    if req.relevant:
        db.set_none_correct(search_id, False)
    return {"ok": True}


class NoneCorrectRequest(BaseModel):
    value: bool


@app.post("/api/searches/{search_id}/none-correct")
def none_correct(search_id: int, req: NoneCorrectRequest):
    detail = db.get_search_detail(search_id)
    if not detail:
        raise HTTPException(404, "Search not found")
    if req.value:  # "None are correct" replaces any ✓ marks
        for key, relevant in detail["marks"].items():
            if relevant:
                db.set_mark(search_id, key, None)
    db.set_none_correct(search_id, req.value)
    return {"ok": True}


class VoteRequest(BaseModel):
    model_id: Optional[int] = None


@app.post("/api/searches/{search_id}/vote")
def vote(search_id: int, req: VoteRequest):
    if not db.get_search_detail(search_id):
        raise HTTPException(404, "Search not found")
    db.set_vote(search_id, req.model_id)
    return {"ok": True}


# ---------------------------------------------------------------------------
# API: Documents
# ---------------------------------------------------------------------------

@app.get("/api/documents")
def list_documents():
    return db.get_documents()


@app.get("/api/documents/{doc_id}")
def get_document(doc_id: str):
    doc = db.get_document(doc_id)
    if not doc:
        raise HTTPException(404, "Document not found")
    return doc


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str):
    doc = db.get_document(doc_id)
    if not doc:
        raise HTTPException(404, "Document not found")

    db.delete_document(doc_id)
    sm.delete_document(doc_id, doc.get("supermemory_id"))

    if doc.get("file_path") and os.path.exists(doc["file_path"]):
        os.remove(doc["file_path"])

    return {"status": "deleted", "doc_id": doc_id}


# ---------------------------------------------------------------------------
# API: File preview
# ---------------------------------------------------------------------------

@app.get("/api/documents/{doc_id}/preview")
def preview_document(doc_id: str):
    doc = db.get_document(doc_id)
    if not doc:
        raise HTTPException(404, "Document not found")

    file_path = doc["file_path"]
    if not os.path.exists(file_path):
        raise HTTPException(404, "File not found on disk")

    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        return FileResponse(file_path, media_type="application/pdf")
    else:
        text = extract_text(file_path)
        return {"type": "text", "content": text, "filename": doc["filename"]}


# ---------------------------------------------------------------------------
# API: Search history (global flat list)
# ---------------------------------------------------------------------------

@app.get("/api/history")
def get_history():
    return db.get_all_history()


@app.get("/api/history/{search_id}")
def get_search_detail(search_id: int):
    detail = db.get_search_detail(search_id)
    if not detail:
        raise HTTPException(404, "Search not found")
    return detail


# ---------------------------------------------------------------------------
# API: Analytics (global)
# ---------------------------------------------------------------------------

@app.get("/api/analytics")
def get_analytics():
    return db.get_analytics()


@app.get("/api/analytics/models")
def get_model_analytics():
    return db.get_model_analytics()


@app.get("/api/reranker")
def get_reranker_info():
    return reranker.info()


@app.get("/api/analytics/reranker")
def get_reranker_analytics():
    return db.get_reranker_analytics()
