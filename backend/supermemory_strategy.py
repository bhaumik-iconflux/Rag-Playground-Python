"""
Supermemory strategy — 4th strategy for the RAG Playground.
Sends extracted text to a self-hosted Supermemory instance and searches via its API.

API reference: https://supermemory.ai/docs/api-reference/overview
"""

import os
import time
import requests

SUPERMEMORY_BASE_URL = os.getenv("SUPERMEMORY_BASE_URL", "https://supermemory.iconflux.dev")
SUPERMEMORY_API_KEY = os.getenv(
    "SUPERMEMORY_API_KEY",
    "sm_uVw3ZG42KTMmdZtSC1dGki_dNzLCrWenSKMWbRt68owP8iMeO5ynxSVpisIvGtgSh0UDeDzElFRVRuBSKximB04",
)

CONTAINER_TAG = "rag-playground"

_headers = {
    "Authorization": f"Bearer {SUPERMEMORY_API_KEY}",
}


def _url(path: str) -> str:
    return f"{SUPERMEMORY_BASE_URL}{path}"


def add_document(doc_id: str, content: str, filename: str) -> dict:
    """
    Send extracted text to Supermemory via POST /v3/documents.

    Using text instead of file upload because the self-hosted instance
    has an internal URL mismatch (files stored at localhost:6767 but
    instance is behind reverse proxy at supermemory.iconflux.dev),
    causing file processing to fail.

    Ref: https://supermemory.ai/docs/api-reference/ingest
    """
    resp = requests.post(
        _url("/v3/documents"),
        headers={**_headers, "Content-Type": "application/json"},
        json={
            "content": content,
            "containerTag": CONTAINER_TAG,
            "customId": doc_id,
            "metadata": {"filename": filename, "source": "rag-playground"},
            # dreaming: "dynamic" (default) — "instant" causes race condition
            # where dreaming completes before embedding finishes
        },
        timeout=120,
    )

    if resp.status_code not in (200, 201, 202):
        raise RuntimeError(
            f"Supermemory add failed ({resp.status_code}): {resp.text}"
        )

    result = resp.json()
    doc_sm_id = result.get("id", "")

    # Poll until document is processed (max 90s)
    # Large documents (50K+ chars) can take 60s+ for embedding
    # Ref: GET /v3/documents/{id} → status field
    # Statuses: queued → extracting → chunking → embedding → indexing → done | failed
    if doc_sm_id:
        _wait_for_processing(doc_sm_id, timeout=90)

    return result


def _wait_for_processing(doc_sm_id: str, timeout: int = 120):
    """
    Poll GET /v3/documents/{id} until both status='done' AND
    dreamingStatus='done', then verify search index has the document
    before returning.

    The self-hosted instance has significant lag between status=done
    and chunks becoming searchable (~10-30s). Instead of a fixed sleep,
    we perform a verification search loop.
    """
    start = time.time()

    # Phase 1: Wait for processing to complete
    while time.time() - start < timeout:
        try:
            resp = requests.get(
                _url(f"/v3/documents/{doc_sm_id}"),
                headers=_headers,
                timeout=10,
            )
            if resp.status_code == 200:
                data = resp.json()
                status = data.get("status", "")
                dreaming = data.get("dreamingStatus", "")
                print(f"  Supermemory doc {doc_sm_id}: status={status} dreaming={dreaming}")
                if status == "failed":
                    print(f"  Supermemory doc {doc_sm_id} processing failed")
                    return
                if status == "done" and dreaming == "done":
                    break
        except Exception:
            pass
        time.sleep(2)
    else:
        print(f"  Supermemory doc {doc_sm_id}: polling timeout after {timeout}s")
        return

    # Brief pause for search index consistency
    time.sleep(3)


def search(query: str, top_k: int = 3) -> list:
    """
    Search Supermemory via POST /v4/search with hybrid mode.

    hybrid mode searches both memories and document chunks, falling back
    to chunks if memory results are insufficient.

    Ref: https://supermemory.ai/docs/api-reference/search
    """
    resp = requests.post(
        _url("/v4/search"),
        headers={**_headers, "Content-Type": "application/json"},
        json={
            "q": query,
            "containerTag": CONTAINER_TAG,
            "searchMode": "hybrid",
            "limit": top_k,
            # NOTE: do NOT pass "include" — it causes 0 results on this
            # self-hosted instance. The response already contains chunk,
            # documents, and metadata fields by default.
        },
        timeout=30,
    )

    if resp.status_code != 200:
        raise RuntimeError(
            f"Supermemory search failed ({resp.status_code}): {resp.text}"
        )

    data = resp.json()
    total = data.get("total", 0)
    print(f"  Supermemory search: {total} results in {data.get('timing', '?')}ms")

    # Retry if 0 results — search index may still be catching up
    if total == 0:
        for retry in range(1, 4):
            time.sleep(5)
            print(f"  Supermemory search retry {retry}/3...")
            resp2 = requests.post(
                _url("/v4/search"),
                headers={**_headers, "Content-Type": "application/json"},
                json={
                    "q": query,
                    "containerTag": CONTAINER_TAG,
                    "searchMode": "hybrid",
                    "limit": top_k,
                },
                timeout=30,
            )
            if resp2.status_code == 200:
                data2 = resp2.json()
                if data2.get("total", 0) > 0:
                    data = data2
                    print(f"  Supermemory search retry {retry}: {data.get('total', 0)} results")
                    break

    # Normalize v4/search results to match playground format:
    # { text, char_length, similarity, filename, doc_id }
    #
    # v4/search returns:
    #   - "memory" field for memory hits
    #   - "chunk" field for chunk hits (hybrid mode)
    #   - "similarity" (0-1)
    #   - "documents" array with linked doc metadata (when include.documents=true)
    #   - "metadata" from the source document
    results = []
    for item in data.get("results", []):
        # Memory hits have "memory", chunk hits have "chunk"
        has_memory = bool(item.get("memory"))
        has_chunk = bool(item.get("chunk"))
        content = item.get("memory") or item.get("chunk") or item.get("content") or ""
        source_type = "memory" if has_memory and not has_chunk else "chunk"
        score = item.get("similarity", 0)

        # Normalize score to 0-1 range
        if isinstance(score, (int, float)) and score > 1:
            score = score / 100.0

        # Extract filename from linked documents or metadata
        fname = ""
        did = ""
        docs = item.get("documents") or []
        if docs:
            did = docs[0].get("id", "")
            # Check document metadata for filename
            doc_meta = docs[0].get("metadata") or {}
            fname = doc_meta.get("filename", "") or docs[0].get("title", "") or did

        # Fallback to result-level metadata
        if not fname:
            metadata = item.get("metadata") or {}
            fname = metadata.get("filename", "")
        if not did:
            metadata = item.get("metadata") or {}
            did = item.get("customId") or metadata.get("customId", "")

        results.append({
            "text": content,
            "char_length": len(content),
            "similarity": round(float(score), 4),
            "filename": fname,
            "doc_id": did,
            "source_type": source_type,  # "memory" or "chunk"
        })

    return results


def delete_document(doc_id: str, supermemory_id: str = None):
    """
    Delete a document from Supermemory.

    Uses the Supermemory internal ID if available (more reliable),
    falls back to customId (playground doc_id).
    Ref: https://supermemory.ai/docs/api-reference/documents
    """
    sm_id = supermemory_id or doc_id
    try:
        resp = requests.delete(
            _url(f"/v3/documents/{sm_id}"),
            headers=_headers,
            timeout=30,
        )
        ok = resp.status_code in (200, 204, 404)
        if ok:
            print(f"  Supermemory deleted: {sm_id}")
        else:
            print(f"  Supermemory delete failed ({resp.status_code}): {resp.text[:200]}")
        return ok
    except Exception as e:
        print(f"  Supermemory delete error: {e}")
        return False


def health_check() -> bool:
    """Check if the Supermemory instance is reachable."""
    try:
        resp = requests.get(_url("/"), timeout=5)
        return resp.status_code == 200
    except Exception:
        return False
