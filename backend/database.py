"""
Database — PostgreSQL + pgvector operations.

Chunks are stored once per strategy table (text only). Vectors live in
chunk_embeddings — one row per chunk per embedding model — so models with
different dimensions can share the same chunks.
"""

import os
import json
import psycopg2
from psycopg2.extras import execute_values

STRATEGY_TABLES = ["sentence_splitter", "semantic_splitter", "hierarchical_splitter"]
RANKING_DEPTH = 10  # how many results we keep per model for accuracy scoring


def get_connection():
    return psycopg2.connect(
        host=os.environ.get("DB_HOST", "/tmp"),
        port=int(os.environ.get("DB_PORT", 5432)),
        user=os.environ.get("DB_USER", os.getenv("USER", "iconflux")),
        dbname=os.environ.get("DB_NAME", "rag_playground"),
    )


def _fetch(sql: str, params=None) -> list:
    conn = get_connection()
    with conn.cursor() as cur:
        cur.execute(sql, params)
        rows = cur.fetchall()
    conn.close()
    return rows


def _execute(sql: str, params=None, returning: bool = False):
    conn = get_connection()
    with conn.cursor() as cur:
        cur.execute(sql, params)
        result = cur.fetchone()[0] if returning else None
    conn.commit()
    conn.close()
    return result


def init_db(seed_models: list):
    """Create all tables, enable pgvector and seed the default embedding models."""
    conn = get_connection()
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")

        cur.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id              TEXT PRIMARY KEY,
                filename        TEXT NOT NULL UNIQUE,
                file_path       TEXT NOT NULL,
                file_size       INTEGER NOT NULL,
                char_count      INTEGER NOT NULL,
                chunk_counts    JSONB DEFAULT '{}',
                status          TEXT DEFAULT 'processing',
                supermemory_id  TEXT,
                created_at      TIMESTAMP DEFAULT NOW()
            );
        """)

        cur.execute("""
            CREATE TABLE IF NOT EXISTS embedding_models (
                id              SERIAL PRIMARY KEY,
                display_name    TEXT NOT NULL,
                model_name      TEXT NOT NULL,
                provider        TEXT NOT NULL,          -- 'local' | 'openai'
                api_key         TEXT,
                base_url        TEXT,
                query_prompt    TEXT DEFAULT '',
                doc_prompt      TEXT DEFAULT '',
                dimensions      INTEGER,
                is_default      BOOLEAN DEFAULT FALSE,
                active          BOOLEAN DEFAULT TRUE,
                created_at      TIMESTAMP DEFAULT NOW()
            );
        """)
        # Longer texts are cut to this many tokens before embedding (API models reject them otherwise)
        cur.execute("ALTER TABLE embedding_models ADD COLUMN IF NOT EXISTS max_input_tokens INTEGER;")
        # Matryoshka models can be shortened: keep the first N numbers of each vector.
        # The same model may then be added several times, once per size.
        cur.execute("ALTER TABLE embedding_models ADD COLUMN IF NOT EXISTS output_dimensions INTEGER;")
        cur.execute("ALTER TABLE embedding_models DROP CONSTRAINT IF EXISTS embedding_models_provider_model_name_key;")
        cur.execute("""CREATE UNIQUE INDEX IF NOT EXISTS idx_model_variant
                       ON embedding_models (provider, model_name, COALESCE(output_dimensions, 0));""")

        # Chunk text — shared by every embedding model
        for table in ["sentence_splitter", "semantic_splitter"]:
            cur.execute(f"""
                CREATE TABLE IF NOT EXISTS {table} (
                    id            SERIAL PRIMARY KEY,
                    doc_id        TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    chunk_index   INTEGER NOT NULL,
                    content       TEXT NOT NULL,
                    char_length   INTEGER NOT NULL
                );
            """)

        cur.execute("""
            CREATE TABLE IF NOT EXISTS hierarchical_splitter (
                id              SERIAL PRIMARY KEY,
                doc_id          TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                node_id         TEXT NOT NULL,
                parent_node_id  TEXT,
                level           TEXT NOT NULL,
                content         TEXT NOT NULL,
                char_length     INTEGER NOT NULL
            );
        """)

        # One vector per chunk per model; no fixed dimension so any model fits
        cur.execute("""
            CREATE TABLE IF NOT EXISTS chunk_embeddings (
                id          SERIAL PRIMARY KEY,
                strategy    TEXT NOT NULL,
                chunk_id    INTEGER NOT NULL,
                doc_id      TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                model_id    INTEGER NOT NULL REFERENCES embedding_models(id) ON DELETE CASCADE,
                embedding   vector NOT NULL,
                UNIQUE (strategy, chunk_id, model_id)
            );
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_ce_model ON chunk_embeddings (model_id, strategy);")

        # Embedding progress of each document for each model
        cur.execute("""
            CREATE TABLE IF NOT EXISTS doc_model_status (
                doc_id      TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                model_id    INTEGER NOT NULL REFERENCES embedding_models(id) ON DELETE CASCADE,
                status      TEXT NOT NULL DEFAULT 'pending',  -- pending|queued|embedding|done|failed
                done        INTEGER DEFAULT 0,
                total       INTEGER DEFAULT 0,
                seconds     REAL DEFAULT 0,
                error       TEXT,
                PRIMARY KEY (doc_id, model_id)
            );
        """)

        cur.execute("""
            CREATE TABLE IF NOT EXISTS search_history (
                id              SERIAL PRIMARY KEY,
                query           TEXT NOT NULL,
                mode            TEXT NOT NULL DEFAULT 'strategies',  -- 'models' | 'strategies'
                results         JSONB NOT NULL,
                none_correct    BOOLEAN DEFAULT FALSE,
                created_at      TIMESTAMP DEFAULT NOW()
            );
        """)

        # ✓ / ✗ marks on result chunks (models mode)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS relevance_marks (
                search_id   INTEGER NOT NULL REFERENCES search_history(id) ON DELETE CASCADE,
                chunk_key   TEXT NOT NULL,
                relevant    BOOLEAN NOT NULL,
                PRIMARY KEY (search_id, chunk_key)
            );
        """)

        # 👍 Best answer — one vote per search
        cur.execute("""
            CREATE TABLE IF NOT EXISTS model_votes (
                search_id   INTEGER PRIMARY KEY REFERENCES search_history(id) ON DELETE CASCADE,
                model_id    INTEGER NOT NULL REFERENCES embedding_models(id) ON DELETE CASCADE
            );
        """)

        # Jobs interrupted by a server restart go back to pending
        cur.execute("UPDATE doc_model_status SET status = 'pending' WHERE status IN ('queued', 'embedding')")

        cur.execute("SELECT COUNT(*) FROM embedding_models")
        if cur.fetchone()[0] == 0:
            for m in seed_models:
                cur.execute(
                    """INSERT INTO embedding_models
                       (display_name, model_name, provider, api_key, query_prompt, doc_prompt, is_default, active)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
                    (m["display_name"], m["model_name"], m["provider"], m.get("api_key"),
                     m.get("query_prompt", ""), m.get("doc_prompt", ""),
                     m.get("is_default", False), m.get("active", True)),
                )
    conn.commit()
    conn.close()


# ---------------------------------------------------------------------------
# Embedding models
# ---------------------------------------------------------------------------

MODEL_COLUMNS = ("id, display_name, model_name, provider, api_key, base_url, query_prompt, "
                 "doc_prompt, dimensions, is_default, active, created_at, max_input_tokens, "
                 "output_dimensions")


def _model_row(row) -> dict:
    return {
        "id": row[0], "display_name": row[1], "model_name": row[2], "provider": row[3],
        "api_key": row[4], "base_url": row[5], "query_prompt": row[6] or "",
        "doc_prompt": row[7] or "", "dimensions": row[8], "is_default": row[9],
        "active": row[10], "created_at": row[11].isoformat() if row[11] else None,
        "max_input_tokens": row[12], "output_dimensions": row[13],
    }


def get_models(active_only: bool = False) -> list:
    where = "WHERE active" if active_only else ""
    rows = _fetch(f"SELECT {MODEL_COLUMNS} FROM embedding_models {where} ORDER BY is_default DESC, id")
    return [_model_row(r) for r in rows]


def get_model(model_id: int) -> dict | None:
    rows = _fetch(f"SELECT {MODEL_COLUMNS} FROM embedding_models WHERE id = %s", (model_id,))
    return _model_row(rows[0]) if rows else None


def get_default_model() -> dict | None:
    rows = _fetch(f"SELECT {MODEL_COLUMNS} FROM embedding_models WHERE is_default LIMIT 1")
    return _model_row(rows[0]) if rows else None


def model_exists(provider: str, model_name: str, output_dimensions=None) -> bool:
    return bool(_fetch("SELECT 1 FROM embedding_models WHERE provider = %s AND model_name = %s "
                       "AND COALESCE(output_dimensions, 0) = %s",
                       (provider, model_name, output_dimensions or 0)))


def add_model(display_name, model_name, provider, api_key, base_url,
              query_prompt, doc_prompt, dimensions, max_input_tokens=None,
              output_dimensions=None) -> int:
    model_id = _execute(
        """INSERT INTO embedding_models
           (display_name, model_name, provider, api_key, base_url, query_prompt, doc_prompt,
            dimensions, max_input_tokens, output_dimensions)
           VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id""",
        (display_name, model_name, provider, api_key, base_url, query_prompt, doc_prompt,
         dimensions, max_input_tokens, output_dimensions),
        returning=True,
    )
    # Every existing document now needs this model's vectors
    _execute(
        """INSERT INTO doc_model_status (doc_id, model_id, status)
           SELECT id, %s, 'pending' FROM documents ON CONFLICT DO NOTHING""",
        (model_id,),
    )
    return model_id


def update_model(model_id: int, fields: dict):
    allowed = {"display_name", "api_key", "base_url", "query_prompt", "active", "dimensions",
               "max_input_tokens"}
    sets = {k: v for k, v in fields.items() if k in allowed}
    if sets:
        cols = ", ".join(f"{k} = %s" for k in sets)
        _execute(f"UPDATE embedding_models SET {cols} WHERE id = %s", (*sets.values(), model_id))
    if fields.get("is_default"):
        _execute("UPDATE embedding_models SET is_default = (id = %s), "
                 "active = CASE WHEN id = %s THEN TRUE ELSE active END", (model_id, model_id))


def delete_model(model_id: int):
    """CASCADE removes the model's vectors, statuses and votes."""
    _execute("DELETE FROM embedding_models WHERE id = %s", (model_id,))


# ---------------------------------------------------------------------------
# Chunks + embeddings
# ---------------------------------------------------------------------------

def insert_standard_chunks(conn, table_name: str, doc_id: str, chunks: list):
    with conn.cursor() as cur:
        execute_values(
            cur,
            f"INSERT INTO {table_name} (doc_id, chunk_index, content, char_length) VALUES %s",
            [(doc_id, i, c, len(c)) for i, c in enumerate(chunks)],
        )
    conn.commit()


def insert_hierarchical_chunks(conn, doc_id: str, nodes: list):
    with conn.cursor() as cur:
        execute_values(
            cur,
            """INSERT INTO hierarchical_splitter
                (doc_id, node_id, parent_node_id, level, content, char_length) VALUES %s""",
            [(doc_id, n["node_id"], n["parent_node_id"], n["level"], n["content"], len(n["content"]))
             for n in nodes],
        )
    conn.commit()


def get_chunks_to_embed(doc_id: str) -> list:
    """All searchable chunks of a document: (strategy, chunk_id, text).
    Hierarchical search only matches leaves, so only leaves get vectors."""
    rows = []
    for table in ["sentence_splitter", "semantic_splitter"]:
        rows += [(table, r[0], r[1]) for r in
                 _fetch(f"SELECT id, content FROM {table} WHERE doc_id = %s ORDER BY id", (doc_id,))]
    rows += [("hierarchical_splitter", r[0], r[1]) for r in
             _fetch("SELECT id, content FROM hierarchical_splitter "
                    "WHERE doc_id = %s AND level = 'leaf' ORDER BY id", (doc_id,))]
    return rows


def insert_embeddings(doc_id: str, model_id: int, items: list):
    """items: [(strategy, chunk_id, vector)]"""
    conn = get_connection()
    with conn.cursor() as cur:
        execute_values(
            cur,
            """INSERT INTO chunk_embeddings (strategy, chunk_id, doc_id, model_id, embedding) VALUES %s
               ON CONFLICT (strategy, chunk_id, model_id) DO UPDATE SET embedding = EXCLUDED.embedding""",
            [(s, cid, doc_id, model_id, str(vec)) for s, cid, vec in items],
            template="(%s, %s, %s, %s, %s::vector)",
        )
    conn.commit()
    conn.close()


def clear_embeddings(doc_id: str, model_id: int):
    _execute("DELETE FROM chunk_embeddings WHERE doc_id = %s AND model_id = %s", (doc_id, model_id))


# ---------------------------------------------------------------------------
# Per document / per model embedding status
# ---------------------------------------------------------------------------

def set_model_status(doc_id: str, model_id: int, status: str, done: int = None,
                     total: int = None, seconds: float = None, error: str = None):
    _execute(
        """INSERT INTO doc_model_status (doc_id, model_id, status, done, total, seconds, error)
           VALUES (%s, %s, %s, COALESCE(%s, 0), COALESCE(%s, 0), COALESCE(%s, 0), %s)
           ON CONFLICT (doc_id, model_id) DO UPDATE SET
               status  = EXCLUDED.status,
               done    = COALESCE(%s, doc_model_status.done),
               total   = COALESCE(%s, doc_model_status.total),
               seconds = COALESCE(%s, doc_model_status.seconds),
               error   = EXCLUDED.error""",
        (doc_id, model_id, status, done, total, seconds, error, done, total, seconds),
    )


def get_jobs_to_sync(doc_id: str = None) -> list:
    """(doc_id, model_id) pairs for active models whose vectors are missing or failed."""
    sql = """
        SELECT d.id, m.id
        FROM documents d CROSS JOIN embedding_models m
        LEFT JOIN doc_model_status s ON s.doc_id = d.id AND s.model_id = m.id
        WHERE m.active AND d.status <> 'error'
          AND COALESCE(s.status, 'pending') IN ('pending', 'failed')
    """
    params = ()
    if doc_id:
        sql += " AND d.id = %s"
        params = (doc_id,)
    return [(r[0], r[1]) for r in _fetch(sql, params)]


def count_missing_docs(model_id: int) -> int:
    """Documents this model cannot search yet."""
    rows = _fetch("""
        SELECT COUNT(*) FROM documents d
        LEFT JOIN doc_model_status s ON s.doc_id = d.id AND s.model_id = %s
        WHERE d.status <> 'error' AND COALESCE(s.status, 'pending') <> 'done'
    """, (model_id,))
    return rows[0][0]


def get_model_speed() -> dict:
    """Average corpus embedding seconds per chunk, by model."""
    rows = _fetch("""SELECT model_id, SUM(seconds), SUM(total) FROM doc_model_status
                     WHERE status = 'done' AND total > 0 GROUP BY model_id""")
    return {r[0]: r[1] / r[2] for r in rows if r[2]}


# ---------------------------------------------------------------------------
# Search — always scoped to one embedding model
# ---------------------------------------------------------------------------

def search_standard(table_name: str, model_id: int, query_embedding: list, top_k: int) -> list:
    rows = _fetch(
        f"""
        SELECT t.id, t.content, t.char_length,
               1 - (e.embedding <=> %s::vector) AS similarity,
               d.filename, d.id
        FROM chunk_embeddings e
        JOIN {table_name} t ON t.id = e.chunk_id
        JOIN documents d ON d.id = t.doc_id
        WHERE e.model_id = %s AND e.strategy = %s
        ORDER BY e.embedding <=> %s::vector
        LIMIT %s;
        """,
        (str(query_embedding), model_id, table_name, str(query_embedding), top_k),
    )
    return [
        {
            "chunk_key": f"{table_name}:{r[0]}", "text": r[1], "char_length": r[2],
            "similarity": float(r[3]), "filename": r[4], "doc_id": r[5],
        }
        for r in rows
    ]


def search_hierarchical(model_id: int, query_embedding: list, top_k: int) -> list:
    rows = _fetch(
        """
        SELECT
            leaf.id, leaf.content, leaf.char_length,
            1 - (e.embedding <=> %s::vector) AS similarity,
            COALESCE(grandparent.content, parent.content)         AS parent_content,
            COALESCE(grandparent.char_length, parent.char_length) AS parent_char_length,
            COALESCE(grandparent.level, parent.level)             AS parent_level,
            d.filename, d.id
        FROM chunk_embeddings e
        JOIN hierarchical_splitter leaf ON leaf.id = e.chunk_id
        JOIN documents d ON d.id = leaf.doc_id
        LEFT JOIN hierarchical_splitter parent
            ON leaf.parent_node_id = parent.node_id AND leaf.doc_id = parent.doc_id
        LEFT JOIN hierarchical_splitter grandparent
            ON parent.parent_node_id = grandparent.node_id AND parent.doc_id = grandparent.doc_id
        WHERE e.model_id = %s AND e.strategy = 'hierarchical_splitter'
        ORDER BY e.embedding <=> %s::vector
        LIMIT %s;
        """,
        (str(query_embedding), model_id, str(query_embedding), top_k),
    )
    return [
        {
            "chunk_key": f"hierarchical_splitter:{r[0]}",
            "leaf_text": r[1], "leaf_char_length": r[2], "similarity": float(r[3]),
            "parent_text": r[4], "parent_char_length": r[5], "parent_level": r[6],
            "filename": r[7], "doc_id": r[8],
        }
        for r in rows
    ]


def search_strategy(strategy: str, model_id: int, query_embedding: list, top_k: int) -> list:
    if strategy == "hierarchical_splitter":
        return search_hierarchical(model_id, query_embedding, top_k)
    return search_standard(strategy, model_id, query_embedding, top_k)


# ---------------------------------------------------------------------------
# Document management
# ---------------------------------------------------------------------------

def save_document(doc_id: str, filename: str, file_path: str, file_size: int, char_count: int):
    _execute(
        """INSERT INTO documents (id, filename, file_path, file_size, char_count, status)
           VALUES (%s, %s, %s, %s, %s, 'processing')""",
        (doc_id, filename, file_path, file_size, char_count),
    )


def update_document_status(doc_id: str, status: str, chunk_counts: dict = None):
    if chunk_counts:
        _execute("UPDATE documents SET status = %s, chunk_counts = %s WHERE id = %s",
                 (status, json.dumps(chunk_counts), doc_id))
    else:
        _execute("UPDATE documents SET status = %s WHERE id = %s", (status, doc_id))


def update_supermemory_id(doc_id: str, supermemory_id: str):
    """Store the Supermemory internal document ID for proper cleanup on delete."""
    _execute("UPDATE documents SET supermemory_id = %s WHERE id = %s", (supermemory_id, doc_id))


def get_documents() -> list:
    docs = [
        {
            "id": r[0], "filename": r[1], "file_size": r[2], "char_count": r[3],
            "chunk_counts": r[4] or {}, "status": r[5],
            "created_at": r[6].isoformat() if r[6] else None, "supermemory_id": r[7],
            "models": [],
        }
        for r in _fetch("SELECT id, filename, file_size, char_count, chunk_counts, status, "
                        "created_at, supermemory_id FROM documents ORDER BY created_at DESC")
    ]
    by_id = {d["id"]: d for d in docs}
    rows = _fetch("""
        SELECT d.id, m.id, m.display_name, COALESCE(s.status, 'pending'),
               COALESCE(s.done, 0), COALESCE(s.total, 0), s.error
        FROM documents d CROSS JOIN embedding_models m
        LEFT JOIN doc_model_status s ON s.doc_id = d.id AND s.model_id = m.id
        WHERE m.active
        ORDER BY m.is_default DESC, m.id
    """)
    for r in rows:
        by_id[r[0]]["models"].append({
            "model_id": r[1], "name": r[2], "status": r[3],
            "done": r[4], "total": r[5], "error": r[6],
        })
    return docs


def get_document(doc_id: str) -> dict | None:
    rows = _fetch(
        "SELECT id, filename, file_path, file_size, char_count, chunk_counts, status, created_at, "
        "supermemory_id FROM documents WHERE id = %s", (doc_id,))
    if not rows:
        return None
    r = rows[0]
    return {
        "id": r[0], "filename": r[1], "file_path": r[2], "file_size": r[3], "char_count": r[4],
        "chunk_counts": r[5] or {}, "status": r[6],
        "created_at": r[7].isoformat() if r[7] else None, "supermemory_id": r[8],
    }


def filename_exists(filename: str) -> bool:
    return bool(_fetch("SELECT 1 FROM documents WHERE filename = %s", (filename,)))


def delete_document(doc_id: str):
    """CASCADE removes chunks, vectors and statuses."""
    _execute("DELETE FROM documents WHERE id = %s", (doc_id,))


# ---------------------------------------------------------------------------
# Search history, marks and votes
# ---------------------------------------------------------------------------

def save_search(query: str, mode: str, results: dict) -> int:
    return _execute(
        "INSERT INTO search_history (query, mode, results) VALUES (%s, %s, %s) RETURNING id",
        (query, mode, json.dumps(results)), returning=True,
    )


def update_search_results(search_id: int, results: dict):
    _execute("UPDATE search_history SET results = %s WHERE id = %s", (json.dumps(results), search_id))


def get_all_history() -> list:
    rows = _fetch("""
        SELECT h.id, h.query, h.mode, h.created_at, h.none_correct,
               (SELECT COUNT(*) FROM relevance_marks r WHERE r.search_id = h.id AND r.relevant)
        FROM search_history h ORDER BY h.created_at DESC
    """)
    return [
        {"id": r[0], "query": r[1], "mode": r[2],
         "created_at": r[3].isoformat() if r[3] else None,
         "rated": bool(r[4] or r[5])}
        for r in rows
    ]


def get_search_detail(search_id: int) -> dict | None:
    rows = _fetch("SELECT id, query, mode, results, none_correct, created_at "
                  "FROM search_history WHERE id = %s", (search_id,))
    if not rows:
        return None
    r = rows[0]
    marks = {m[0]: m[1] for m in
             _fetch("SELECT chunk_key, relevant FROM relevance_marks WHERE search_id = %s", (search_id,))}
    vote = _fetch("SELECT model_id FROM model_votes WHERE search_id = %s", (search_id,))
    return {
        "id": r[0], "query": r[1], "mode": r[2], "results": r[3], "none_correct": r[4],
        "created_at": r[5].isoformat() if r[5] else None,
        "marks": marks, "vote": vote[0][0] if vote else None,
    }


def set_mark(search_id: int, chunk_key: str, relevant):
    """relevant: True (✓), False (✗) or None (clear)."""
    if relevant is None:
        _execute("DELETE FROM relevance_marks WHERE search_id = %s AND chunk_key = %s",
                 (search_id, chunk_key))
    else:
        _execute("""INSERT INTO relevance_marks (search_id, chunk_key, relevant) VALUES (%s, %s, %s)
                    ON CONFLICT (search_id, chunk_key) DO UPDATE SET relevant = EXCLUDED.relevant""",
                 (search_id, chunk_key, relevant))


def set_none_correct(search_id: int, value: bool):
    _execute("UPDATE search_history SET none_correct = %s WHERE id = %s", (value, search_id))


def set_vote(search_id: int, model_id):
    if model_id is None:
        _execute("DELETE FROM model_votes WHERE search_id = %s", (search_id,))
    else:
        _execute("""INSERT INTO model_votes (search_id, model_id) VALUES (%s, %s)
                    ON CONFLICT (search_id) DO UPDATE SET model_id = EXCLUDED.model_id""",
                 (search_id, model_id))


def get_rated_searches() -> list:
    """Models-mode searches that have at least one ✓ mark or 'None are correct'."""
    rows = _fetch("""
        SELECT h.id, h.query, h.results, h.none_correct, h.created_at,
               COALESCE(ARRAY_AGG(r.chunk_key) FILTER (WHERE r.relevant), '{}')
        FROM search_history h
        LEFT JOIN relevance_marks r ON r.search_id = h.id
        WHERE h.mode = 'models'
        GROUP BY h.id
        HAVING h.none_correct OR BOOL_OR(r.relevant)
        ORDER BY h.created_at
    """)
    return [
        {"id": r[0], "query": r[1], "results": r[2], "none_correct": r[3],
         "created_at": r[4].isoformat() if r[4] else None, "relevant": set(r[5])}
        for r in rows
    ]


# ---------------------------------------------------------------------------
# Analytics — embedding models
# ---------------------------------------------------------------------------

def get_model_analytics() -> dict:
    models = {m["id"]: m for m in get_models()}
    speed = get_model_speed()
    rated = get_rated_searches()

    stats = {mid: {"ranks": [], "doc_hits": 0, "per_question": [], "query_ms": []} for mid in models}
    by_doc = {}       # filename -> {model_id: [top1 hits]}
    all_missed = []

    for s in rated:
        res = s["results"]
        # Find each relevant chunk's document from any model's ranking
        chunk_doc = {}
        for entry in res.get("models", []):
            for item in entry.get("ranking", []):
                chunk_doc[item["key"]] = item["filename"]
        relevant = set() if s["none_correct"] else s["relevant"]
        rel_docs = {chunk_doc[k] for k in relevant if k in chunk_doc}
        question_doc = sorted(rel_docs)[0] if rel_docs else None

        found_by_any = False
        for entry in res.get("models", []):
            mid = entry["model_id"]
            if mid not in stats:
                continue
            ranking = entry.get("ranking", [])
            rank = next((i + 1 for i, item in enumerate(ranking) if item["key"] in relevant), None)
            found_by_any = found_by_any or rank is not None
            st = stats[mid]
            st["ranks"].append(rank)
            if ranking and ranking[0]["filename"] in rel_docs:
                st["doc_hits"] += 1
            st["per_question"].append({"search_id": s["id"], "query": s["query"], "rank": rank})
            if question_doc:
                by_doc.setdefault(question_doc, {}).setdefault(mid, []).append(rank == 1)

        if not found_by_any:
            all_missed.append({"search_id": s["id"], "query": s["query"],
                               "none_correct": s["none_correct"]})

    # Query embedding time from every models-mode search
    for r in _fetch("SELECT results FROM search_history WHERE mode = 'models'"):
        for entry in r[0].get("models", []):
            if entry.get("model_id") in stats and entry.get("query_ms") is not None:
                stats[entry["model_id"]]["query_ms"].append(entry["query_ms"])

    votes = {r[0]: r[1] for r in _fetch("SELECT model_id, COUNT(*) FROM model_votes GROUP BY model_id")}
    total_votes = sum(votes.values())

    leaderboard = []
    for mid, m in models.items():
        st = stats[mid]
        n = len(st["ranks"])
        hit = lambda k: sum(1 for r in st["ranks"] if r and r <= k) / n if n else None
        leaderboard.append({
            "model_id": mid, "name": m["display_name"], "model_name": m["model_name"],
            "provider": m["provider"], "dimensions": m["dimensions"],
            "is_default": m["is_default"], "active": m["active"],
            "rated": n,
            "top1": hit(1), "top3": hit(3), "top5": hit(5),
            "mrr": sum(1 / r for r in st["ranks"] if r) / n if n else None,
            "doc1": st["doc_hits"] / n if n else None,
            "sec_per_chunk": speed.get(mid),
            "query_ms": sum(st["query_ms"]) / len(st["query_ms"]) if st["query_ms"] else None,
            "votes": votes.get(mid, 0),
            "vote_pct": votes.get(mid, 0) / total_votes if total_votes else 0,
            "per_question": st["per_question"],
        })
    leaderboard.sort(key=lambda x: (x["top1"] is None, -(x["top1"] or 0), -(x["mrr"] or 0)))

    doc_accuracy = [
        {"filename": fn, "models": {mid: sum(h) / len(h) for mid, h in per_model.items()}}
        for fn, per_model in sorted(by_doc.items())
    ]

    return {
        "rated_questions": len(rated),
        "total_votes": total_votes,
        "leaderboard": leaderboard,
        "doc_accuracy": doc_accuracy,
        "all_missed": all_missed,
    }


# ---------------------------------------------------------------------------
# Analytics — reranker impact (same search scored before and after reranking)
# ---------------------------------------------------------------------------

def get_reranker_analytics() -> dict:
    """For every rated search made with reranking on, score each model's plain vector
    ranking ('before') and its reranked ranking ('after') against the same ✓ marks."""
    models = {m["id"]: m["display_name"] for m in get_models()}
    groups = {}   # (model_id, candidates) -> stats
    questions = []

    for s in get_rated_searches():
        relevant = set() if s["none_correct"] else s["relevant"]
        for entry in s["results"].get("models", []):
            if not entry.get("reranked") or entry.get("error"):
                continue

            def rank_of(ranking):
                return next((i + 1 for i, r in enumerate(ranking) if r["key"] in relevant), None)

            before, after = rank_of(entry.get("ranking", [])), rank_of(entry.get("ranking_reranked", []))
            key = (entry["model_id"], entry.get("candidates"))
            g = groups.setdefault(key, {"before": [], "after": [], "rerank_ms": [], "query_ms": []})
            g["before"].append(before)
            g["after"].append(after)
            g["rerank_ms"].append(entry.get("rerank_ms") or 0)
            g["query_ms"].append(entry.get("query_ms") or 0)
            questions.append({"search_id": s["id"], "query": s["query"], "model_id": entry["model_id"],
                              "candidates": entry.get("candidates"), "before": before, "after": after})

    def metrics(ranks):
        n = len(ranks)
        hit = lambda k: sum(1 for r in ranks if r and r <= k) / n
        return {"top1": hit(1), "top3": hit(3), "top5": hit(5),
                "mrr": sum(1 / r for r in ranks if r) / n}

    def better(b, a):   # is rank a better than rank b? (None = not found)
        return (a or 99) < (b or 99)

    rows = []
    for (mid, cand), g in groups.items():
        pairs = list(zip(g["before"], g["after"]))
        rows.append({
            "model_id": mid, "name": models.get(mid, f"Model {mid}"), "candidates": cand,
            "questions": len(pairs),
            "before": metrics(g["before"]), "after": metrics(g["after"]),
            "improved": sum(1 for b, a in pairs if better(b, a)),
            "worse": sum(1 for b, a in pairs if better(a, b)),
            "same": sum(1 for b, a in pairs if (a or 99) == (b or 99)),
            "rerank_ms": sum(g["rerank_ms"]) / len(g["rerank_ms"]),
            "query_ms": sum(g["query_ms"]) / len(g["query_ms"]),
        })
    rows.sort(key=lambda r: (r["name"], r["candidates"] or 0))
    return {"rows": rows, "questions": questions,
            "rated_questions": len({q["search_id"] for q in questions})}


# ---------------------------------------------------------------------------
# Analytics — chunking strategies (strategy-comparison searches only)
# ---------------------------------------------------------------------------

def get_analytics() -> dict:
    rows = _fetch("SELECT id, query, results, created_at FROM search_history "
                  "WHERE mode = 'strategies' ORDER BY created_at ASC")
    if not rows:
        return {"total_queries": 0}

    strategies_key = ["sentence_splitter", "semantic_splitter", "hierarchical_splitter", "supermemory"]
    strategy_names = {
        "sentence_splitter": "SentenceSplitter",
        "semantic_splitter": "SemanticSplitter",
        "hierarchical_splitter": "HierarchicalNodeParser",
        "supermemory": "Supermemory",
    }

    query_details = []
    strategy_scores = {k: [] for k in strategies_key}
    strategy_wins = {k: 0 for k in strategies_key}
    doc_appearances = {}  # filename -> count of queries where it appeared

    for search_id, query, results, created_at in rows:
        strategies = results.get("strategies", {})
        best_strategy = None
        best_score = -1
        query_scores = {}
        query_docs = set()

        for key in strategies_key:
            strat = strategies.get(key)
            if not strat or not strat.get("results"):
                continue
            score = strat["results"][0].get("similarity", 0)
            strategy_scores[key].append(score)
            query_scores[key] = score
            if score > best_score:
                best_score = score
                best_strategy = key
            for r in strat["results"]:
                if r.get("filename"):
                    query_docs.add(r["filename"])

        if best_strategy:
            strategy_wins[best_strategy] += 1
        for fn in query_docs:
            doc_appearances[fn] = doc_appearances.get(fn, 0) + 1

        query_details.append({
            "search_id": search_id,
            "query": query,
            "model": results.get("model_name"),
            "scores": query_scores,
            "best_strategy": best_strategy,
            "best_score": best_score,
            "created_at": created_at.isoformat() if created_at else None,
        })

    scoreboard = []
    for key in strategies_key:
        scores = strategy_scores[key]
        if scores:
            scoreboard.append({
                "key": key, "name": strategy_names[key],
                "avg_score": sum(scores) / len(scores),
                "min_score": min(scores), "max_score": max(scores),
                "wins": strategy_wins[key], "total_queries": len(scores),
            })

    low_score_queries = [qd for qd in query_details
                         if qd["scores"] and all(s < 0.5 for s in qd["scores"].values())]

    # Chunk size distribution
    chunk_distribution = {}
    for key in ["sentence_splitter", "semantic_splitter"]:
        sizes = [r[0] for r in _fetch(f"SELECT char_length FROM {key}")]
        if sizes:
            buckets = {"0-200": 0, "200-500": 0, "500-1000": 0, "1000-2000": 0, "2000+": 0}
            for s in sizes:
                if s < 200: buckets["0-200"] += 1
                elif s < 500: buckets["200-500"] += 1
                elif s < 1000: buckets["500-1000"] += 1
                elif s < 2000: buckets["1000-2000"] += 1
                else: buckets["2000+"] += 1
            chunk_distribution[key] = {
                "name": strategy_names[key], "total": len(sizes),
                "avg": sum(sizes) // len(sizes), "min": min(sizes), "max": max(sizes),
                "buckets": buckets,
            }

    h_rows = _fetch("SELECT level, char_length FROM hierarchical_splitter")
    if h_rows:
        levels = {}
        for level, cl in h_rows:
            levels.setdefault(level, []).append(cl)
        chunk_distribution["hierarchical_splitter"] = {
            "name": strategy_names["hierarchical_splitter"],
            "levels": {
                lvl: {"count": len(sizes), "avg": sum(sizes) // len(sizes),
                      "min": min(sizes), "max": max(sizes)}
                for lvl, sizes in levels.items()
            },
        }

    total_queries = len(query_details)
    doc_coverage = [
        {"filename": fn, "count": cnt, "pct": round(cnt / total_queries * 100)}
        for fn, cnt in sorted(doc_appearances.items(), key=lambda x: -x[1])
    ]

    return {
        "total_queries": total_queries,
        "scoreboard": scoreboard,
        "query_details": query_details,
        "low_score_queries": low_score_queries,
        "chunk_distribution": chunk_distribution,
        "doc_coverage": doc_coverage,
    }
