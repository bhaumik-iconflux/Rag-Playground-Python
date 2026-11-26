# RAG Chunking Playground

A web-based playground to upload documents and compare 3 LlamaIndex chunking strategies for Retrieval-Augmented Generation (RAG).

**URL:** `http://localhost:8000` (or `http://<your-ip>:8000` for network access)

---

## Architecture

```
Frontend (Single HTML)          Backend (FastAPI)           Database (PostgreSQL + pgvector)
┌─────────────────────┐    ┌──────────────────────┐    ┌────────────────────────────┐
│  index.html          │───▶│  main.py (API)        │───▶│  documents                 │
│  4 tabs:             │    │  chunking.py          │    │  sentence_splitter         │
│  Playground          │    │  file_parser.py       │    │  semantic_splitter         │
│  Documents           │    │  database.py          │    │  hierarchical_splitter     │
│  History             │    │                       │    │  search_history            │
│  Analytics           │    └──────────────────────┘    └────────────────────────────┘
└─────────────────────┘
```

## RAG Pipeline

```
Upload → Parse → Chunk (3 strategies) → Embed → Store in PostgreSQL
Search → Embed query → Cosine similarity search → Return ranked results
```

---

## Tech Stack

| Component        | Technology                                        |
| ---------------- | ------------------------------------------------- |
| Backend          | FastAPI + Uvicorn                                 |
| Frontend         | Single HTML file (vanilla JS, no frameworks)      |
| Database         | PostgreSQL with pgvector extension                |
| Embedding Model  | `BAAI/bge-small-en-v1.5` (384 dimensions)        |
| Chunking         | LlamaIndex (`SentenceSplitter`, `SemanticSplitterNodeParser`, `HierarchicalNodeParser`) |
| Query Prefix     | `"Represent this sentence: "` (BGE query-side only) |

---

## File Structure

```
rag_playground/
├── backend/
│   ├── main.py              # FastAPI app — all API endpoints
│   ├── database.py          # PostgreSQL/pgvector operations
│   ├── chunking.py          # 3 LlamaIndex chunking strategies
│   ├── file_parser.py       # Text extraction from 8 file types
│   └── requirements.txt     # Python dependencies
├── frontend/
│   └── index.html           # Single-page UI (4 tabs)
├── data/
│   └── uploads/             # Uploaded files stored here
├── run.sh                   # Start script (uvicorn on 0.0.0.0:8000)
└── PLAYGROUND.md            # This file
```

---

## Database Schema

5 tables in the `rag_playground` database. All chunk tables reference `documents` via `doc_id` with `ON DELETE CASCADE`.

### `documents`
| Column       | Type      | Notes                        |
| ------------ | --------- | ---------------------------- |
| id           | TEXT PK   | 12-char hex UUID             |
| filename     | TEXT      | UNIQUE — prevents duplicates |
| file_path    | TEXT      | Absolute path on disk        |
| file_size    | INTEGER   | Bytes                        |
| char_count   | INTEGER   | Characters after extraction  |
| chunk_counts | JSONB     | `{strategy: {total: N}}`     |
| status       | TEXT      | `processing` / `ready` / `error` |
| created_at   | TIMESTAMP | Auto-set                     |

### `sentence_splitter` / `semantic_splitter`
| Column      | Type         | Notes                          |
| ----------- | ------------ | ------------------------------ |
| id          | SERIAL PK    |                                |
| doc_id      | TEXT FK      | → documents.id (CASCADE)       |
| chunk_index | INTEGER      | Order within document          |
| content     | TEXT         | Chunk text                     |
| char_length | INTEGER      |                                |
| embedding   | vector(384)  | BGE-small embedding            |

### `hierarchical_splitter`
| Column         | Type         | Notes                         |
| -------------- | ------------ | ----------------------------- |
| id             | SERIAL PK    |                               |
| doc_id         | TEXT FK      | → documents.id (CASCADE)      |
| node_id        | TEXT         | LlamaIndex node ID            |
| parent_node_id | TEXT         | Parent's node_id (nullable)   |
| level          | TEXT         | `leaf` / `root` / `mid`       |
| content        | TEXT         | Node text                     |
| char_length    | INTEGER      |                               |
| embedding      | vector(384)  | BGE-small embedding            |

### `search_history`
| Column     | Type      | Notes                               |
| ---------- | --------- | ----------------------------------- |
| id         | SERIAL PK |                                     |
| query      | TEXT      | User's search query                 |
| results    | JSONB     | Full results from all 3 strategies  |
| created_at | TIMESTAMP | Auto-set                            |

---

## 3 Chunking Strategies

### 1. SentenceSplitter
- **Type:** Rule-based
- **Config:** 256 tokens per chunk, 30 token overlap
- **How it works:** Splits text on sentence boundaries. Simple, predictable, fast.
- **Search:** Direct cosine similarity on chunks.

### 2. SemanticSplitterNodeParser
- **Type:** AI-based
- **Config:** Uses the embedding model to detect topic shifts
- **How it works:** Compares consecutive sentence embeddings. When similarity drops (topic change), it starts a new chunk. Chunks are variable-length.
- **Search:** Direct cosine similarity on chunks.

### 3. HierarchicalNodeParser
- **Type:** Multi-level tree
- **Config:** 3 levels — 1024 / 256 / 64 tokens
- **How it works:** Creates a tree of chunks at different granularities. Leaf nodes (64 tokens) are used for search, but the top-level parent (1024 tokens) is returned for context.
- **Search:** Cosine similarity on leaf nodes → double LEFT JOIN with COALESCE to retrieve the grandparent (or parent if no grandparent exists).

---

## API Endpoints

### Upload
- **`POST /api/upload`** — Multi-file upload
  - Accepts: `multipart/form-data` with `files` field (multiple)
  - Duplicate prevention: rejects files with same filename
  - Returns: `{uploaded: [...], errors: [...]}`
  - Pipeline: parse → chunk (3 strategies) → embed → store

### Search
- **`POST /api/search`** — Global search across all documents
  - Body: `{query: string, top_k: number}`
  - Returns results from all 3 strategies with similarity scores
  - Each result includes the source document's filename
  - Automatically saved to search history

### Documents
- **`GET /api/documents`** — List all documents
- **`GET /api/documents/{doc_id}`** — Get single document
- **`DELETE /api/documents/{doc_id}`** — Permanently delete (file + all chunks)
- **`GET /api/documents/{doc_id}/preview`** — File content preview (PDF returns as-is, others as extracted text)

### History
- **`GET /api/history`** — Flat list of all searches (newest first)
- **`GET /api/history/{search_id}`** — Full detail with all strategy results

### Analytics
- **`GET /api/analytics`** — Global analytics across all queries/documents
  - Strategy scoreboard (avg score, wins)
  - Document coverage (which docs appear in results)
  - Chunk size distribution per strategy
  - Low score alerts (all strategies < 50%)
  - Per-query detail table

---

## Frontend — 4 Tabs

### ⚡ Playground
- **Upload area:** Drag & drop or click to browse. Multi-file supported.
- **Search bar:** Type a question, select Top K (1–10), click Send.
- **Results:** 3-column grid showing results from each strategy side by side.
  - Each result shows: rank, similarity % bar, source document name, chunk text.
  - Hierarchical results show both leaf (matched) and parent (context) text.
- **Clear button (✕):** Clears both the query text and the results area.

### 📁 Documents
- Table listing all uploaded files.
- Columns: filename, size, characters, chunk counts, status, upload date.
- Actions: preview (👁) and delete (🗑) per document.
- Delete permanently removes file from disk + all chunks from database.

### 📜 History
- Flat list of all search queries (newest first) with relative timestamps.
- Click any query → detail page showing the full 3-strategy results.

### 📊 Analytics
- **Strategy Scoreboard:** Average similarity, win count per strategy.
- **Document Coverage:** Which documents appear in search results and how often.
- **Chunk Size Distribution:** Bar chart of chunk sizes per strategy.
- **Low Score Alerts:** Queries where all strategies scored below 50%.
- **Query Details Table:** Per-query scores with winner highlighted.

---

## Supported File Types

| Extension | Parser           |
| --------- | ---------------- |
| `.txt`    | Plain text read  |
| `.md`     | Plain text read  |
| `.pdf`    | PyPDF2           |
| `.docx`   | python-docx      |
| `.html`   | BeautifulSoup4   |
| `.csv`    | csv module       |
| `.pptx`   | python-pptx      |
| `.xlsx`   | openpyxl         |

---

## How to Run

```bash
cd /Users/iconflux/Documents/python_learning/rag_playground
bash run.sh
```

This runs `uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload`.

**Prerequisites:**
- Python with dependencies from `requirements.txt`
- PostgreSQL running locally with pgvector extension
- Database `rag_playground` exists (tables auto-created on startup)

---

## Key Design Decisions

1. **Shared tables (not per-document):** All chunks stored in 3 strategy tables with `doc_id` column. Enables global search across all documents.
2. **Original filenames:** No prefix added. UNIQUE constraint prevents duplicates.
3. **BGE query prefix:** `"Represent this sentence: "` added query-side only (not to stored chunks) for better BGE model performance.
4. **CASCADE deletes:** Deleting a document automatically removes all its chunks from all 3 tables.
5. **Hierarchical grandparent retrieval:** Double LEFT JOIN with COALESCE to get the highest-level parent available for maximum context.
