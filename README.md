# RAG Chunking Playground

Upload a document (.txt, .pdf, .docx) and compare 3 LlamaIndex chunking strategies side by side.

## Strategies compared

| Strategy | How it works |
|----------|-------------|
| **SentenceSplitter** | Splits on sentence boundaries (256 tokens, 30 overlap) |
| **SemanticSplitter** | AI-based — detects topic shifts using embeddings |
| **HierarchicalNodeParser** | 3 levels (1024/256/64 tokens) — search leaf, return parent |

## Quick start

```bash
docker compose up --build
```

Open [http://localhost:8000](http://localhost:8000)

## How it works

1. **Upload** a .txt, .pdf, or .docx file
2. Text is extracted and chunked using all 3 strategies
3. Each chunk is embedded using `BAAI/bge-small-en-v1.5` (384 dimensions)
4. Embeddings are stored in PostgreSQL + pgvector
5. **Ask a question** — it searches all 3 strategies and shows full results side by side

## Tech stack

- **Backend:** FastAPI (Python)
- **Frontend:** Plain HTML/CSS/JS (no build step)
- **Database:** PostgreSQL + pgvector
- **Embedding:** BAAI/bge-small-en-v1.5 (384d, runs locally)
- **Chunking:** LlamaIndex
- **Deployment:** Docker Compose
