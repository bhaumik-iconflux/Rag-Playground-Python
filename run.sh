#!/bin/bash
# RAG Chunking Playground — Local runner
# Access from this PC:    http://localhost:8000
# Access from network:    http://<your-ip>:8000

cd "$(dirname "$0")"
echo ""
echo "🔍 RAG Chunking Playground"
echo "   Local:   http://localhost:8000"
echo "   Network: http://$(ipconfig getifaddr en0 2>/dev/null || echo '<your-ip>'):8000"
echo ""
python3 -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
