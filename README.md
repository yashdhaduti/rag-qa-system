# RAG Question Answering System

A question-answering system built with RAG (retrieval-augmented generation) that can answer questions about Indian cooking. Uses FAISS for vector search and FLAN-T5 for answer generation.

## What it does

Ask questions about Indian cooking and get answers based on a knowledge base. The system remembers conversation history so you can ask follow-up questions.

## Tech Stack

**Backend**
- FastAPI for the API
- FAISS for vector similarity search
- SentenceTransformers for embeddings
- Google FLAN-T5 for text generation
- PyTorch, LangChain

**Frontend**
- React
- Vite

**Deployment**
- Docker Compose
- Nginx

## Running it

### With Docker

```bash
docker-compose up --build
```

Then go to http://localhost:3000

### Without Docker

Backend:
```bash
cd docker_rag
pip install -r requirements.txt
python build_index.py
uvicorn main:app --reload --port 8000
```

Frontend (separate terminal):
```bash
cd frontend
npm install
npm run dev
```

## How it works

1. Text gets split into chunks
2. Chunks are embedded into vectors using SentenceTransformers
3. FAISS indexes the vectors for fast similarity search
4. When you ask a question, it finds the most relevant chunks
5. FLAN-T5 generates an answer based on those chunks + conversation history

## Files

- `docker_rag/main.py` - FastAPI server
- `docker_rag/rag_core.py` - Core RAG logic
- `docker_rag/build_index.py` - Builds the FAISS index
- `frontend/src/App.jsx` - React frontend
- `indiancookingtips.txt` - Knowledge base

## Configuration

You can adjust these in the UI or via environment variables:

- `TOP_K` - How many chunks to retrieve (default 4)
- `MAX_HISTORY_TURNS` - Conversation memory length (default 6)
- `CHUNK_SIZE` - Text chunk size (default 300)
- `CHUNK_OVERLAP` - Overlap between chunks (default 40)
