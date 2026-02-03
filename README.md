# RAG Question Answering System

A retrieval-augmented generation (RAG) system for answering questions about Indian cooking using FAISS vector search and Google FLAN-T5.

## Features

- Semantic search with FAISS cosine similarity
- Conversational memory for multi-turn dialogue
- Adjustable Top-K retrieval and history parameters
- FastAPI backend with session management
- React frontend with real-time parameter tuning
- Dockerized deployment

## Tech Stack

**Backend:**
- Python, FastAPI, PyTorch
- Transformers (Google FLAN-T5)
- Sentence-Transformers (all-MiniLM-L6-v2)
- FAISS vector search
- LangChain text splitters

**Frontend:**
- React, Axios
- Vite build tool

**Deployment:**
- Docker, Docker Compose
- Nginx reverse proxy

## Quick Start

### Option 1: Docker (Recommended)

```bash
docker-compose up --build
```

Visit http://localhost:3000

### Option 2: Local Development

**Backend:**
```bash
cd docker_rag
pip install -r requirements.txt
python build_index.py
uvicorn main:app --reload --port 8000
```

**Frontend:**
```bash
cd frontend
npm install
npm run dev
```

Visit http://localhost:3000

## Project Structure

```
.
├── docker_rag/
│   ├── main.py              # FastAPI application
│   ├── rag_core.py          # RAG logic (retrieval + generation)
│   ├── build_index.py       # Build FAISS index
│   ├── indiancookingtips.txt
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   ├── src/
│   │   └── App.jsx
│   ├── package.json
│   ├── Dockerfile
│   └── nginx.conf
└── docker-compose.yml
```

## API Endpoints

- `GET /health` - Check backend status and index info
- `POST /ask` - Ask a question with configurable parameters
- `POST /reset` - Clear conversation history for a session

## How It Works

1. **Document Processing**: Text is split into chunks using LangChain's RecursiveCharacterTextSplitter
2. **Embedding**: Chunks are embedded using SentenceTransformers (384-dim vectors)
3. **Indexing**: FAISS builds a cosine similarity index with L2-normalized vectors
4. **Retrieval**: User queries are embedded and Top-K most similar chunks are retrieved
5. **Generation**: FLAN-T5 generates answers using retrieved context and conversation history

## Configuration

Adjust parameters via environment variables or the frontend UI:

- `TOP_K`: Number of chunks to retrieve (default: 4)
- `MAX_HISTORY_TURNS`: Conversation history length (default: 6)
- `CHUNK_SIZE`: Text chunk size (default: 300)
- `CHUNK_OVERLAP`: Chunk overlap (default: 40)


