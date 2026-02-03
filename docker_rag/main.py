import os
import asyncio
import numpy as np
import faiss
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
from sentence_transformers import SentenceTransformer

from rag_core import make_generator, answer_question

app = FastAPI()

ARTIFACT_DIR = os.getenv("ARTIFACT_DIR", "artifacts")
DEFAULT_K = int(os.getenv("TOP_K", "4"))
DEFAULT_MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", "6"))

chunks = None
index = None
embed_model = None
generator = None

session_memory = {}
mem_lock = asyncio.Lock()


class AskRequest(BaseModel):
    session_id: str
    question: str
    k: int | None = None
    max_history_turns: int | None = None


class AskResponse(BaseModel):
    session_id: str
    answer: str


class ResetRequest(BaseModel):
    session_id: str


@app.on_event("startup")
def load_everything():
    global chunks, index, embed_model, generator

    index_path = os.path.join(ARTIFACT_DIR, "index.faiss")
    chunks_path = os.path.join(ARTIFACT_DIR, "chunks.npy")

    if not os.path.exists(index_path):
        raise RuntimeError(f"Missing {index_path}")
    if not os.path.exists(chunks_path):
        raise RuntimeError(f"Missing {chunks_path}")

    index = faiss.read_index(index_path)
    chunks = np.load(chunks_path, allow_pickle=True).tolist()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    embed_model = SentenceTransformer("all-MiniLM-L6-v2", device=device)
    generator = make_generator()


@app.get("/health")
def health():
    if index is None or chunks is None:
        raise HTTPException(status_code=503, detail="Not ready")
    return {"status": "ok", "chunks": len(chunks), "vectors": int(index.ntotal)}


@app.post("/ask")
async def ask(req: AskRequest):
    if index is None:
        raise HTTPException(status_code=503, detail="Not ready")

    k = req.k or DEFAULT_K
    max_history_turns = req.max_history_turns or DEFAULT_MAX_HISTORY_TURNS

    async with mem_lock:
        history = session_memory.get(req.session_id, [])

    ans = await run_in_threadpool(
        answer_question, req.question, chunks, embed_model,
        index, generator, history, k, False, max_history_turns
    )

    async with mem_lock:
        session_memory.setdefault(req.session_id, []).append((req.question, ans))

    return {"session_id": req.session_id, "answer": ans}


@app.post("/reset")
async def reset(req: ResetRequest):
    async with mem_lock:
        session_memory.pop(req.session_id, None)
    return {"status": "cleared", "session_id": req.session_id}
