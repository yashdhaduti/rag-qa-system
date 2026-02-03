import os
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

from rag_core import build_chunks, build_faiss_cosine_index


def main():
    kb_path = os.getenv("KB_PATH", "indiancookingtips.txt")
    out_dir = os.getenv("ARTIFACT_DIR", "artifacts")

    chunk_size = int(os.getenv("CHUNK_SIZE", "300"))
    chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "40"))

    os.makedirs(out_dir, exist_ok=True)

    with open(kb_path, 'r', encoding='utf-8') as f:
        knowledge_text = f.read()

    chunks = build_chunks(knowledge_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    print(f"Built {len(chunks)} chunks")

    embed_model = SentenceTransformer('all-MiniLM-L6-v2')
    chunk_emb = embed_model.encode(chunks, convert_to_numpy=True).astype('float32')

    index, _ = build_faiss_cosine_index(chunk_emb)
    print(f"FAISS index has {index.ntotal} vectors")

    faiss.write_index(index, os.path.join(out_dir, 'index.faiss'))
    np.save(os.path.join(out_dir, 'chunks.npy'), np.array(chunks, dtype=object), allow_pickle=True)

    print("Saved artifacts to:", out_dir)


if __name__ == '__main__':
    main()