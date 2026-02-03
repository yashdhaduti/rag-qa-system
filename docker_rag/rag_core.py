import numpy as np
import faiss
import torch
from transformers import pipeline
from langchain_text_splitters import RecursiveCharacterTextSplitter


def build_chunks(text, chunk_size=300, chunk_overlap=40):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    return splitter.split_text(text)


def build_faiss_cosine_index(embeddings):
    # normalize for cosine similarity
    embeddings = embeddings.astype('float32')
    faiss.normalize_L2(embeddings)

    d = embeddings.shape[1]
    index = faiss.IndexFlatIP(d)
    index.add(embeddings)
    return index, embeddings


def make_generator():
    device = 0 if torch.cuda.is_available() else -1
    return pipeline("text2text-generation", model="google/flan-t5-base", device=device)


def format_chat_history(chat_history, max_turns=6):
    recent = chat_history[-max_turns:]
    lines = []
    for u, a in recent:
        lines.append(f"User: {u}")
        lines.append(f"Assistant: {a}")
    return "\n".join(lines)

def answer_question(query, chunks, embed_model, index, generator,
                    chat_history, k=4, show_debug=False, max_history_turns=6):

    # embed the query
    q_emb = embed_model.encode([query]).astype('float32')
    faiss.normalize_L2(q_emb)

    # get top k chunks
    scores, idxs = index.search(q_emb, k)
    retrieved = [chunks[i] for i in idxs[0] if i != -1]
    context = "\n\n".join(retrieved)

    # add conversation history if exists
    history_text = format_chat_history(chat_history, max_turns=max_history_turns)
    if history_text:
        history_block = f"\n\nConversation so far:\n{history_text}\n"
    else:
        history_block = ""

    # build the prompt
    prompt = f"""Answer the question using only the information in the context.
If the answer is not in the context, say: "I don't have that information."
Be concise.
{history_block}

Context:
{context}

User question:
{query}

Answer:"""

    # generate answer
    out = generator(prompt, max_new_tokens=250, do_sample=False)
    answer = out[0]['generated_text'].strip()

    if show_debug:
        print(scores)
        print(context)

    return answer


