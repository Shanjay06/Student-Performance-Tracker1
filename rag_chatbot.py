import os
import numpy as np
import faiss
import google.generativeai as genai
from knowledge_base import SECE_KNOWLEDGE_BASE

# ── Configuration ──────────────────────────────────────────────────────────────
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "YOUR_GEMINI_API_KEY_HERE")
EMBED_MODEL    = "models/text-embedding-004"
CHAT_MODEL     = "gemini-1.5-flash"
CHUNK_SIZE     = 150   # words
OVERLAP        = 20    # words
TOP_K          = 4

genai.configure(api_key=GEMINI_API_KEY)


# ── 1. Chunking ────────────────────────────────────────────────────────────────
def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[str]:
    words  = text.split()
    chunks = []
    start  = 0
    while start < len(words):
        chunk = " ".join(words[start : start + size])
        chunks.append(chunk)
        start += size - overlap
    return chunks


# ── 2. Embedding ───────────────────────────────────────────────────────────────
def embed_texts(texts: list[str]) -> np.ndarray:
    result = genai.embed_content(
        model=EMBED_MODEL,
        content=texts,
        task_type="retrieval_document",
    )
    return np.array(result["embedding"], dtype="float32")


def embed_query(query: str) -> np.ndarray:
    result = genai.embed_content(
        model=EMBED_MODEL,
        content=query,
        task_type="retrieval_query",
    )
    return np.array(result["embedding"], dtype="float32").reshape(1, -1)


# ── 3. FAISS index (cosine similarity via L2 on normalised vectors) ─────────────
def build_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(embeddings.shape[1])   # Inner-product == cosine after normalisation
    index.add(embeddings)
    return index


# ── 4. Retrieval ───────────────────────────────────────────────────────────────
def retrieve(query: str, index: faiss.IndexFlatIP, chunks: list[str], k: int = TOP_K):
    q_vec = embed_query(query)
    faiss.normalize_L2(q_vec)
    scores, indices = index.search(q_vec, k)
    return [(chunks[i], float(scores[0][rank])) for rank, i in enumerate(indices[0])]


# ── 5. Generation ──────────────────────────────────────────────────────────────
def generate_answer(query: str, context_chunks: list[tuple[str, float]]) -> str:
    context = "\n\n".join(f"[Chunk {i+1}] {chunk}" for i, (chunk, _) in enumerate(context_chunks))
    prompt  = f"""You are a helpful assistant for Sri Eshwar College of Engineering (SECE), Coimbatore.
Answer the question ONLY using the context below.
If the answer is not found in the context, say: "I don't have that information. Please visit sece.ac.in for more details."

Context:
{context}

Question: {query}

Answer:"""
    model    = genai.GenerativeModel(CHAT_MODEL)
    response = model.generate_content(prompt)
    return response.text.strip()


# ── 6. RAG Pipeline ────────────────────────────────────────────────────────────
class SECEChatbot:
    def __init__(self):
        print("Building knowledge base...")
        self.chunks     = chunk_text(SECE_KNOWLEDGE_BASE)
        print(f"  → {len(self.chunks)} chunks created")
        print("Embedding chunks (this may take a moment)...")
        embeddings      = embed_texts(self.chunks)
        self.index      = build_index(embeddings)
        print("  → FAISS index ready\n")

    def ask(self, query: str) -> dict:
        results = retrieve(query, self.index, self.chunks)
        answer  = generate_answer(query, results)
        return {"query": query, "answer": answer, "retrieved_chunks": results}


# ── 7. Pretty printer ──────────────────────────────────────────────────────────
def print_response(response: dict):
    print("=" * 70)
    print(f"Q: {response['query']}")
    print("-" * 70)
    print(f"A: {response['answer']}")
    print("\n📌 Retrieved Chunks & Scores:")
    for i, (chunk, score) in enumerate(response["retrieved_chunks"], 1):
        preview = chunk[:100].replace("\n", " ")
        print(f"  [{i}] Score: {score:.4f} | {preview}...")
    print("=" * 70 + "\n")
