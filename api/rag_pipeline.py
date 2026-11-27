"""Document chunking, Ollama embedding ingestion, semantic retrieval, and RAG QA."""

from typing import Dict, List
from api.ollama_client import OllamaClient
from api.vector_store import IndexType, SemanticVectorStore


def chunk_document(text: str, chunk_size: int = 320, overlap: int = 50) -> List[str]:
    words = text.split()
    if not words:
        return []
    chunks = []
    step = max(1, chunk_size - overlap)
    for start in range(0, len(words), step):
        chunk = " ".join(words[start : start + chunk_size])
        chunks.append(chunk)
        if start + chunk_size >= len(words):
            break
    return chunks


class LocalRAGPipeline:
    def __init__(self, store: SemanticVectorStore, ollama: OllamaClient) -> None:
        self.store = store
        self.ollama = ollama

    def index_document(self, doc_id: str, text: str, source: str = "uploaded") -> int:
        chunks = chunk_document(text)
        for i, chunk in enumerate(chunks):
            emb = self.ollama.embed(chunk)
            self.store.insert(
                doc_id=f"{doc_id}_chunk_{i}",
                text=chunk,
                vector=emb,
                meta={"source": source, "chunk_index": i},
            )
        return len(chunks)

    def answer_question(self, question: str, top_k: int = 4, index_type: IndexType = "hnsw") -> Dict:
        q_emb = self.ollama.embed(question)
        retrieved = self.store.search(q_emb, top_k=top_k, index_type=index_type)
        context_block = "\n\n".join(
            f"[{i+1}] ({r['id']}): {r['text']}" for i, r in enumerate(retrieved)
        )
        prompt = (
            "You are a precise technical assistant. Answer the user's question strictly using the context below.\n\n"
            f"Context:\n{context_block}\n\n"
            f"Question: {question}\nAnswer:"
        )
        answer = self.ollama.generate(prompt)
        return {"question": question, "answer": answer, "sources": retrieved}
