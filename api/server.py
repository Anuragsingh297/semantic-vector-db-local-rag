"""FastAPI REST server for vector insertion, semantic search, benchmarking, PCA, and Local RAG."""

from pathlib import Path
from typing import Dict, List, Optional
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

from api.ollama_client import OllamaClient
from api.rag_pipeline import LocalRAGPipeline
from api.vector_store import IndexType, SemanticVectorStore

app = FastAPI(title="Semantic Vector Database & Local RAG API", version="1.0.0")

store = SemanticVectorStore()
ollama = OllamaClient()
rag = LocalRAGPipeline(store=store, ollama=ollama)
WEB_INDEX = Path(__file__).resolve().parents[1] / "web" / "index.html"


class InsertRequest(BaseModel):
    id: str
    text: str
    vector: Optional[List[float]] = None
    metadata: Optional[Dict] = None


class SearchRequest(BaseModel):
    query: str
    top_k: int = 5
    index_type: IndexType = "hnsw"


class IndexDocRequest(BaseModel):
    doc_id: str
    content: str
    source: str = "local_doc"


class RAGQueryRequest(BaseModel):
    question: str
    top_k: int = 4
    index_type: IndexType = "hnsw"


@app.get("/")
def serve_ui():
    return FileResponse(WEB_INDEX)


@app.post("/vectors/insert")
def insert_vector(req: InsertRequest):
    vec = req.vector if req.vector is not None else ollama.embed(req.text)
    idx = store.insert(req.id, req.text, vec, req.metadata)
    return {"status": "inserted", "internal_index": idx, "total_vectors": len(store.vectors)}


@app.post("/search")
def semantic_search(req: SearchRequest):
    q_vec = ollama.embed(req.query)
    return {"index_type": req.index_type, "results": store.search(q_vec, req.top_k, req.index_type)}


@app.post("/benchmark")
def run_benchmark(req: SearchRequest):
    q_vec = ollama.embed(req.query)
    return {"total_vectors": len(store.vectors), "metrics": store.benchmark(q_vec, req.top_k)}


@app.get("/visualize/pca")
def visualize_pca():
    return {"points": store.pca_projection()}


@app.post("/rag/index")
def rag_index(req: IndexDocRequest):
    n_chunks = rag.index_document(req.doc_id, req.content, req.source)
    return {"status": "indexed", "doc_id": req.doc_id, "chunks_added": n_chunks}


@app.post("/rag/query")
def rag_query(req: RAGQueryRequest):
    return rag.answer_question(req.question, req.top_k, req.index_type)
