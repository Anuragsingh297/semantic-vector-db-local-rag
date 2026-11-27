"""Local Ollama client for dense embeddings and LLM generation with offline fallback."""

import hashlib
import os
from typing import List
import numpy as np
import requests


class OllamaClient:
    def __init__(
        self,
        base_url: str | None = None,
        embed_model: str = "nomic-embed-text",
        llm_model: str = "llama3.2",
        fallback_dim: int = 128,
    ) -> None:
        self.base_url = (base_url or os.getenv("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        self.embed_model = embed_model
        self.llm_model = llm_model
        self.fallback_dim = fallback_dim

    def embed(self, text: str) -> List[float]:
        """Request dense embedding from Ollama; fallback to deterministic hashed projection if offline."""
        try:
            resp = requests.post(
                f"{self.base_url}/api/embeddings",
                json={"model": self.embed_model, "prompt": text},
                timeout=3.0,
            )
            resp.raise_for_status()
            data = resp.json()
            if "embedding" in data:
                return [float(x) for x in data["embedding"]]
        except Exception:
            pass
        return self._fallback_embedding(text)

    def generate(self, prompt: str) -> str:
        """Generate grounded answer via local Ollama LLM with deterministic fallback."""
        try:
            resp = requests.post(
                f"{self.base_url}/api/generate",
                json={"model": self.llm_model, "prompt": prompt, "stream": False},
                timeout=10.0,
            )
            resp.raise_for_status()
            return resp.json().get("response", "").strip()
        except Exception:
            return (
                "[Local Ollama offline — Extractive RAG Fallback]\n"
                "Top retrieved context snippets matched your query above. "
                "Start Ollama (`ollama serve`) with `nomic-embed-text` and `llama3.2` for full generative synthesis."
            )

    def _fallback_embedding(self, text: str) -> List[float]:
        vec = np.zeros(self.fallback_dim, dtype=np.float32)
        tokens = [t.strip(".,!?;:()[]{}\"'").lower() for t in text.split() if t.strip()]
        for tok in tokens:
            h = int(hashlib.sha256(tok.encode("utf-8")).hexdigest(), 16)
            idx = h % self.fallback_dim
            sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
            vec[idx] += sign
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec /= norm
        return vec.tolist()
