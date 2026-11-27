"""Multi-index vector store exposing Brute Force, KD-Tree, HNSW, benchmarking, and PCA projection."""

import time
from typing import Dict, List, Literal
import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import KDTree

IndexType = Literal["hnsw", "kdtree", "bruteforce"]


class SemanticVectorStore:
    def __init__(self) -> None:
        self.ids: List[str] = []
        self.texts: List[str] = []
        self.metadata: List[Dict] = []
        self.vectors: List[np.ndarray] = []
        self._kdtree: KDTree | None = None
        self._hnsw_graph: Dict[int, List[int]] = {}

    def insert(self, doc_id: str, text: str, vector: List[float], meta: Dict | None = None) -> int:
        vec = np.asarray(vector, dtype=np.float32)
        idx = len(self.vectors)
        self.ids.append(doc_id)
        self.texts.append(text)
        self.metadata.append(meta or {})
        self.vectors.append(vec)
        self._kdtree = None

        # Incremental navigable small-world neighbor linking
        self._hnsw_graph[idx] = []
        if idx > 0:
            mat = np.vstack(self.vectors[:-1])
            dists = np.linalg.norm(mat - vec, axis=1)
            m_links = min(12, len(dists))
            neighbors = np.argsort(dists)[:m_links].tolist()
            self._hnsw_graph[idx] = neighbors
            for nb in neighbors:
                self._hnsw_graph[nb].append(idx)
        return idx

    def search(self, query_vec: List[float], top_k: int = 5, index_type: IndexType = "hnsw") -> List[Dict]:
        if not self.vectors:
            return []
        q = np.asarray(query_vec, dtype=np.float32)
        k = min(top_k, len(self.vectors))
        mat = np.vstack(self.vectors)

        if index_type == "bruteforce":
            dists = np.linalg.norm(mat - q, axis=1)
            order = np.argsort(dists)[:k]
            return self._format_results(order.tolist(), dists[order].tolist())

        if index_type == "kdtree":
            if self._kdtree is None:
                self._kdtree = KDTree(mat)
            dists, inds = self._kdtree.query(q.reshape(1, -1), k=k)
            return self._format_results(inds[0].tolist(), dists[0].tolist())

        # HNSW greedy beam exploration
        visited = {0}
        candidates = [(float(np.linalg.norm(self.vectors[0] - q)), 0)]
        best = list(candidates)
        ef = max(k * 4, 24)

        while candidates:
            candidates.sort(key=lambda x: x[0])
            c_dist, c_idx = candidates.pop(0)
            best.sort(key=lambda x: x[0])
            if len(best) >= ef and c_dist > best[ef - 1][0]:
                break
            for nb in self._hnsw_graph.get(c_idx, []):
                if nb not in visited:
                    visited.add(nb)
                    d = float(np.linalg.norm(self.vectors[nb] - q))
                    candidates.append((d, nb))
                    best.append((d, nb))

        best.sort(key=lambda x: x[0])
        top = best[:k]
        return self._format_results([i for _, i in top], [d for d, _ in top])

    def benchmark(self, query_vec: List[float], top_k: int = 5) -> List[Dict]:
        metrics = []
        gt = {r["id"] for r in self.search(query_vec, top_k=top_k, index_type="bruteforce")}
        for idx_type in ("bruteforce", "kdtree", "hnsw"):
            t0 = time.perf_counter()
            res = self.search(query_vec, top_k=top_k, index_type=idx_type)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            hits = sum(1 for r in res if r["id"] in gt)
            recall = hits / max(len(gt), 1)
            metrics.append({
                "index": idx_type,
                "latency_ms": round(elapsed_ms, 4),
                "recall_at_k": round(recall, 4),
            })
        return metrics

    def pca_projection(self) -> List[Dict]:
        if len(self.vectors) < 2:
            return [{"id": self.ids[0], "text": self.texts[0], "x": 0.0, "y": 0.0}] if self.vectors else []
        mat = np.vstack(self.vectors)
        coords = PCA(n_components=2, random_state=42).fit_transform(mat)
        return [
            {"id": self.ids[i], "text": self.texts[i][:80], "x": float(coords[i, 0]), "y": float(coords[i, 1])}
            for i in range(len(self.ids))
        ]

    def _format_results(self, indices: List[int], dists: List[float]) -> List[Dict]:
        return [
            {
                "id": self.ids[i],
                "text": self.texts[i],
                "distance": round(float(d), 4),
                "metadata": self.metadata[i],
            }
            for i, d in zip(indices, dists)
        ]
