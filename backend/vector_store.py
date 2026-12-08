"""朝花夕拾 · 内存 NumPy 归一化向量索引（同时支撑 RAG 切片粗排与 KG 实体语义对齐/检索）。"""

from __future__ import annotations

import threading

import numpy as np

from .db import Database


def vec_to_normalized_blob(vec: list[float]) -> tuple[bytes, np.ndarray]:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 1e-12:
        arr = arr / norm
    return arr.tobytes(), arr


def blob_to_ndarray(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32).copy()


class VectorStore:
    """线程安全的双内存向量索引：chunk 向量（支持按笔记本过滤） + 实体节点向量。"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        # chunk_id -> (notebook_id, unit_vector)
        self._chunks: dict[int, tuple[int, np.ndarray]] = {}
        # node_id -> unit_vector
        self._entities: dict[str, np.ndarray] = {}

    def load_from_db(self, db: Database) -> dict[str, int]:
        chunk_rows = db.get_all_chunk_vectors()
        node_rows = db.get_all_kg_nodes()
        with self._lock:
            self._chunks.clear()
            for r in chunk_rows:
                if r["embedding"]:
                    self._chunks[int(r["id"])] = (int(r["notebook_id"]), blob_to_ndarray(r["embedding"]))
            self._entities.clear()
            for n in node_rows:
                if n.get("embedding"):
                    self._entities[str(n["id"])] = blob_to_ndarray(n["embedding"])
            return {"chunk_vectors": len(self._chunks), "entity_vectors": len(self._entities)}

    def upsert_chunks(self, entries: list[tuple[int, int, np.ndarray]]) -> None:
        with self._lock:
            for chunk_id, notebook_id, arr in entries:
                self._chunks[int(chunk_id)] = (int(notebook_id), arr)

    def remove_chunks(self, chunk_ids: list[int]) -> None:
        if not chunk_ids:
            return
        with self._lock:
            for cid in chunk_ids:
                self._chunks.pop(int(cid), None)

    def upsert_entities(self, entries: list[tuple[str, np.ndarray]]) -> None:
        with self._lock:
            for node_id, arr in entries:
                self._entities[str(node_id)] = arr

    def remove_entities(self, node_ids: list[str]) -> None:
        if not node_ids:
            return
        with self._lock:
            for nid in node_ids:
                self._entities.pop(str(nid), None)

    def search_chunks(
        self,
        query_vec: np.ndarray,
        notebook_ids: list[int] | None = None,
        top_k: int = 20,
    ) -> list[tuple[int, float]]:
        q_dim = query_vec.shape[0]
        allowed = set(notebook_ids) if notebook_ids else None
        cids: list[int] = []
        vecs: list[np.ndarray] = []
        with self._lock:
            for cid, (nb_id, arr) in self._chunks.items():
                if allowed is not None and nb_id not in allowed:
                    continue
                if arr.shape[0] == q_dim:
                    cids.append(cid)
                    vecs.append(arr)
        if not vecs:
            return []
        mat = np.vstack(vecs)
        sims = mat @ query_vec
        k = min(top_k, len(cids))
        if len(cids) > k:
            part = np.argpartition(sims, -k)[-k:]
            order = part[np.argsort(sims[part])[::-1]]
        else:
            order = np.argsort(sims)[::-1]
        return [(cids[i], float(sims[i])) for i in order.tolist()]

    def search_entities(
        self,
        query_vec: np.ndarray,
        top_k: int = 25,
        min_score: float = 0.0,
    ) -> list[tuple[str, float]]:
        q_dim = query_vec.shape[0]
        nids: list[str] = []
        vecs: list[np.ndarray] = []
        with self._lock:
            for nid, arr in self._entities.items():
                if arr.shape[0] == q_dim:
                    nids.append(nid)
                    vecs.append(arr)
        if not vecs:
            return []
        mat = np.vstack(vecs)
        sims = mat @ query_vec
        k = min(top_k, len(nids))
        if len(nids) > k:
            part = np.argpartition(sims, -k)[-k:]
            order = part[np.argsort(sims[part])[::-1]]
        else:
            order = np.argsort(sims)[::-1]
        return [(nids[i], float(sims[i])) for i in order.tolist() if float(sims[i]) >= min_score]

    def counts(self) -> dict[str, int]:
        with self._lock:
            return {"chunk_vectors": len(self._chunks), "entity_vectors": len(self._entities)}
