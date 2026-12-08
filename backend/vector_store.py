"""朝花夕拾 · 内存 NumPy 归一化向量索引（懒失效连续 float32 矩阵缓存，支撑毫秒级 RAG 粗排与 KG 实体检索）。"""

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
    """
    线程安全的双内存向量索引：chunk 向量（支持按笔记本过滤） + 实体节点向量。
    内部按维度维护懒失效连续 C-contiguous float32 矩阵缓存，消除每次查询的 np.vstack 分配开销。
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        # chunk_id -> (notebook_id, unit_vector)
        self._chunks: dict[int, tuple[int, np.ndarray]] = {}
        # node_id -> unit_vector
        self._entities: dict[str, np.ndarray] = {}

        # 懒失效连续矩阵缓存：dim -> (C-contiguous float32 mat, ids, nb_ids)
        self._chunk_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._chunks_dirty: bool = True

        self._entity_cache: dict[int, tuple[np.ndarray, list[str]]] = {}
        self._entities_dirty: bool = True

    def _ensure_chunk_cache_locked(self) -> None:
        if not self._chunks_dirty:
            return
        grouped: dict[int, tuple[list[int], list[int], list[np.ndarray]]] = {}
        for cid, (nb_id, arr) in self._chunks.items():
            dim = int(arr.shape[0])
            bucket = grouped.get(dim)
            if bucket is None:
                bucket = ([], [], [])
                grouped[dim] = bucket
            bucket[0].append(cid)
            bucket[1].append(nb_id)
            bucket[2].append(arr)

        new_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for dim, (cids, nbs, vecs) in grouped.items():
            mat = np.ascontiguousarray(np.vstack(vecs), dtype=np.float32)
            new_cache[dim] = (
                mat,
                np.asarray(cids, dtype=np.int64),
                np.asarray(nbs, dtype=np.int64),
            )
        self._chunk_cache = new_cache
        self._chunks_dirty = False

    def _ensure_entity_cache_locked(self) -> None:
        if not self._entities_dirty:
            return
        grouped: dict[int, tuple[list[str], list[np.ndarray]]] = {}
        for nid, arr in self._entities.items():
            dim = int(arr.shape[0])
            bucket = grouped.get(dim)
            if bucket is None:
                bucket = ([], [])
                grouped[dim] = bucket
            bucket[0].append(nid)
            bucket[1].append(arr)

        new_cache: dict[int, tuple[np.ndarray, list[str]]] = {}
        for dim, (nids, vecs) in grouped.items():
            mat = np.ascontiguousarray(np.vstack(vecs), dtype=np.float32)
            new_cache[dim] = (mat, nids)
        self._entity_cache = new_cache
        self._entities_dirty = False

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
            self._chunks_dirty = True
            self._entities_dirty = True
            self._ensure_chunk_cache_locked()
            self._ensure_entity_cache_locked()
            return {"chunk_vectors": len(self._chunks), "entity_vectors": len(self._entities)}

    def upsert_chunks(self, entries: list[tuple[int, int, np.ndarray]]) -> None:
        if not entries:
            return
        with self._lock:
            for chunk_id, notebook_id, arr in entries:
                self._chunks[int(chunk_id)] = (int(notebook_id), np.asarray(arr, dtype=np.float32))
            self._chunks_dirty = True

    def remove_chunks(self, chunk_ids: list[int]) -> None:
        if not chunk_ids:
            return
        with self._lock:
            changed = False
            for cid in chunk_ids:
                if self._chunks.pop(int(cid), None) is not None:
                    changed = True
            if changed:
                self._chunks_dirty = True

    def upsert_entities(self, entries: list[tuple[str, np.ndarray]]) -> None:
        if not entries:
            return
        with self._lock:
            for node_id, arr in entries:
                self._entities[str(node_id)] = np.asarray(arr, dtype=np.float32)
            self._entities_dirty = True

    def remove_entities(self, node_ids: list[str]) -> None:
        if not node_ids:
            return
        with self._lock:
            changed = False
            for nid in node_ids:
                if self._entities.pop(str(nid), None) is not None:
                    changed = True
            if changed:
                self._entities_dirty = True

    def score_chunk_ids(self, query_vec: np.ndarray, chunk_ids: list[int]) -> dict[int, float]:
        """精确计算指定 chunk_id 集合与查询向量的余弦相似度，供多标签候选优选排序。"""
        if not chunk_ids:
            return {}
        q = np.asarray(query_vec, dtype=np.float32)
        q_dim = int(q.shape[0])
        out: dict[int, float] = {}
        with self._lock:
            for cid in chunk_ids:
                entry = self._chunks.get(int(cid))
                if entry is not None and entry[1].shape[0] == q_dim:
                    out[int(cid)] = float(np.dot(entry[1], q))
        return out

    def search_chunks(
        self,
        query_vec: np.ndarray,
        notebook_ids: list[int] | None = None,
        top_k: int = 20,
    ) -> list[tuple[int, float]]:
        q = np.asarray(query_vec, dtype=np.float32)
        q_dim = int(q.shape[0])
        with self._lock:
            self._ensure_chunk_cache_locked()
            cached = self._chunk_cache.get(q_dim)
            if cached is None:
                return []
            mat, cids_arr, nbs_arr = cached

        if notebook_ids:
            mask = np.isin(nbs_arr, list({int(x) for x in notebook_ids}))
            if not np.any(mask):
                return []
            sub_mat = mat[mask]
            sub_ids = cids_arr[mask]
        else:
            sub_mat = mat
            sub_ids = cids_arr

        n = int(sub_ids.shape[0])
        if n == 0:
            return []
        sims = sub_mat @ q
        k = min(top_k, n)
        if n > k:
            part = np.argpartition(sims, -k)[-k:]
            order = part[np.argsort(sims[part])[::-1]]
        else:
            order = np.argsort(sims)[::-1]
        return [(int(sub_ids[i]), float(sims[i])) for i in order.tolist()]

    def search_entities(
        self,
        query_vec: np.ndarray,
        top_k: int = 25,
        min_score: float = 0.0,
    ) -> list[tuple[str, float]]:
        q = np.asarray(query_vec, dtype=np.float32)
        q_dim = int(q.shape[0])
        with self._lock:
            self._ensure_entity_cache_locked()
            cached = self._entity_cache.get(q_dim)
            if cached is None:
                return []
            mat, nids = cached

        n = len(nids)
        if n == 0:
            return []
        sims = mat @ q
        k = min(top_k, n)
        if n > k:
            part = np.argpartition(sims, -k)[-k:]
            order = part[np.argsort(sims[part])[::-1]]
        else:
            order = np.argsort(sims)[::-1]
        return [(nids[i], float(sims[i])) for i in order.tolist() if float(sims[i]) >= min_score]

    def counts(self) -> dict[str, int]:
        with self._lock:
            return {"chunk_vectors": len(self._chunks), "entity_vectors": len(self._entities)}
