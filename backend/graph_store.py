"""朝花夕拾 · NetworkX 3.7 增量知识图谱引擎（SQLite 同步 / 实体对齐 / Louvain 社区 / BFS 子图检索 / Graphify 导出）。"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from collections import deque
from typing import Any

import networkx as nx
import numpy as np
from networkx.algorithms.community import louvain_communities

from .db import Database
from .schemas import NoteExtractionResult
from .vector_store import VectorStore, vec_to_normalized_blob

CONFIDENCE_RANK = {"EXTRACTED": 3, "INFERRED": 2, "AMBIGUOUS": 1}


def normalize_key(text: str) -> str:
    """实体名称与别名归一化（去首尾空白、折叠空白、小写）。"""
    return re.sub(r"\s+", " ", (text or "").strip()).lower()


def make_canonical_node_id(name: str, existing_ids: set[str]) -> str:
    slug = re.sub(r"[^0-9a-zA-Z\u4e00-\u9fff]+", "_", name.strip()).strip("_")[:36]
    digest = hashlib.md5(normalize_key(name).encode("utf-8")).hexdigest()[:8]
    base = f"ent_{slug}_{digest}" if slug else f"ent_{digest}"
    cand = base
    idx = 2
    while cand in existing_ids:
        cand = f"{base}_{idx}"
        idx += 1
    return cand


class GraphStore:
    """SQLite 与内存 NetworkX MultiDiGraph 双向同步的增量图谱引擎。"""

    def __init__(self, db: Database, vector_store: VectorStore) -> None:
        self.db = db
        self.vector_store = vector_store
        self._lock = threading.RLock()
        self.G: nx.MultiDiGraph = nx.MultiDiGraph()
        # 归一化名称/别名 -> canonical node_id
        self._alias_to_id: dict[str, str] = {}
        # node_id -> set[note_id]
        self._node_note_ids: dict[str, set[int]] = {}
        # node_id -> set[notebook_id]
        self._node_notebook_ids: dict[str, set[int]] = {}

    def load_from_db(self) -> dict[str, int]:
        nodes = self.db.get_all_kg_nodes()
        edges = self.db.get_all_kg_edges()
        sources = self.db.get_all_kg_node_sources()

        with self._lock:
            self.G.clear()
            self._alias_to_id.clear()
            self._node_note_ids.clear()
            self._node_notebook_ids.clear()

            for n in nodes:
                nid = str(n["id"])
                aliases = list(n.get("aliases") or [])
                self.G.add_node(
                    nid,
                    name=n["name"],
                    entity_type=n["entity_type"],
                    summary=n["summary"],
                    aliases=aliases,
                    community_id=int(n["community_id"]),
                    degree=int(n["degree"]),
                )
                self._index_node_aliases(nid, n["name"], aliases)
                self._node_note_ids[nid] = set()
                self._node_notebook_ids[nid] = set()

            for s in sources:
                nid = str(s["node_id"])
                if nid in self.G:
                    self._node_note_ids.setdefault(nid, set()).add(int(s["note_id"]))
                    self._node_notebook_ids.setdefault(nid, set()).add(int(s["notebook_id"]))

            for e in edges:
                u, v = str(e["source_id"]), str(e["target_id"])
                if u in self.G and v in self.G:
                    self.G.add_edge(
                        u,
                        v,
                        key=int(e["id"]),
                        edge_id=int(e["id"]),
                        relation=e["relation"],
                        confidence=e["confidence"],
                        evidence=e["evidence"],
                        weight=float(e["weight"]),
                        source_note_id=int(e["source_note_id"]),
                        source_note_title=e.get("source_note_title") or "",
                        source_notebook_id=int(e["source_notebook_id"]) if e.get("source_notebook_id") else 0,
                    )
            return {"nodes": self.G.number_of_nodes(), "edges": self.G.number_of_edges()}

    def _index_node_aliases(self, node_id: str, name: str, aliases: list[str]) -> None:
        nk = normalize_key(name)
        if nk:
            self._alias_to_id[nk] = node_id
        for al in aliases:
            ak = normalize_key(al)
            if ak and ak not in self._alias_to_id:
                self._alias_to_id[ak] = node_id

    def rollback_note_provenance(self, note_id: int) -> dict[str, int]:
        """精准清除单篇笔记对图谱的贡献，并裁剪无来源的孤儿节点（零 LLM 消耗）。"""
        removed_edges, orphan_ids = self.db.delete_kg_by_note(note_id)
        if orphan_ids:
            self.vector_store.remove_entities(orphan_ids)
        # 轻量重同步内存图保证 100% 一致
        self.load_from_db()
        return {"removed_edges": removed_edges, "removed_nodes": len(orphan_ids)}

    def build_entity_glossary(
        self,
        note_vec: np.ndarray | None,
        note_text: str,
        top_sim: int = 25,
        top_hubs: int = 15,
    ) -> list[dict[str, Any]]:
        """为整理 Agent 构造紧凑的已有规范实体词典，实现跨笔记实体对齐防孤岛。"""
        with self._lock:
            if self.G.number_of_nodes() == 0:
                return []
            picked_ids: list[str] = []
            seen: set[str] = set()

            def _add(nid: str) -> None:
                if nid in self.G and nid not in seen:
                    seen.add(nid)
                    picked_ids.append(nid)

            # 1. 语义向量最相近的已有实体
            if note_vec is not None:
                for nid, _score in self.vector_store.search_entities(note_vec, top_k=top_sim, min_score=0.25):
                    _add(nid)

            # 2. 正文直接提及的已有实体名称或别名（精确词面命中）
            lower_text = note_text.lower()
            for alias_key, nid in self._alias_to_id.items():
                if len(alias_key) >= 2 and alias_key in lower_text:
                    _add(nid)
                if len(picked_ids) >= top_sim + 12:
                    break

            # 3. 补充全局高连接度 Hub 实体
            hub_sorted = sorted(self.G.nodes(data=True), key=lambda x: (-self.G.degree(x[0]), x[0]))
            for nid, _data in hub_sorted[:top_hubs]:
                _add(nid)

            glossary = []
            for nid in picked_ids[:45]:
                data = self.G.nodes[nid]
                glossary.append(
                    {
                        "id": nid,
                        "name": data.get("name", nid),
                        "type": data.get("entity_type", "concept"),
                        "aliases": (data.get("aliases") or [])[:5],
                        "summary": (data.get("summary") or "")[:90],
                    }
                )
            return glossary

    def prepare_node_resolution(
        self,
        result: NoteExtractionResult,
    ) -> tuple[dict[str, str], list[dict[str, Any]], list[dict[str, Any]]]:
        """
        将 LLM 抽取出的实体映射到已有规范 ID 或规划新 ID。
        返回：(local_ref_to_canonical_id, reused_nodes_plan, new_nodes_plan)
        """
        with self._lock:
            existing_ids = set(self.G.nodes())
            local_map: dict[str, str] = {}
            reused: list[dict[str, Any]] = []
            created: list[dict[str, Any]] = []
            created_by_norm: dict[str, str] = {}

            for ent in result.entities:
                canon_id: str | None = None
                # 1. 优先信任 LLM 显式对齐的已有规范 ID
                if ent.matched_existing_id and ent.matched_existing_id in existing_ids:
                    canon_id = ent.matched_existing_id
                # 2. 次优匹配已有名称或别名索引
                if canon_id is None:
                    nk = normalize_key(ent.name)
                    if nk in self._alias_to_id:
                        canon_id = self._alias_to_id[nk]
                if canon_id is None:
                    for al in ent.aliases:
                        ak = normalize_key(al)
                        if ak in self._alias_to_id:
                            canon_id = self._alias_to_id[ak]
                            break

                # 3. 本批次内部去重
                nk = normalize_key(ent.name)
                if canon_id is None and nk in created_by_norm:
                    canon_id = created_by_norm[nk]

                if canon_id is not None:
                    is_existing = canon_id in existing_ids
                    extra_aliases = list(ent.aliases)
                    if is_existing and normalize_key(self.G.nodes[canon_id]["name"]) != nk:
                        extra_aliases.append(ent.name)
                    if is_existing:
                        reused.append(
                            {
                                "canonical_id": canon_id,
                                "name": self.G.nodes[canon_id]["name"],
                                "entity_type": ent.entity_type,
                                "summary": ent.summary,
                                "aliases": extra_aliases,
                            }
                        )
                else:
                    canon_id = make_canonical_node_id(ent.name, existing_ids | set(created_by_norm.values()))
                    created_by_norm[nk] = canon_id
                    created.append(
                        {
                            "canonical_id": canon_id,
                            "name": ent.name.strip(),
                            "entity_type": ent.entity_type,
                            "summary": ent.summary,
                            "aliases": list(ent.aliases),
                        }
                    )

                local_map[ent.id] = canon_id
                local_map[normalize_key(ent.id)] = canon_id
                local_map[normalize_key(ent.name)] = canon_id
                for al in ent.aliases:
                    local_map[normalize_key(al)] = canon_id

            return local_map, reused, created

    def apply_note_extraction(
        self,
        note_id: int,
        note_title: str,
        notebook_id: int,
        result: NoteExtractionResult,
        local_map: dict[str, str],
        reused_plan: list[dict[str, Any]],
        new_plan: list[dict[str, Any]],
        new_node_embeddings: dict[str, list[float]],
    ) -> dict[str, int]:
        """增量写入对齐后的节点、溯源与关系边，并热更新内存 NetworkX 与实体向量索引。"""
        vec_entries: list[tuple[str, np.ndarray]] = []
        reused_count = 0
        new_nodes_count = 0
        new_edges_count = 0

        with self._lock:
            # 1. 更新复用的旧节点并追加本笔记溯源
            seen_reused: set[str] = set()
            for item in reused_plan:
                cid = item["canonical_id"]
                if cid in seen_reused:
                    continue
                seen_reused.add(cid)
                reused_count += 1
                self.db.upsert_kg_node(
                    node_id=cid,
                    name=item["name"],
                    entity_type=item["entity_type"],
                    summary=item["summary"],
                    aliases=item["aliases"],
                )
                self.db.add_kg_node_source(cid, note_id, excerpt=item["summary"] or note_title)
                if cid in self.G:
                    old_al = list(self.G.nodes[cid].get("aliases") or [])
                    merged_al = list(dict.fromkeys(old_al + item["aliases"]))[:15]
                    self.G.nodes[cid]["aliases"] = merged_al
                    if item["summary"] and len(item["summary"]) > len(self.G.nodes[cid].get("summary") or ""):
                        self.G.nodes[cid]["summary"] = item["summary"]
                    self._index_node_aliases(cid, self.G.nodes[cid]["name"], merged_al)
                    self._node_note_ids.setdefault(cid, set()).add(note_id)
                    self._node_notebook_ids.setdefault(cid, set()).add(notebook_id)

            # 2. 插入全新实体节点与实体向量
            for item in new_plan:
                cid = item["canonical_id"]
                raw_vec = new_node_embeddings.get(cid)
                blob, arr = (vec_to_normalized_blob(raw_vec) if raw_vec else (None, None))
                self.db.upsert_kg_node(
                    node_id=cid,
                    name=item["name"],
                    entity_type=item["entity_type"],
                    summary=item["summary"],
                    aliases=item["aliases"],
                    embedding_blob=blob,
                    embedding_dim=int(arr.shape[0]) if arr is not None else 0,
                )
                self.db.add_kg_node_source(cid, note_id, excerpt=item["summary"] or note_title)
                self.G.add_node(
                    cid,
                    name=item["name"],
                    entity_type=item["entity_type"],
                    summary=item["summary"],
                    aliases=list(item["aliases"]),
                    community_id=-1,
                    degree=0,
                )
                self._index_node_aliases(cid, item["name"], item["aliases"])
                self._node_note_ids[cid] = {note_id}
                self._node_notebook_ids[cid] = {notebook_id}
                if arr is not None:
                    vec_entries.append((cid, arr))
                new_nodes_count += 1

            if vec_entries:
                self.vector_store.upsert_entities(vec_entries)

            # 3. 写入关系边（支持按 local_id / 已有 canonical_id / 归一化名称解析端点）
            def _resolve_endpoint(ref: str) -> str | None:
                if ref in self.G:
                    return ref
                if ref in local_map and local_map[ref] in self.G:
                    return local_map[ref]
                nr = normalize_key(ref)
                if nr in local_map and local_map[nr] in self.G:
                    return local_map[nr]
                if nr in self._alias_to_id and self._alias_to_id[nr] in self.G:
                    return self._alias_to_id[nr]
                return None

            for edge in result.edges:
                u = _resolve_endpoint(edge.source)
                v = _resolve_endpoint(edge.target)
                if not u or not v or u == v:
                    continue
                eid = self.db.insert_kg_edge(
                    source_id=u,
                    target_id=v,
                    relation=edge.relation.strip(),
                    confidence=edge.confidence,
                    evidence=edge.evidence.strip(),
                    weight=edge.weight,
                    source_note_id=note_id,
                )
                if eid is not None:
                    self.G.add_edge(
                        u,
                        v,
                        key=eid,
                        edge_id=eid,
                        relation=edge.relation.strip(),
                        confidence=edge.confidence,
                        evidence=edge.evidence.strip(),
                        weight=float(edge.weight),
                        source_note_id=note_id,
                        source_note_title=note_title,
                        source_notebook_id=notebook_id,
                    )
                    new_edges_count += 1

        return {
            "new_nodes": new_nodes_count,
            "reused_nodes": reused_count,
            "new_edges": new_edges_count,
        }

    def recompute_communities_and_global_map(self) -> dict[str, Any]:
        """
        零 Token 内存图社区检测（Louvain）+ 确定性生成浓缩版全局图谱地图（供静态 system 前缀吃满缓存）。
        """
        with self._lock:
            n_nodes = self.G.number_of_nodes()
            n_edges = self.G.number_of_edges()
            if n_nodes == 0:
                empty_map = "（当前个人知识图谱为空，尚未整理笔记。）"
                stats = {"nodes": 0, "edges": 0, "communities": 0}
                self.db.update_graph_metrics([], [], empty_map, json.dumps(stats, ensure_ascii=False))
                return stats

            # 投影为无向加权图执行 Louvain 社区划分（固定 seed=42 保证确定性，保护前缀缓存）
            ug = nx.Graph()
            for nid in self.G.nodes():
                ug.add_node(nid)
            for u, v, data in self.G.edges(data=True):
                w = float(data.get("weight", 1.0))
                if ug.has_edge(u, v):
                    ug[u][v]["weight"] += w
                else:
                    ug.add_edge(u, v, weight=w)

            raw_comms = list(louvain_communities(ug, weight="weight", seed=42)) if n_edges > 0 else [{nid} for nid in sorted(ug.nodes())]
            # 确定性排序：大社区优先，同规模按最小节点 ID 排序
            sorted_comms = sorted(raw_comms, key=lambda c: (-len(c), min(c)))

            node_to_comm: dict[str, int] = {}
            comm_records: list[dict[str, Any]] = []
            for cid, members in enumerate(sorted_comms):
                ranked_members = sorted(members, key=lambda nid: (-self.G.degree(nid), self.G.nodes[nid].get("name", nid)))
                for nid in ranked_members:
                    node_to_comm[nid] = cid
                    self.G.nodes[nid]["community_id"] = cid
                    self.G.nodes[nid]["degree"] = int(self.G.degree(nid))
                top_names = [self.G.nodes[nid].get("name", nid) for nid in ranked_members[:5]]
                label = " · ".join(top_names[:2]) if len(top_names) >= 2 else (top_names[0] if top_names else f"主题 {cid + 1}")
                comm_records.append(
                    {
                        "community_id": cid,
                        "label": label[:80],
                        "summary": f"涵盖 {', '.join(top_names)} 等 {len(members)} 个实体",
                        "node_count": len(members),
                        "top_nodes": top_names,
                    }
                )

            node_metrics = [(node_to_comm[nid], int(self.G.degree(nid)), nid) for nid in self.G.nodes()]

            # 构造紧凑、确定性、缓存友好的全局图谱社区地图（约 400~1500 字）
            hub_nodes = sorted(
                self.G.nodes(data=True),
                key=lambda x: (-self.G.degree(x[0]), x[1].get("name", "")),
            )[:15]
            hub_line = "、".join(f"{d['name']}({self.G.degree(nid)}连)" for nid, d in hub_nodes)

            lines = [
                f"【个人知识图谱全局地图】共 {n_nodes} 个核心概念、{n_edges} 条关系、{len(comm_records)} 个知识主题社区。",
                f"核心枢纽概念：{hub_line}",
                "主题社区目录：",
            ]
            for c in comm_records[:12]:
                lines.append(f"- [社区{c['community_id'] + 1}] {c['label']}（{c['node_count']}节点）：{', '.join(c['top_nodes'])}")

            # 提取跨社区桥接关系，帮助大模型发现跨领域联系
            bridges: list[tuple[int, str]] = []
            seen_bridge: set[tuple[str, str, str]] = set()
            for u, v, d in self.G.edges(data=True):
                cu, cv = node_to_comm.get(u, -1), node_to_comm.get(v, -1)
                if cu != cv:
                    key = (u, v, d.get("relation", ""))
                    if key in seen_bridge:
                        continue
                    seen_bridge.add(key)
                    score = self.G.degree(u) + self.G.degree(v) + CONFIDENCE_RANK.get(d.get("confidence", "INFERRED"), 1)
                    uname = self.G.nodes[u].get("name", u)
                    vname = self.G.nodes[v].get("name", v)
                    bridges.append((score, f"- {uname} --[{d.get('relation', '关联')}]--> {vname} ({d.get('confidence', 'EXTRACTED')})"))
            bridges.sort(key=lambda x: (-x[0], x[1]))
            if bridges:
                lines.append("跨主题关键桥接：")
                lines.extend(b[1] for b in bridges[:10])

            global_map_text = "\n".join(lines)
            stats = {"nodes": n_nodes, "edges": n_edges, "communities": len(comm_records)}
            self.db.update_graph_metrics(node_metrics, comm_records, global_map_text, json.dumps(stats, ensure_ascii=False))
            return stats

    def query_subgraph(
        self,
        query: str,
        query_vec: np.ndarray | None,
        notebook_ids: list[int] | None = None,
        hops: int = 2,
        max_edges: int = 18,
        boost_note_ids: set[int] | None = None,
        matched_tags: list[str] | None = None,
    ) -> dict[str, Any]:
        """根据问题做实体语义+词面+多标签关联定位，并沿图谱执行 1~2 跳 BFS 扩展局部子图。"""
        with self._lock:
            if self.G.number_of_nodes() == 0:
                return {"seed_nodes": [], "nodes": [], "edges": [], "expansion_terms": [], "formatted_context": ""}

            allowed_nbs = set(notebook_ids) if notebook_ids else None
            boost_notes = set(boost_note_ids) if boost_note_ids else set()
            seed_scores: dict[str, float] = {}

            def _node_allowed(nid: str) -> bool:
                if allowed_nbs is None:
                    return True
                return bool(self._node_notebook_ids.get(nid, set()) & allowed_nbs)

            # 1. 词面/别名直接命中（权重高）
            q_lower = query.lower()
            for alias_key, nid in self._alias_to_id.items():
                if len(alias_key) >= 2 and alias_key in q_lower and nid in self.G and _node_allowed(nid):
                    seed_scores[nid] = max(seed_scores.get(nid, 0.0), 0.95 + min(0.04, len(alias_key) * 0.005))

            # 2. 实体向量语义命中
            if query_vec is not None:
                for nid, score in self.vector_store.search_entities(query_vec, top_k=12, min_score=0.36):
                    if nid in self.G and _node_allowed(nid):
                        seed_scores[nid] = max(seed_scores.get(nid, 0.0), score)

            # 2.5 LLM 提取的多标签联动加权（关联标签对应笔记中的实体与同名别名）
            if matched_tags:
                for tag in matched_tags:
                    tk = normalize_key(tag)
                    if len(tk) >= 2 and tk in self._alias_to_id:
                        nid = self._alias_to_id[tk]
                        if nid in self.G and _node_allowed(nid):
                            seed_scores[nid] = max(seed_scores.get(nid, 0.0), 0.84)
            if boost_notes:
                for nid, note_set in self._node_note_ids.items():
                    if nid not in self.G or not _node_allowed(nid):
                        continue
                    overlap = len(note_set & boost_notes)
                    if overlap > 0:
                        if nid in seed_scores:
                            seed_scores[nid] = min(1.15, seed_scores[nid] + 0.16)
                        else:
                            seed_scores[nid] = 0.56 + min(0.16, overlap * 0.05)

            if not seed_scores:
                return {"seed_nodes": [], "nodes": [], "edges": [], "expansion_terms": [], "formatted_context": ""}

            seed_limit = 6 if boost_notes else 4
            top_seeds = [nid for nid, _ in sorted(seed_scores.items(), key=lambda x: -x[1])[:seed_limit]]
            visited: dict[str, int] = {nid: 0 for nid in top_seeds}
            queue: deque[tuple[str, int]] = deque((nid, 0) for nid in top_seeds)
            candidate_edges: list[tuple[float, dict[str, Any]]] = []
            seen_edge_ids: set[int] = set()

            while queue:
                cur, depth = queue.popleft()
                if depth >= hops:
                    continue
                incident = list(self.G.out_edges(cur, data=True)) + list(self.G.in_edges(cur, data=True))
                for u, v, d in incident:
                    eid = int(d.get("edge_id", 0))
                    if eid in seen_edge_ids:
                        continue
                    if allowed_nbs is not None:
                        nb = int(d.get("source_notebook_id", 0))
                        if nb and nb not in allowed_nbs and not (_node_allowed(u) and _node_allowed(v)):
                            continue
                    seen_edge_ids.add(eid)
                    nxt = v if u == cur else u
                    if nxt not in visited:
                        visited[nxt] = depth + 1
                        if depth + 1 < hops and len(visited) < 40:
                            queue.append((nxt, depth + 1))

                    # 边优先级：近跳 > 高置信度 > 标签命中笔记加成 > 节点枢纽度
                    src_note_id = int(d.get("source_note_id", 0))
                    tag_bonus = 4.0 if (boost_notes and src_note_id in boost_notes) else 0.0
                    priority = (
                        (hops - depth) * 10.0
                        + CONFIDENCE_RANK.get(d.get("confidence", "INFERRED"), 1) * 3.0
                        + tag_bonus
                        + min(5.0, (self.G.degree(u) + self.G.degree(v)) * 0.25)
                    )
                    candidate_edges.append(
                        (
                            priority,
                            {
                                "edge_id": eid,
                                "source_id": u,
                                "source_name": self.G.nodes[u].get("name", u),
                                "target_id": v,
                                "target_name": self.G.nodes[v].get("name", v),
                                "relation": d.get("relation", "关联"),
                                "confidence": d.get("confidence", "EXTRACTED"),
                                "evidence": d.get("evidence", ""),
                                "source_note_id": int(d.get("source_note_id", 0)),
                                "source_note_title": d.get("source_note_title", "") or f"笔记 #{d.get('source_note_id', '')}",
                            },
                        )
                    )

            candidate_edges.sort(key=lambda x: -x[0])
            selected_edges = [e for _, e in candidate_edges[:max_edges]]

            sub_node_ids = set(top_seeds)
            for e in selected_edges:
                sub_node_ids.add(e["source_id"])
                sub_node_ids.add(e["target_id"])

            sub_nodes = []
            for nid in sorted(sub_node_ids, key=lambda x: (0 if x in top_seeds else 1, -self.G.degree(x))):
                d = self.G.nodes[nid]
                sub_nodes.append(
                    {
                        "id": nid,
                        "name": d.get("name", nid),
                        "entity_type": d.get("entity_type", "concept"),
                        "summary": d.get("summary", ""),
                        "is_seed": nid in top_seeds,
                        "degree": int(self.G.degree(nid)),
                    }
                )

            seed_node_objs = [n for n in sub_nodes if n["is_seed"]]
            expansion_terms = [n["name"] for n in sub_nodes[:8]]

            # 组装给大模型的清晰图谱子图文本
            ctx_lines = ["【知识图谱关联子图】"]
            ctx_lines.append("命中核心实体：" + "；".join(
                f"{n['name']}（{n['entity_type']}{('：' + n['summary']) if n['summary'] else ''}）"
                for n in sub_nodes[:8]
            ))
            if selected_edges:
                ctx_lines.append("相关知识脉络：")
                for e in selected_edges:
                    ev = f"｜依据：{e['evidence']}" if e["evidence"] else ""
                    ctx_lines.append(
                        f"- {e['source_name']} --[{e['relation']}]--> {e['target_name']} "
                        f"[{e['confidence']}]（出自《{e['source_note_title']}》{ev}）"
                    )
            formatted_context = "\n".join(ctx_lines)

            return {
                "seed_nodes": seed_node_objs,
                "nodes": sub_nodes,
                "edges": selected_edges,
                "expansion_terms": expansion_terms,
                "formatted_context": formatted_context,
            }

    def get_graph_payload(
        self,
        notebook_id: int | None = None,
        community_id: int | None = None,
        confidence: str | None = None,
        q: str = "",
    ) -> dict[str, Any]:
        """返回给离线 Canvas 力导向图谱渲染所需的节点、边与社区元数据。"""
        communities = self.db.get_communities()
        comm_label_map = {int(c["community_id"]): c["label"] for c in communities}
        q_lower = q.strip().lower()

        with self._lock:
            nodes_out: list[dict[str, Any]] = []
            allowed_nodes: set[str] = set()

            for nid, d in self.G.nodes(data=True):
                if notebook_id is not None and notebook_id not in self._node_notebook_ids.get(nid, set()):
                    continue
                if community_id is not None and int(d.get("community_id", -1)) != community_id:
                    continue
                allowed_nodes.add(nid)

            edges_out: list[dict[str, Any]] = []
            for u, v, d in self.G.edges(data=True):
                if u not in allowed_nodes or v not in allowed_nodes:
                    continue
                if confidence and d.get("confidence") != confidence:
                    continue
                edges_out.append(
                    {
                        "id": int(d.get("edge_id", 0)),
                        "source": u,
                        "target": v,
                        "relation": d.get("relation", ""),
                        "confidence": d.get("confidence", "EXTRACTED"),
                        "evidence": d.get("evidence", ""),
                        "weight": float(d.get("weight", 1.0)),
                        "source_note_id": int(d.get("source_note_id", 0)),
                        "source_note_title": d.get("source_note_title", ""),
                    }
                )

            for nid in allowed_nodes:
                d = self.G.nodes[nid]
                cid = int(d.get("community_id", -1))
                name = d.get("name", nid)
                aliases = list(d.get("aliases") or [])
                matched = False
                if q_lower:
                    matched = q_lower in name.lower() or any(q_lower in a.lower() for a in aliases) or q_lower in (d.get("summary") or "").lower()
                nodes_out.append(
                    {
                        "id": nid,
                        "name": name,
                        "entity_type": d.get("entity_type", "concept"),
                        "summary": d.get("summary", ""),
                        "aliases": aliases,
                        "community_id": cid,
                        "community_label": comm_label_map.get(cid, "未分组"),
                        "degree": int(self.G.degree(nid)),
                        "note_count": len(self._node_note_ids.get(nid, set())),
                        "matched": matched,
                    }
                )

        return {
            "nodes": nodes_out,
            "edges": edges_out,
            "communities": communities,
            "global_map": self.db.get_global_meta("global_map_text", ""),
        }

    def export_graphify_json(self) -> dict[str, Any]:
        """导出兼容 Graphify 格式的持久化 graph.json。"""
        communities = self.db.get_communities()
        with self._lock:
            nodes_json = []
            for nid, d in self.G.nodes(data=True):
                nodes_json.append(
                    {
                        "id": nid,
                        "label": d.get("name", nid),
                        "file_type": "document",
                        "entity_type": d.get("entity_type", "concept"),
                        "summary": d.get("summary", ""),
                        "aliases": list(d.get("aliases") or []),
                        "community": int(d.get("community_id", -1)),
                        "degree": int(self.G.degree(nid)),
                        "source_note_ids": sorted(self._node_note_ids.get(nid, set())),
                    }
                )
            links_json = []
            for u, v, d in self.G.edges(data=True):
                links_json.append(
                    {
                        "source": u,
                        "target": v,
                        "relation": d.get("relation", "conceptually_related_to"),
                        "confidence": d.get("confidence", "EXTRACTED"),
                        "evidence": d.get("evidence", ""),
                        "weight": float(d.get("weight", 1.0)),
                        "source_file": f"note_{d.get('source_note_id', 0)}",
                        "source_note_title": d.get("source_note_title", ""),
                    }
                )
        return {
            "directed": True,
            "multigraph": True,
            "graph": {
                "generator": "zhaohua_xishi",
                "version": self.db.get_global_meta("graph_version", "1"),
                "communities": communities,
            },
            "nodes": nodes_json,
            "links": links_json,
        }
