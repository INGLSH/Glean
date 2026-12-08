"""朝花夕拾 · 基于 LangGraph StateGraph + SqliteSaver 的混合检索问答与防缓存失效记忆引擎。"""

from __future__ import annotations

import asyncio
import hashlib
import re
import sqlite3
import threading
import time
from collections.abc import AsyncIterator
from typing import Any, TypedDict

import numpy as np
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from .clients import CloudLLMClient, parse_json_object, strip_think_tags
from .config import parse_bool, parse_float, parse_int
from .db import Database
from .graph_store import GraphStore
from .vector_store import VectorStore, vec_to_normalized_blob

STATIC_BASE_SYSTEM_PROMPT = """你是个人知识库软件「朝花夕拾」的智能阅读与思考助手。
你的职责是结合用户长期积累的个人笔记、知识图谱关系脉络和历史对话上下文，给出准确、深刻、条理清晰的中文解答。

回答原则：
1. 优先依据用户当轮消息中提供的【知识图谱关联子图】与【知识库原文片段】作答，明确串联跨笔记知识点。
2. **行内来源引用**：当你引用下方【知识库原文片段】或【图谱参考来源编号】中的具体内容时，请在对应句末自然标注编号如 `[1]`、`[2]`（编号须严格对应提供的来源序号，切勿编造不存在的编号），以便前端渲染为可点击的来源溯源徽标。
3. 当图谱边标注为 `INFERRED` 或 `AMBIGUOUS` 时保持审慎语气，不把推测说成铁证。
4. 若检索结果仅覆盖部分内容或未命中，可诚实说明并结合通用知识补充完善，方便用户后续「拾取成笔记」沉淀。
5. 善用标准 Markdown 排版（分层标题、列表、表格、标明语言的代码块），涉及数学公式时使用标准 LaTeX 语法（行内 `$...$`，独立公式块 `$$...$$`），保持表达精炼、重点突出。"""

QUERY_REWRITE_PROMPT = """你是检索查询分析助手。请结合【最近对话脉络】与【已有标签词表】，一次性完成三件事：
1. 将用户的【最新追问】改写为一句独立、完整、无代词歧义的检索查询词（`search_query`）；如果本身意思已完整则保持原意。
2. 从【已有标签词表】中挑选出 0~4 个与该问题最相关的标签（`matched_tags`），用于辅助 RAG 与知识图谱联合检索（可做语义联想匹配；若无相关标签则返回空数组 `[]`）。
3. 判断问题检索意图（`intent`）：`local`（单点具体事实/参数查询）、`multi_hop`（跨 2~3 个概念的因果/机制关联推理）、`global`（通览全库、跨领域总结或体系梳理）。
规则：仅输出严格合法的 JSON 对象，格式为 `{"search_query": "...", "matched_tags": ["标签1"], "intent": "local"}`，不要包含解释文字或 Markdown 围栏。"""

QUERY_TAG_EXTRACT_PROMPT = """你是个人知识库检索查询分析助手。请根据用户的提问与下方【已有标签词表】，一次性完成两件事：
1. 从【已有标签词表】中自动挑选出 0~4 个最相关的主题标签（`matched_tags`），用于增强 RAG 原文与知识图谱检索（可跨同义表达语义联想，但严禁编造词表之外的标签，无合适标签返回 `[]`）。
2. 判断问题检索意图（`intent`）：`local`（单点具体事实/参数）、`multi_hop`（跨多篇笔记的因果关联或对比）、`global`（通览全部笔记、跨领域总结或全盘演进梳理）。
规则：仅输出严格合法的 JSON 对象：`{"matched_tags": ["标签1"], "intent": "local"}`，不要输出任何额外解释。"""

SUMMARY_SYSTEM_PROMPT = """你是对话记忆压缩助手。请将【原有早期摘要】与【待归档历史对话】合并压缩为一段 180~350 字的紧凑中文背景摘要。
要求：保留用户探讨的核心主题、关键结论、提到的笔记/概念名称与未竟问题，去除寒暄与冗余细节，直接输出摘要正文。"""


def build_static_system_prompt(custom_prompt: str, global_map_text: str) -> str:
    """
    构造严格锁死在 messages[0] 的静态前缀：
    只要用户不点击「整理」且不改自定义角色设定，任意会话任意轮次逐字节完全一致，吃满 DeepSeek 1 折前缀缓存。
    """
    parts = []
    if custom_prompt.strip():
        parts.append(custom_prompt.strip())
    parts.append(STATIC_BASE_SYSTEM_PROMPT)
    if global_map_text.strip():
        parts.append(global_map_text.strip())
    return "\n\n".join(parts)


class ChatPrepareState(TypedDict, total=False):
    session_id: int
    raw_query: str
    search_query: str
    rewritten: bool
    matched_tags: list[str]
    query_intent: str
    precomputed_query_vec: list[float] | None
    precompute_warning: str
    notebook_ids: list[int] | None
    enable_kg: bool
    enable_rag: bool
    enable_query_rewrite: bool
    settings: dict[str, str]
    # 持久化在 LangGraph SqliteSaver 中的干净对话状态
    clean_history: list[dict[str, str]]
    rolling_summary: str
    # 本轮临时输出
    kg_context: dict[str, Any]
    rag_refs: list[dict[str, Any]]
    sources: list[dict[str, Any]]
    retrieval_meta: dict[str, Any]
    messages_for_llm: list[dict[str, str]]
    static_prefix_hash: str


class ChatCommitState(TypedDict, total=False):
    session_id: int
    raw_query: str
    assistant_reply: str
    settings: dict[str, str]
    clean_history: list[dict[str, str]]
    rolling_summary: str
    summarized: bool


class ChatAgentService:
    """结合 LangGraph SqliteSaver 多轮记忆、KG+RAG 并行检索与三明治前缀缓存保活的问答服务。"""

    def __init__(
        self,
        db: Database,
        vector_store: VectorStore,
        graph_store: GraphStore,
        llm_client: CloudLLMClient,
    ) -> None:
        self.db = db
        self.vector_store = vector_store
        self.graph_store = graph_store
        self.llm_client = llm_client
        self._ckpt_lock = threading.RLock()
        self._ckpt_conn = sqlite3.connect(str(self.db.memory_db_path), check_same_thread=False)
        self._ckpt_conn.execute("PRAGMA journal_mode = WAL")
        self.checkpointer = SqliteSaver(self._ckpt_conn)
        self.checkpointer.setup()
        self._prepare_graph = self._build_prepare_graph()
        self._commit_graph = self._build_commit_graph()

    def close(self) -> None:
        with self._ckpt_lock:
            try:
                self._ckpt_conn.close()
            except Exception:
                pass

    def _thread_config(self, session_id: int) -> dict[str, Any]:
        return {"configurable": {"thread_id": f"session_{session_id}"}}

    def _load_clean_memory(self, session_id: int) -> tuple[list[dict[str, str]], str]:
        """优先从 LangGraph SqliteSaver 读取干净多轮历史；若新迁移则从 chat_messages 自动补载。"""
        with self._ckpt_lock:
            snap = self._commit_graph.get_state(self._thread_config(session_id))
        values = dict(snap.values) if (snap and snap.values) else {}
        history = list(values.get("clean_history") or [])
        summary = str(values.get("rolling_summary") or "")
        if not history:
            sess = self.db.get_session(session_id)
            if sess:
                summary = summary or str(sess.get("rolling_summary") or "")
            msgs = self.db.list_messages(session_id)
            history = [{"role": m["role"], "content": m["content"]} for m in msgs if m["role"] in ("user", "assistant")]
        return history, summary

    def _build_prepare_graph(self):
        builder = StateGraph(ChatPrepareState)
        builder.add_node("load_memory", self._node_load_memory)
        builder.add_node("rewrite_query", self._node_rewrite_query)
        builder.add_node("hybrid_retrieve", self._node_hybrid_retrieve)
        builder.add_node("assemble_prompt", self._node_assemble_prompt)

        builder.add_edge(START, "load_memory")
        builder.add_edge("load_memory", "rewrite_query")
        builder.add_edge("rewrite_query", "hybrid_retrieve")
        builder.add_edge("hybrid_retrieve", "assemble_prompt")
        builder.add_edge("assemble_prompt", END)
        return builder.compile()

    def _build_commit_graph(self):
        builder = StateGraph(ChatCommitState)
        builder.add_node("append_and_compress", self._node_append_and_compress)
        builder.add_edge(START, "append_and_compress")
        builder.add_edge("append_and_compress", END)
        return builder.compile(checkpointer=self.checkpointer)

    async def _node_load_memory(self, state: ChatPrepareState) -> dict[str, Any]:
        history, summary = self._load_clean_memory(int(state["session_id"]))
        return {"clean_history": history, "rolling_summary": summary}

    @staticmethod
    def _normalize_matched_tags(raw_tags: Any, available_tags: list[str]) -> list[str]:
        if not available_tags:
            return []
        canon_map = {t.lower(): t for t in available_tags}
        picked: list[str] = []
        if isinstance(raw_tags, list):
            for item in raw_tags:
                s = str(item).strip().lstrip("#")
                if not s:
                    continue
                low = s.lower()
                if low in canon_map and canon_map[low] not in picked:
                    picked.append(canon_map[low])
        return picked[:4]

    @staticmethod
    def _local_tag_hits(query_text: str, available_tags: list[str]) -> list[str]:
        q_low = (query_text or "").lower()
        hits: list[str] = []
        for tag in available_tags:
            tl = tag.lower()
            if len(tl) >= 2 and tl in q_low and tag not in hits:
                hits.append(tag)
        return hits[:4]

    @staticmethod
    def _detect_intent_heuristic(query_text: str) -> str:
        q = (query_text or "").strip()
        if re.search(r"通览|全部笔记|所有笔记|综合.*笔记|总结.*所有|跨越.*两类|跨领域|一共设计了|如何演进|全面梳理|体系总结", q):
            return "global"
        if re.search(r"分别对应|如何协同|为什么.*导致|如何结合|有什么关系|怎么配合|对比|如何同时保证|既要.*又要", q):
            return "multi_hop"
        return "local"

    @staticmethod
    def _normalize_intent(raw_intent: Any, query_text: str) -> str:
        cand = str(raw_intent or "").strip().lower()
        heur = ChatAgentService._detect_intent_heuristic(query_text)
        if cand in ("global", "multi_hop", "local"):
            # 若启发式明确命中全局归纳词（如“通览全部笔记”），优先确保按全局扩窗处理
            if heur == "global":
                return "global"
            return cand
        return heur

    async def _node_rewrite_query(self, state: ChatPrepareState) -> dict[str, Any]:
        raw_query = state["raw_query"].strip()
        history = state.get("clean_history") or []
        settings = state["settings"]
        enable_rw = bool(state.get("enable_query_rewrite", True))
        enable_kg = bool(state.get("enable_kg", True))
        enable_rag = bool(state.get("enable_rag", True))

        needs_rewrite = enable_rw and len(history) >= 2
        available_tags = (
            [t["name"] for t in self.db.list_all_tags(include_default=False)[:45]]
            if (enable_kg or enable_rag)
            else []
        )
        has_sf_key = bool(settings.get("siliconflow_api_key", "").strip())
        need_vec = has_sf_key and (
            (enable_rag and self.vector_store.counts()["chunk_vectors"] > 0)
            or (enable_kg and self.vector_store.counts()["entity_vectors"] > 0)
        )

        if not needs_rewrite and not available_tags:
            return {
                "search_query": raw_query,
                "rewritten": False,
                "matched_tags": [],
                "query_intent": self._detect_intent_heuristic(raw_query),
                "precomputed_query_vec": None,
                "precompute_warning": "",
            }

        model_name = settings.get("organize_model") or settings.get("deepseek_model", "deepseek-chat")
        search_query = raw_query
        rewritten = False
        matched_tags: list[str] = []
        raw_intent: Any = None
        precomputed_vec: list[float] | None = None
        precompute_warn = ""

        # 情况 A：需要多轮追问改写（合并在单次极速 JSON 调用里同时产出 search_query + matched_tags + intent）
        if needs_rewrite:
            recent = history[-4:]
            recent_text = "\n".join(f"{'用户' if m['role'] == 'user' else '助手'}：{m['content'][:220]}" for m in recent)
            vocab_line = "、".join(available_tags) if available_tags else "（无）"
            try:
                raw_resp, _ = await self.llm_client.chat_complete(
                    [
                        {"role": "system", "content": QUERY_REWRITE_PROMPT},
                        {
                            "role": "user",
                            "content": (
                                f"【最近对话脉络】\n{recent_text}\n\n"
                                f"【已有标签词表】\n{vocab_line}\n\n"
                                f"【最新追问】\n{raw_query}"
                            ),
                        },
                    ],
                    settings,
                    model_override=model_name,
                    temperature=0.0,
                    json_mode=True,
                    max_tokens=190,
                )
                try:
                    parsed = parse_json_object(raw_resp)
                    cand_q = str(parsed.get("search_query") or "").strip().strip('"').strip("'")
                    if cand_q and len(cand_q) <= 220:
                        search_query = cand_q
                        rewritten = cand_q != raw_query
                    matched_tags = self._normalize_matched_tags(parsed.get("matched_tags"), available_tags)
                    raw_intent = parsed.get("intent")
                except Exception:
                    cleaned = strip_think_tags(raw_resp).splitlines()[0].strip().strip('"').strip("'")
                    if cleaned and len(cleaned) <= 220:
                        search_query = cleaned
                        rewritten = cleaned != raw_query
            except Exception:
                pass
        # 情况 B：无需改写（首轮或关闭改写）-> 并行执行「LLM 多标签+意图分析」与「原始问题向量化」，砍掉一次串行网络往返！
        elif available_tags:
            vocab_line = "、".join(available_tags)

            async def _task_analyze_tags() -> tuple[list[str], Any]:
                try:
                    raw_resp, _ = await self.llm_client.chat_complete(
                        [
                            {"role": "system", "content": QUERY_TAG_EXTRACT_PROMPT},
                            {
                                "role": "user",
                                "content": f"【已有标签词表】\n{vocab_line}\n\n【用户提问】\n{raw_query}",
                            },
                        ],
                        settings,
                        model_override=model_name,
                        temperature=0.0,
                        json_mode=True,
                        max_tokens=120,
                    )
                    parsed = parse_json_object(raw_resp)
                    return self._normalize_matched_tags(parsed.get("matched_tags"), available_tags), parsed.get("intent")
                except Exception:
                    return [], None

            async def _task_embed_raw() -> tuple[list[float] | None, str]:
                if not need_vec:
                    return None, ""
                try:
                    q_vecs = await self.llm_client.embed_texts([raw_query], settings)
                    if q_vecs:
                        _, arr = vec_to_normalized_blob(q_vecs[0])
                        return arr.tolist(), ""
                except Exception as exc:
                    return None, f"向量检索降级：{exc}"
                return None, ""

            (matched_tags, raw_intent), (precomputed_vec, precompute_warn) = await asyncio.gather(
                _task_analyze_tags(),
                _task_embed_raw(),
            )

        # 若 LLM 未命中但问题字面直接提到了已有标签，做零延迟兜底补全
        if available_tags:
            for lt in self._local_tag_hits(search_query, available_tags):
                if lt not in matched_tags and len(matched_tags) < 4:
                    matched_tags.append(lt)

        query_intent = self._normalize_intent(raw_intent, search_query)
        return {
            "search_query": search_query,
            "rewritten": rewritten,
            "matched_tags": matched_tags,
            "query_intent": query_intent,
            "precomputed_query_vec": precomputed_vec,
            "precompute_warning": precompute_warn,
        }

    async def _node_hybrid_retrieve(self, state: ChatPrepareState) -> dict[str, Any]:
        t0 = time.perf_counter()
        search_query = state.get("search_query") or state["raw_query"]
        matched_tags = list(state.get("matched_tags") or [])
        query_intent = str(state.get("query_intent") or self._detect_intent_heuristic(search_query))
        notebook_ids = state.get("notebook_ids")
        enable_kg = bool(state.get("enable_kg", True))
        enable_rag = bool(state.get("enable_rag", True))
        settings = state["settings"]

        # 意图感知动态检索预算：单点精准保持紧凑，多跳与全局汇总自动扩窗，兼顾精度与跨文档覆盖率
        kg_hops = parse_int(settings.get("kg_hops"), 2, 1, 3)
        base_kg_edges = parse_int(settings.get("kg_max_edges"), 18, 4, 40)
        base_top_k = parse_int(settings.get("top_k"), 5, 1, 15)
        base_threshold = parse_float(settings.get("score_threshold"), 0.22, 0.0, 0.95)

        if query_intent == "global":
            top_k = min(12, base_top_k + 4)
            kg_max_edges = min(36, base_kg_edges + 10)
            threshold = max(0.14, round(base_threshold - 0.06, 3))
        elif query_intent == "multi_hop":
            top_k = min(10, base_top_k + 2)
            kg_max_edges = min(30, base_kg_edges + 6)
            threshold = max(0.16, round(base_threshold - 0.04, 3))
        else:
            top_k = base_top_k
            kg_max_edges = base_kg_edges
            threshold = base_threshold

        empty_kg = {"seed_nodes": [], "nodes": [], "edges": [], "expansion_terms": [], "formatted_context": ""}
        meta: dict[str, Any] = {
            "search_query": search_query,
            "rewritten": bool(state.get("rewritten", False)),
            "matched_tags": matched_tags,
            "query_intent": query_intent,
            "effective_top_k": top_k,
            "kg_enabled": enable_kg,
            "rag_enabled": enable_rag,
            "kg_node_hits": 0,
            "kg_edge_hits": 0,
            "rag_hits": 0,
            "warnings": [],
            "elapsed_ms": 0,
        }

        if not enable_kg and not enable_rag:
            return {"kg_context": empty_kg, "rag_refs": [], "retrieval_meta": meta}

        # 0. 将 LLM 提取的相关标签映射为“笔记 -> 命中标签数”字典，供 KG 与 RAG 精准分级加权
        tag_hit_counts = self.db.get_note_tag_hit_counts(matched_tags, notebook_ids=notebook_ids) if matched_tags else {}
        tag_note_ids = set(tag_hit_counts.keys())

        # 1. 优先复用并行预计算好的查询向量（0 额外延迟）；仅在改写后或未预计算时调用向量化
        query_vec: np.ndarray | None = None
        has_sf_key = bool(settings.get("siliconflow_api_key", "").strip())
        need_vec = has_sf_key and (
            (enable_rag and self.vector_store.counts()["chunk_vectors"] > 0)
            or (enable_kg and self.vector_store.counts()["entity_vectors"] > 0)
        )
        pre_vec = state.get("precomputed_query_vec")
        pre_warn = state.get("precompute_warning") or ""
        if pre_vec is not None and not state.get("rewritten"):
            query_vec = np.asarray(pre_vec, dtype=np.float32)
        elif pre_warn:
            meta["warnings"].append(pre_warn)
        elif need_vec:
            try:
                q_vecs = await self.llm_client.embed_texts([search_query], settings)
                if q_vecs:
                    _, query_vec = vec_to_normalized_blob(q_vecs[0])
            except Exception as exc:
                meta["warnings"].append(f"向量检索降级：{exc}")
        elif not has_sf_key and enable_rag:
            meta["warnings"].append("未填写硅基流动 API Key，已跳过向量与重排检索")

        # 2. 路 1：知识图谱 1~2 跳子图检索（融合标签命中笔记的实体加权）
        kg_result = empty_kg
        kg_note_priority: dict[int, int] = {}
        if enable_kg and self.graph_store.G.number_of_nodes() > 0:
            kg_result = self.graph_store.query_subgraph(
                query=search_query,
                query_vec=query_vec,
                notebook_ids=notebook_ids,
                hops=kg_hops,
                max_edges=kg_max_edges,
                boost_note_ids=tag_note_ids,
                matched_tags=matched_tags,
            )
            meta["kg_node_hits"] = len(kg_result.get("nodes") or [])
            meta["kg_edge_hits"] = len(kg_result.get("edges") or [])
            for rank_i, edge in enumerate(kg_result.get("edges") or []):
                nid = int(edge.get("source_note_id") or 0)
                if nid and nid not in kg_note_priority:
                    kg_note_priority[nid] = rank_i + 1

        # 3. 路 2：向量 + 图谱直连出处 + 多标签三路候选融合 -> 单次 Rerank 精排（免去二次云端 Embedding 延迟！）
        rag_refs: list[dict[str, Any]] = []
        kg_note_ids = set(kg_note_priority.keys())
        if enable_rag and (
            (query_vec is not None and self.vector_store.counts()["chunk_vectors"] > 0)
            or bool(tag_note_ids)
            or bool(kg_note_ids)
        ):
            candidates: list[dict[str, Any]] = []
            sim_map: dict[int, float] = {}
            vec_rank_map: dict[int, int] = {}
            seen_cids: set[int] = set()

            # 3a. 内存连续矩阵毫秒级向量粗排（Top-20）
            if query_vec is not None and self.vector_store.counts()["chunk_vectors"] > 0:
                coarse_k = 24 if query_intent == "global" else 20
                coarse = self.vector_store.search_chunks(query_vec, notebook_ids=notebook_ids, top_k=coarse_k)
                if coarse:
                    cid_order = [cid for cid, _ in coarse]
                    for rnk, (cid, score) in enumerate(coarse, start=1):
                        sim_map[cid] = score
                        vec_rank_map[cid] = rnk
                    chunk_rows = {int(c["id"]): c for c in self.db.get_chunks_by_ids(cid_order)}
                    for cid in cid_order:
                        if cid in chunk_rows:
                            candidates.append(chunk_rows[cid])
                            seen_cids.add(cid)

            # 3b. 直接并入 KG 子图桥接命中的笔记切片（0 额外 Embedding API 延迟，直击多跳断链）
            if kg_note_ids:
                kg_chunks = self.db.get_chunks_by_note_ids(kg_note_ids, limit=18, notebook_ids=notebook_ids)
                if query_vec is not None and kg_chunks:
                    extra_sims = self.vector_store.score_chunk_ids(query_vec, [int(c["id"]) for c in kg_chunks])
                    sim_map.update(extra_sims)
                kg_chunks.sort(
                    key=lambda c: (
                        kg_note_priority.get(int(c["note_id"]), 99),
                        -sim_map.get(int(c["id"]), 0.0),
                    )
                )
                added_kg = 0
                for kc in kg_chunks:
                    cid = int(kc["id"])
                    if cid not in seen_cids:
                        candidates.append(kc)
                        seen_cids.add(cid)
                        sim_map.setdefault(cid, max(threshold, 0.28))
                        added_kg += 1
                        if added_kg >= 8:
                            break

            # 3c. 按“标签命中数 × 本地余弦相似度”优选并入多标签候选切片（避免高频宽标签按 note_id 倒序挤占）
            if tag_note_ids:
                tag_chunks = self.db.get_chunks_by_note_ids(tag_note_ids, limit=28, notebook_ids=notebook_ids)
                if query_vec is not None and tag_chunks:
                    extra_sims = self.vector_store.score_chunk_ids(query_vec, [int(c["id"]) for c in tag_chunks])
                    sim_map.update(extra_sims)
                tag_chunks.sort(
                    key=lambda c: (
                        -tag_hit_counts.get(int(c["note_id"]), 0),
                        -sim_map.get(int(c["id"]), 0.0),
                    )
                )
                added_tag = 0
                for tc in tag_chunks:
                    cid = int(tc["id"])
                    if cid not in seen_cids:
                        candidates.append(tc)
                        seen_cids.add(cid)
                        sim_map.setdefault(cid, max(threshold, 0.30))
                        added_tag += 1
                        if added_tag >= 10:
                            break

            if candidates:
                # 限制精排候选上限在 28 条以内，保证 Rerank 低延迟
                candidates = candidates[:28]
                docs = [f"{c['title']}\n{c['content']}".strip() for c in candidates]
                if has_sf_key:
                    try:
                        reranked = await self.llm_client.rerank_documents(
                            search_query,
                            docs,
                            settings,
                            top_n=min(len(candidates), top_k + 6),
                        )
                        scored_items: list[dict[str, Any]] = []
                        for rerank_pos, (idx, rscore) in enumerate(reranked, start=1):
                            if 0 <= idx < len(candidates):
                                cand = candidates[idx]
                                nid = int(cand["note_id"])
                                cid = int(cand["id"])
                                tag_hits = tag_hit_counts.get(nid, 0)
                                is_tag_hit = tag_hits > 0
                                is_kg_hit = nid in kg_note_ids
                                # 多信号平衡融合：仅当 Rerank 分数 >= 0.08 时叠加 KG/Tag/RRF 加成，严守库外问题零误召回红线
                                bonus = 0.0
                                if float(rscore) >= 0.08:
                                    if is_kg_hit:
                                        bonus += 0.045
                                    if is_tag_hit:
                                        bonus += 0.03 * min(2, tag_hits)
                                    # 轻量 RRF 排名一致信号（同时在向量前排与 Rerank 前排）
                                    vr = vec_rank_map.get(cid)
                                    if vr is not None and vr <= 6:
                                        bonus += 0.02 / (1.0 + 0.25 * (vr - 1))
                                eff_score = min(0.9999, float(rscore) + bonus)
                                if eff_score >= threshold:
                                    item = dict(cand)
                                    item["score"] = round(eff_score, 4)
                                    item["coarse_score"] = round(float(sim_map.get(cid, 0.0)), 4)
                                    item["tag_matched"] = is_tag_hit
                                    item["kg_matched"] = is_kg_hit
                                    scored_items.append(item)
                        scored_items.sort(key=lambda x: -x["score"])
                        rag_refs = scored_items[:top_k]
                    except Exception as exc:
                        meta["warnings"].append(f"Rerank 重排降级为余弦分数：{exc}")
                        scored_fb: list[dict[str, Any]] = []
                        for c in candidates:
                            nid = int(c["note_id"])
                            tag_hits = tag_hit_counts.get(nid, 0)
                            is_tag_hit = tag_hits > 0
                            is_kg_hit = nid in kg_note_ids
                            base_cs = sim_map.get(c["id"], 0.0)
                            cs = min(
                                0.9999,
                                base_cs + (0.05 * min(2, tag_hits) if is_tag_hit else 0.0) + (0.04 if is_kg_hit else 0.0),
                            )
                            if cs >= threshold:
                                item = dict(c)
                                item["score"] = round(float(cs), 4)
                                item["tag_matched"] = is_tag_hit
                                item["kg_matched"] = is_kg_hit
                                scored_fb.append(item)
                        scored_fb.sort(key=lambda x: -x["score"])
                        rag_refs = scored_fb[:top_k]
                else:
                    for c in candidates[:top_k]:
                        item = dict(c)
                        item["score"] = round(float(sim_map.get(c["id"], 0.35)), 4)
                        item["tag_matched"] = int(c["note_id"]) in tag_note_ids
                        item["kg_matched"] = int(c["note_id"]) in kg_note_ids
                        rag_refs.append(item)
            meta["rag_hits"] = len(rag_refs)

        meta["elapsed_ms"] = int((time.perf_counter() - t0) * 1000)
        return {"kg_context": kg_result, "rag_refs": rag_refs, "retrieval_meta": meta}

    async def _node_assemble_prompt(self, state: ChatPrepareState) -> dict[str, Any]:
        settings = state["settings"]
        raw_query = state["raw_query"].strip()
        history = state.get("clean_history") or []
        rolling_summary = (state.get("rolling_summary") or "").strip()
        kg_context = state.get("kg_context") or {}
        rag_refs = state.get("rag_refs") or []

        # 1. 静态 system 前缀（固定指令 + 全局图谱社区地图）—— 全程字节不变，吃满 DeepSeek 前缀缓存
        global_map = self.db.get_global_meta("global_map_text", "")
        static_sys = build_static_system_prompt(settings.get("system_prompt", ""), global_map)
        static_hash = hashlib.sha256(static_sys.encode("utf-8")).hexdigest()[:16]

        messages: list[dict[str, str]] = [{"role": "system", "content": static_sys}]

        # 2. 可选早期对话摘要（仅在超长对话压缩后出现，不污染 messages[0] 静态前缀）
        if rolling_summary:
            messages.append({"role": "system", "content": f"【更早对话背景摘要】\n{rolling_summary}"})

        # 3. 干净多轮历史窗口（不含历史轮次的大段 KG/RAG 检索原料）
        hist_win = parse_int(settings.get("history_window"), 8, 0, 24)
        if hist_win > 0 and history:
            messages.extend(history[-(hist_win * 2) :])

        # 4. 构造统一编号的参考来源表（供大模型输出 [1]、[2] 并在前端渲染可点击来源胶囊）
        sources: list[dict[str, Any]] = []
        represented_note_ids: set[int] = set()
        for idx, ref in enumerate(rag_refs, start=1):
            nid = int(ref.get("note_id") or 0)
            note_title = ref.get("note_title") or ref.get("title") or f"笔记 #{nid}"
            if nid:
                represented_note_ids.add(nid)
            sources.append(
                {
                    "index": idx,
                    "kind": "rag",
                    "note_id": nid,
                    "title": note_title,
                    "tags": list(ref.get("tags") or []),
                    "snippet": str(ref.get("content") or "")[:240],
                    "score": ref.get("score"),
                    "tag_matched": bool(ref.get("tag_matched")),
                }
            )

        extra_kg_sources: list[dict[str, Any]] = []
        extra_kg_limit = 6 if state.get("query_intent") in ("global", "multi_hop") else 4
        for edge in kg_context.get("edges") or []:
            nid = int(edge.get("source_note_id") or 0)
            if not nid or nid in represented_note_ids:
                continue
            represented_note_ids.add(nid)
            idx = len(sources) + 1
            ev = edge.get("evidence") or ""
            snip = f"{edge.get('source_name', '')} —[{edge.get('relation', '关联')}]→ {edge.get('target_name', '')}"
            if ev:
                snip += f"：{ev}"
            item = {
                "index": idx,
                "kind": "kg",
                "note_id": nid,
                "title": edge.get("source_note_title") or f"笔记 #{nid}",
                "tags": [],
                "snippet": snip[:240],
                "confidence": edge.get("confidence", "EXTRACTED"),
            }
            sources.append(item)
            extra_kg_sources.append(item)
            if len(extra_kg_sources) >= extra_kg_limit:
                break

        # 5. 尾部动态注入（局部图谱子图 + 编号来源原文 + 用户当前提问）
        dynamic_sections: list[str] = []
        kg_text = (kg_context.get("formatted_context") or "").strip()
        if kg_text:
            dynamic_sections.append(kg_text)

        if rag_refs:
            ref_blocks = []
            for idx, ref in enumerate(rag_refs, start=1):
                note_title = ref.get("note_title") or ref.get("title") or f"笔记 #{ref.get('note_id')}"
                tag_str = " ".join(f"#{t}" for t in (ref.get("tags") or [])[:4])
                tag_part = f" · 标签 {tag_str}" if tag_str else ""
                ref_blocks.append(
                    f"[{idx}] 出自《{note_title}》（相关度 {ref['score']}{tag_part}）\n{ref['content']}"
                )
            dynamic_sections.append("【知识库原文片段】\n" + "\n\n---\n\n".join(ref_blocks))

        if extra_kg_sources:
            kg_idx_lines = [f"[{s['index']}] 《{s['title']}》（知识图谱出处：{s['snippet']}）" for s in extra_kg_sources]
            dynamic_sections.append("【图谱参考来源编号】\n" + "\n".join(kg_idx_lines))

        if dynamic_sections:
            final_user_content = "\n\n".join(dynamic_sections) + f"\n\n【用户当前提问】\n{raw_query}"
        else:
            final_user_content = raw_query

        messages.append({"role": "user", "content": final_user_content})
        return {"messages_for_llm": messages, "static_prefix_hash": static_hash, "sources": sources}

    def _node_append_and_compress(self, state: ChatCommitState) -> dict[str, Any]:
        """同步提交至 LangGraph SqliteSaver Checkpointer，避免同步 Checkpointer 异步调用异常。"""
        return {
            "clean_history": list(state.get("clean_history") or []),
            "rolling_summary": str(state.get("rolling_summary") or ""),
            "summarized": bool(state.get("summarized")),
        }

    async def prepare_turn(
        self,
        *,
        session_id: int,
        query: str,
        notebook_ids: list[int] | None,
        enable_kg: bool | None,
        enable_rag: bool | None,
        enable_query_rewrite: bool | None,
    ) -> ChatPrepareState:
        settings = self.db.get_settings()
        use_kg = parse_bool(settings.get("enable_kg"), True) if enable_kg is None else enable_kg
        use_rag = parse_bool(settings.get("enable_rag"), True) if enable_rag is None else enable_rag
        use_rw = parse_bool(settings.get("enable_query_rewrite"), True) if enable_query_rewrite is None else enable_query_rewrite

        result = await self._prepare_graph.ainvoke(
            {
                "session_id": session_id,
                "raw_query": query,
                "notebook_ids": notebook_ids if notebook_ids else None,
                "enable_kg": use_kg,
                "enable_rag": use_rag,
                "enable_query_rewrite": use_rw,
                "settings": settings,
            }
        )
        return result

    async def commit_turn(
        self,
        session_id: int,
        raw_query: str,
        assistant_reply: str,
        *,
        prior_history: list[dict[str, str]] | None = None,
        prior_summary: str | None = None,
    ) -> dict[str, Any]:
        settings = self.db.get_settings()
        if prior_history is None or prior_summary is None:
            with self._ckpt_lock:
                loaded_hist, loaded_sum = self._load_clean_memory(session_id)
            history = list(loaded_hist if prior_history is None else prior_history)
            rolling_summary = str(loaded_sum if prior_summary is None else prior_summary)
        else:
            history = list(prior_history)
            rolling_summary = str(prior_summary)
        history.append({"role": "user", "content": raw_query})
        history.append({"role": "assistant", "content": assistant_reply})

        hist_win = parse_int(settings.get("history_window"), 8, 1, 24)
        trigger_turns = parse_int(settings.get("summary_trigger_turns"), 10, hist_win + 1, 40)
        summarized = False

        if len(history) >= trigger_turns * 2:
            keep_msgs = hist_win * 2
            to_archive = history[:-keep_msgs]
            history = history[-keep_msgs:]
            archive_text = "\n".join(
                f"{'用户' if m['role'] == 'user' else '助手'}：{m['content'][:400]}" for m in to_archive
            )
            try:
                new_sum, _ = await self.llm_client.chat_complete(
                    [
                        {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": f"【原有早期摘要】\n{rolling_summary or '（无）'}\n\n【待归档历史对话】\n{archive_text}",
                        },
                    ],
                    settings,
                    model_override=settings.get("organize_model") or settings.get("deepseek_model", "deepseek-chat"),
                    temperature=0.2,
                    max_tokens=500,
                )
                cleaned_sum = strip_think_tags(new_sum)
                if cleaned_sum:
                    rolling_summary = cleaned_sum[:1600]
                    summarized = True
            except Exception:
                fallback = "；".join(m["content"][:60] for m in to_archive if m["role"] == "user")
                rolling_summary = f"{rolling_summary}\n早期问过：{fallback}".strip()[:1600]
                summarized = True
            self.db.update_session_summary(session_id, rolling_summary, 0)

        # 使用同步 invoke 持久化至 LangGraph SqliteSaver
        with self._ckpt_lock:
            out = self._commit_graph.invoke(
                {
                    "session_id": session_id,
                    "raw_query": raw_query,
                    "assistant_reply": assistant_reply,
                    "settings": settings,
                    "clean_history": history,
                    "rolling_summary": rolling_summary,
                    "summarized": summarized,
                },
                config=self._thread_config(session_id),
            )
        return {
            "history_turns": len(out.get("clean_history") or []) // 2,
            "has_rolling_summary": bool(out.get("rolling_summary")),
            "summarized": bool(out.get("summarized")),
        }

    async def run_chat_stream(
        self,
        *,
        query: str,
        session_id: int | None = None,
        notebook_ids: list[int] | None = None,
        enable_kg: bool | None = None,
        enable_rag: bool | None = None,
        enable_query_rewrite: bool | None = None,
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        """端到端 SSE 流式对话：先检后答 + 透明展示 KG/RAG 溯源 + 前缀缓存命中统计 + SqliteSaver 记忆持久化。"""
        clean_q = query.strip()
        if not clean_q:
            yield ("error", {"message": "请输入问题后再发送"})
            return

        settings = self.db.get_settings()
        if not settings.get("deepseek_api_key", "").strip():
            yield ("error", {"message": "请先在左侧「设置」中填写你的 DeepSeek API Key"})
            return

        # 1. 创建或获取会话并写入用户消息
        if not session_id:
            sess = self.db.create_session(clean_q[:28])
            session_id = int(sess["id"])
        else:
            sess = self.db.get_session(int(session_id))
            if not sess:
                sess = self.db.create_session(clean_q[:28])
                session_id = int(sess["id"])
            elif sess["title"] == "新对话":
                self.db.rename_session(session_id, clean_q[:28])

        # 记住用户勾选的笔记本范围和开关偏好
        pref_updates: dict[str, Any] = {}
        if notebook_ids is not None:
            pref_updates["selected_notebook_ids"] = ",".join(str(x) for x in notebook_ids)
        if enable_kg is not None:
            pref_updates["enable_kg"] = enable_kg
        if enable_rag is not None:
            pref_updates["enable_rag"] = enable_rag
        if enable_query_rewrite is not None:
            pref_updates["enable_query_rewrite"] = enable_query_rewrite
        if pref_updates:
            self.db.save_settings(pref_updates)

        # 注意：在 prepare_turn 之前先不把当前 user 消息写进 chat_messages，避免历史补载重复
        yield ("status", {"stage": "retrieving", "session_id": session_id})
        t_prep0 = time.perf_counter()
        prep = await self.prepare_turn(
            session_id=session_id,
            query=clean_q,
            notebook_ids=notebook_ids,
            enable_kg=enable_kg,
            enable_rag=enable_rag,
            enable_query_rewrite=enable_query_rewrite,
        )
        total_prepare_ms = int((time.perf_counter() - t_prep0) * 1000)

        user_msg_id = self.db.add_message(session_id, "user", clean_q)
        kg_ctx = prep.get("kg_context") or {}
        rag_refs = prep.get("rag_refs") or []
        sources = prep.get("sources") or []
        retrieval_meta = dict(prep.get("retrieval_meta") or {})
        retrieval_meta["prepare_total_ms"] = total_prepare_ms
        retrieval_meta["static_prefix_hash"] = prep.get("static_prefix_hash", "")
        retrieval_meta["has_rolling_summary"] = bool(prep.get("rolling_summary"))
        retrieval_meta["history_turns_used"] = len(prep.get("clean_history") or []) // 2
        retrieval_meta["sources"] = sources

        # 推送检索结果供前端先行展示
        yield (
            "references",
            {
                "session_id": session_id,
                "user_msg_id": user_msg_id,
                "kg": {
                    "seed_nodes": kg_ctx.get("seed_nodes") or [],
                    "nodes": kg_ctx.get("nodes") or [],
                    "edges": kg_ctx.get("edges") or [],
                },
                "rag": rag_refs,
                "sources": sources,
                "meta": retrieval_meta,
            },
        )

        ds_model = settings.get("deepseek_model", "deepseek-chat").strip() or "deepseek-chat"
        yield ("status", {"stage": "generating", "model": ds_model})

        full_content = ""
        full_reasoning = ""
        usage: dict[str, int] = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "prompt_cache_hit_tokens": 0,
            "prompt_cache_miss_tokens": 0,
        }

        try:
            async for chunk in self.llm_client.chat_stream(prep["messages_for_llm"], settings):
                ctype = chunk.get("type")
                if ctype == "reasoning":
                    txt = chunk.get("text", "")
                    full_reasoning += txt
                    yield ("reasoning", {"text": txt})
                elif ctype == "delta":
                    txt = chunk.get("text", "")
                    full_content += txt
                    yield ("delta", {"text": txt})
                elif ctype == "usage":
                    usage = chunk.get("usage") or usage
        except Exception as exc:
            yield ("error", {"message": f"生成失败：{exc}"})
            return

        cache_rate = (
            round(usage["prompt_cache_hit_tokens"] / usage["prompt_tokens"] * 100, 1)
            if usage["prompt_tokens"] > 0
            else 0.0
        )
        final_meta = {
            **retrieval_meta,
            "model": ds_model,
            "usage": usage,
            "cache_hit_rate": cache_rate,
        }

        assistant_msg_id = self.db.add_message(
            session_id=session_id,
            role="assistant",
            content=full_content,
            reasoning=full_reasoning,
            kg_context={
                "seed_nodes": kg_ctx.get("seed_nodes") or [],
                "nodes": kg_ctx.get("nodes") or [],
                "edges": kg_ctx.get("edges") or [],
            },
            rag_refs=rag_refs,
            meta=final_meta,
        )

        mem_info = await self.commit_turn(
            session_id,
            clean_q,
            full_content,
            prior_history=list(prep.get("clean_history") or []),
            prior_summary=str(prep.get("rolling_summary") or ""),
        )
        final_meta["memory"] = mem_info

        yield (
            "done",
            {
                "session_id": session_id,
                "user_msg_id": user_msg_id,
                "assistant_msg_id": assistant_msg_id,
                "meta": final_meta,
            },
        )
