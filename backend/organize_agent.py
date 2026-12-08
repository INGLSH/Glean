"""朝花夕拾 · 基于 LangGraph StateGraph 的增量整理 Agent（严格仅追加/单篇局部同步，不重跑旧笔记）。"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import AsyncIterator, Callable
from typing import Any, TypedDict

import numpy as np
from langgraph.graph import END, START, StateGraph

from .clients import CloudLLMClient, parse_json_object
from .db import Database
from .graph_store import GraphStore
from .schemas import NoteExtractionResult
from .vector_store import VectorStore, vec_to_normalized_blob

EXTRACTION_SYSTEM_PROMPT = """你是「朝花夕拾」个人知识整理 Agent。你的任务是从用户的一篇笔记或心得体会中，提炼高辨识度的客观标题、规范主题标签，并抽取精准、克制、高价值的知识图谱实体（entities）与关系边（edges），与用户已有知识图谱中的规范实体对齐。

必须严格遵守以下规则：
1. **跨笔记实体对齐（防孤岛核心）**：下方会提供【已有图谱相关实体词典】。如果当前笔记提到的概念与词典中某个已有实体是同一事物（包括中英文等价、简称/全称，如 StateGraph 与 LangGraph 状态图），你**必须**在 `matched_existing_id` 中填入该已有实体的精确 `id`，不要重复造孤岛节点！
2. **克制提炼实体**：每篇笔记提炼 2~10 个真正有长期价值的核心概念/工具/方法/人物/原则/作品作为实体；忽略泛泛的虚词（如“今天”“心得”“方法”“总结”）。
3. **置信度诚实标注**：每条边必须标注 `confidence`：
   - `EXTRACTED`：笔记原文明确陈述的关系；
   - `INFERRED`：基于笔记语义与已有实体可合理推断的关联；
   - `AMBIGUOUS`：存在一定猜测性、待后续笔记验证的关联。
4. **客观命题式标题规范（`suggested_title`，重点要求）**：
   - 无论原文是否已有标题，都必须在 `suggested_title` 中输出一个 8~26 字、信息密度高的客观中文标题；
   - 标题必须客观表达该笔记承载的核心**「问题」**、**「观点」**或**「想法」**之一：
     - **问题式**（笔记在记录疑惑、排查或待解课题）：如「为什么历史对话混入检索片段会破坏前缀缓存？」「如何防止跨笔记并图产生孤岛实体？」
     - **观点式**（笔记在沉淀结论、判断、方法论或规律）：如「把动态检索放在尾部消息才能保住前缀缓存」「增量并图比全量重构更适合个人笔记长期演化」
     - **想法式**（笔记在记录构想、实验方案或灵感）：如「用已有标签词表约束提取以统一 RAG 与图谱召回」「借助静态社区地图替代全量图谱注入上下文的设想」
   - **严禁**日记体、空洞泛称或水词后缀：绝不要出现“XX笔记”“XX心得”“XX总结”“XX随感”“今天学了XX”“关于XX的思考”等敷衍表述！
5. **自动提取与复用标签（`suggested_tags`）**：
   - 必须提炼 1~4 个简短精准的主题标签（不含 `#` 符号，单个标签 2~12 字）；
   - 下方会提供【已有标签词表】：当语义等价时**优先复用已有规范标签**，避免同义碎片化；若确属新主题，再创建简洁的新标签；
   - 严禁输出“默认”“随手记”“笔记”“其他”等无信息量占位标签。
6. **输出格式**：仅输出严格合法的 JSON 对象，不要包含任何额外解释文字或 Markdown 围栏。

输出 JSON 结构：
{
  "suggested_title": "客观表达笔记核心问题/观点/想法的标题（8~26字）",
  "suggested_tags": ["主题标签1", "主题标签2"],
  "entities": [
    {
      "id": "本地临时ID或已有ID（如 e1 或 ent_xxx）",
      "name": "规范实体名称",
      "entity_type": "concept|tool|method|person|book|project|principle|domain",
      "summary": "一句话精准解释该实体在本笔记语境下的含义",
      "aliases": ["别名1", "英文名"],
      "matched_existing_id": null
    }
  ],
  "edges": [
    {
      "source": "起点实体的 id（对应 entities 里的 id 或词典里的已有 id）",
      "target": "终点实体的 id",
      "relation": "简洁中文动词短语关系（如：依赖、改进自、应用于、对比、启发、属于）",
      "confidence": "EXTRACTED",
      "evidence": "从笔记摘录的一句简短依据（≤80字）",
      "weight": 1.0
    }
  ]
}"""


def split_note_into_chunks(title: str, content: str, chunk_size: int = 550, overlap: int = 70) -> list[dict[str, Any]]:
    """按 Markdown 段落边界智能切块；短笔记保持 1 块完整语义，避免切碎上下文。"""
    raw = (content or "").replace("\r\n", "\n").strip()
    if not raw:
        return []
    clean_title = (title or "").strip()
    if len(raw) <= chunk_size + 80:
        return [{"chunk_index": 0, "title": clean_title or raw.splitlines()[0][:60], "content": raw}]

    paras = [p.strip() for p in re.split(r"\n{2,}", raw) if p.strip()]
    chunks: list[dict[str, Any]] = []
    buf = ""
    current_heading = clean_title

    def _flush(text: str) -> None:
        t = text.strip()
        if not t:
            return
        chunks.append(
            {
                "chunk_index": len(chunks),
                "title": current_heading or t.splitlines()[0][:60],
                "content": t,
            }
        )

    for p in paras:
        first_line = p.splitlines()[0].strip()
        if re.match(r"^#{1,3}\s+", first_line):
            if buf:
                _flush(buf)
                buf = ""
            heading_text = re.sub(r"^#{1,3}\s+", "", first_line).strip()
            current_heading = f"{clean_title} · {heading_text}" if clean_title and clean_title != heading_text else heading_text

        if len(p) > chunk_size:
            if buf:
                _flush(buf)
                buf = ""
            step = max(120, chunk_size - overlap)
            for i in range(0, len(p), step):
                _flush(p[i : i + chunk_size])
        elif len(buf) + len(p) + 2 > chunk_size:
            _flush(buf)
            tail = buf[-overlap:].strip() if overlap > 0 else ""
            buf = f"{tail}\n\n{p}".strip() if tail else p
        else:
            buf = f"{buf}\n\n{p}".strip() if buf else p

    if buf:
        _flush(buf)
    return chunks


class SingleNoteOrganizeState(TypedDict, total=False):
    note: dict[str, Any]
    settings: dict[str, str]
    chunks_added: int
    note_vec: list[float] | None
    glossary: list[dict[str, Any]]
    raw_output: str
    extraction_dict: dict[str, Any] | None
    validation_error: str
    retry_count: int
    rollback_stats: dict[str, int]
    merge_stats: dict[str, int]
    warnings: list[str]
    final_title: str


class OrganizeAgentService:
    """封装 LangGraph 增量整理流水线、并发防重入锁与实时 SSE 进度推送。"""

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
        self._lock = asyncio.Lock()
        self._running = False
        self._emit_fn: Callable[[str, dict[str, Any]], None] | None = None
        self._graph = self._build_single_note_graph()

    @property
    def is_running(self) -> bool:
        return self._running

    def _emit(self, event: str, payload: dict[str, Any]) -> None:
        if self._emit_fn is not None:
            self._emit_fn(event, payload)

    def _build_single_note_graph(self):
        builder = StateGraph(SingleNoteOrganizeState)
        builder.add_node("rollback_if_dirty", self._node_rollback_if_dirty)
        builder.add_node("chunk_and_embed", self._node_chunk_and_embed)
        builder.add_node("fetch_entity_glossary", self._node_fetch_entity_glossary)
        builder.add_node("extract_entities", self._node_extract_entities)
        builder.add_node("validate_extraction", self._node_validate_extraction)
        builder.add_node("merge_into_graph", self._node_merge_into_graph)

        builder.add_edge(START, "rollback_if_dirty")
        builder.add_edge("rollback_if_dirty", "chunk_and_embed")
        builder.add_edge("chunk_and_embed", "fetch_entity_glossary")
        builder.add_edge("fetch_entity_glossary", "extract_entities")
        builder.add_edge("extract_entities", "validate_extraction")
        builder.add_conditional_edges(
            "validate_extraction",
            self._route_after_validate,
            {
                "retry": "extract_entities",
                "merge": "merge_into_graph",
            },
        )
        builder.add_edge("merge_into_graph", END)
        return builder.compile()

    async def _node_rollback_if_dirty(self, state: SingleNoteOrganizeState) -> dict[str, Any]:
        note = state["note"]
        note_id = int(note["id"])
        rollback_stats = {"removed_edges": 0, "removed_nodes": 0, "removed_chunks": 0}
        if note.get("sync_status") == "dirty":
            self._emit("step", {"note_id": note_id, "stage": "rollback", "message": "检测到笔记已修订，精准清理该篇旧切片与旧图谱边..."})
            old_cids = self.db.delete_note_chunks(note_id)
            self.vector_store.remove_chunks(old_cids)
            kg_rm = self.graph_store.rollback_note_provenance(note_id)
            rollback_stats = {
                "removed_chunks": len(old_cids),
                "removed_edges": kg_rm["removed_edges"],
                "removed_nodes": kg_rm["removed_nodes"],
            }
        return {"rollback_stats": rollback_stats, "warnings": list(state.get("warnings") or []), "retry_count": 0}

    async def _node_chunk_and_embed(self, state: SingleNoteOrganizeState) -> dict[str, Any]:
        note = state["note"]
        settings = state["settings"]
        note_id = int(note["id"])
        notebook_id = int(note["notebook_id"])
        title = note.get("title", "")
        content = note.get("content", "")

        self._emit("step", {"note_id": note_id, "stage": "rag_chunk", "message": "正在智能切块并调用向量模型增量入库..."})
        raw_chunks = split_note_into_chunks(title, content)
        if not raw_chunks:
            return {"chunks_added": 0, "note_vec": None}

        texts_to_embed = [f"{c['title']}\n{c['content']}".strip() for c in raw_chunks]
        vecs = await self.llm_client.embed_texts(texts_to_embed, settings)

        chunk_records = []
        norm_arrays: list[np.ndarray] = []
        for ch, vec in zip(raw_chunks, vecs):
            blob, arr = vec_to_normalized_blob(vec)
            norm_arrays.append(arr)
            chunk_records.append(
                {
                    "chunk_index": ch["chunk_index"],
                    "title": ch["title"],
                    "content": ch["content"],
                    "embedding_blob": blob,
                    "embedding_dim": int(arr.shape[0]),
                }
            )

        # 防御性清理可能残留的同名 note 切片（保持幂等）
        old_cids = self.db.delete_note_chunks(note_id)
        if old_cids:
            self.vector_store.remove_chunks(old_cids)

        new_cids = self.db.insert_note_chunks(note_id, notebook_id, chunk_records)
        self.vector_store.upsert_chunks([(cid, notebook_id, arr) for cid, arr in zip(new_cids, norm_arrays)])

        # 用切片均值归一化向量代表整篇笔记，零额外 API 即可做旧图谱实体词典语义检索
        mean_arr = np.mean(np.vstack(norm_arrays), axis=0)
        norm = float(np.linalg.norm(mean_arr))
        if norm > 1e-12:
            mean_arr = mean_arr / norm

        return {"chunks_added": len(new_cids), "note_vec": mean_arr.tolist()}

    async def _node_fetch_entity_glossary(self, state: SingleNoteOrganizeState) -> dict[str, Any]:
        note = state["note"]
        note_id = int(note["id"])
        raw_vec = state.get("note_vec")
        note_vec = np.asarray(raw_vec, dtype=np.float32) if raw_vec else None
        full_text = f"{note.get('title', '')}\n{note.get('content', '')}"
        glossary = self.graph_store.build_entity_glossary(note_vec, full_text)
        self._emit(
            "step",
            {
                "note_id": note_id,
                "stage": "glossary",
                "message": f"已检索已有图谱相关实体词典（{len(glossary)} 个候选旧实体用于对齐）...",
            },
        )
        return {"glossary": glossary}

    async def _node_extract_entities(self, state: SingleNoteOrganizeState) -> dict[str, Any]:
        note = state["note"]
        settings = state["settings"]
        note_id = int(note["id"])
        glossary = state.get("glossary") or []
        retry_count = int(state.get("retry_count") or 0)
        prev_err = state.get("validation_error") or ""

        stage_msg = (
            f"正在重试知识图谱结构化抽取（第 {retry_count} 次自纠）..."
            if retry_count > 0
            else "正在调用整理 Agent 抽取核心概念、关系边与跨笔记对齐..."
        )
        self._emit("step", {"note_id": note_id, "stage": "extract", "message": stage_msg})

        glossary_text = (
            json.dumps(glossary, ensure_ascii=False, indent=2)
            if glossary
            else "（当前知识图谱为空，本次将作为首批种子概念入图）"
        )
        existing_tags = ", ".join(note.get("tags") or []) or "无"
        vocab_items = self.db.list_all_tags(include_default=False)[:40]
        tag_vocab_text = (
            "、".join(f"{t['name']}({t['count']})" for t in vocab_items)
            if vocab_items
            else "（暂无自定义标签，请直接提炼 1~4 个精准主题标签）"
        )
        user_prompt = (
            f"【已有图谱相关实体词典（优先复用 matched_existing_id）】\n{glossary_text}\n\n"
            f"【已有标签词表（语义相同时优先复用，绝不输出“默认”）】\n{tag_vocab_text}\n\n"
            f"【待整理笔记信息】\n"
            f"- 所属笔记本：{note.get('notebook_name', '随手记')}\n"
            f"- 原标题：{note.get('title') or '（空，请以客观的“问题/观点/想法”形式提炼标题）'}\n"
            f"- 当前标签：{existing_tags}\n"
            f"- 笔记正文：\n{note.get('content', '')[:6000]}"
        )
        if prev_err:
            user_prompt += f"\n\n【上一次输出校验失败，请修正以下问题并仅输出合法 JSON】\n{prev_err}"

        organize_model = settings.get("organize_model", "").strip() or settings.get("deepseek_model", "deepseek-chat")
        raw_text, _usage = await self.llm_client.chat_complete(
            [
                {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            settings,
            model_override=organize_model,
            temperature=0.1,
            json_mode=True,
            max_tokens=2400,
        )
        return {"raw_output": raw_text}

    async def _node_validate_extraction(self, state: SingleNoteOrganizeState) -> dict[str, Any]:
        raw_output = state.get("raw_output") or ""
        retry_count = int(state.get("retry_count") or 0)
        try:
            obj = parse_json_object(raw_output)
            parsed = NoteExtractionResult.model_validate(obj)
            # 确认至少结构完整
            return {
                "extraction_dict": parsed.model_dump(),
                "validation_error": "",
            }
        except Exception as exc:
            return {
                "extraction_dict": None,
                "validation_error": str(exc),
                "retry_count": retry_count + 1,
            }

    @staticmethod
    def _route_after_validate(state: SingleNoteOrganizeState) -> str:
        if state.get("validation_error") and int(state.get("retry_count") or 0) <= 2:
            return "retry"
        return "merge"

    async def _node_merge_into_graph(self, state: SingleNoteOrganizeState) -> dict[str, Any]:
        note = state["note"]
        settings = state["settings"]
        note_id = int(note["id"])
        notebook_id = int(note["notebook_id"])
        warnings = list(state.get("warnings") or [])
        extraction_dict = state.get("extraction_dict")

        if not extraction_dict:
            warn_msg = f"笔记 #{note_id} 图谱抽取多次校验失败，已保留 RAG 向量切片（原因：{state.get('validation_error', '未知')}）"
            warnings.append(warn_msg)
            self._emit("warning", {"note_id": note_id, "message": warn_msg})
            self.db.mark_note_organized(note_id)
            return {
                "merge_stats": {"new_nodes": 0, "reused_nodes": 0, "new_edges": 0},
                "warnings": warnings,
                "final_title": note.get("title") or f"无标题笔记 #{note_id}",
            }

        result = NoteExtractionResult.model_validate(extraction_dict)
        self._emit("step", {"note_id": note_id, "stage": "merge", "message": "正在执行实体对齐、向量化新概念并增量并图..."})

        local_map, reused_plan, new_plan = self.graph_store.prepare_node_resolution(result)

        # 仅为全新实体批量生成 bge-m3 向量（旧实体已有向量，零浪费）
        new_node_embeddings: dict[str, list[float]] = {}
        if new_plan:
            ent_texts = [
                f"{item['name']} ({item['entity_type']}) {' '.join(item['aliases'])} {item['summary']}".strip()
                for item in new_plan
            ]
            ent_vecs = await self.llm_client.embed_texts(ent_texts, settings)
            for item, vec in zip(new_plan, ent_vecs):
                new_node_embeddings[item["canonical_id"]] = vec

        final_title = note.get("title", "").strip() or result.suggested_title.strip() or f"随手记 #{note_id}"
        merge_stats = self.graph_store.apply_note_extraction(
            note_id=note_id,
            note_title=final_title,
            notebook_id=notebook_id,
            result=result,
            local_map=local_map,
            reused_plan=reused_plan,
            new_plan=new_plan,
            new_node_embeddings=new_node_embeddings,
        )
        self.db.mark_note_organized(
            note_id=note_id,
            title=result.suggested_title,
            tags=result.suggested_tags,
        )
        return {
            "merge_stats": merge_stats,
            "warnings": warnings,
            "final_title": final_title,
        }

    async def run_organize_stream(self, note_ids: list[int] | None = None) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        """执行全量待整理笔记的增量整理，并以 (event_name, payload) 异步流实时推送前端。"""
        if self._lock.locked():
            yield ("error", {"message": "已有整理任务正在执行中，请等待本次完成"})
            return

        async with self._lock:
            self._running = True
            t0 = time.perf_counter()
            queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()

            def _enqueue(evt: str, data: dict[str, Any]) -> None:
                queue.put_nowait((evt, data))

            async def _worker() -> None:
                try:
                    settings = self.db.get_settings()
                    pending = self.db.get_pending_notes(note_ids)
                    if not pending:
                        _enqueue(
                            "complete",
                            {
                                "processed_notes": 0,
                                "chunks_added": 0,
                                "new_nodes": 0,
                                "reused_nodes": 0,
                                "new_edges": 0,
                                "removed_nodes": 0,
                                "removed_edges": 0,
                                "warnings": [],
                                "elapsed_ms": int((time.perf_counter() - t0) * 1000),
                                "message": "所有笔记均已整理完毕，无需重复更新。",
                                "graph_stats": {
                                    "nodes": self.graph_store.G.number_of_nodes(),
                                    "edges": self.graph_store.G.number_of_edges(),
                                    "communities": len(self.db.get_communities()),
                                },
                            },
                        )
                        return

                    _enqueue(
                        "start",
                        {
                            "total_notes": len(pending),
                            "note_ids": [int(n["id"]) for n in pending],
                            "message": f"扫描到 {len(pending)} 篇待增量整理的笔记（旧笔记跳过不重跑）",
                        },
                    )

                    totals = {
                        "processed_notes": 0,
                        "chunks_added": 0,
                        "new_nodes": 0,
                        "reused_nodes": 0,
                        "new_edges": 0,
                        "removed_nodes": 0,
                        "removed_edges": 0,
                    }
                    all_warnings: list[str] = []
                    self._emit_fn = _enqueue

                    for idx, note in enumerate(pending, start=1):
                        display_title = note.get("title") or (note.get("content", "").splitlines()[0][:24] + "...")
                        _enqueue(
                            "note_start",
                            {
                                "index": idx,
                                "total": len(pending),
                                "note_id": int(note["id"]),
                                "title": display_title,
                                "sync_status": note.get("sync_status"),
                            },
                        )
                        final_state = await self._graph.ainvoke(
                            {"note": note, "settings": settings},
                            config={"recursion_limit": 20},
                        )
                        ms = final_state.get("merge_stats") or {}
                        rb = final_state.get("rollback_stats") or {}
                        totals["processed_notes"] += 1
                        totals["chunks_added"] += int(final_state.get("chunks_added") or 0)
                        totals["new_nodes"] += int(ms.get("new_nodes") or 0)
                        totals["reused_nodes"] += int(ms.get("reused_nodes") or 0)
                        totals["new_edges"] += int(ms.get("new_edges") or 0)
                        totals["removed_nodes"] += int(rb.get("removed_nodes") or 0)
                        totals["removed_edges"] += int(rb.get("removed_edges") or 0)
                        all_warnings.extend(final_state.get("warnings") or [])

                        _enqueue(
                            "note_done",
                            {
                                "index": idx,
                                "total": len(pending),
                                "note_id": int(note["id"]),
                                "title": final_state.get("final_title") or display_title,
                                "chunks_added": int(final_state.get("chunks_added") or 0),
                                "new_nodes": int(ms.get("new_nodes") or 0),
                                "reused_nodes": int(ms.get("reused_nodes") or 0),
                                "new_edges": int(ms.get("new_edges") or 0),
                            },
                        )

                    _enqueue("step", {"stage": "community", "message": "正在零 Token 重算图谱社区聚类与静态全局地图..."})
                    graph_stats = self.graph_store.recompute_communities_and_global_map()
                    elapsed_ms = int((time.perf_counter() - t0) * 1000)

                    summary_payload = {
                        **totals,
                        "warnings": all_warnings,
                        "elapsed_ms": elapsed_ms,
                        "graph_stats": graph_stats,
                        "message": (
                            f"增量整理完成！处理 {totals['processed_notes']} 篇笔记："
                            f"+{totals['chunks_added']} 知识切片，+{totals['new_nodes']} 新实体"
                            f"（对齐复用 {totals['reused_nodes']} 个旧实体），+{totals['new_edges']} 条关系边。"
                        ),
                    }
                    self.db.set_global_meta("last_organize_stats_json", json.dumps(summary_payload, ensure_ascii=False))
                    _enqueue("complete", summary_payload)
                except Exception as exc:
                    _enqueue("error", {"message": f"整理中断：{exc}"})
                finally:
                    self._emit_fn = None
                    queue.put_nowait(None)

            task = asyncio.create_task(_worker())
            try:
                while True:
                    item = await queue.get()
                    if item is None:
                        break
                    yield item
            finally:
                await task
                self._running = False
