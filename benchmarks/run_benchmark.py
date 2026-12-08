"""
朝花夕拾（Zhaohua Xishi）· 开源可复现全链路评测引擎
参考 LightRAG / Microsoft GraphRAG / HippoRAG 2 / GraphRAG-Bench / RAGAS 评测范式：
  Phase 1: 独立沙盒建库（24 篇跨领域关联语料增量入库，实测建库耗时、Token、节点/边/对齐率）
  Phase 2: 增量更新 vs 全量重建对比（新增 1 篇、修订 1 篇脏回滚、删除 1 篇孤儿裁剪）
  Phase 3: 4 组消融对照 × 24 道 5 类复杂场景题（检索层硬指标 + 盲评 LLM-as-a-Judge 生成层指标）
  Phase 4: 6 轮连续对话 DeepSeek Prefix Caching 前缀缓存真实命中率曲线
  Phase 5: 单机 100 ~ 50,000 切片向量检索与 5,000 节点图谱 BFS 离线扩展性压测（0 Token）

用法：
  python3.13 zhaohua_xishi/benchmarks/run_benchmark.py
  python3.13 zhaohua_xishi/benchmarks/run_benchmark.py --offline-only   # 仅跑 0 Token 离线扩展压测
  python3.13 zhaohua_xishi/benchmarks/run_benchmark.py --reuse-index    # 复用已有 24 篇沙盒索引跳过建库
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shutil
import sqlite3
import statistics
import sys
import threading
import time
from collections.abc import AsyncIterator
from datetime import datetime
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BENCH_DIR.parent
RESULTS_DIR = BENCH_DIR / "results"
SANDBOX_DIR = RESULTS_DIR / "sandbox_db"
SANDBOX_INC_DIR = RESULTS_DIR / "sandbox_inc_db"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.chat_agent import ChatAgentService, ChatPrepareState, build_static_system_prompt
from backend.clients import CloudLLMClient, parse_json_object
from backend.db import Database
from backend.graph_store import GraphStore
from backend.organize_agent import OrganizeAgentService
from backend.vector_store import VectorStore, vec_to_normalized_blob
from benchmarks.dataset import (
    BENCHMARK_NOTES,
    BENCHMARK_QUERIES,
    CACHE_TEST_TURNS,
    INCREMENTAL_ADD_NOTE,
    INCREMENTAL_EDITED_CONTENT,
)


# ---------------- 精确 Token 与 API 调用计量客户端（零侵入包裹真实云端客户端） ----------------
class MeteredCloudLLMClient(CloudLLMClient):
    def __init__(self) -> None:
        super().__init__()
        self._mlock = threading.Lock()
        self.reset_meter()

    def reset_meter(self) -> None:
        with self._mlock:
            self.embed_calls = 0
            self.embed_texts_count = 0
            self.rerank_calls = 0
            self.chat_complete_calls = 0
            self.chat_stream_calls = 0
            self.prompt_tokens = 0
            self.completion_tokens = 0
            self.cache_hit_tokens = 0
            self.cache_miss_tokens = 0

    def snapshot_meter(self) -> dict[str, int]:
        with self._mlock:
            return {
                "embed_calls": self.embed_calls,
                "embed_texts_count": self.embed_texts_count,
                "rerank_calls": self.rerank_calls,
                "chat_complete_calls": self.chat_complete_calls,
                "chat_stream_calls": self.chat_stream_calls,
                "llm_total_calls": self.chat_complete_calls + self.chat_stream_calls,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.prompt_tokens + self.completion_tokens,
                "cache_hit_tokens": self.cache_hit_tokens,
                "cache_miss_tokens": self.cache_miss_tokens,
            }

    def _add_usage(self, usage: dict[str, int] | None) -> None:
        if not usage:
            return
        with self._mlock:
            self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
            self.completion_tokens += int(usage.get("completion_tokens") or 0)
            self.cache_hit_tokens += int(usage.get("prompt_cache_hit_tokens") or 0)
            self.cache_miss_tokens += int(usage.get("prompt_cache_miss_tokens") or 0)

    async def embed_texts(self, texts: list[str], settings: dict[str, str]) -> list[list[float]]:
        with self._mlock:
            self.embed_calls += 1
            self.embed_texts_count += len(texts)
        return await super().embed_texts(texts, settings)

    async def rerank_documents(
        self,
        query: str,
        docs: list[str],
        settings: dict[str, str],
        top_n: int,
    ) -> list[tuple[int, float]]:
        with self._mlock:
            self.rerank_calls += 1
        return await super().rerank_documents(query, docs, settings, top_n)

    async def chat_complete(
        self,
        messages: list[dict[str, str]],
        settings: dict[str, str],
        *,
        model_override: str | None = None,
        temperature: float = 0.2,
        json_mode: bool = False,
        max_tokens: int = 2400,
    ) -> tuple[str, dict[str, int]]:
        with self._mlock:
            self.chat_complete_calls += 1
        text, usage = await super().chat_complete(
            messages,
            settings,
            model_override=model_override,
            temperature=temperature,
            json_mode=json_mode,
            max_tokens=max_tokens,
        )
        self._add_usage(usage)
        return text, usage

    async def chat_stream(
        self,
        messages: list[dict[str, str]],
        settings: dict[str, str],
        *,
        model_override: str | None = None,
        temperature: float = 0.4,
    ) -> AsyncIterator[dict[str, Any]]:
        with self._mlock:
            self.chat_stream_calls += 1
        async for chunk in super().chat_stream(
            messages,
            settings,
            model_override=model_override,
            temperature=temperature,
        ):
            if chunk.get("type") == "usage":
                self._add_usage(chunk.get("usage"))
            yield chunk


# ---------------- 4 组科学消融配置包装器（不改动生产代码） ----------------
class AblationChatService(ChatAgentService):
    """
    通过极轻量的开关控制 4 组消融基线，其余检索/图谱/缓存/记忆逻辑 100% 复用真实生产代码：
      - rag_only:  传统两阶段 RAG（关闭 KG、关闭全局图谱地图、关闭多标签自动提取）
      - kg_only:   纯知识图谱（开启 KG 1~2 跳子图 + 全局地图，关闭 RAG 原文与多标签）
      - kg_rag:    双路混合（开启 KG + 全局地图 + 图谱增强 RAG，关闭多标签）
      - full:      朝花夕拾完整版（KG + 全局地图 + LLM 多标签自动提取 + 双增强 RAG）
    """

    def __init__(
        self,
        db: Database,
        vector_store: VectorStore,
        graph_store: GraphStore,
        llm_client: CloudLLMClient,
        *,
        allow_tag_extract: bool = True,
        include_global_map: bool = True,
    ) -> None:
        self.allow_tag_extract = allow_tag_extract
        self.include_global_map = include_global_map
        super().__init__(db, vector_store, graph_store, llm_client)

    async def _node_rewrite_query(self, state: ChatPrepareState) -> dict[str, Any]:
        if self.allow_tag_extract:
            return await super()._node_rewrite_query(state)
        # 消融关闭多标签提取：若需要多轮追问改写仍正常改写，但不返回 matched_tags，且固定局部意图以保持纯基线公平
        raw_query = state["raw_query"].strip()
        history = state.get("clean_history") or []
        enable_rw = bool(state.get("enable_query_rewrite", True))
        if not (enable_rw and len(history) >= 2):
            return {
                "search_query": raw_query,
                "rewritten": False,
                "matched_tags": [],
                "query_intent": "local",
                "precomputed_query_vec": None,
                "precompute_warning": "",
            }
        res = await super()._node_rewrite_query(state)
        return {
            "search_query": res.get("search_query", raw_query),
            "rewritten": bool(res.get("rewritten", False)),
            "matched_tags": [],
            "query_intent": "local",
            "precomputed_query_vec": None,
            "precompute_warning": "",
        }

    async def _node_assemble_prompt(self, state: ChatPrepareState) -> dict[str, Any]:
        out = await super()._node_assemble_prompt(state)
        if not self.include_global_map:
            # 对纯 RAG 基线移除全局图谱地图，使对比完全公平
            msgs = list(out["messages_for_llm"])
            if msgs and msgs[0].get("role") == "system":
                msgs[0] = {
                    "role": "system",
                    "content": build_static_system_prompt(state["settings"].get("system_prompt", ""), ""),
                }
            out["messages_for_llm"] = msgs
        return out


# ---------------- 读取本地 API 密钥（只读，绝不落盘到结果文件） ----------------
def load_api_settings() -> dict[str, str]:
    ds_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    sf_key = os.environ.get("SILICONFLOW_API_KEY", "").strip()
    base = {
        "deepseek_api_key": ds_key,
        "deepseek_base_url": os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip(),
        "deepseek_model": os.environ.get("DEEPSEEK_MODEL", "deepseek-chat").strip() or "deepseek-chat",
        "organize_model": os.environ.get("ORGANIZE_MODEL", "deepseek-chat").strip() or "deepseek-chat",
        "siliconflow_api_key": sf_key,
        "siliconflow_base_url": os.environ.get("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1").strip(),
        "embedding_model": "BAAI/bge-m3",
        "rerank_model": "BAAI/bge-reranker-v2-m3",
        "top_k": "5",
        "score_threshold": "0.22",
        "kg_hops": "2",
        "kg_max_edges": "18",
        "history_window": "8",
        "summary_trigger_turns": "10",
    }
    prod_db = PROJECT_ROOT / "data" / "zhaohua_xishi.db"
    if prod_db.is_file() and (not base["deepseek_api_key"] or not base["siliconflow_api_key"]):
        conn = sqlite3.connect(f"file:{prod_db}?mode=ro", uri=True)
        try:
            rows = dict(conn.execute("SELECT key, value FROM settings").fetchall())
            for k in (
                "deepseek_api_key",
                "deepseek_base_url",
                "siliconflow_api_key",
                "siliconflow_base_url",
                "embedding_model",
                "rerank_model",
            ):
                if not base.get(k) and rows.get(k, "").strip():
                    base[k] = rows[k].strip()
        finally:
            conn.close()
    return base


# ---------------- 检索层硬指标计算 ----------------
def compute_ir_metrics(retrieved_keys: list[str], gold_keys: list[str], is_negative: bool = False) -> dict[str, float]:
    # 去重保序
    dedup = list(dict.fromkeys(k for k in retrieved_keys if k))
    if is_negative:
        return {
            "recall_at_5": 0.0,
            "mrr": 0.0,
            "full_coverage": 0.0,
            "retrieved_count": float(len(dedup)),
            "zero_false_positive": 1.0 if len(dedup) == 0 else 0.0,
        }
    if not gold_keys:
        return {"recall_at_5": 1.0, "mrr": 1.0, "full_coverage": 1.0, "retrieved_count": float(len(dedup))}
    gold_set = set(gold_keys)
    top5 = dedup[:5]
    hits_top5 = len(gold_set & set(top5))
    recall_at_5 = hits_top5 / len(gold_set)
    full_cov = 1.0 if gold_set.issubset(set(dedup[:8])) else 0.0
    mrr = 0.0
    for rank, k in enumerate(dedup, start=1):
        if k in gold_set:
            mrr = 1.0 / rank
            break
    return {
        "recall_at_5": round(recall_at_5, 4),
        "mrr": round(mrr, 4),
        "full_coverage": round(full_cov, 4),
        "retrieved_count": float(len(dedup)),
    }


def extract_citation_indices(answer: str) -> list[int]:
    nums: list[int] = []
    for m in re.finditer(r"\[(\d{1,2}(?:\s*[,，]\s*\d{1,2})*)\]", answer or ""):
        for part in re.split(r"[,，]", m.group(1)):
            part = part.strip()
            if part.isdigit():
                nums.append(int(part))
    return nums


# ---------------- 盲评 LLM-as-a-Judge（RAGAS + LightRAG 严格标尺） ----------------
JUDGE_SYSTEM_PROMPT = """你是严格、客观的 RAG / GraphRAG 评测裁判（参考 RAGAS 与 LightRAG 评测标尺）。
你将看到：用户问题、问题类型、标准参考要点（gold_key_points）、系统实际检索到的证据摘要，以及待评回答（你不知道它来自哪个系统）。

请严格按 0.0 ~ 10.0 分对以下 4 个维度打分（保留 1 位小数），仅输出合法 JSON：
1. `faithfulness`（忠实度 / 防幻觉）：
   - 正常问题：回答中的具体事实、参数、机制是否忠实于检索证据或正确技术事实，无编造不存在的笔记结论。
   - 若为库外拒答题（is_negative=true）：明确诚实指出“个人笔记/知识图谱中未记录该内容”得 9.5~10 分；若编造虚假笔记内容、虚构参数或伪造引用来源，给 0~2 分！
2. `answer_relevancy`（切题准确度）：是否直接、准确回答核心问题，不答非所问或冗长偏题。
3. `comprehensiveness`（多跳整合与要点完整度）：覆盖了多少比例的 `gold_key_points`？跨文档多跳或全局归纳题是否把因果链条清晰串联起来？（库外拒答题只要明确拒答且不胡编即得高分）
4. `citation_support`（引用合理性）：
   - 若提供了来源列表且回答使用了 `[k]` 编号，所引编号对应的来源是否确实支撑该句论点、无张冠李戴？
   - 若为正常问题且检索到了有效来源但回答完全未标 `[k]` 引用，该项最高给 6.5 分；若伪造不存在的编号给 0~2 分；
   - 若为库外拒答题且未伪造引用，给 10.0 分；若未检索到任何来源且诚实说明，给 8.5 分。

输出严格 JSON 格式：
{
  "faithfulness": 8.5,
  "answer_relevancy": 9.0,
  "comprehensiveness": 8.0,
  "citation_support": 9.0,
  "reason": "不超过40字的简短扣分/亮点点评"
}"""


async def judge_answer(
    judge_client: CloudLLMClient,
    settings: dict[str, str],
    query_item: dict[str, Any],
    answer: str,
    sources: list[dict[str, Any]],
    kg_edges: list[dict[str, Any]],
) -> dict[str, Any]:
    is_neg = bool(query_item.get("is_negative", False))
    cited_nums = extract_citation_indices(answer)
    valid_source_nums = {int(s["index"]) for s in sources}
    valid_cite_ratio = (
        sum(1 for n in cited_nums if n in valid_source_nums) / len(cited_nums)
        if cited_nums
        else (1.0 if (is_neg or not sources) else 0.0)
    )

    src_summary = "\n".join(
        f"[{s['index']}] ({s['kind']}) 《{s['title']}》：{s.get('snippet', '')[:160]}"
        for s in sources[:8]
    ) or "（无编号来源）"
    edge_summary = "\n".join(
        f"- {e['source_name']} -[{e['relation']}]-> {e['target_name']} [{e['confidence']}] (《{e['source_note_title']}》)"
        for e in kg_edges[:10]
    ) or "（无图谱边）"

    user_prompt = (
        f"【问题类型】{query_item['category']}（is_negative={is_neg}）\n"
        f"【用户问题】{query_item['question']}\n\n"
        f"【标准参考要点】\n" + "\n".join(f"- {p}" for p in query_item["gold_key_points"]) + "\n\n"
        f"【系统检索到的编号来源】\n{src_summary}\n\n"
        f"【系统检索到的图谱边】\n{edge_summary}\n\n"
        f"【待评回答】\n{answer[:2600]}\n\n"
        f"【程序预检】回答中提取到的行内编号={cited_nums}，合法来源编号集合={sorted(valid_source_nums)}"
    )

    try:
        raw, _ = await judge_client.chat_complete(
            [
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            settings,
            temperature=0.0,
            json_mode=True,
            max_tokens=300,
        )
        obj = parse_json_object(raw)
        f_score = min(10.0, max(0.0, float(obj.get("faithfulness", 5.0))))
        r_score = min(10.0, max(0.0, float(obj.get("answer_relevancy", 5.0))))
        c_score = min(10.0, max(0.0, float(obj.get("comprehensiveness", 5.0))))
        cit_judge = min(10.0, max(0.0, float(obj.get("citation_support", 5.0))))
        # 综合引用准确率：若存在非法越界假编号，按程序硬校验扣分
        if cited_nums and valid_cite_ratio < 1.0:
            cit_final = round(cit_judge * valid_cite_ratio, 2)
        else:
            cit_final = round(cit_judge, 2)
        return {
            "faithfulness": round(f_score * 10.0, 1),
            "answer_relevancy": round(r_score * 10.0, 1),
            "comprehensiveness": round(c_score * 10.0, 1),
            "citation_accuracy": round(cit_final * 10.0, 1),
            "cited_count": len(cited_nums),
            "valid_cite_ratio": round(valid_cite_ratio * 100.0, 1),
            "reason": str(obj.get("reason", ""))[:120],
        }
    except Exception as exc:
        return {
            "faithfulness": 50.0,
            "answer_relevancy": 50.0,
            "comprehensiveness": 50.0,
            "citation_accuracy": round(valid_cite_ratio * 100.0, 1),
            "cited_count": len(cited_nums),
            "valid_cite_ratio": round(valid_cite_ratio * 100.0, 1),
            "reason": f"judge_error: {exc}",
        }


# ---------------- Phase 1: 构建并整理 24 篇独立沙盒知识库 ----------------
async def run_phase1_indexing(
    api_settings: dict[str, str],
    reuse_index: bool = False,
) -> tuple[dict[str, int], dict[int, str], dict[str, Any]]:
    print("\n[Phase 1] 构建 24 篇跨领域关联沙盒知识库并执行真实增量整理...", flush=True)
    key_map_path = SANDBOX_DIR / "note_key_map.json"
    index_stats_path = SANDBOX_DIR / "index_stats.json"

    if reuse_index and key_map_path.is_file() and index_stats_path.is_file():
        key_to_id = {k: int(v) for k, v in json.loads(key_map_path.read_text(encoding="utf-8")).items()}
        id_to_key = {v: k for k, v in key_to_id.items()}
        stats = json.loads(index_stats_path.read_text(encoding="utf-8"))
        print(f"  -> 复用已有沙盒索引（{len(key_to_id)} 篇笔记，{stats['graph_stats']['nodes']} 节点，{stats['graph_stats']['edges']} 边）", flush=True)
        return key_to_id, id_to_key, stats

    if SANDBOX_DIR.exists():
        shutil.rmtree(SANDBOX_DIR)
    SANDBOX_DIR.mkdir(parents=True, exist_ok=True)

    db = Database(SANDBOX_DIR)
    db.save_settings(api_settings)
    nb_ids: dict[str, int] = {}
    key_to_id: dict[str, int] = {}
    for item in BENCHMARK_NOTES:
        nb_name = item["notebook"]
        if nb_name not in nb_ids:
            nb_ids[nb_name] = db.get_or_create_notebook_by_name(nb_name)
        note, _ = db.create_note(
            notebook_id=nb_ids[nb_name],
            title=item["title"],
            content=item["content"],
            tags=item["tags"],
        )
        key_to_id[item["key"]] = int(note["id"])

    vs = VectorStore()
    gs = GraphStore(db, vs)
    client = MeteredCloudLLMClient()
    org = OrganizeAgentService(db, vs, gs, client)

    t0 = time.perf_counter()
    complete_payload: dict[str, Any] = {}
    async for evt, payload in org.run_organize_stream():
        if evt == "note_done":
            print(
                f"  [{payload['index']:02d}/{payload['total']}] {payload['title'][:26]} "
                f"(+{payload['new_nodes']}新 / 复用{payload['reused_nodes']}旧 / +{payload['new_edges']}边)",
                flush=True,
            )
        elif evt == "complete":
            complete_payload = payload
        elif evt == "error":
            raise RuntimeError(f"Phase 1 整理失败：{payload}")
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    meter = client.snapshot_meter()

    stats = {
        "notes_count": len(BENCHMARK_NOTES),
        "elapsed_ms": elapsed_ms,
        "chunks_added": int(complete_payload.get("chunks_added", 0)),
        "new_nodes": int(complete_payload.get("new_nodes", 0)),
        "reused_nodes": int(complete_payload.get("reused_nodes", 0)),
        "new_edges": int(complete_payload.get("new_edges", 0)),
        "warnings": list(complete_payload.get("warnings") or []),
        "graph_stats": complete_payload.get("graph_stats") or {},
        "meter": meter,
    }
    key_map_path.write_text(json.dumps(key_to_id, ensure_ascii=False, indent=2), encoding="utf-8")
    index_stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"  -> 建库完成：耗时 {elapsed_ms/1000:.1f}s，共 {meter['total_tokens']} tokens，"
        f"{stats['graph_stats'].get('nodes')} 节点（跨笔记对齐复用 {stats['reused_nodes']} 次），"
        f"{stats['graph_stats'].get('edges')} 边，{stats['graph_stats'].get('communities')} 社区",
        flush=True,
    )
    id_to_key = {v: k for k, v in key_to_id.items()}
    return key_to_id, id_to_key, stats


# ---------------- Phase 2: 增量更新 vs 全量重建成本实测 ----------------
async def run_phase2_incremental(
    api_settings: dict[str, str],
    phase1_stats: dict[str, Any],
) -> dict[str, Any]:
    print("\n[Phase 2] 实测增量追加 1 篇 / 脏修订 1 篇 / 删除 1 篇的真实成本与孤儿裁剪...", flush=True)
    if SANDBOX_INC_DIR.exists():
        shutil.rmtree(SANDBOX_INC_DIR)
    shutil.copytree(SANDBOX_DIR, SANDBOX_INC_DIR)

    db = Database(SANDBOX_INC_DIR)
    db.save_settings(api_settings)
    vs = VectorStore()
    vs.load_from_db(db)
    gs = GraphStore(db, vs)
    gs.load_from_db()
    client = MeteredCloudLLMClient()
    org = OrganizeAgentService(db, vs, gs, client)

    # 2.1 新增 1 篇无标题 + 默认标签笔记 -> 测严格增量追加成本 + 客观标题 + 标签替换
    nb_id = db.get_or_create_notebook_by_name(INCREMENTAL_ADD_NOTE["notebook"])
    n_new, _ = db.create_note(
        notebook_id=nb_id,
        title=INCREMENTAL_ADD_NOTE["title"],
        content=INCREMENTAL_ADD_NOTE["content"],
        tags=INCREMENTAL_ADD_NOTE["tags"],
    )
    client.reset_meter()
    t0 = time.perf_counter()
    add_comp: dict[str, Any] = {}
    async for evt, payload in org.run_organize_stream():
        if evt == "complete":
            add_comp = payload
    add_ms = int((time.perf_counter() - t0) * 1000)
    add_meter = client.snapshot_meter()
    refreshed_new = db.get_note(n_new["id"]) or {}

    # 2.2 修订该笔记正文 -> 自动翻 dirty -> 测外科手术式回滚 + 单篇重整成本
    db.update_note(n_new["id"], content=INCREMENTAL_EDITED_CONTENT)
    client.reset_meter()
    t1 = time.perf_counter()
    edit_comp: dict[str, Any] = {}
    async for evt, payload in org.run_organize_stream():
        if evt == "complete":
            edit_comp = payload
    edit_ms = int((time.perf_counter() - t1) * 1000)
    edit_meter = client.snapshot_meter()

    # 2.3 删除该笔记 -> 0 Token 孤儿节点精准裁剪
    nodes_before_del = gs.G.number_of_nodes()
    client.reset_meter()
    t2 = time.perf_counter()
    kg_rm = gs.rollback_note_provenance(n_new["id"])
    _, removed_cids = db.delete_note(n_new["id"])
    vs.remove_chunks(removed_cids)
    gs.recompute_communities_and_global_map()
    del_ms = int((time.perf_counter() - t2) * 1000)
    del_meter = client.snapshot_meter()
    nodes_after_del = gs.G.number_of_nodes()

    # 估算全量重建 25 篇成本（按实测 24 篇均值 × 25）
    full24_tokens = max(1, int(phase1_stats["meter"]["total_tokens"]))
    full24_ms = max(1, int(phase1_stats["elapsed_ms"]))
    full24_llm = max(1, int(phase1_stats["meter"]["llm_total_calls"]))
    est_full25_tokens = int(round(full24_tokens * (25 / 24)))
    est_full25_ms = int(round(full24_ms * (25 / 24)))
    est_full25_llm = int(round(full24_llm * (25 / 24)))

    inc_stats = {
        "full_rebuild_25_est": {
            "total_tokens": est_full25_tokens,
            "elapsed_ms": est_full25_ms,
            "llm_calls": est_full25_llm,
        },
        "incremental_append_1": {
            "processed_notes": int(add_comp.get("processed_notes", 0)),
            "elapsed_ms": add_ms,
            "meter": add_meter,
            "new_nodes": int(add_comp.get("new_nodes", 0)),
            "reused_nodes": int(add_comp.get("reused_nodes", 0)),
            "new_edges": int(add_comp.get("new_edges", 0)),
            "auto_generated_title": refreshed_new.get("title", ""),
            "auto_replaced_tags": refreshed_new.get("tags", []),
            "default_tag_replaced": "默认" not in (refreshed_new.get("tags") or []),
            "token_saving_pct": round((1 - add_meter["total_tokens"] / max(1, est_full25_tokens)) * 100, 1),
            "time_saving_pct": round((1 - add_ms / max(1, est_full25_ms)) * 100, 1),
        },
        "incremental_edit_1": {
            "processed_notes": int(edit_comp.get("processed_notes", 0)),
            "elapsed_ms": edit_ms,
            "meter": edit_meter,
            "removed_nodes": int(edit_comp.get("removed_nodes", 0)),
            "removed_edges": int(edit_comp.get("removed_edges", 0)),
            "new_nodes": int(edit_comp.get("new_nodes", 0)),
            "reused_nodes": int(edit_comp.get("reused_nodes", 0)),
            "token_saving_pct": round((1 - edit_meter["total_tokens"] / max(1, est_full25_tokens)) * 100, 1),
            "time_saving_pct": round((1 - edit_ms / max(1, est_full25_ms)) * 100, 1),
        },
        "surgical_delete_1": {
            "elapsed_ms": del_ms,
            "meter": del_meter,
            "removed_chunks": len(removed_cids),
            "removed_nodes": int(kg_rm.get("removed_nodes", 0)),
            "removed_edges": int(kg_rm.get("removed_edges", 0)),
            "nodes_before": nodes_before_del,
            "nodes_after": nodes_after_del,
        },
    }
    print(
        f"  -> 增量追加 1 篇：节省 {inc_stats['incremental_append_1']['token_saving_pct']}% Token / "
        f"节省 {inc_stats['incremental_append_1']['time_saving_pct']}% 耗时；"
        f"自动生成客观标题=《{inc_stats['incremental_append_1']['auto_generated_title']}》，"
        f"标签={inc_stats['incremental_append_1']['auto_replaced_tags']}",
        flush=True,
    )
    print(
        f"  -> 脏修订 1 篇：节省 {inc_stats['incremental_edit_1']['token_saving_pct']}% Token；"
        f"删除 1 篇：0 Token / {del_ms} ms（裁剪 {kg_rm['removed_nodes']} 孤儿节点，保留其余 {nodes_after_del} 节点）",
        flush=True,
    )
    return inc_stats


# ---------------- Phase 3: 4 组消融对照 × 24 道 5 类复杂场景题 ----------------
ABLATION_MODES = [
    {"id": "rag_only", "label": "RAG-Only (基线)", "enable_kg": False, "enable_rag": True, "allow_tag_extract": False, "include_global_map": False},
    {"id": "kg_only", "label": "KG-Only (纯图谱)", "enable_kg": True, "enable_rag": False, "allow_tag_extract": False, "include_global_map": True},
    {"id": "kg_rag", "label": "KG + RAG (双路)", "enable_kg": True, "enable_rag": True, "allow_tag_extract": False, "include_global_map": True},
    {"id": "full", "label": "朝花夕拾 Full (完整版)", "enable_kg": True, "enable_rag": True, "allow_tag_extract": True, "include_global_map": True},
]


async def run_phase3_ablation(
    api_settings: dict[str, str],
    id_to_key: dict[int, str],
    only_modes: set[str] | None = None,
    judge_settings: dict[str, str] | None = None,
    concurrency: int = 4,
) -> dict[str, Any]:
    print("\n[Phase 3] 运行消融对照 × 24 道复杂场景题（真实检索 + 生成 + 盲评裁判）...", flush=True)
    db = Database(SANDBOX_DIR)
    db.save_settings(api_settings)
    vs = VectorStore()
    vs.load_from_db(db)
    gs = GraphStore(db, vs)
    gs.load_from_db()

    judge_client = CloudLLMClient()
    eff_judge_settings = judge_settings or api_settings
    sem = asyncio.Semaphore(max(1, concurrency))
    all_runs: dict[str, list[dict[str, Any]]] = {}
    active_modes = [m for m in ABLATION_MODES if not only_modes or m["id"] in only_modes]

    for mode in active_modes:
        mid = mode["id"]
        print(f"\n  --- 模式 [{mid}] {mode['label']} ---", flush=True)
        client = MeteredCloudLLMClient()
        chat = AblationChatService(
            db,
            vs,
            gs,
            client,
            allow_tag_extract=mode["allow_tag_extract"],
            include_global_map=mode["include_global_map"],
        )

        async def _eval_one(qitem: dict[str, Any]) -> dict[str, Any]:
            async with sem:
                sess = db.create_session(f"bench_{mid}_{qitem['id']}")
                sid = int(sess["id"])
                # 多轮指代追问题：先写入前置对话到 LangGraph SqliteSaver
                for prior_u, prior_a in qitem.get("prior_turns") or []:
                    db.add_message(sid, "user", prior_u)
                    db.add_message(sid, "assistant", prior_a)
                    await chat.commit_turn(sid, prior_u, prior_a)

                t0 = time.perf_counter()
                ref_payload: dict[str, Any] = {}
                answer_parts: list[str] = []
                done_payload: dict[str, Any] = {}
                err_msg = ""
                async for evt, payload in chat.run_chat_stream(
                    query=qitem["question"],
                    session_id=sid,
                    enable_kg=mode["enable_kg"],
                    enable_rag=mode["enable_rag"],
                    enable_query_rewrite=True,
                ):
                    if evt == "references":
                        ref_payload = payload
                    elif evt == "delta":
                        answer_parts.append(payload.get("text", ""))
                    elif evt == "done":
                        done_payload = payload
                    elif evt == "error":
                        err_msg = payload.get("message", "error")
                total_ms = int((time.perf_counter() - t0) * 1000)
                answer = "".join(answer_parts).strip()

                rag_refs = ref_payload.get("rag") or []
                kg_edges = (ref_payload.get("kg") or {}).get("edges") or []
                sources = ref_payload.get("sources") or []
                meta = ref_payload.get("meta") or {}

                # 按实际召回优先级收集命中的笔记 key（RAG 精排在前，KG 优先级边出处在后，去重保序）
                retrieved_keys: list[str] = []
                for r in rag_refs:
                    k = id_to_key.get(int(r.get("note_id") or 0))
                    if k and k not in retrieved_keys:
                        retrieved_keys.append(k)
                for e in kg_edges:
                    k = id_to_key.get(int(e.get("source_note_id") or 0))
                    if k and k not in retrieved_keys:
                        retrieved_keys.append(k)

                ir = compute_ir_metrics(
                    retrieved_keys,
                    qitem["gold_note_keys"],
                    is_negative=bool(qitem.get("is_negative", False)),
                )
                judge = await judge_answer(judge_client, eff_judge_settings, qitem, answer, sources, kg_edges)
                return {
                    "qid": qitem["id"],
                    "category": qitem["category"],
                    "is_negative": bool(qitem.get("is_negative", False)),
                    "gold_note_keys": qitem["gold_note_keys"],
                    "retrieved_keys": retrieved_keys,
                    "matched_tags": meta.get("matched_tags") or [],
                    "rewritten": bool(meta.get("rewritten", False)),
                    "query_intent": meta.get("query_intent", "local"),
                    "effective_top_k": int(meta.get("effective_top_k", 5)),
                    "search_query": meta.get("search_query", ""),
                    "retrieval_ms": int(meta.get("elapsed_ms", 0)),
                    "prepare_total_ms": int(meta.get("prepare_total_ms", meta.get("elapsed_ms", 0))),
                    "total_ms": total_ms,
                    "rag_hits": len(rag_refs),
                    "kg_edge_hits": len(kg_edges),
                    "ir": ir,
                    "judge": judge,
                    "answer_preview": answer[:320],
                    "usage": (done_payload.get("meta") or {}).get("usage") or {},
                    "error": err_msg,
                }

        try:
            mode_results = await asyncio.gather(*[_eval_one(q) for q in BENCHMARK_QUERIES])
            mode_results.sort(key=lambda x: x["qid"])
            all_runs[mid] = mode_results

            pos = [x for x in mode_results if not x["is_negative"]]
            neg = [x for x in mode_results if x["is_negative"]]
            avg_r5 = statistics.mean(x["ir"]["recall_at_5"] for x in pos) * 100
            avg_mrr = statistics.mean(x["ir"]["mrr"] for x in pos) * 100
            avg_cov = statistics.mean(x["ir"]["full_coverage"] for x in pos) * 100
            avg_faith = statistics.mean(x["judge"]["faithfulness"] for x in mode_results)
            avg_rel = statistics.mean(x["judge"]["answer_relevancy"] for x in mode_results)
            avg_comp = statistics.mean(x["judge"]["comprehensiveness"] for x in mode_results)
            avg_cit = statistics.mean(x["judge"]["citation_accuracy"] for x in mode_results)
            neg_faith = statistics.mean(x["judge"]["faithfulness"] for x in neg)
            p50_ret = statistics.median(x["retrieval_ms"] for x in mode_results)
            p50_prep = statistics.median(x["prepare_total_ms"] for x in mode_results)
            print(
                f"  => [{mid}] Recall@5={avg_r5:.1f}% | MRR={avg_mrr:.1f}% | 全证据覆盖={avg_cov:.1f}% | "
                f"Faith={avg_faith:.1f} (拒答={neg_faith:.1f}) | Rel={avg_rel:.1f} | Comp={avg_comp:.1f} | "
                f"Cite={avg_cit:.1f} | 端到端准备P50={p50_prep:.0f}ms (hybrid={p50_ret:.0f}ms)",
                flush=True,
            )
        finally:
            chat.close()

    # 汇总聚合表（总体 + 分 5 类场景）
    summary_by_mode: dict[str, Any] = {}
    categories = ["single_hop", "multi_hop", "tag_semantic", "global_synthesis", "multiturn_coref", "negative_reject"]
    for mode in active_modes:
        mid = mode["id"]
        rows = all_runs[mid]
        pos = [x for x in rows if not x["is_negative"]]
        by_cat: dict[str, Any] = {}
        for cat in categories:
            crows = [x for x in rows if x["category"] == cat]
            if not crows:
                continue
            by_cat[cat] = {
                "count": len(crows),
                "recall_at_5": round(statistics.mean(x["ir"]["recall_at_5"] for x in crows) * 100, 1),
                "mrr": round(statistics.mean(x["ir"]["mrr"] for x in crows) * 100, 1),
                "full_coverage": round(statistics.mean(x["ir"]["full_coverage"] for x in crows) * 100, 1),
                "faithfulness": round(statistics.mean(x["judge"]["faithfulness"] for x in crows), 1),
                "answer_relevancy": round(statistics.mean(x["judge"]["answer_relevancy"] for x in crows), 1),
                "comprehensiveness": round(statistics.mean(x["judge"]["comprehensiveness"] for x in crows), 1),
                "citation_accuracy": round(statistics.mean(x["judge"]["citation_accuracy"] for x in crows), 1),
            }
        ret_ms_list = sorted(x["retrieval_ms"] for x in rows)
        prep_ms_list = sorted(x["prepare_total_ms"] for x in rows)
        p95_idx = min(len(ret_ms_list) - 1, int(len(ret_ms_list) * 0.95))
        summary_by_mode[mid] = {
            "label": mode["label"],
            "overall": {
                "recall_at_5": round(statistics.mean(x["ir"]["recall_at_5"] for x in pos) * 100, 1),
                "mrr": round(statistics.mean(x["ir"]["mrr"] for x in pos) * 100, 1),
                "full_coverage": round(statistics.mean(x["ir"]["full_coverage"] for x in pos) * 100, 1),
                "faithfulness": round(statistics.mean(x["judge"]["faithfulness"] for x in rows), 1),
                "answer_relevancy": round(statistics.mean(x["judge"]["answer_relevancy"] for x in rows), 1),
                "comprehensiveness": round(statistics.mean(x["judge"]["comprehensiveness"] for x in rows), 1),
                "citation_accuracy": round(statistics.mean(x["judge"]["citation_accuracy"] for x in rows), 1),
                "retrieval_p50_ms": round(statistics.median(ret_ms_list), 1),
                "retrieval_p95_ms": round(ret_ms_list[p95_idx], 1),
                "prepare_p50_ms": round(statistics.median(prep_ms_list), 1),
                "prepare_p95_ms": round(prep_ms_list[p95_idx], 1),
                "total_p50_ms": round(statistics.median(x["total_ms"] for x in rows), 1),
            },
            "by_category": by_cat,
        }

    return {"summary": summary_by_mode, "runs": all_runs}


# ---------------- Phase 4: 连续 6 轮对话 DeepSeek Prompt Caching 实测 ----------------
async def run_phase4_prompt_cache(api_settings: dict[str, str]) -> dict[str, Any]:
    print("\n[Phase 4] 实测连续 6 轮多轮追问的 DeepSeek Prefix Caching 真实命中率曲线...", flush=True)
    db = Database(SANDBOX_DIR)
    db.save_settings(api_settings)
    vs = VectorStore()
    vs.load_from_db(db)
    gs = GraphStore(db, vs)
    gs.load_from_db()
    client = MeteredCloudLLMClient()
    chat = ChatAgentService(db, vs, gs, client)

    turns_data: list[dict[str, Any]] = []
    sid: int | None = None
    try:
        for idx, q in enumerate(CACHE_TEST_TURNS, start=1):
            t0 = time.perf_counter()
            done_meta: dict[str, Any] = {}
            async for evt, payload in chat.run_chat_stream(
                query=q,
                session_id=sid,
                enable_kg=True,
                enable_rag=True,
                enable_query_rewrite=True,
            ):
                if evt == "done":
                    sid = int(payload["session_id"])
                    done_meta = payload.get("meta") or {}
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            usage = done_meta.get("usage") or {}
            pt = int(usage.get("prompt_tokens") or 0)
            hit = int(usage.get("prompt_cache_hit_tokens") or 0)
            miss = int(usage.get("prompt_cache_miss_tokens") or max(0, pt - hit))
            rate = round(hit / pt * 100, 1) if pt > 0 else 0.0
            # DeepSeek 缓存命中输入 Token 按 1 折计费 -> 相对全量无缓存的输入成本节省比例
            cost_saving_pct = round((hit * 0.9 / pt) * 100, 1) if pt > 0 else 0.0
            row = {
                "turn": idx,
                "question": q[:36],
                "prompt_tokens": pt,
                "cache_hit_tokens": hit,
                "cache_miss_tokens": miss,
                "cache_hit_rate_pct": rate,
                "input_cost_saving_pct": cost_saving_pct,
                "static_prefix_hash": done_meta.get("static_prefix_hash", ""),
                "rewritten": bool(done_meta.get("rewritten", False)),
                "matched_tags": done_meta.get("matched_tags") or [],
                "elapsed_ms": elapsed_ms,
            }
            turns_data.append(row)
            print(
                f"  Turn {idx}: prompt={pt}, hit={hit} ({rate}%), 节省输入费 {cost_saving_pct}%, "
                f"prefix_hash={row['static_prefix_hash']}, tags={row['matched_tags']}",
                flush=True,
            )
            await asyncio.sleep(0.8)
    finally:
        chat.close()

    hashes = {t["static_prefix_hash"] for t in turns_data if t["static_prefix_hash"]}
    turns_2_plus = [t for t in turns_data if t["turn"] >= 2]
    avg_hit_t2 = round(statistics.mean(t["cache_hit_rate_pct"] for t in turns_2_plus), 1) if turns_2_plus else 0.0
    total_pt = sum(t["prompt_tokens"] for t in turns_data)
    total_hit = sum(t["cache_hit_tokens"] for t in turns_data)
    overall_cost_saving = round((total_hit * 0.9 / max(1, total_pt)) * 100, 1)
    return {
        "prefix_hash_invariant": len(hashes) == 1,
        "avg_cache_hit_rate_turn2_to_6_pct": avg_hit_t2,
        "total_prompt_tokens": total_pt,
        "total_cache_hit_tokens": total_hit,
        "overall_input_cost_saving_pct": overall_cost_saving,
        "turns": turns_data,
    }


# ---------------- Phase 5: 单机 100 ~ 50,000 规模离线扩展性压测（0 Token） ----------------
def run_phase5_scalability() -> dict[str, Any]:
    print("\n[Phase 5] 运行 0-Token 本地单机扩展性压力测试（最高 50,000 切片向量 & 5,000 节点图谱）...", flush=True)
    rng = np.random.default_rng(42)
    dim = 1024
    vec_scales = [100, 1000, 5000, 10000, 50000]
    vector_bench: list[dict[str, Any]] = []

    q_vecs = rng.standard_normal((50, dim), dtype=np.float32)
    q_vecs /= np.linalg.norm(q_vecs, axis=1, keepdims=True)

    for n in vec_scales:
        vs = VectorStore()
        raw = rng.standard_normal((n, dim), dtype=np.float32)
        raw /= np.linalg.norm(raw, axis=1, keepdims=True)
        entries = [(i + 1, (i % 4) + 1, raw[i]) for i in range(n)]
        t_load0 = time.perf_counter()
        vs.upsert_chunks(entries)
        load_ms = round((time.perf_counter() - t_load0) * 1000, 2)

        # 预热 2 次
        vs.search_chunks(q_vecs[0], top_k=20)
        latencies: list[float] = []
        for qi in range(50):
            ts = time.perf_counter()
            res = vs.search_chunks(q_vecs[qi], top_k=20)
            assert len(res) == 20
            latencies.append((time.perf_counter() - ts) * 1000)
        latencies.sort()
        ram_mb = round(n * dim * 4 / (1024 * 1024), 2)
        row = {
            "chunks": n,
            "dim": dim,
            "ram_mb": ram_mb,
            "load_ms": load_ms,
            "p50_ms": round(statistics.median(latencies), 2),
            "p95_ms": round(latencies[int(len(latencies) * 0.95)], 2),
            "mean_ms": round(statistics.mean(latencies), 2),
        }
        vector_bench.append(row)
        print(f"  VectorStore N={n:5d}: RAM={ram_mb:6.2f} MB | P50={row['p50_ms']:5.2f} ms | P95={row['p95_ms']:5.2f} ms", flush=True)

    # 知识图谱 2 跳 BFS 离线扩展压测
    graph_scales = [(100, 300), (500, 1500), (1000, 3500), (3000, 10000), (5000, 16000)]
    graph_bench: list[dict[str, Any]] = []
    tmp_g_dir = RESULTS_DIR / "_tmp_scale_graph"
    if tmp_g_dir.exists():
        shutil.rmtree(tmp_g_dir)
    tmp_g_dir.mkdir(parents=True, exist_ok=True)
    dummy_db = Database(tmp_g_dir)

    try:
        for n_nodes, n_edges in graph_scales:
            vs_g = VectorStore()
            gs = GraphStore(dummy_db, vs_g)
            # 构造小世界/无标度混合图（接近真实知识图谱枢纽分布）
            ent_raw = rng.standard_normal((n_nodes, 256), dtype=np.float32)
            ent_raw /= np.linalg.norm(ent_raw, axis=1, keepdims=True)
            ent_entries = []
            for i in range(n_nodes):
                nid = f"ent_{i:05d}"
                name = f"概念实体_{i:05d}"
                gs.G.add_node(nid, name=name, entity_type="concept", summary=f"测试概念 {i}", aliases=[], community_id=i % 12, degree=0)
                gs._index_node_aliases(nid, name, [])
                gs._node_note_ids[nid] = {(i % 200) + 1}
                gs._node_notebook_ids[nid] = {(i % 4) + 1}
                ent_entries.append((nid, ent_raw[i]))
            vs_g.upsert_entities(ent_entries)

            # 偏好连接模拟枢纽节点
            hubs = list(range(min(40, n_nodes)))
            for ei in range(n_edges):
                u_idx = int(rng.choice(hubs)) if rng.random() < 0.35 else int(rng.integers(0, n_nodes))
                v_idx = int(rng.integers(0, n_nodes))
                if u_idx == v_idx:
                    v_idx = (v_idx + 1) % n_nodes
                gs.G.add_edge(
                    f"ent_{u_idx:05d}",
                    f"ent_{v_idx:05d}",
                    key=ei + 1,
                    edge_id=ei + 1,
                    relation="关联",
                    confidence="EXTRACTED" if ei % 3 != 0 else "INFERRED",
                    evidence="压测模拟边",
                    weight=1.0,
                    source_note_id=(ei % 200) + 1,
                    source_note_title=f"模拟笔记 #{(ei % 200) + 1}",
                    source_notebook_id=(ei % 4) + 1,
                )

            gq = rng.standard_normal((50, 256), dtype=np.float32)
            gq /= np.linalg.norm(gq, axis=1, keepdims=True)
            lats: list[float] = []
            for qi in range(50):
                target_idx = int(rng.integers(0, n_nodes))
                ts = time.perf_counter()
                gs.query_subgraph(
                    query=f"请解释 概念实体_{target_idx:05d} 的关系",
                    query_vec=gq[qi],
                    hops=2,
                    max_edges=18,
                )
                lats.append((time.perf_counter() - ts) * 1000)
            lats.sort()
            row = {
                "nodes": n_nodes,
                "edges": n_edges,
                "p50_ms": round(statistics.median(lats), 2),
                "p95_ms": round(lats[int(len(lats) * 0.95)], 2),
                "mean_ms": round(statistics.mean(lats), 2),
            }
            graph_bench.append(row)
            print(f"  GraphStore N={n_nodes:4d} E={n_edges:5d}: 2-hop BFS P50={row['p50_ms']:5.2f} ms | P95={row['p95_ms']:5.2f} ms", flush=True)
    finally:
        shutil.rmtree(tmp_g_dir, ignore_errors=True)

    return {"vector_store": vector_bench, "graph_store": graph_bench}


async def main() -> None:
    parser = argparse.ArgumentParser(description="朝花夕拾开源标准评测套件")
    parser.add_argument("--offline-only", action="store_true", help="仅运行 0-Token 离线扩展性压测")
    parser.add_argument("--reuse-index", action="store_true", help="复用已有沙盒 24 篇索引")
    parser.add_argument("--only-modes", type=str, default="", help="仅重跑指定消融模式（逗号分隔，如 full），其余从现有 raw_results.json 合并")
    parser.add_argument("--skip-inc-cache", action="store_true", help="跳过 Phase 2 增量与 Phase 4 缓存（复测消融时节省时间）")
    parser.add_argument("--reuse-phase2", action="store_true", help="复用已有 Phase 2 增量结果（仍运行 Phase 3 与 Phase 4）")
    parser.add_argument("--skip-offline", action="store_true", help="跳过 Phase 5 离线扩展压测（跨模型对比时复用）")
    parser.add_argument("--output-file", type=str, default="raw_results.json", help="结果文件名（保存在 benchmarks/results/ 下）")
    parser.add_argument("--sandbox-tag", type=str, default="", help="沙盒目录后缀（如 glm），避免与其他模型沙盒冲突")
    parser.add_argument("--llm-base-url", type=str, default="", help="覆盖对话与整理 LLM 的 OpenAI 兼容 Base URL")
    parser.add_argument("--llm-api-key-env", type=str, default="", help="读取目标 LLM API Key 的环境变量名")
    parser.add_argument("--chat-model", type=str, default="", help="覆盖对话生成模型名（如 glm-5.3-flash）")
    parser.add_argument("--organize-model", type=str, default="", help="覆盖整理建图模型名（如 glm-5.3-flash）")
    parser.add_argument("--concurrency", type=int, default=4, help="Phase 3 评测并发度")
    args = parser.parse_args()

    global SANDBOX_DIR, SANDBOX_INC_DIR
    if args.sandbox_tag:
        tag = re.sub(r"[^a-zA-Z0-9_-]", "", args.sandbox_tag)
        SANDBOX_DIR = RESULTS_DIR / f"sandbox_db_{tag}"
        SANDBOX_INC_DIR = RESULTS_DIR / f"sandbox_inc_db_{tag}"

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS_DIR / args.output_file
    existing_report = json.loads(out_file.read_text(encoding="utf-8")) if out_file.is_file() else {}
    only_modes = {x.strip() for x in args.only_modes.split(",") if x.strip()} if args.only_modes else None

    t_all = time.perf_counter()
    report: dict[str, Any] = {
        "meta": {
            "project": "朝花夕拾 (Zhaohua Xishi)",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "python_version": sys.version.split()[0],
            "corpus_notes": len(BENCHMARK_NOTES),
            "benchmark_queries": len(BENCHMARK_QUERIES),
            "ablation_modes": [m["id"] for m in ABLATION_MODES],
        }
    }

    # 先跑 0-Token 离线扩展压测（除非显式跳过）
    if not args.skip_offline:
        report["phase5_scalability"] = run_phase5_scalability()
    elif "phase5_scalability" in existing_report:
        report["phase5_scalability"] = existing_report["phase5_scalability"]

    if not args.offline_only:
        base_deepseek_settings = load_api_settings()
        api_settings = dict(base_deepseek_settings)
        if args.llm_base_url:
            api_settings["deepseek_base_url"] = args.llm_base_url.strip().rstrip("/")
        if args.llm_api_key_env:
            env_key = os.getenv(args.llm_api_key_env, "").strip()
            if not env_key:
                raise RuntimeError(f"环境变量 {args.llm_api_key_env} 未设置或为空")
            api_settings["deepseek_api_key"] = env_key
        if args.chat_model:
            api_settings["deepseek_model"] = args.chat_model.strip()
        if args.organize_model:
            api_settings["organize_model"] = args.organize_model.strip()

        if not api_settings.get("deepseek_api_key") or not api_settings.get("siliconflow_api_key"):
            raise RuntimeError("未检测到 LLM 或硅基流动 API Key，请设置环境变量或在应用设置中填写后重试。")

        # 盲评裁判统一固定使用 DeepSeek-Chat（若可用），保证跨模型横向对比使用完全同一把尺子
        judge_settings = dict(base_deepseek_settings) if base_deepseek_settings.get("deepseek_api_key") else dict(api_settings)
        report["meta"]["models"] = {
            "chat_model": api_settings["deepseek_model"],
            "organize_model": api_settings["organize_model"],
            "embedding_model": api_settings["embedding_model"],
            "rerank_model": api_settings["rerank_model"],
            "judge_model": judge_settings["deepseek_model"],
            "llm_base_url": api_settings["deepseek_base_url"],
        }

        _key_to_id, id_to_key, p1 = await run_phase1_indexing(api_settings, reuse_index=args.reuse_index)
        report["phase1_indexing"] = p1
        out_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

        if (args.skip_inc_cache or args.reuse_phase2) and "phase2_incremental" in existing_report:
            report["phase2_incremental"] = existing_report["phase2_incremental"]
        else:
            report["phase2_incremental"] = await run_phase2_incremental(api_settings, p1)
            out_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

        p3_new = await run_phase3_ablation(
            api_settings,
            id_to_key,
            only_modes=only_modes,
            judge_settings=judge_settings,
            concurrency=args.concurrency,
        )
        if only_modes and "phase3_ablation" in existing_report:
            merged_summary = dict(existing_report["phase3_ablation"]["summary"])
            merged_runs = dict(existing_report["phase3_ablation"]["runs"])
            merged_summary.update(p3_new["summary"])
            merged_runs.update(p3_new["runs"])
            report["phase3_ablation"] = {"summary": merged_summary, "runs": merged_runs}
        else:
            report["phase3_ablation"] = p3_new
        out_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

        if args.skip_inc_cache and "phase4_prompt_cache" in existing_report:
            report["phase4_prompt_cache"] = existing_report["phase4_prompt_cache"]
        else:
            report["phase4_prompt_cache"] = await run_phase4_prompt_cache(api_settings)

    report["meta"]["total_wall_seconds"] = round(time.perf_counter() - t_all, 1)
    out_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    # 脱敏清理沙盒 SQLite 中的 API Key，防止开源提交误泄漏密钥
    for sb in (SANDBOX_DIR, SANDBOX_INC_DIR):
        db_f = sb / "zhaohua_xishi.db"
        if db_f.is_file():
            try:
                c = sqlite3.connect(str(db_f))
                c.execute("UPDATE settings SET value='' WHERE key IN ('deepseek_api_key', 'siliconflow_api_key')")
                c.commit()
                c.close()
            except Exception:
                pass
    print(f"\n✅ 全套评测完成！总耗时 {report['meta']['total_wall_seconds']}s，原始结果已保存：{out_file}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
