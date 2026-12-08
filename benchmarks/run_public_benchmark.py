"""
朝花夕拾（Zhaohua Xishi）· 公开学术多跳基准评测引擎（HotpotQA Official Dev Distractor）
严格对齐 HippoRAG 2 (ICML 2025) 池化语料评测协议：
  - 语料：100 道官方 HotpotQA Hard 多跳题（79 Bridge + 21 Comparison）池化后的全部 991 篇真实维基段落
    （200 篇金标证据 + 791 篇高相似干扰项，每道题在全量 991 篇中检索）
  - 模型：纯 GLM-5.3-Flash（建图 + 标签意图 + 问答） + 硅基流动 BAAI/bge-m3 & BAAI/bge-reranker-v2-m3
  - 消融：RAG-Only vs KG+RAG vs 朝花夕拾 Full（3 组 × 100 题 = 300 次端到端实测）
  - 指标：官方 Recall@2 / Recall@5 / Full-Coverage@5 / Full-Coverage@8 / MRR + 官方归一化 EM / Token F1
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
import string
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BENCH_DIR.parent
DATA_CACHE = BENCH_DIR / "data_cache" / "hotpotqa_val_200.json"
RESULTS_DIR = BENCH_DIR / "results"
SANDBOX_DIR = RESULTS_DIR / "sandbox_hotpot_glm"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.clients import parse_json_object
from backend.db import Database
from backend.graph_store import GraphStore
from backend.schemas import NoteExtractionResult
from backend.organize_agent import EXTRACTION_SYSTEM_PROMPT, split_note_into_chunks
from backend.vector_store import VectorStore, vec_to_normalized_blob
from benchmarks.run_benchmark import AblationChatService, MeteredCloudLLMClient, load_api_settings


# ---------------- HotpotQA 官方归一化 EM / Token F1（严格对齐 hotpot_evaluate_v1.py） ----------------
def normalize_answer(s: str) -> str:
    def remove_articles(text: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def remove_punc(text: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text: str) -> str:
        return (text or "").lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def compute_em_f1(prediction: str, ground_truth: str) -> tuple[float, float]:
    norm_pred = normalize_answer(prediction)
    norm_gold = normalize_answer(ground_truth)
    if norm_pred in ("yes", "no", "noanswer") and norm_pred != norm_gold:
        return 0.0, 0.0
    if norm_gold in ("yes", "no", "noanswer") and norm_pred != norm_gold:
        return 0.0, 0.0
    em = 1.0 if norm_pred == norm_gold else 0.0
    pred_tokens = norm_pred.split()
    gold_tokens = norm_gold.split()
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return em, 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return em, f1


def extract_short_answer(raw_text: str) -> str:
    text = (raw_text or "").strip()
    # 优先匹配 "Answer:" 或 "Final Answer:" 后的短答案
    m = re.search(r"(?:Final\s+Answer|Answer)\s*[:：]\s*(.+)", text, flags=re.IGNORECASE)
    if m:
        ans = m.group(1).strip().splitlines()[0].strip()
        ans = re.sub(r"^\*\*|\*\*$", "", ans).strip()
        ans = re.sub(r"\[\d+(?:\s*,\s*\d+)*\]", "", ans).strip()
        return ans.rstrip(".")
    # 兜底取最后一行非空文本
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return re.sub(r"\[\d+(?:\s*,\s*\d+)*\]", "", lines[-1]).strip().rstrip(".") if lines else ""


def compute_hotpot_ir(retrieved_titles: list[str], gold_titles: list[str]) -> dict[str, float]:
    dedup = list(dict.fromkeys(t for t in retrieved_titles if t))
    gold_set = set(gold_titles)
    if not gold_set:
        return {"recall_at_2": 1.0, "recall_at_5": 1.0, "full_cov_at_5": 1.0, "full_cov_at_8": 1.0, "mrr": 1.0}
    r2 = len(gold_set & set(dedup[:2])) / len(gold_set)
    r5 = len(gold_set & set(dedup[:5])) / len(gold_set)
    fc5 = 1.0 if gold_set.issubset(set(dedup[:5])) else 0.0
    fc8 = 1.0 if gold_set.issubset(set(dedup[:8])) else 0.0
    mrr = 0.0
    for rank, t in enumerate(dedup, start=1):
        if t in gold_set:
            mrr = 1.0 / rank
            break
    return {
        "recall_at_2": round(r2, 4),
        "recall_at_5": round(r5, 4),
        "full_cov_at_5": round(fc5, 4),
        "full_cov_at_8": round(fc8, 4),
        "mrr": round(mrr, 4),
    }


HOTPOT_QA_SYSTEM_PROMPT = (
    "You are a precise multi-hop question answering assistant. "
    "Answer the question strictly based on the provided Knowledge Graph relations and Retrieved Passages. "
    "Connect facts across multiple passages carefully. "
    "Output a brief 1-sentence reasoning if helpful, and end with a single line strictly in the format:\n"
    "Answer: <concise exact answer>\n"
    "For yes/no questions, output strictly `Answer: yes` or `Answer: no`. "
    "Keep the answer after `Answer:` as short and exact as possible (entity name, date, number, or yes/no)."
)


async def run_concurrent_indexing(
    questions: list[dict[str, Any]],
    api_settings: dict[str, str],
    concurrency: int = 3,
    reuse_index: bool = False,
) -> tuple[dict[int, str], dict[str, Any]]:
    meta_path = SANDBOX_DIR / "hotpot_index_meta.json"
    if reuse_index and meta_path.is_file() and (SANDBOX_DIR / "zhaohua_xishi.db").is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        id_to_title = {int(k): v for k, v in meta["id_to_title"].items()}
        print(
            f"[Phase A] 复用已有 HotpotQA 沙盒索引：{meta['passages_count']} 篇段落，"
            f"{meta['graph_stats'].get('nodes')} 节点，{meta['graph_stats'].get('edges')} 边",
            flush=True,
        )
        return id_to_title, meta["stats"]

    # 1. 收集全部池化唯一维基段落
    pooled_docs: dict[str, str] = {}
    for item in questions:
        for title, sents in zip(item["context"]["title"], item["context"]["sentences"]):
            if title not in pooled_docs:
                pooled_docs[title] = " ".join(sents).strip()

    print(
        f"[Phase A] 开始高并发建库（concurrency={concurrency}）：{len(pooled_docs)} 篇真实维基段落（来自 {len(questions)} 道官方 HotpotQA Hard 题）...",
        flush=True,
    )
    SANDBOX_DIR.mkdir(parents=True, exist_ok=True)
    db = Database(SANDBOX_DIR)
    db.save_settings(api_settings)
    vs = VectorStore()
    vs.load_from_db(db)
    gs = GraphStore(db, vs)
    gs.load_from_db()
    client = MeteredCloudLLMClient()

    nb_id = db.get_or_create_notebook_by_name("HotpotQA")
    existing_notes = {n["title"]: n for n in db.list_notes(notebook_id=nb_id)}

    # 创建尚未入库的笔记
    title_to_note: dict[str, dict[str, Any]] = {}
    for title, content in pooled_docs.items():
        if title in existing_notes:
            title_to_note[title] = existing_notes[title]
        else:
            n, _ = db.create_note(notebook_id=nb_id, title=title, content=content, tags=["Wikipedia"])
            title_to_note[title] = n

    pending = [n for n in title_to_note.values() if n.get("sync_status") != "clean"]
    print(f"  -> 总段落 {len(pooled_docs)} 篇，待整理 {len(pending)} 篇（已完成 {len(pooled_docs) - len(pending)} 篇断点续传）", flush=True)

    t0 = time.perf_counter()
    # 2. 批量向量化所有待处理段落切片（每批 32 条，极速）
    chunks_added_total = 0
    if pending:
        all_chunk_tasks: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
        flat_texts: list[str] = []
        for n in pending:
            cks = split_note_into_chunks(n["title"], n["content"])
            all_chunk_tasks.append((n, cks))
            for ck in cks:
                flat_texts.append(f"{ck['title']}\n{ck['content']}")

        flat_vecs: list[list[float]] = []
        batch_sz = 32
        for bi in range(0, len(flat_texts), batch_sz):
            b_vecs = await client.embed_texts(flat_texts[bi : bi + batch_sz], api_settings)
            flat_vecs.extend(b_vecs)

        v_cursor = 0
        for n, cks in all_chunk_tasks:
            nid = int(n["id"])
            nb = int(n["notebook_id"])
            chunk_records = []
            norm_arrays = []
            for ck in cks:
                vec = flat_vecs[v_cursor]
                v_cursor += 1
                blob, arr = vec_to_normalized_blob(vec)
                norm_arrays.append(arr)
                chunk_records.append(
                    {
                        "chunk_index": ck["chunk_index"],
                        "title": ck["title"],
                        "content": ck["content"],
                        "embedding_blob": blob,
                        "embedding_dim": int(arr.shape[0]),
                    }
                )
            old_cids = db.delete_note_chunks(nid)
            if old_cids:
                vs.remove_chunks(old_cids)
            new_cids = db.insert_note_chunks(nid, nb, chunk_records)
            vs.upsert_chunks([(cid, nb, arr) for cid, arr in zip(new_cids, norm_arrays)])
            chunks_added_total += len(new_cids)
        print(f"  -> 批量向量化完成：{chunks_added_total} 切片（耗时 {time.perf_counter() - t0:.1f}s）", flush=True)

    # 3. 并发调用 GLM-5.3-Flash 抽取实体与关系（semaphore 控制并发，主循环顺序安全并图）
    sem = asyncio.Semaphore(max(1, concurrency))
    organize_model = api_settings.get("organize_model") or api_settings.get("deepseek_model")
    merge_lock = asyncio.Lock()
    done_cnt = 0
    fail_cnt = 0
    new_nodes_total = 0
    reused_nodes_total = 0
    new_edges_total = 0

    async def _extract_and_merge(note: dict[str, Any]) -> None:
        nonlocal done_cnt, fail_cnt, new_nodes_total, reused_nodes_total, new_edges_total
        nid = int(note["id"])
        nb = int(note["notebook_id"])
        title = note["title"]
        content = note["content"]

        user_prompt = (
            f"【笔记标题】{title}\n"
            f"【笔记正文】\n{content}\n\n"
            "请按 JSON 格式抽取该段落的核心实体（保留精确英文专有名词）、关系三元组（含具体关系动词与证据短句）以及 1~3 个主题标签。"
        )
        parsed: NoteExtractionResult | None = None
        async with sem:
            for attempt in range(2):
                try:
                    raw, _ = await client.chat_complete(
                        [
                            {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                            {"role": "user", "content": user_prompt},
                        ],
                        api_settings,
                        model_override=organize_model,
                        temperature=0.1,
                        json_mode=True,
                        max_tokens=1600,
                    )
                    obj = parse_json_object(raw)
                    parsed = NoteExtractionResult.model_validate(obj)
                    break
                except Exception:
                    if attempt == 1:
                        parsed = None
                    else:
                        await asyncio.sleep(1.0)

        if parsed is None:
            async with merge_lock:
                fail_cnt += 1
                db.mark_note_organized(nid)
                done_cnt += 1
            return

        # 顺序安全并图（实体对齐 + 仅对新实体向量化）
        async with merge_lock:
            local_map, reused_plan, new_plan = gs.prepare_node_resolution(parsed)
        new_node_embs: dict[str, list[float]] = {}
        if new_plan:
            ent_texts = [
                f"{it['name']} ({it['entity_type']}) {' '.join(it['aliases'])} {it['summary']}".strip()
                for it in new_plan
            ]
            try:
                ent_vecs = await client.embed_texts(ent_texts, api_settings)
                for it, vec in zip(new_plan, ent_vecs):
                    new_node_embs[it["canonical_id"]] = vec
            except Exception:
                pass
        async with merge_lock:
            ms = gs.apply_note_extraction(
                note_id=nid,
                note_title=title,
                notebook_id=nb,
                result=parsed,
                local_map=local_map,
                reused_plan=reused_plan,
                new_plan=new_plan,
                new_node_embeddings=new_node_embs,
            )
            db.mark_note_organized(nid, tags=parsed.suggested_tags)
            new_nodes_total += int(ms.get("new_nodes", 0))
            reused_nodes_total += int(ms.get("reused_nodes", 0))
            new_edges_total += int(ms.get("new_edges", 0))
            done_cnt += 1
            if done_cnt % 50 == 0 or done_cnt == len(pending):
                elapsed = time.perf_counter() - t0
                snap = client.snapshot_meter()
                print(
                    f"  [建库进度 {done_cnt}/{len(pending)}] 耗时 {elapsed:.1f}s | "
                    f"累计 Token={snap['total_tokens']/1e6:.2f}M | 节点={gs.G.number_of_nodes()} (复用 {reused_nodes_total}) | "
                    f"边={gs.G.number_of_edges()} | 失败={fail_cnt}",
                    flush=True,
                )

    if pending:
        await asyncio.gather(*[_extract_and_merge(n) for n in pending])

    print("  -> 正在零 Token 重算全库 Louvain 社区与全局静态地图...", flush=True)
    graph_stats = gs.recompute_communities_and_global_map()
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    meter = client.snapshot_meter()

    id_to_title = {int(n["id"]): n["title"] for n in title_to_note.values()}
    stats = {
        "passages_count": len(pooled_docs),
        "elapsed_ms": elapsed_ms,
        "chunks_added": chunks_added_total,
        "new_nodes": new_nodes_total,
        "reused_nodes": reused_nodes_total,
        "new_edges": new_edges_total,
        "extract_failures": fail_cnt,
        "graph_stats": graph_stats,
        "meter": meter,
    }
    meta_path.write_text(
        json.dumps(
            {"passages_count": len(pooled_docs), "id_to_title": id_to_title, "graph_stats": graph_stats, "stats": stats},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"  => Phase A 完成：{len(pooled_docs)} 篇段落，耗时 {elapsed_ms/1000:.1f}s，"
        f"Token={meter['total_tokens']/1e6:.2f}M，{graph_stats.get('nodes')} 节点，{graph_stats.get('edges')} 边，"
        f"{graph_stats.get('communities')} 社区",
        flush=True,
    )
    return id_to_title, stats


PUBLIC_MODES = [
    {"id": "rag_only", "label": "RAG-Only (bge-m3 + reranker)", "enable_kg": False, "enable_rag": True, "allow_tag_extract": False, "include_global_map": False},
    {"id": "kg_rag", "label": "KG + RAG (2-Hop 图谱融合)", "enable_kg": True, "enable_rag": True, "allow_tag_extract": False, "include_global_map": True},
    {"id": "full", "label": "朝花夕拾 Full (图谱+向量+多标签)", "enable_kg": True, "enable_rag": True, "allow_tag_extract": True, "include_global_map": True},
]


async def run_public_eval(
    questions: list[dict[str, Any]],
    api_settings: dict[str, str],
    id_to_title: dict[int, str],
    concurrency: int = 3,
    only_modes: set[str] | None = None,
) -> dict[str, Any]:
    print(f"\n[Phase B] 在 991 篇真实维基段落上评测 {len(questions)} 道官方 HotpotQA Hard 多跳题（concurrency={concurrency}）...", flush=True)
    db = Database(SANDBOX_DIR)
    db.save_settings(api_settings)
    vs = VectorStore()
    vs.load_from_db(db)
    gs = GraphStore(db, vs)
    gs.load_from_db()

    sem = asyncio.Semaphore(max(1, concurrency))
    active_modes = [m for m in PUBLIC_MODES if not only_modes or m["id"] in only_modes]
    all_runs: dict[str, list[dict[str, Any]]] = {}
    summary: dict[str, Any] = {}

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
        done_q = 0
        t_mode = time.perf_counter()

        async def _eval_one(idx: int, item: dict[str, Any]) -> dict[str, Any]:
            nonlocal done_q
            qtext = item["question"]
            gold_ans = item["answer"]
            gold_titles = list(dict.fromkeys(item["supporting_facts"]["title"]))
            qtype = item["type"]

            async with sem:
                t0 = time.perf_counter()
                sess = db.create_session(f"hp_{mid}_{idx}")
                sid = int(sess["id"])
                # 1. 使用 100% 生产级检索管线（无魔改）
                t_prep0 = time.perf_counter()
                prep = await chat.prepare_turn(
                    session_id=sid,
                    query=qtext,
                    notebook_ids=None,
                    enable_kg=mode["enable_kg"],
                    enable_rag=mode["enable_rag"],
                    enable_query_rewrite=False,
                )
                prep_ms = int((time.perf_counter() - t_prep0) * 1000)
                rag_refs = prep.get("rag_refs") or []
                kg_edges = (prep.get("kg_context") or {}).get("edges") or []
                meta = dict(prep.get("retrieval_meta") or {})
                meta["prepare_total_ms"] = prep_ms

                # 按实际召回优先级去重保序收集命中的维基词条标题
                retrieved_titles: list[str] = []
                for r in rag_refs:
                    t = id_to_title.get(int(r.get("note_id") or 0))
                    if t and t not in retrieved_titles:
                        retrieved_titles.append(t)
                for e in kg_edges:
                    t = id_to_title.get(int(e.get("source_note_id") or 0))
                    if t and t not in retrieved_titles:
                        retrieved_titles.append(t)

                ir = compute_hotpot_ir(retrieved_titles, gold_titles)

                # 2. 用 GLM-5.3-Flash 基于生产管线拼装好的检索上下文生成多跳短答案
                msgs_prod = prep.get("messages_for_llm") or []
                user_ctx_prompt = msgs_prod[-1]["content"] if msgs_prod else f"Question: {qtext}"
                messages = [
                    {"role": "system", "content": HOTPOT_QA_SYSTEM_PROMPT},
                    {"role": "user", "content": user_ctx_prompt},
                ]
                ans_parts: list[str] = []
                err = ""
                try:
                    async for ch in client.chat_stream(messages, api_settings, temperature=0.1):
                        if ch.get("type") == "delta":
                            ans_parts.append(ch.get("text", ""))
                except Exception as exc:
                    err = str(exc)

                raw_ans = "".join(ans_parts).strip()
                pred_short = extract_short_answer(raw_ans)
                em, f1 = compute_em_f1(pred_short, gold_ans)
                total_ms = int((time.perf_counter() - t0) * 1000)

                done_q += 1
                if done_q % 20 == 0 or done_q == len(questions):
                    print(
                        f"    [{mid}] 进度 {done_q}/{len(questions)} ({time.perf_counter()-t_mode:.1f}s) | "
                        f"累计 Token={client.snapshot_meter()['total_tokens']/1e6:.2f}M",
                        flush=True,
                    )
                return {
                    "idx": idx,
                    "id": item["id"],
                    "type": qtype,
                    "question": qtext,
                    "gold_answer": gold_ans,
                    "pred_answer": pred_short,
                    "gold_titles": gold_titles,
                    "retrieved_titles": retrieved_titles[:8],
                    "ir": ir,
                    "em": round(em * 100.0, 1),
                    "f1": round(f1 * 100.0, 1),
                    "retrieval_ms": int(meta.get("elapsed_ms", 0)),
                    "prepare_total_ms": int(meta.get("prepare_total_ms", meta.get("elapsed_ms", 0))),
                    "total_ms": total_ms,
                    "error": err,
                }

        try:
            rows = await asyncio.gather(*[_eval_one(i, q) for i, q in enumerate(questions)])
            rows.sort(key=lambda x: x["idx"])
            all_runs[mid] = rows
            meter = client.snapshot_meter()

            def _agg(subset: list[dict[str, Any]]) -> dict[str, float]:
                if not subset:
                    return {}
                return {
                    "count": len(subset),
                    "recall_at_2": round(statistics.mean(r["ir"]["recall_at_2"] for r in subset) * 100, 1),
                    "recall_at_5": round(statistics.mean(r["ir"]["recall_at_5"] for r in subset) * 100, 1),
                    "full_cov_at_5": round(statistics.mean(r["ir"]["full_cov_at_5"] for r in subset) * 100, 1),
                    "full_cov_at_8": round(statistics.mean(r["ir"]["full_cov_at_8"] for r in subset) * 100, 1),
                    "mrr": round(statistics.mean(r["ir"]["mrr"] for r in subset) * 100, 1),
                    "em": round(statistics.mean(r["em"] for r in subset), 1),
                    "f1": round(statistics.mean(r["f1"] for r in subset), 1),
                    "retrieval_p50_ms": round(statistics.median(r["retrieval_ms"] for r in subset), 1),
                    "prepare_p50_ms": round(statistics.median(r["prepare_total_ms"] for r in subset), 1),
                    "total_p50_ms": round(statistics.median(r["total_ms"] for r in subset), 1),
                    "errors": sum(1 for r in subset if r["error"]),
                }

            ov = _agg(rows)
            by_type = {
                t: _agg([r for r in rows if r["type"] == t])
                for t in ("bridge", "comparison")
            }
            summary[mid] = {"label": mode["label"], "overall": ov, "by_type": by_type, "meter": meter}
            print(
                f"  => [{mid}] R@2={ov['recall_at_2']}% | R@5={ov['recall_at_5']}% | "
                f"FullCov@5={ov['full_cov_at_5']}% | FullCov@8={ov['full_cov_at_8']}% | "
                f"MRR={ov['mrr']}% | EM={ov['em']} | F1={ov['f1']} | "
                f"prepP50={ov['prepare_p50_ms']}ms | errs={ov['errors']}",
                flush=True,
            )
        finally:
            chat.close()

    return {"summary": summary, "runs": all_runs}


async def main() -> None:
    parser = argparse.ArgumentParser(description="朝花夕拾 · 公开学术基准 HotpotQA 评测（GLM-5.3-Flash）")
    parser.add_argument("--num-questions", type=int, default=100, help="评测题目数（默认 100，对应 991 篇池化维基段落）")
    parser.add_argument("--concurrency", type=int, default=3, help="GLM 并发数（默认 3）")
    parser.add_argument("--reuse-index", action="store_true", help="复用已有 HotpotQA 沙盒索引")
    parser.add_argument("--only-modes", type=str, default="", help="仅跑指定模式（逗号分隔）")
    parser.add_argument("--llm-api-key-env", type=str, default="GLM_API_KEY", help="GLM API Key 环境变量名")
    args = parser.parse_args()

    if not DATA_CACHE.is_file():
        raise FileNotFoundError(f"缺少公开数据集缓存文件：{DATA_CACHE}")
    raw_all = json.loads(DATA_CACHE.read_text(encoding="utf-8"))
    questions = raw_all[: args.num_questions]

    api_settings = load_api_settings()
    glm_key = os.getenv(args.llm_api_key_env, "").strip()
    if not glm_key:
        raise RuntimeError(f"环境变量 {args.llm_api_key_env} 未设置")
    api_settings["deepseek_api_key"] = glm_key
    api_settings["deepseek_base_url"] = "https://open.bigmodel.cn/api/paas/v4"
    api_settings["deepseek_model"] = "glm-5.3-flash"
    api_settings["organize_model"] = "glm-5.3-flash"

    out_file = RESULTS_DIR / "public_hotpotqa_glm.json"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    only_modes = {x.strip() for x in args.only_modes.split(",") if x.strip()} if args.only_modes else None

    t0 = time.perf_counter()
    id_to_title, p_idx = await run_concurrent_indexing(
        questions, api_settings, concurrency=args.concurrency, reuse_index=args.reuse_index
    )
    p_eval = await run_public_eval(
        questions, api_settings, id_to_title, concurrency=args.concurrency, only_modes=only_modes
    )

    total_tokens = int(p_idx["meter"]["total_tokens"]) + sum(
        int(m["meter"]["total_tokens"]) for m in p_eval["summary"].values()
    )
    report = {
        "meta": {
            "dataset": "HotpotQA (official distractor validation, pooled corpus)",
            "num_questions": len(questions),
            "num_passages": p_idx["passages_count"],
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "concurrency": args.concurrency,
            "models": {
                "chat_model": "glm-5.3-flash",
                "organize_model": "glm-5.3-flash",
                "embedding_model": api_settings["embedding_model"],
                "rerank_model": api_settings["rerank_model"],
            },
            "total_tokens": total_tokens,
            "total_wall_seconds": round(time.perf_counter() - t0, 1),
        },
        "indexing": p_idx,
        "evaluation": p_eval,
    }
    out_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # 脱敏清理沙盒 SQLite 中的 API Key
    db_f = SANDBOX_DIR / "zhaohua_xishi.db"
    if db_f.is_file():
        try:
            c = sqlite3.connect(str(db_f))
            c.execute("UPDATE settings SET value='' WHERE key IN ('deepseek_api_key', 'siliconflow_api_key')")
            c.commit()
            c.close()
        except Exception:
            pass
    print(
        f"\n✅ 公开基准 HotpotQA 评测完成！总消耗 {total_tokens/1e6:.2f}M tokens，总耗时 {report['meta']['total_wall_seconds']}s，"
        f"结果保存至：{out_file}",
        flush=True,
    )


if __name__ == "__main__":
    asyncio.run(main())
