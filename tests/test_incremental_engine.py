"""测试 1：增量整理 Agent（严格仅追加、跨笔记实体对齐、单篇编辑精准回滚、删除孤儿清理、校验重试与 Graphify 导出）。"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.db import Database
from backend.graph_store import GraphStore
from backend.organize_agent import OrganizeAgentService
from backend.vector_store import VectorStore
from tests.mock_client import MockLLMClient


def _collect_stream(service: OrganizeAgentService, note_ids=None):
    async def _run():
        events = []
        async for evt, payload in service.run_organize_stream(note_ids=note_ids):
            events.append((evt, payload))
        return events

    return asyncio.run(_run())


def _setup_env(tmp_path: Path):
    db = Database(tmp_path)
    db.save_settings({"deepseek_api_key": "mock-ds", "siliconflow_api_key": "mock-sf"})
    vs = VectorStore()
    gs = GraphStore(db, vs)
    mock = MockLLMClient()
    svc = OrganizeAgentService(db, vs, gs, mock)
    return db, vs, gs, mock, svc


def test_incremental_append_and_entity_alignment(tmp_path: Path):
    db, vs, gs, mock, svc = _setup_env(tmp_path)

    # 1. 添加 2 篇待整理笔记并首次点击「整理」
    n1, _ = db.create_note(
        title="",
        content="今天学习了 LangGraph 状态图，可以通过节点和条件边把 Agent 做成可控流水线，并结合 SqliteSaver 实现持久化记忆。",
    )
    n2, _ = db.create_note(
        title="RAG 两阶段检索笔记",
        content="使用硅基流动 bge-m3 做向量粗排，再通过 bge-reranker-v2-m3 重排精排，大幅提升知识库召回准确度。",
    )
    assert db.get_pending_count() == 2

    evts1 = _collect_stream(svc)
    complete1 = next(p for e, p in evts1 if e == "complete")
    assert complete1["processed_notes"] == 2
    assert complete1["chunks_added"] >= 2
    assert complete1["new_nodes"] >= 3
    assert mock.extract_calls == 2
    assert db.get_pending_count() == 0
    # 无标题笔记 1 应由整理 Agent 自动补全标题
    refreshed_n1 = db.get_note(n1["id"])
    assert refreshed_n1["title"] != ""
    assert refreshed_n1["sync_status"] == "organized"
    assert db.get_global_meta("global_map_text") != ""

    nodes_before = gs.G.number_of_nodes()
    lg_node_id = next(nid for nid, d in gs.G.nodes(data=True) if "LangGraph" in d["name"])

    # 2. 仅追加第 3 篇新笔记（用英文同义词 StateGraph 提及旧实体，并引入 Prompt Caching 新概念）
    n3, _ = db.create_note(
        title="缓存优化感悟",
        content="用 StateGraph 编排问答流程时，把全局图谱地图锁死在前缀里可以吃满 Prompt Caching 缓存折扣。",
    )
    assert db.get_pending_count() == 1

    evts2 = _collect_stream(svc)
    complete2 = next(p for e, p in evts2 if e == "complete")
    # 核心断言：严格仅增量处理 1 篇新笔记，旧 2 篇绝不重跑！
    assert complete2["processed_notes"] == 1
    assert mock.extract_calls == 3  # 仅增加 1 次抽取
    assert complete2["reused_nodes"] >= 1  # 成功对齐复用已有 LangGraph 节点
    assert complete2["new_nodes"] == 1  # 仅新增 Prompt Caching 1 个新节点
    assert gs.G.number_of_nodes() == nodes_before + 1

    # 验证跨笔记连边：新节点 Prompt Caching 直接连到了旧节点 lg_node_id 上（无孤岛）
    detail = db.get_node_detail(lg_node_id)
    source_note_ids = {nt["id"] for nt in detail["notes"]}
    assert n1["id"] in source_note_ids and n3["id"] in source_note_ids

    # 3. 再次点击整理（无待整理笔记）→ 0 次 LLM 调用
    evts3 = _collect_stream(svc)
    complete3 = next(p for e, p in evts3 if e == "complete")
    assert complete3["processed_notes"] == 0
    assert mock.extract_calls == 3


def test_dirty_edit_surgical_rollback_and_delete_orphan_pruning(tmp_path: Path):
    db, vs, gs, mock, svc = _setup_env(tmp_path)

    n1, _ = db.create_note(title="笔记一", content="LangGraph 状态图与 SqliteSaver 持久化记忆非常搭。")
    n2, _ = db.create_note(title="笔记二", content="StateGraph 也能配合 RAG 两阶段检索使用。")
    _collect_stream(svc)
    assert mock.extract_calls == 2

    # 1. 编辑已整理的笔记一 → 自动变为 dirty
    updated = db.update_note(n1["id"], content="LangGraph 状态图现在配合修订新概念一起演进。")
    assert updated["sync_status"] == "dirty"
    assert db.get_pending_count() == 1

    evts = _collect_stream(svc)
    comp = next(p for e, p in evts if e == "complete")
    # 仅重跑被修订的笔记一（抽取次数 +1，笔记二完全不动）
    assert comp["processed_notes"] == 1
    assert mock.extract_calls == 3
    assert comp["removed_nodes"] >= 1  # SqliteSaver 仅由笔记一支撑，修订后被精准裁剪
    names = {d["name"] for _, d in gs.G.nodes(data=True)}
    assert "修订后独有主题" in names
    assert "SqliteSaver 检查点记忆" not in names
    assert "RAG 两阶段检索" in names  # 笔记二贡献完好无损

    # 2. 删除笔记一 → 零 LLM 清理独有孤儿节点，保留与笔记二共享的 LangGraph 节点
    kg_rm = gs.rollback_note_provenance(n1["id"])
    deleted, removed_cids = db.delete_note(n1["id"])
    vs.remove_chunks(removed_cids)
    assert deleted is True
    assert kg_rm["removed_nodes"] >= 1
    names_after = {d["name"] for _, d in gs.G.nodes(data=True)}
    assert "修订后独有主题" not in names_after
    assert "LangGraph 状态图" in names_after
    assert "RAG 两阶段检索" in names_after
    assert mock.extract_calls == 3  # 零额外 LLM 调用


def test_organize_validation_retry_and_graphify_export(tmp_path: Path):
    db, vs, gs, mock, svc = _setup_env(tmp_path)
    db.create_note(title="重试验证笔记", content="增量知识图谱配合 RAG 两阶段检索提升回答相关性。")

    # 故意让第 1 次 JSON 输出畸形，验证 LangGraph 条件边自动重试成功
    mock.fail_next_extract_times = 1
    evts = _collect_stream(svc)
    comp = next(p for e, p in evts if e == "complete")
    assert comp["processed_notes"] == 1
    assert comp["new_nodes"] >= 2
    assert mock.extract_calls == 2  # 第 1 次失败 + 第 2 次重试成功

    exported = gs.export_graphify_json()
    assert exported["directed"] is True
    assert len(exported["nodes"]) >= 2
    assert len(exported["links"]) >= 1
    assert exported["graph"]["generator"] == "zhaohua_xishi"
