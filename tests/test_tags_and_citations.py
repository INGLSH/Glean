"""测试 4：标签搜索聚合、整理替换「默认」标签、客观标题提示词规范、多标签联合增强检索与统一编号来源表。"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.chat_agent import ChatAgentService
from backend.db import Database
from backend.graph_store import GraphStore
from backend.organize_agent import EXTRACTION_SYSTEM_PROMPT, OrganizeAgentService
from backend.server import create_app
from backend.vector_store import VectorStore
from tests.mock_client import MockLLMClient


def test_objective_title_prompt_and_default_tag_replacement(tmp_path: Path):
    # 1. 验证整理提示词明确要求“问题/观点/想法”客观标题并禁止水词
    for must_have in ("问题", "观点", "想法", "严禁", "默认"):
        assert must_have in EXTRACTION_SYSTEM_PROMPT

    db = Database(tmp_path)
    db.save_settings({"deepseek_api_key": "mock-ds", "siliconflow_api_key": "mock-sf"})
    vs = VectorStore()
    gs = GraphStore(db, vs)
    mock = MockLLMClient()
    org = OrganizeAgentService(db, vs, gs, mock)

    # 2. 原标签仅为“默认”且无标题 -> 整理后自动替换为 AI 提取的真实标签，并补全客观标题
    n_default, _ = db.create_note(
        title="",
        content="用 LangGraph 状态图配合 SqliteSaver 持久化记忆，可以稳定控制多轮循环边界。",
        tags=["默认"],
    )
    # 3. 用户手动打了自定义标签 -> 整理后保留自定义标签并合并 AI 标签，且绝不混入“默认”
    n_custom, _ = db.create_note(
        title="用户手写标题应保留",
        content="使用 bge-m3 向量粗排与 Rerank 精排构成 RAG 两阶段检索。",
        tags=["我的核心框架"],
    )

    async def _run():
        async for _e, _p in org.run_organize_stream():
            pass

    asyncio.run(_run())

    r1 = db.get_note(n_default["id"])
    assert r1 is not None
    assert "默认" not in r1["tags"]
    assert "LangGraph" in r1["tags"]
    assert r1["title"].startswith("为什么")  # 由整理 Agent 自动补全的客观命题式标题

    r2 = db.get_note(n_custom["id"])
    assert r2 is not None
    assert r2["title"] == "用户手写标题应保留"
    assert "我的核心框架" in r2["tags"]
    assert "RAG" in r2["tags"]
    assert "默认" not in r2["tags"]

    # 4. 验证整理 Agent 调用时把已有标签词表传入了 user prompt
    assert any("【已有标签词表" in p for p in mock.recorded_extract_prompts)


def test_tags_api_and_llm_multi_tag_retrieval_sources(tmp_path: Path):
    mock = MockLLMClient()
    app = create_app(data_dir=tmp_path / "data", llm_client=mock)

    with TestClient(app) as client:
        client.post("/api/settings", json={"settings": {"deepseek_api_key": "mock-ds", "siliconflow_api_key": "mock-sf"}})
        client.post(
            "/api/notes",
            json={
                "title": "把动态检索放尾部保住前缀缓存",
                "content": "将全局图谱地图锁死在 system 顶部，可吃满 Prompt Caching 缓存折扣，显著降低 API 成本。",
                "tags": ["默认"],
            },
        )
        client.post(
            "/api/notes",
            json={
                "title": "用状态图编排可控 Agent 循环",
                "content": "LangGraph 状态图与 SqliteSaver 持久化记忆协同工作。",
                "tags": ["默认"],
            },
        )

        # 整理前标签接口仅看到默认
        t_before = client.get("/api/tags").json()["items"]
        assert any(t["name"] == "默认" and t["count"] == 2 for t in t_before)
        assert client.get("/api/tags?include_default=false").json()["items"] == []

        # 执行整理 -> AI 提取真实标签并替换“默认”
        org_resp = client.post("/api/organize/stream", json={})
        assert org_resp.status_code == 200

        t_after = client.get("/api/tags?include_default=false").json()["items"]
        tag_names = [t["name"] for t in t_after]
        assert "缓存优化" in tag_names
        assert "LangGraph" in tag_names
        assert "默认" not in tag_names

    # 5. 验证对话检索：语义提问（未出现原词“Prompt Caching”，仅问“怎么省 API 费用”）触发 LLM 自动提取“缓存优化”标签，
    #    联动召回 RAG 原文与知识图谱，并产出编号 sources 供前端渲染行内 [1] 来源胶囊，且不破坏 messages[0] 静态缓存前缀！
    db = Database(tmp_path / "data")
    vs = VectorStore()
    vs.load_from_db(db)
    gs = GraphStore(db, vs)
    gs.load_from_db()
    chat = ChatAgentService(db, vs, gs, mock)
    try:
        async def _ask(q: str, sid=None):
            evts = []
            async for e, p in chat.run_chat_stream(query=q, session_id=sid, enable_kg=True, enable_rag=True, enable_query_rewrite=True):
                evts.append((e, p))
            return evts

        evts = asyncio.run(_ask("怎么省 API 费用并控制折扣？"))
        ref = next(p for e, p in evts if e == "references")
        done = next(p for e, p in evts if e == "done")

        assert "缓存优化" in ref["meta"]["matched_tags"]
        assert len(ref["rag"]) >= 1
        assert len(ref["sources"]) >= 1
        assert ref["sources"][0]["index"] == 1
        assert ref["sources"][0]["title"]
        assert len(done["meta"]["sources"]) == len(ref["sources"])
        assert mock.tag_extract_calls >= 1
    finally:
        chat.close()


def test_vector_matrix_cache_and_parallel_intent_optimization(tmp_path: Path):
    import numpy as np

    # 1. 验证 VectorStore 懒失效连续矩阵缓存在 upsert / remove / notebook 过滤下结果严格正确
    vs = VectorStore()
    v1 = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.asarray([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    v3 = np.asarray([0.8, 0.6, 0.0, 0.0], dtype=np.float32)
    vs.upsert_chunks([(1, 10, v1), (2, 20, v2), (3, 10, v3)])

    top_all = vs.search_chunks(v1, top_k=2)
    assert [cid for cid, _ in top_all] == [1, 3]
    top_nb20 = vs.search_chunks(v1, notebook_ids=[20], top_k=5)
    assert [cid for cid, _ in top_nb20] == [2]

    # 删除 chunk 1 后缓存自动失效重建
    vs.remove_chunks([1])
    top_after_del = vs.search_chunks(v1, top_k=2)
    assert [cid for cid, _ in top_after_del] == [3, 2]
    assert vs.score_chunk_ids(v1, [3, 2])[3] > 0.79

    # 2. 验证全局意图动态扩窗 + 并行预计算向量仅触发 1 次云端 embed（消除二次云端 Embedding 往返）
    db = Database(tmp_path / "opt_data")
    db.save_settings({"deepseek_api_key": "mock-ds", "siliconflow_api_key": "mock-sf", "top_k": "5"})
    db.create_note(
        title="前缀缓存设计",
        content="通过三明治结构和固定种子全局地图保住 Prompt Caching 前缀缓存。",
        tags=["缓存优化"],
    )
    vs2 = VectorStore()
    gs2 = GraphStore(db, vs2)
    mock = MockLLMClient()
    org = OrganizeAgentService(db, vs2, gs2, mock)
    asyncio.run(_drain(org.run_organize_stream()))

    chat = ChatAgentService(db, vs2, gs2, mock)
    try:
        embeds_before = mock.embed_calls
        prep = asyncio.run(
            chat.prepare_turn(
                session_id=db.create_session("opt")["id"],
                query="通览我全部笔记，总结一下缓存优化方案",
                notebook_ids=None,
                enable_kg=True,
                enable_rag=True,
                enable_query_rewrite=True,
            )
        )
        assert mock.embed_calls - embeds_before == 1  # 并行预计算且免除二次 Embedding 调用
        assert prep["retrieval_meta"]["query_intent"] == "global"
        assert prep["retrieval_meta"]["effective_top_k"] == 9  # base_top_k(5) + 4 动态扩窗
    finally:
        chat.close()


async def _drain(aiter):
    async for _ in aiter:
        pass

