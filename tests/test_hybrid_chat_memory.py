"""测试 2：KG+RAG 混合检索、三明治前缀缓存保活红线、LangGraph SqliteSaver 跨重启记忆与超长摘要压缩。"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.chat_agent import ChatAgentService
from backend.db import Database
from backend.graph_store import GraphStore
from backend.organize_agent import OrganizeAgentService
from backend.vector_store import VectorStore
from tests.mock_client import MockLLMClient


def _seed_organized_brain(tmp_path: Path):
    db = Database(tmp_path)
    db.save_settings({"deepseek_api_key": "mock-ds", "siliconflow_api_key": "mock-sf"})
    nb_tech = db.create_notebook("技术笔记", "技术学习")
    nb_life = db.create_notebook("读书随感", "日常感悟")

    db.create_note(
        notebook_id=nb_tech["id"],
        title="LangGraph 与记忆机制",
        content="LangGraph 状态图结合 SqliteSaver 持久化记忆，可以跨进程恢复对话上下文并控制工具调用边界。",
    )
    db.create_note(
        notebook_id=nb_tech["id"],
        title="Hybrid GraphRAG 与前缀缓存",
        content="将增量知识图谱全局地图固定在 system 顶部，可吃满 Prompt Caching 前缀缓存，同时用 RAG 两阶段检索补齐细节。",
    )
    db.create_note(
        notebook_id=nb_life["id"],
        title="朝花夕拾阅读随感",
        content="日常零碎读书心得如果不定期整理，很容易变成孤立碎片，需要回头重读建立联系。",
    )

    vs = VectorStore()
    gs = GraphStore(db, vs)
    mock = MockLLMClient()
    org = OrganizeAgentService(db, vs, gs, mock)

    async def _run_org():
        async for _e, _p in org.run_organize_stream():
            pass

    asyncio.run(_run_org())
    return db, vs, gs, mock, nb_tech["id"], nb_life["id"]


def test_prompt_cache_prefix_invariance_and_hybrid_retrieval(tmp_path: Path):
    db, vs, gs, mock, nb_tech_id, _nb_life_id = _seed_organized_brain(tmp_path)
    chat = ChatAgentService(db, vs, gs, mock)
    try:
        async def _chat(q: str, sid=None, nb_ids=None, rw=True):
            evts = []
            async for e, p in chat.run_chat_stream(
                query=q, session_id=sid, notebook_ids=nb_ids, enable_kg=True, enable_rag=True, enable_query_rewrite=rw
            ):
                evts.append((e, p))
            return evts

        # 第 1 轮：查 LangGraph 与记忆
        evts1 = asyncio.run(_chat("LangGraph 状态图怎么实现持久化记忆？", nb_ids=[nb_tech_id]))
        ref1 = next(p for e, p in evts1 if e == "references")
        done1 = next(p for e, p in evts1 if e == "done")
        sid = done1["session_id"]

        assert len(ref1["kg"]["edges"]) >= 1
        assert len(ref1["rag"]) >= 1
        assert all(r["notebook_id"] == nb_tech_id for r in ref1["rag"])
        assert mock.rewrite_calls == 0  # 首轮零改写延迟

        # 第 2 轮：多轮指代追问（开启改写）
        evts2 = asyncio.run(_chat("它和前缀缓存怎么配合？", sid=sid, nb_ids=[nb_tech_id], rw=True))
        ref2 = next(p for e, p in evts2 if e == "references")
        done2 = next(p for e, p in evts2 if e == "done")
        assert mock.rewrite_calls == 1
        assert ref2["meta"]["rewritten"] is True
        assert done2["meta"]["cache_hit_rate"] > 0

        # 第 3 轮：继续提问不同问题（关闭改写）
        asyncio.run(_chat("RAG 两阶段检索有什么作用？", sid=sid, nb_ids=[nb_tech_id], rw=False))
        assert mock.rewrite_calls == 1  # 关闭改写后不再调用

        # 红线断言 1：3 轮发给大模型的 messages[0] 静态前缀（含全局图谱地图）必须逐字节完全一致！
        assert len(mock.recorded_stream_messages) == 3
        sys0 = mock.recorded_stream_messages[0][0]
        sys1 = mock.recorded_stream_messages[1][0]
        sys2 = mock.recorded_stream_messages[2][0]
        assert sys0["role"] == "system"
        assert "【个人知识图谱全局地图】" in sys0["content"]
        assert sys0["content"] == sys1["content"] == sys2["content"]

        # 红线断言 2：第 3 轮历史消息中绝不能混入前两轮动态召回的大段 RAG/KG 原料！
        msgs_turn3 = mock.recorded_stream_messages[2]
        history_slice = msgs_turn3[1:-1]
        assert len(history_slice) == 4  # 前 2 轮干净问答
        for hm in history_slice:
            assert "【知识库原文片段】" not in hm["content"]
            assert "【知识图谱关联子图】" not in hm["content"]
        # 而最后一条当前 user 消息里应包含动态注入上下文
        assert "【知识库原文片段】" in msgs_turn3[-1]["content"] or "【知识图谱关联子图】" in msgs_turn3[-1]["content"]
    finally:
        chat.close()


def test_sqlite_saver_persistence_and_rolling_summary(tmp_path: Path):
    db, vs, gs, mock, _nb_tech_id, _nb_life_id = _seed_organized_brain(tmp_path)
    # 调小窗口触发阈值，方便验证自动摘要压缩
    db.save_settings({"history_window": "2", "summary_trigger_turns": "3"})

    chat1 = ChatAgentService(db, vs, gs, mock)
    try:
        async def _ask(service, q, sid=None):
            done = None
            async for e, p in service.run_chat_stream(query=q, session_id=sid, enable_query_rewrite=False):
                if e == "done":
                    done = p
            return done

        d1 = asyncio.run(_ask(chat1, "第1轮问题：介绍一下 LangGraph"))
        sid = d1["session_id"]
        asyncio.run(_ask(chat1, "第2轮问题：介绍一下 RAG 两阶段检索", sid=sid))
        # 第 3 轮达到 summary_trigger_turns=3，自动压缩早期历史为摘要
        d3 = asyncio.run(_ask(chat1, "第3轮问题：介绍一下前缀缓存", sid=sid))
        assert d3["meta"]["memory"]["summarized"] is True
        assert mock.summary_calls == 1
    finally:
        chat1.close()

    # 模拟软件重启：重新构造 ChatAgentService，验证从 SqliteSaver 跨重启恢复记忆与早期摘要！
    chat2 = ChatAgentService(db, vs, gs, mock)
    try:
        prep = asyncio.run(
            chat2.prepare_turn(
                session_id=sid,
                query="第4轮继续追问",
                notebook_ids=None,
                enable_kg=True,
                enable_rag=True,
                enable_query_rewrite=False,
            )
        )
        assert len(prep["clean_history"]) == 4  # 滑动窗口保留最近 2 轮（4 条干净消息）
        assert "早期讨论要点" in prep["rolling_summary"]
        # 验证摘要挂在 messages[1]，messages[0] 静态全局地图前缀依然保持纯洁不被污染！
        msgs = prep["messages_for_llm"]
        assert "【个人知识图谱全局地图】" in msgs[0]["content"]
        assert "早期讨论要点" not in msgs[0]["content"]
        assert "【更早对话背景摘要】" in msgs[1]["content"]
    finally:
        chat2.close()
