"""测试 3：FastAPI 全链路 REST/SSE、拾取成笔记与旧版知库只读无损迁移端到端测试。"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.server import create_app
from tests.mock_client import MockLLMClient


def _parse_sse_text(raw: str) -> list[tuple[str, dict]]:
    events = []
    for block in raw.strip().split("\n\n"):
        if not block.strip():
            continue
        evt = "message"
        data_lines = []
        for line in block.splitlines():
            if line.startswith("event:"):
                evt = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            events.append((evt, json.loads("\n".join(data_lines))))
    return events


def _create_fake_legacy_kb(path: Path) -> Path:
    conn = sqlite3.connect(str(path))
    conn.executescript(
        """
        CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE knowledge_bases (id INTEGER PRIMARY KEY, name TEXT, description TEXT);
        CREATE TABLE kb_chunks (id INTEGER PRIMARY KEY, kb_id INTEGER, title TEXT, content TEXT, source_type TEXT, source_name TEXT);
        INSERT INTO settings VALUES ('deepseek_api_key', 'legacy-ds-key');
        INSERT INTO settings VALUES ('siliconflow_api_key', 'legacy-sf-key');
        INSERT INTO knowledge_bases VALUES (1, '算法旧库', '旧知库迁移测试');
        INSERT INTO kb_chunks VALUES (1, 1, 'Dijkstra 笔记', 'Dijkstra 适用于非负权图的最短路求解。', 'manual', '手动');
        INSERT INTO kb_chunks VALUES (2, 1, 'LangGraph 备忘', 'LangGraph 状态图适合构建可控循环工作流。', 'manual', '手动');
        """
    )
    conn.commit()
    conn.close()
    return path


def test_full_api_sse_and_legacy_import(tmp_path: Path):
    mock = MockLLMClient()
    app = create_app(data_dir=tmp_path / "app_data", llm_client=mock)

    with TestClient(app) as client:
        # 1. 健康检查
        r = client.get("/api/health")
        assert r.status_code == 200
        assert r.json()["ready"] is True

        # 2. 只读迁移旧版知库（含 API Key 自动同步）
        legacy_db = _create_fake_legacy_kb(tmp_path / "personal_kb.db")
        r_imp = client.post("/api/import/legacy-kb", json={"db_path": str(legacy_db), "import_keys": True})
        assert r_imp.status_code == 200
        assert r_imp.json()["imported_notes"] == 2
        assert "deepseek_api_key" in r_imp.json()["keys_imported"]

        # 重复导入应自动去重跳过
        r_imp2 = client.post("/api/import/legacy-kb", json={"db_path": str(legacy_db), "import_keys": False})
        assert r_imp2.json()["imported_notes"] == 0
        assert r_imp2.json()["skipped_duplicates"] == 2

        # 3. Markdown 按分隔符导入
        md_resp = client.post(
            "/api/notes/import-md",
            json={
                "filename": "学习心得.md",
                "split_mode": "separator",
                "separator": "===QA_SEP===",
                "text": "Q: Prompt Caching 怎么用\nA: 把全局图谱地图锁死在静态前缀以命中缓存。\n===QA_SEP===\nQ: RAG 精排\nA: 用 bge-m3 粗排再用 Rerank 精排。",
                "tags": ["学习"],
            },
        )
        assert md_resp.status_code == 200
        assert md_resp.json()["imported"] == 2
        assert md_resp.json()["pending_count"] == 4

        # 4. 触发 SSE 增量「整理」
        org_resp = client.post("/api/organize/stream", json={})
        assert org_resp.status_code == 200
        org_events = _parse_sse_text(org_resp.text)
        evt_names = [e for e, _ in org_events]
        assert "start" in evt_names and "complete" in evt_names
        comp = next(p for e, p in org_events if e == "complete")
        assert comp["processed_notes"] == 4
        assert comp["graph_stats"]["nodes"] >= 3

        # 5. 查询图谱 + 点击节点反查关联笔记 + 导出 Graphify JSON
        g_resp = client.get("/api/graph")
        assert g_resp.status_code == 200
        g_data = g_resp.json()
        assert len(g_data["nodes"]) >= 3
        first_nid = g_data["nodes"][0]["id"]
        nd_resp = client.get(f"/api/graph/nodes/{first_nid}")
        assert nd_resp.status_code == 200
        assert len(nd_resp.json()["notes"]) >= 1

        exp_resp = client.get("/api/graph/export")
        assert exp_resp.status_code == 200
        assert len(exp_resp.json()["nodes"]) == len(g_data["nodes"])

        # 6. 主页 SSE 混合问答（KG + RAG + 上下文记忆）
        chat_resp = client.post(
            "/api/chat/stream",
            json={"query": "结合我的笔记讲讲 LangGraph 和 Prompt Caching 怎么配合？", "enable_kg": True, "enable_rag": True},
        )
        assert chat_resp.status_code == 200
        chat_events = _parse_sse_text(chat_resp.text)
        c_names = [e for e, _ in chat_events]
        assert "references" in c_names and "delta" in c_names and "done" in c_names
        done_payload = next(p for e, p in chat_events if e == "done")
        asst_msg_id = done_payload["assistant_msg_id"]

        # 7. 对话回复一键「📌 拾取成笔记」回流待整理池
        pick_resp = client.post(
            f"/api/messages/{asst_msg_id}/pick-note",
            json={"title": "对话拾取：混合架构总结", "tags": ["精选"]},
        )
        assert pick_resp.status_code == 200
        assert pick_resp.json()["pending_count"] == 1
        picked_note_id = pick_resp.json()["note"]["id"]

        # 8. 删除笔记接口验证
        del_resp = client.delete(f"/api/notes/{picked_note_id}")
        assert del_resp.status_code == 200
        assert del_resp.json()["pending_count"] == 0

        # 9. 验证操作日志 log.txt 已正确记录时间戳与核心操作名（且绝不泄漏密钥明文）
        log_file = tmp_path / "log.txt"
        assert log_file.is_file()
        log_text = log_file.read_text(encoding="utf-8")
        for expected_op in ("[迁移旧版知库]", "[导入文档笔记]", "[触发增量整理]", "[完成增量整理]", "[查看图谱节点]", "[导出知识图谱]", "[发起混合问答]", "[完成混合问答]", "[拾取回答成笔记]", "[删除笔记]"):
            assert expected_op in log_text
        assert "legacy-ds-key" not in log_text
