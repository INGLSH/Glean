"""朝花夕拾 · FastAPI 后端应用（REST API + SSE 实时流 + 静态资源托管 + lifespan 预加载）。"""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .chat_agent import ChatAgentService
from .clients import CloudLLMClient
from .config import APP_NAME, APP_VERSION, DEFAULT_DATA_DIR, LEGACY_KB_DB_CANDIDATE, STATIC_DIR
from .db import Database
from .graph_store import GraphStore
from .importer import import_legacy_personal_kb, parse_markdown_to_notes
from .oplog import OperationLogger
from .organize_agent import OrganizeAgentService
from .schemas import (
    ChatStreamRequest,
    ImportLegacyKbRequest,
    ImportMarkdownRequest,
    NotebookCreate,
    NotebookUpdate,
    NoteCreate,
    NoteUpdate,
    OrganizeRequest,
    PickNoteRequest,
    SessionCreate,
    SessionUpdate,
    SettingsUpdate,
    TestKeysRequest,
)
from .vector_store import VectorStore


def sse_encode(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


class AppRuntime:
    """集中持有数据库、双内存索引、图谱引擎、双 LangGraph Agent 服务与操作日志，方便测试隔离。"""

    def __init__(
        self,
        data_dir: Path | None = None,
        llm_client: CloudLLMClient | None = None,
        log_path: Path | None = None,
    ) -> None:
        t0 = time.perf_counter()
        self.data_dir = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
        self.oplog = OperationLogger(log_path or (self.data_dir.parent / "log.txt"))
        self.db = Database(self.data_dir)
        self.vector_store = VectorStore()
        self.graph_store = GraphStore(self.db, self.vector_store)
        self.llm_client = llm_client or CloudLLMClient()

        vec_stats = self.vector_store.load_from_db(self.db)
        graph_stats = self.graph_store.load_from_db()

        self.organize_service = OrganizeAgentService(
            db=self.db,
            vector_store=self.vector_store,
            graph_store=self.graph_store,
            llm_client=self.llm_client,
        )
        self.chat_service = ChatAgentService(
            db=self.db,
            vector_store=self.vector_store,
            graph_store=self.graph_store,
            llm_client=self.llm_client,
        )
        self.init_ms = int((time.perf_counter() - t0) * 1000)
        self.init_stats = {**vec_stats, **graph_stats, "init_ms": self.init_ms}

    def close(self) -> None:
        self.chat_service.close()


def create_app(
    data_dir: Path | None = None,
    llm_client: CloudLLMClient | None = None,
    log_path: Path | None = None,
) -> FastAPI:
    runtime_holder: dict[str, AppRuntime] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        rt = AppRuntime(data_dir=data_dir, llm_client=llm_client, log_path=log_path)
        runtime_holder["rt"] = rt
        app.state.runtime = rt
        try:
            yield
        finally:
            rt.close()

    app = FastAPI(title=APP_NAME, version=APP_VERSION, lifespan=lifespan)

    def get_rt() -> AppRuntime:
        return runtime_holder["rt"]

    # ---------------- 健康检查与配置 ----------------
    @app.get("/api/health")
    def api_health() -> dict[str, Any]:
        rt = get_rt()
        settings = rt.db.get_settings()
        stats = rt.db.get_overview_stats()
        last_org_raw = rt.db.get_global_meta("last_organize_stats_json", "")
        last_org = json.loads(last_org_raw) if last_org_raw else None
        return {
            "ready": True,
            "app": APP_NAME,
            "version": APP_VERSION,
            "data_dir": str(rt.data_dir),
            "init_ms": rt.init_ms,
            "stats": stats,
            "vectors": rt.vector_store.counts(),
            "has_deepseek_key": bool(settings.get("deepseek_api_key", "").strip()),
            "has_siliconflow_key": bool(settings.get("siliconflow_api_key", "").strip()),
            "deepseek_model": settings.get("deepseek_model", "deepseek-chat"),
            "organize_running": rt.organize_service.is_running,
            "last_organize_stats": last_org,
            "legacy_kb_exists": LEGACY_KB_DB_CANDIDATE.is_file(),
            "legacy_kb_path": str(LEGACY_KB_DB_CANDIDATE),
        }

    @app.get("/api/settings")
    def api_get_settings() -> dict[str, Any]:
        return {"settings": get_rt().db.get_settings()}

    @app.post("/api/settings")
    def api_save_settings(req: SettingsUpdate) -> dict[str, Any]:
        rt = get_rt()
        saved = rt.db.save_settings(req.settings)
        # 仅记录修改的字段名（脱敏，绝不落盘明文密钥）
        changed_keys = sorted(str(k) for k in req.settings.keys())
        rt.oplog.record("保存系统设置", f"更新项={','.join(changed_keys)}")
        return {"ok": True, "settings": saved, "message": "设置已保存"}

    @app.post("/api/settings/test")
    async def api_test_keys(req: TestKeysRequest) -> dict[str, Any]:
        rt = get_rt()
        merged = dict(rt.db.get_settings())
        for k, v in req.model_dump(exclude_none=True).items():
            merged[k] = str(v).strip()
        res = await rt.llm_client.test_connectivity(merged)
        rt.oplog.record("测试API连通性", f"DeepSeek={res.get('deepseek_ok')} | SiliconFlow={res.get('silicon_ok')}")
        return res

    @app.post("/api/import/legacy-kb")
    def api_import_legacy_kb(req: ImportLegacyKbRequest) -> dict[str, Any]:
        rt = get_rt()
        try:
            res = import_legacy_personal_kb(rt.db, legacy_db_path=req.db_path, import_keys=req.import_keys)
            rt.oplog.record("迁移旧版知库", f"导入笔记={res.get('imported_notes')} | 跳过重复={res.get('skipped_duplicates')}")
            return res
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"导入失败：{exc}") from exc

    # ---------------- 笔记本 ----------------
    @app.get("/api/tags")
    def api_list_tags(include_default: bool = Query(default=True)) -> dict[str, Any]:
        return {"items": get_rt().db.list_all_tags(include_default=include_default)}

    @app.get("/api/notebooks")
    def api_list_notebooks() -> dict[str, Any]:
        return {"items": get_rt().db.list_notebooks()}

    @app.post("/api/notebooks")
    def api_create_notebook(req: NotebookCreate) -> dict[str, Any]:
        rt = get_rt()
        try:
            item = rt.db.create_notebook(req.name, req.description, req.color)
            rt.oplog.record("新建笔记本", f"名称={item['name']}")
            return {"ok": True, "item": item}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.put("/api/notebooks/{notebook_id}")
    def api_update_notebook(notebook_id: int, req: NotebookUpdate) -> dict[str, Any]:
        rt = get_rt()
        try:
            item = rt.db.update_notebook(notebook_id, req.name, req.description, req.color)
            rt.oplog.record("修改笔记本", f"id={notebook_id} | 名称={item['name']}")
            return {"ok": True, "item": item}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/notebooks/{notebook_id}")
    def api_delete_notebook(notebook_id: int) -> dict[str, Any]:
        rt = get_rt()
        try:
            rt.db.delete_notebook(notebook_id)
            rt.oplog.record("删除笔记本", f"id={notebook_id}")
            return {"ok": True}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ---------------- 笔记与待整理池 ----------------
    @app.get("/api/notes")
    def api_list_notes(
        notebook_id: int | None = Query(default=None),
        status: str | None = Query(default=None),
        tag: str | None = Query(default=None),
        q: str = Query(default=""),
        limit: int = Query(default=300, ge=1, le=1000),
    ) -> dict[str, Any]:
        rt = get_rt()
        items = rt.db.list_notes(notebook_id=notebook_id, status=status, tag=tag, q=q, limit=limit)
        return {"items": items, "pending_count": rt.db.get_pending_count()}

    @app.get("/api/notes/pending-count")
    def api_pending_count() -> dict[str, int]:
        return {"pending_count": get_rt().db.get_pending_count()}

    @app.get("/api/notes/{note_id}")
    def api_get_note(note_id: int) -> dict[str, Any]:
        note = get_rt().db.get_note(note_id)
        if not note:
            raise HTTPException(status_code=404, detail="笔记不存在")
        return {"item": note}

    @app.post("/api/notes")
    def api_create_note(req: NoteCreate) -> dict[str, Any]:
        rt = get_rt()
        try:
            item, created = rt.db.create_note(
                content=req.content,
                title=req.title,
                notebook_id=req.notebook_id,
                tags=req.tags,
                source_type=req.source_type,
                source_name=req.source_name,
            )
            rt.oplog.record(
                "新增笔记",
                f"id={item['id']} | 笔记本={item['notebook_name']} | 标题={item['title'] or '无标题'} | 标签={','.join(item['tags'])}",
            )
            return {"ok": True, "created": created, "item": item, "pending_count": rt.db.get_pending_count()}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.put("/api/notes/{note_id}")
    def api_update_note(note_id: int, req: NoteUpdate) -> dict[str, Any]:
        rt = get_rt()
        try:
            item = rt.db.update_note(
                note_id=note_id,
                title=req.title,
                content=req.content,
                notebook_id=req.notebook_id,
                tags=req.tags,
            )
            rt.oplog.record("编辑笔记", f"id={note_id} | 标题={item['title'] or '无标题'} | 状态={item['sync_status']}")
            return {"ok": True, "item": item, "pending_count": rt.db.get_pending_count()}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/notes/{note_id}")
    def api_delete_note(note_id: int) -> dict[str, Any]:
        """删除笔记：零 Token 即时精准清理该篇切片、图谱边与 0 来源孤儿节点，并刷新社区与全局地图。"""
        rt = get_rt()
        kg_rm = rt.graph_store.rollback_note_provenance(note_id)
        deleted, removed_cids = rt.db.delete_note(note_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="笔记不存在")
        rt.vector_store.remove_chunks(removed_cids)
        if kg_rm["removed_edges"] > 0 or kg_rm["removed_nodes"] > 0:
            rt.graph_store.recompute_communities_and_global_map()
        rt.oplog.record(
            "删除笔记",
            f"id={note_id} | 清理切片={len(removed_cids)} | 清理边={kg_rm['removed_edges']} | 清理孤儿节点={kg_rm['removed_nodes']}",
        )
        return {
            "ok": True,
            "removed_chunks": len(removed_cids),
            "removed_edges": kg_rm["removed_edges"],
            "removed_nodes": kg_rm["removed_nodes"],
            "pending_count": rt.db.get_pending_count(),
        }

    @app.post("/api/notes/import-md")
    def api_import_md(req: ImportMarkdownRequest) -> dict[str, Any]:
        rt = get_rt()
        parsed = parse_markdown_to_notes(
            text=req.text,
            filename=req.filename,
            split_mode=req.split_mode,
            separator=req.separator,
        )
        if not parsed:
            raise HTTPException(status_code=400, detail="文件内容为空，未解析到有效笔记")
        imported = 0
        skipped = 0
        created_ids: list[int] = []
        for p in parsed:
            note, created = rt.db.create_note(
                content=p["content"],
                title=p["title"],
                notebook_id=req.notebook_id,
                tags=req.tags,
                source_type="file",
                source_name=req.filename,
                dedup_hash=True,
            )
            if created:
                imported += 1
                created_ids.append(int(note["id"]))
            else:
                skipped += 1
        rt.oplog.record("导入文档笔记", f"文件={req.filename} | 拆分={req.split_mode} | 新增={imported} | 跳过重复={skipped}")
        return {
            "ok": True,
            "imported": imported,
            "skipped": skipped,
            "note_ids": created_ids,
            "pending_count": rt.db.get_pending_count(),
            "message": f"已导入 {imported} 篇待整理笔记" + (f"（跳过重复 {skipped} 篇）" if skipped else ""),
        }

    # ---------------- 增量「整理」Agent ----------------
    @app.get("/api/organize/status")
    def api_organize_status() -> dict[str, Any]:
        rt = get_rt()
        raw = rt.db.get_global_meta("last_organize_stats_json", "")
        return {
            "running": rt.organize_service.is_running,
            "pending_count": rt.db.get_pending_count(),
            "last_stats": json.loads(raw) if raw else None,
        }

    @app.post("/api/organize/stream")
    async def api_organize_stream(req: OrganizeRequest | None = None) -> StreamingResponse:
        rt = get_rt()
        note_ids = req.note_ids if req else None
        rt.oplog.record("触发增量整理", f"指定笔记={note_ids if note_ids else '全部待整理'} | 当前待整理={rt.db.get_pending_count()}")

        async def _gen() -> AsyncIterator[str]:
            async for evt, payload in rt.organize_service.run_organize_stream(note_ids=note_ids):
                if evt == "complete":
                    rt.oplog.record(
                        "完成增量整理",
                        f"处理={payload.get('processed_notes', 0)}篇 | +{payload.get('chunks_added', 0)}切片 | "
                        f"+{payload.get('new_nodes', 0)}新实体(复用{payload.get('reused_nodes', 0)}) | "
                        f"+{payload.get('new_edges', 0)}边 | 耗时={payload.get('elapsed_ms', 0)}ms",
                    )
                elif evt == "error":
                    rt.oplog.record("增量整理失败", str(payload.get("message", "")))
                yield sse_encode(evt, payload)

        return StreamingResponse(
            _gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # ---------------- 知识图谱 ----------------
    @app.get("/api/graph")
    def api_get_graph(
        notebook_id: int | None = Query(default=None),
        community_id: int | None = Query(default=None),
        confidence: str | None = Query(default=None),
        q: str = Query(default=""),
    ) -> dict[str, Any]:
        return get_rt().graph_store.get_graph_payload(
            notebook_id=notebook_id,
            community_id=community_id,
            confidence=confidence,
            q=q,
        )

    @app.get("/api/graph/nodes/{node_id}")
    def api_get_node_detail(node_id: str) -> dict[str, Any]:
        rt = get_rt()
        detail = rt.db.get_node_detail(node_id)
        if not detail:
            raise HTTPException(status_code=404, detail="找不到该图谱节点")
        rt.oplog.record("查看图谱节点", f"节点={detail['node']['name']} | 关联笔记={len(detail['notes'])}篇")
        return detail

    @app.get("/api/graph/export")
    def api_export_graph() -> JSONResponse:
        rt = get_rt()
        data = rt.graph_store.export_graphify_json()
        rt.oplog.record("导出知识图谱", f"节点={len(data['nodes'])} | 边={len(data['links'])}")
        return JSONResponse(
            content=data,
            headers={"Content-Disposition": 'attachment; filename="zhaohua_xishi_graph.json"'},
        )

    # ---------------- 会话与混合问答 ----------------
    @app.get("/api/sessions")
    def api_list_sessions() -> dict[str, Any]:
        return {"items": get_rt().db.list_sessions()}

    @app.post("/api/sessions")
    def api_create_session(req: SessionCreate) -> dict[str, Any]:
        rt = get_rt()
        item = rt.db.create_session(req.title)
        rt.oplog.record("新建对话", f"会话#{item['id']} | 标题={item['title']}")
        return {"ok": True, "item": item}

    @app.put("/api/sessions/{session_id}")
    def api_rename_session(session_id: int, req: SessionUpdate) -> dict[str, Any]:
        rt = get_rt()
        try:
            rt.db.rename_session(session_id, req.title)
            rt.oplog.record("重命名对话", f"会话#{session_id} | 新标题={req.title}")
            return {"ok": True}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/sessions/{session_id}")
    def api_delete_session(session_id: int) -> dict[str, Any]:
        rt = get_rt()
        rt.db.delete_session(session_id)
        rt.oplog.record("删除对话", f"会话#{session_id}")
        return {"ok": True}

    @app.get("/api/sessions/{session_id}/messages")
    def api_list_messages(session_id: int) -> dict[str, Any]:
        rt = get_rt()
        sess = rt.db.get_session(session_id)
        if not sess:
            raise HTTPException(status_code=404, detail="会话不存在")
        return {
            "session": sess,
            "items": rt.db.list_messages(session_id),
        }

    @app.post("/api/chat/stream")
    async def api_chat_stream(req: ChatStreamRequest) -> StreamingResponse:
        rt = get_rt()
        rt.oplog.record(
            "发起混合问答",
            f"会话={req.session_id or '新会话'} | 图谱={req.enable_kg} RAG={req.enable_rag} 改写={req.enable_query_rewrite} | 提问={req.query[:60]}",
        )

        async def _gen() -> AsyncIterator[str]:
            async for evt, payload in rt.chat_service.run_chat_stream(
                query=req.query,
                session_id=req.session_id,
                notebook_ids=req.notebook_ids,
                enable_kg=req.enable_kg,
                enable_rag=req.enable_rag,
                enable_query_rewrite=req.enable_query_rewrite,
            ):
                if evt == "done":
                    m = payload.get("meta") or {}
                    rt.oplog.record(
                        "完成混合问答",
                        f"会话#{payload.get('session_id')} | 图谱={m.get('kg_edge_hits', 0)}边 RAG={m.get('rag_hits', 0)}段 | "
                        f"缓存命中率={m.get('cache_hit_rate', 0)}%",
                    )
                elif evt == "error":
                    rt.oplog.record("混合问答失败", str(payload.get("message", "")))
                yield sse_encode(evt, payload)

        return StreamingResponse(
            _gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/messages/{msg_id}/pick-note")
    def api_pick_message_as_note(msg_id: int, req: PickNoteRequest) -> dict[str, Any]:
        """将精彩 AI 回复一键拾取为「待整理」笔记，等待用户点击「✨ 整理」后增量入图入库。"""
        rt = get_rt()
        msg, prev_q = rt.db.get_message_with_prev_user(msg_id)
        if not msg:
            raise HTTPException(status_code=404, detail="找不到该条消息")
        title = (req.title if req.title is not None else prev_q).strip()[:200]
        content = (req.content if req.content is not None else msg["content"]).strip()
        if not content:
            raise HTTPException(status_code=400, detail="拾取内容不能为空")
        note, created = rt.db.create_note(
            content=content,
            title=title,
            notebook_id=req.notebook_id,
            tags=list(dict.fromkeys(["对话拾取"] + list(req.tags))),
            source_type="chat_pick",
            source_name=f"对话消息 #{msg_id}",
            dedup_hash=False,
        )
        rt.db.set_message_picked_note(msg_id, int(note["id"]))
        rt.oplog.record("拾取回答成笔记", f"消息#{msg_id} -> 笔记#{note['id']} | 标题={note['title'] or '无标题'}")
        return {
            "ok": True,
            "created": created,
            "note": note,
            "pending_count": rt.db.get_pending_count(),
            "message": f"已拾取至《{note['notebook_name']}》（待整理），点击「✨ 整理」即可纳入知识图谱与知识库",
        }

    # ---------------- 静态前端 ----------------
    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def serve_index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return app
