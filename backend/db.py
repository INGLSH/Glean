"""朝花夕拾 · SQLite 统一持久化层（10 张核心表 + 线程安全 WAL）。"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import DEFAULT_SETTINGS, ENV_FALLBACK_KEYS, NOTEBOOK_PALETTE, load_dotenv_map


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def compute_content_hash(title: str, content: str) -> str:
    return hashlib.md5(f"{title.strip()}\n{content.strip()}".encode("utf-8")).hexdigest()


class Database:
    """单目录 SQLite 数据库管理器，覆盖笔记、切片、知识图谱、全局地图与会话历史。"""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "zhaohua_xishi.db"
        self.memory_db_path = self.data_dir / "langgraph_memory.db"
        self._lock = threading.RLock()
        self._dotenv = load_dotenv_map(self.data_dir.parent)
        self.init_schema()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        return conn

    def init_schema(self) -> None:
        with self._lock:
            conn = self.connect()
            try:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS settings (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS notebooks (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        name TEXT NOT NULL UNIQUE,
                        description TEXT NOT NULL DEFAULT '',
                        color TEXT NOT NULL DEFAULT '#1F5663',
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS notes (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        notebook_id INTEGER NOT NULL,
                        title TEXT NOT NULL DEFAULT '',
                        content TEXT NOT NULL,
                        tags_json TEXT NOT NULL DEFAULT '[]',
                        content_hash TEXT NOT NULL,
                        source_type TEXT NOT NULL DEFAULT 'manual',
                        source_name TEXT NOT NULL DEFAULT '',
                        sync_status TEXT NOT NULL DEFAULT 'pending',
                        last_organized_at TEXT NOT NULL DEFAULT '',
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        FOREIGN KEY (notebook_id) REFERENCES notebooks(id) ON DELETE RESTRICT
                    );
                    CREATE INDEX IF NOT EXISTS idx_notes_status ON notes(sync_status);
                    CREATE INDEX IF NOT EXISTS idx_notes_notebook ON notes(notebook_id);
                    CREATE INDEX IF NOT EXISTS idx_notes_hash ON notes(content_hash);

                    CREATE TABLE IF NOT EXISTS kb_chunks (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        note_id INTEGER NOT NULL,
                        notebook_id INTEGER NOT NULL,
                        chunk_index INTEGER NOT NULL DEFAULT 0,
                        title TEXT NOT NULL DEFAULT '',
                        content TEXT NOT NULL,
                        content_hash TEXT NOT NULL,
                        embedding BLOB,
                        embedding_dim INTEGER NOT NULL DEFAULT 0,
                        created_at TEXT NOT NULL,
                        FOREIGN KEY (note_id) REFERENCES notes(id) ON DELETE CASCADE,
                        FOREIGN KEY (notebook_id) REFERENCES notebooks(id) ON DELETE CASCADE
                    );
                    CREATE INDEX IF NOT EXISTS idx_chunks_note ON kb_chunks(note_id);
                    CREATE INDEX IF NOT EXISTS idx_chunks_notebook ON kb_chunks(notebook_id);

                    CREATE TABLE IF NOT EXISTS kg_nodes (
                        id TEXT PRIMARY KEY,
                        name TEXT NOT NULL UNIQUE,
                        entity_type TEXT NOT NULL DEFAULT 'concept',
                        summary TEXT NOT NULL DEFAULT '',
                        aliases_json TEXT NOT NULL DEFAULT '[]',
                        community_id INTEGER NOT NULL DEFAULT -1,
                        degree INTEGER NOT NULL DEFAULT 0,
                        embedding BLOB,
                        embedding_dim INTEGER NOT NULL DEFAULT 0,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_kg_nodes_comm ON kg_nodes(community_id);

                    CREATE TABLE IF NOT EXISTS kg_node_sources (
                        node_id TEXT NOT NULL,
                        note_id INTEGER NOT NULL,
                        excerpt TEXT NOT NULL DEFAULT '',
                        created_at TEXT NOT NULL,
                        PRIMARY KEY (node_id, note_id),
                        FOREIGN KEY (node_id) REFERENCES kg_nodes(id) ON DELETE CASCADE,
                        FOREIGN KEY (note_id) REFERENCES notes(id) ON DELETE CASCADE
                    );
                    CREATE INDEX IF NOT EXISTS idx_kg_sources_note ON kg_node_sources(note_id);

                    CREATE TABLE IF NOT EXISTS kg_edges (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        source_id TEXT NOT NULL,
                        target_id TEXT NOT NULL,
                        relation TEXT NOT NULL,
                        confidence TEXT NOT NULL DEFAULT 'EXTRACTED',
                        evidence TEXT NOT NULL DEFAULT '',
                        weight REAL NOT NULL DEFAULT 1.0,
                        source_note_id INTEGER NOT NULL,
                        created_at TEXT NOT NULL,
                        FOREIGN KEY (source_id) REFERENCES kg_nodes(id) ON DELETE CASCADE,
                        FOREIGN KEY (target_id) REFERENCES kg_nodes(id) ON DELETE CASCADE,
                        FOREIGN KEY (source_note_id) REFERENCES notes(id) ON DELETE CASCADE
                    );
                    CREATE INDEX IF NOT EXISTS idx_kg_edges_source ON kg_edges(source_id);
                    CREATE INDEX IF NOT EXISTS idx_kg_edges_target ON kg_edges(target_id);
                    CREATE INDEX IF NOT EXISTS idx_kg_edges_note ON kg_edges(source_note_id);

                    CREATE TABLE IF NOT EXISTS kg_communities (
                        community_id INTEGER PRIMARY KEY,
                        label TEXT NOT NULL,
                        summary TEXT NOT NULL DEFAULT '',
                        node_count INTEGER NOT NULL DEFAULT 0,
                        top_nodes_json TEXT NOT NULL DEFAULT '[]',
                        updated_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS kg_global_meta (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS chat_sessions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        title TEXT NOT NULL DEFAULT '新对话',
                        rolling_summary TEXT NOT NULL DEFAULT '',
                        summarized_up_to_msg_id INTEGER NOT NULL DEFAULT 0,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS chat_messages (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        session_id INTEGER NOT NULL,
                        role TEXT NOT NULL,
                        content TEXT NOT NULL,
                        reasoning TEXT NOT NULL DEFAULT '',
                        kg_context_json TEXT NOT NULL DEFAULT '{}',
                        rag_refs_json TEXT NOT NULL DEFAULT '[]',
                        meta_json TEXT NOT NULL DEFAULT '{}',
                        picked_note_id INTEGER,
                        created_at TEXT NOT NULL,
                        FOREIGN KEY (session_id) REFERENCES chat_sessions(id) ON DELETE CASCADE
                    );
                    CREATE INDEX IF NOT EXISTS idx_chat_msgs_session ON chat_messages(session_id, id);
                    """
                )

                for k, v in DEFAULT_SETTINGS.items():
                    conn.execute("INSERT OR IGNORE INTO settings(key, value) VALUES (?, ?)", (k, v))

                nb_count = conn.execute("SELECT COUNT(*) FROM notebooks").fetchone()[0]
                if nb_count == 0:
                    ts = now_str()
                    conn.execute(
                        "INSERT INTO notebooks (name, description, color, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                        ("随手记", "默认灵感与心得收件箱，随时记录，待点击整理后沉淀进知识图谱与知识库。", NOTEBOOK_PALETTE[0], ts, ts),
                    )
                conn.commit()
            finally:
                conn.close()

    # ---------------- 设置 ----------------
    def get_settings(self) -> dict[str, str]:
        with self._lock:
            conn = self.connect()
            try:
                rows = conn.execute("SELECT key, value FROM settings").fetchall()
            finally:
                conn.close()
        res = dict(DEFAULT_SETTINGS)
        for r in rows:
            res[r["key"]] = r["value"]
        # 环境变量 / .env 兜底
        import os

        for setting_key, env_key in ENV_FALLBACK_KEYS.items():
            if not res.get(setting_key, "").strip():
                fallback = os.environ.get(env_key, "") or self._dotenv.get(env_key, "")
                if fallback.strip():
                    res[setting_key] = fallback.strip()
        return res

    def save_settings(self, updates: dict[str, Any]) -> dict[str, str]:
        with self._lock:
            conn = self.connect()
            try:
                for k, v in updates.items():
                    if k not in DEFAULT_SETTINGS or v is None:
                        continue
                    if isinstance(v, bool):
                        sval = "true" if v else "false"
                    else:
                        sval = str(v).strip()
                    conn.execute("INSERT OR REPLACE INTO settings(key, value) VALUES (?, ?)", (k, sval))
                conn.commit()
            finally:
                conn.close()
        return self.get_settings()

    # ---------------- 笔记本 ----------------
    def get_default_notebook_id(self) -> int:
        with self._lock:
            conn = self.connect()
            try:
                row = conn.execute("SELECT id FROM notebooks ORDER BY id ASC LIMIT 1").fetchone()
                if row:
                    return int(row["id"])
                ts = now_str()
                cur = conn.execute(
                    "INSERT INTO notebooks (name, description, color, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                    ("随手记", "默认灵感收件箱", NOTEBOOK_PALETTE[0], ts, ts),
                )
                conn.commit()
                return int(cur.lastrowid)
            finally:
                conn.close()

    def list_notebooks(self) -> list[dict[str, Any]]:
        with self._lock:
            conn = self.connect()
            try:
                rows = conn.execute(
                    """
                    SELECT b.id, b.name, b.description, b.color, b.created_at, b.updated_at,
                           COUNT(n.id) AS note_count,
                           SUM(CASE WHEN n.sync_status IN ('pending', 'dirty') THEN 1 ELSE 0 END) AS pending_count
                    FROM notebooks b
                    LEFT JOIN notes n ON n.notebook_id = b.id
                    GROUP BY b.id
                    ORDER BY b.id ASC
                    """
                ).fetchall()
            finally:
                conn.close()
        items = []
        for r in rows:
            d = dict(r)
            d["pending_count"] = int(d["pending_count"] or 0)
            items.append(d)
        return items

    def create_notebook(self, name: str, description: str = "", color: str = "") -> dict[str, Any]:
        clean_name = name.strip()[:60]
        if not clean_name:
            raise ValueError("笔记本名称不能为空")
        ts = now_str()
        with self._lock:
            conn = self.connect()
            try:
                cnt = conn.execute("SELECT COUNT(*) FROM notebooks").fetchone()[0]
                chosen_color = color.strip() or NOTEBOOK_PALETTE[cnt % len(NOTEBOOK_PALETTE)]
                cur = conn.execute(
                    "INSERT INTO notebooks (name, description, color, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                    (clean_name, description.strip()[:300], chosen_color, ts, ts),
                )
                nid = int(cur.lastrowid)
                conn.commit()
            except sqlite3.IntegrityError as exc:
                raise ValueError(f"已存在名为「{clean_name}」的笔记本") from exc
            finally:
                conn.close()
        return {"id": nid, "name": clean_name, "description": description.strip(), "color": chosen_color, "created_at": ts, "updated_at": ts, "note_count": 0, "pending_count": 0}

    def get_or_create_notebook_by_name(self, name: str, description: str = "") -> int:
        clean_name = name.strip()[:60] or "随手记"
        with self._lock:
            conn = self.connect()
            try:
                row = conn.execute("SELECT id FROM notebooks WHERE name = ?", (clean_name,)).fetchone()
                if row:
                    return int(row["id"])
            finally:
                conn.close()
        nb = self.create_notebook(clean_name, description=description)
        return int(nb["id"])

    def update_notebook(self, notebook_id: int, name: str, description: str = "", color: str = "#1F5663") -> dict[str, Any]:
        clean_name = name.strip()[:60]
        if not clean_name:
            raise ValueError("笔记本名称不能为空")
        ts = now_str()
        with self._lock:
            conn = self.connect()
            try:
                row = conn.execute("SELECT id FROM notebooks WHERE id = ?", (notebook_id,)).fetchone()
                if not row:
                    raise KeyError("笔记本不存在")
                conn.execute(
                    "UPDATE notebooks SET name=?, description=?, color=?, updated_at=? WHERE id=?",
                    (clean_name, description.strip()[:300], color.strip() or "#1F5663", ts, notebook_id),
                )
                conn.commit()
            except sqlite3.IntegrityError as exc:
                raise ValueError(f"已存在名为「{clean_name}」的笔记本") from exc
            finally:
                conn.close()
        return {"id": notebook_id, "name": clean_name, "description": description.strip(), "color": color, "updated_at": ts}

    def delete_notebook(self, notebook_id: int) -> None:
        with self._lock:
            conn = self.connect()
            try:
                all_nbs = conn.execute("SELECT id FROM notebooks ORDER BY id ASC").fetchall()
                if len(all_nbs) <= 1:
                    raise ValueError("至少需要保留一个笔记本")
                fallback_id = next((int(r["id"]) for r in all_nbs if int(r["id"]) != notebook_id), None)
                if fallback_id is None:
                    raise KeyError("笔记本不存在")
                # 先把该笔记本下的笔记迁移到默认保留笔记本，避免误删用户笔记
                conn.execute("UPDATE notes SET notebook_id = ?, updated_at = ? WHERE notebook_id = ?", (fallback_id, now_str(), notebook_id))
                conn.execute("UPDATE kb_chunks SET notebook_id = ? WHERE notebook_id = ?", (fallback_id, notebook_id))
                conn.execute("DELETE FROM notebooks WHERE id = ?", (notebook_id,))
                conn.commit()
            finally:
                conn.close()

    # ---------------- 笔记 CRUD ----------------
    def _row_to_note(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["tags"] = json.loads(d.pop("tags_json", "[]") or "[]")
        return d

    def create_note(
        self,
        content: str,
        title: str = "",
        notebook_id: int | None = None,
        tags: list[str] | None = None,
        source_type: str = "manual",
        source_name: str = "",
        dedup_hash: bool = False,
    ) -> tuple[dict[str, Any], bool]:
        """创建待整理笔记。返回 (note_dict, created_flag)。"""
        clean_content = content.strip()
        if not clean_content:
            raise ValueError("笔记内容不能为空")
        clean_title = title.strip()[:300]
        nb_id = notebook_id or self.get_default_notebook_id()
        clean_tags = [str(t).strip().lstrip("#")[:30] for t in (tags or []) if str(t).strip()]
        clean_tags = list(dict.fromkeys(clean_tags))[:8]
        chash = compute_content_hash(clean_title, clean_content)
        ts = now_str()

        with self._lock:
            conn = self.connect()
            try:
                nb_row = conn.execute("SELECT id, name, color FROM notebooks WHERE id = ?", (nb_id,)).fetchone()
                if not nb_row:
                    nb_id = self.get_default_notebook_id()
                    nb_row = conn.execute("SELECT id, name, color FROM notebooks WHERE id = ?", (nb_id,)).fetchone()

                if dedup_hash:
                    dup = conn.execute(
                        """
                        SELECT n.*, b.name AS notebook_name, b.color AS notebook_color
                        FROM notes n JOIN notebooks b ON b.id = n.notebook_id
                        WHERE n.content_hash = ? LIMIT 1
                        """,
                        (chash,),
                    ).fetchone()
                    if dup:
                        return self._row_to_note(dup), False

                cur = conn.execute(
                    """
                    INSERT INTO notes
                    (notebook_id, title, content, tags_json, content_hash, source_type, source_name, sync_status, last_organized_at, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', '', ?, ?)
                    """,
                    (
                        nb_id,
                        clean_title,
                        clean_content,
                        json.dumps(clean_tags, ensure_ascii=False),
                        chash,
                        source_type,
                        source_name[:200],
                        ts,
                        ts,
                    ),
                )
                nid = int(cur.lastrowid)
                conn.commit()
                row = conn.execute(
                    """
                    SELECT n.*, b.name AS notebook_name, b.color AS notebook_color,
                           0 AS chunk_count, 0 AS entity_count
                    FROM notes n JOIN notebooks b ON b.id = n.notebook_id
                    WHERE n.id = ?
                    """,
                    (nid,),
                ).fetchone()
            finally:
                conn.close()
        return self._row_to_note(row), True

    def get_note(self, note_id: int) -> dict[str, Any] | None:
        with self._lock:
            conn = self.connect()
            try:
                row = conn.execute(
                    """
                    SELECT n.*, b.name AS notebook_name, b.color AS notebook_color,
                           (SELECT COUNT(*) FROM kb_chunks c WHERE c.note_id = n.id) AS chunk_count,
                           (SELECT COUNT(*) FROM kg_node_sources s WHERE s.note_id = n.id) AS entity_count
                    FROM notes n JOIN notebooks b ON b.id = n.notebook_id
                    WHERE n.id = ?
                    """,
                    (note_id,),
                ).fetchone()
            finally:
                conn.close()
        return self._row_to_note(row) if row else None

    def list_notes(
        self,
        notebook_id: int | None = None,
        status: str | None = None,
        tag: str | None = None,
        q: str = "",
        limit: int = 300,
    ) -> list[dict[str, Any]]:
        sql = """
            SELECT n.*, b.name AS notebook_name, b.color AS notebook_color,
                   (SELECT COUNT(*) FROM kb_chunks c WHERE c.note_id = n.id) AS chunk_count,
                   (SELECT COUNT(*) FROM kg_node_sources s WHERE s.note_id = n.id) AS entity_count
            FROM notes n JOIN notebooks b ON b.id = n.notebook_id
            WHERE 1=1
        """
        params: list[Any] = []
        if notebook_id is not None:
            sql += " AND n.notebook_id = ?"
            params.append(notebook_id)
        if status == "pending_all":
            sql += " AND n.sync_status IN ('pending', 'dirty')"
        elif status in ("pending", "dirty", "organized"):
            sql += " AND n.sync_status = ?"
            params.append(status)
        if tag:
            sql += " AND n.tags_json LIKE ?"
            params.append(f'%"{tag}"%')
        if q.strip():
            like = f"%{q.strip()}%"
            sql += " AND (n.title LIKE ? OR n.content LIKE ? OR n.tags_json LIKE ?)"
            params.extend([like, like, like])
        sql += " ORDER BY CASE WHEN n.sync_status IN ('pending','dirty') THEN 0 ELSE 1 END ASC, n.updated_at DESC, n.id DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            conn = self.connect()
            try:
                rows = conn.execute(sql, params).fetchall()
            finally:
                conn.close()
        return [self._row_to_note(r) for r in rows]

    def update_note(
        self,
        note_id: int,
        title: str | None = None,
        content: str | None = None,
        notebook_id: int | None = None,
        tags: list[str] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            conn = self.connect()
            try:
                old = conn.execute("SELECT * FROM notes WHERE id = ?", (note_id,)).fetchone()
                if not old:
                    raise KeyError("笔记不存在")
                new_title = old["title"] if title is None else title.strip()[:300]
                new_content = old["content"] if content is None else content.strip()
                if not new_content:
                    raise ValueError("笔记内容不能为空")
                new_nb = old["notebook_id"] if notebook_id is None else int(notebook_id)
                new_tags = (
                    json.loads(old["tags_json"] or "[]")
                    if tags is None
                    else list(dict.fromkeys(str(t).strip().lstrip("#")[:30] for t in tags if str(t).strip()))[:8]
                )
                new_hash = compute_content_hash(new_title, new_content)
                content_changed = (
                    new_hash != old["content_hash"]
                    or new_nb != int(old["notebook_id"])
                )
                new_status = old["sync_status"]
                if content_changed and old["sync_status"] == "organized":
                    new_status = "dirty"
                ts = now_str()
                conn.execute(
                    """
                    UPDATE notes
                    SET notebook_id=?, title=?, content=?, tags_json=?, content_hash=?, sync_status=?, updated_at=?
                    WHERE id=?
                    """,
                    (new_nb, new_title, new_content, json.dumps(new_tags, ensure_ascii=False), new_hash, new_status, ts, note_id),
                )
                conn.commit()
            finally:
                conn.close()
        note = self.get_note(note_id)
        assert note is not None
        return note

    def delete_note(self, note_id: int) -> tuple[bool, list[int]]:
        """删除笔记，同时返回因 ON DELETE CASCADE 被级联删除的 chunk_ids。"""
        with self._lock:
            conn = self.connect()
            try:
                exists = conn.execute("SELECT id FROM notes WHERE id = ?", (note_id,)).fetchone()
                if not exists:
                    return False, []
                cids = [int(r["id"]) for r in conn.execute("SELECT id FROM kb_chunks WHERE note_id = ?", (note_id,)).fetchall()]
                conn.execute("DELETE FROM notes WHERE id = ?", (note_id,))
                conn.commit()
            finally:
                conn.close()
        return True, cids

    def get_pending_notes(self, note_ids: list[int] | None = None) -> list[dict[str, Any]]:
        sql = """
            SELECT n.*, b.name AS notebook_name, b.color AS notebook_color
            FROM notes n JOIN notebooks b ON b.id = n.notebook_id
            WHERE n.sync_status IN ('pending', 'dirty')
        """
        params: list[Any] = []
        if note_ids:
            ph = ",".join("?" for _ in note_ids)
            sql += f" AND n.id IN ({ph})"
            params.extend(note_ids)
        sql += " ORDER BY n.id ASC"
        with self._lock:
            conn = self.connect()
            try:
                rows = conn.execute(sql, params).fetchall()
            finally:
                conn.close()
        return [self._row_to_note(r) for r in rows]

    def get_pending_count(self) -> int:
        with self._lock:
            conn = self.connect()
            try:
                cnt = conn.execute("SELECT COUNT(*) FROM notes WHERE sync_status IN ('pending', 'dirty')").fetchone()[0]
            finally:
                conn.close()
        return int(cnt)

    def mark_note_organized(
        self,
        note_id: int,
        title: str | None = None,
        tags: list[str] | None = None,
    ) -> None:
        ts = now_str()
        with self._lock:
            conn = self.connect()
            try:
                row = conn.execute("SELECT title, content, tags_json FROM notes WHERE id = ?", (note_id,)).fetchone()
                if not row:
                    return
                final_title = title.strip()[:300] if (title and not row["title"].strip()) else row["title"]
                old_tags = [str(t).strip().lstrip("#")[:30] for t in json.loads(row["tags_json"] or "[]") if str(t).strip()]
                extracted_tags = [
                    str(t).strip().lstrip("#")[:30]
                    for t in (tags or [])
                    if str(t).strip() and str(t).strip().lstrip("#") != "默认"
                ]
                user_custom_tags = [t for t in old_tags if t != "默认"]
                if extracted_tags:
                    # 若原标签仅为“默认”（或为空），用 AI 提取的真实标签干净替换；若用户手动打过自定义标签，则保留并合并
                    merged_tags = list(dict.fromkeys(user_custom_tags + extracted_tags))[:8]
                else:
                    merged_tags = list(dict.fromkeys(old_tags))[:8] or ["默认"]
                new_hash = compute_content_hash(final_title, row["content"])
                conn.execute(
                    """
                    UPDATE notes
                    SET title=?, tags_json=?, content_hash=?, sync_status='organized', last_organized_at=?, updated_at=?
                    WHERE id=?
                    """,
                    (final_title, json.dumps(merged_tags, ensure_ascii=False), new_hash, ts, ts, note_id),
                )
                conn.commit()
            finally:
                conn.close()

    def list_all_tags(self, include_default: bool = True) -> list[dict[str, Any]]:
        """聚合所有笔记中出现过的标签及频次，供录入搜索补全与检索标签提取使用。"""
        with self._lock:
            conn = self.connect()
            try:
                rows = conn.execute("SELECT tags_json FROM notes").fetchall()
            finally:
                conn.close()
        counts: dict[str, int] = {}
        canonical: dict[str, str] = {}
        for r in rows:
            for raw in json.loads(r["tags_json"] or "[]"):
                t = str(raw).strip().lstrip("#")
                if not t:
                    continue
                if not include_default and t == "默认":
                    continue
                key = t.lower()
                if key not in canonical:
                    canonical[key] = t
                counts[key] = counts.get(key, 0) + 1
        items = [{"name": canonical[k], "count": c} for k, c in counts.items()]
        items.sort(key=lambda x: (-x["count"], x["name"]))
        return items

    def get_note_tag_hit_counts(
        self,
        tags: list[str],
        notebook_ids: list[int] | None = None,
    ) -> dict[int, int]:
        """按标签名列表统计每篇笔记命中的标签个数（用于多标签精准度分级，避免单标签噪声挤占）。"""
        targets = [str(t).strip().lstrip("#").lower() for t in tags if str(t).strip() and str(t).strip().lstrip("#") != "默认"]
        if not targets:
            return {}
        sql = "SELECT id, notebook_id, tags_json FROM notes"
        params: list[Any] = []
        if notebook_ids:
            ph = ",".join("?" for _ in notebook_ids)
            sql += f" WHERE notebook_id IN ({ph})"
            params.extend(notebook_ids)
        with self._lock:
            conn = self.connect()
            try:
                rows = conn.execute(sql, params).fetchall()
            finally:
                conn.close()
        exact_counts: dict[int, int] = {}
        fuzzy_counts: dict[int, int] = {}
        target_set = set(targets)
        for r in rows:
            nid = int(r["id"])
            note_tags = [str(x).strip().lstrip("#").lower() for x in json.loads(r["tags_json"] or "[]") if str(x).strip()]
            ex = sum(1 for nt in note_tags if nt in target_set)
            if ex > 0:
                exact_counts[nid] = ex
            else:
                fz = sum(
                    1
                    for tg in targets
                    if len(tg) >= 2 and any(tg in nt or nt in tg for nt in note_tags if len(nt) >= 2)
                )
                if fz > 0:
                    fuzzy_counts[nid] = fz
        return exact_counts or fuzzy_counts

    def get_note_ids_by_tags(
        self,
        tags: list[str],
        notebook_ids: list[int] | None = None,
    ) -> set[int]:
        """按标签名列表匹配所属笔记 ID（忽略“默认”，支持大小写无关精确匹配与子串兜底）。"""
        return set(self.get_note_tag_hit_counts(tags, notebook_ids=notebook_ids).keys())

    # ---------------- 切片与向量 ----------------
    def delete_note_chunks(self, note_id: int) -> list[int]:
        with self._lock:
            conn = self.connect()
            try:
                cids = [int(r["id"]) for r in conn.execute("SELECT id FROM kb_chunks WHERE note_id = ?", (note_id,)).fetchall()]
                conn.execute("DELETE FROM kb_chunks WHERE note_id = ?", (note_id,))
                conn.commit()
            finally:
                conn.close()
        return cids

    def insert_note_chunks(
        self,
        note_id: int,
        notebook_id: int,
        chunks: list[dict[str, Any]],
    ) -> list[int]:
        """chunks 每项含 chunk_index, title, content, embedding_blob, embedding_dim。"""
        ts = now_str()
        new_ids: list[int] = []
        with self._lock:
            conn = self.connect()
            try:
                for ch in chunks:
                    chash = compute_content_hash(ch["title"], ch["content"])
                    cur = conn.execute(
                        """
                        INSERT INTO kb_chunks
                        (note_id, notebook_id, chunk_index, title, content, content_hash, embedding, embedding_dim, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            note_id,
                            notebook_id,
                            int(ch["chunk_index"]),
                            ch["title"][:300],
                            ch["content"],
                            chash,
                            ch.get("embedding_blob"),
                            int(ch.get("embedding_dim", 0)),
                            ts,
                        ),
                    )
                    new_ids.append(int(cur.lastrowid))
                conn.commit()
            finally:
                conn.close()
        return new_ids

    def get_all_chunk_vectors(self) -> list[sqlite3.Row]:
        with self._lock:
            conn = self.connect()
            try:
                return conn.execute("SELECT id, notebook_id, embedding FROM kb_chunks WHERE embedding IS NOT NULL").fetchall()
            finally:
                conn.close()

    def get_chunks_by_ids(self, chunk_ids: list[int]) -> list[dict[str, Any]]:
        if not chunk_ids:
            return []
        ph = ",".join("?" for _ in chunk_ids)
        with self._lock:
            conn = self.connect()
            try:
                rows = conn.execute(
                    f"""
                    SELECT c.id, c.note_id, c.notebook_id, c.chunk_index, c.title, c.content,
                           n.title AS note_title, n.tags_json AS note_tags_json, b.name AS notebook_name
                    FROM kb_chunks c
                    JOIN notes n ON n.id = c.note_id
                    JOIN notebooks b ON b.id = c.notebook_id
                    WHERE c.id IN ({ph})
                    """,
                    chunk_ids,
                ).fetchall()
            finally:
                conn.close()
        out = []
        for r in rows:
            d = dict(r)
            d["tags"] = json.loads(d.pop("note_tags_json", "[]") or "[]")
            out.append(d)
        return out

    def get_chunks_by_note_ids(
        self,
        note_ids: set[int] | list[int],
        limit: int = 24,
        notebook_ids: list[int] | None = None,
    ) -> list[dict[str, Any]]:
        ids = sorted({int(x) for x in note_ids})
        if not ids:
            return []
        ph = ",".join("?" for _ in ids)
        sql = f"""
            SELECT c.id, c.note_id, c.notebook_id, c.chunk_index, c.title, c.content,
                   n.title AS note_title, n.tags_json AS note_tags_json, b.name AS notebook_name
            FROM kb_chunks c
            JOIN notes n ON n.id = c.note_id
            JOIN notebooks b ON b.id = c.notebook_id
            WHERE c.note_id IN ({ph})
        """
        params: list[Any] = list(ids)
        if notebook_ids:
            nb_ph = ",".join("?" for _ in notebook_ids)
            sql += f" AND c.notebook_id IN ({nb_ph})"
            params.extend(notebook_ids)
        sql += " ORDER BY c.note_id DESC, c.chunk_index ASC LIMIT ?"
        params.append(limit)
        with self._lock:
            conn = self.connect()
            try:
                rows = conn.execute(sql, params).fetchall()
            finally:
                conn.close()
        out = []
        for r in rows:
            d = dict(r)
            d["tags"] = json.loads(d.pop("note_tags_json", "[]") or "[]")
            out.append(d)
        return out

    # ---------------- 知识图谱持久化 ----------------
    def get_all_kg_nodes(self) -> list[dict[str, Any]]:
        with self._lock:
            conn = self.connect()
            try:
                rows = conn.execute("SELECT * FROM kg_nodes ORDER BY id ASC").fetchall()
            finally:
                conn.close()
        out = []
        for r in rows:
            d = dict(r)
            d["aliases"] = json.loads(d.pop("aliases_json", "[]") or "[]")
            out.append(d)
        return out

    def get_all_kg_edges(self) -> list[dict[str, Any]]:
        with self._lock:
            conn = self.connect()
            try:
                rows = conn.execute(
                    """
                    SELECT e.*, n.title AS source_note_title, n.notebook_id AS source_notebook_id
                    FROM kg_edges e
                    LEFT JOIN notes n ON n.id = e.source_note_id
                    ORDER BY e.id ASC
                    """
                ).fetchall()
            finally:
                conn.close()
        return [dict(r) for r in rows]

    def get_all_kg_node_sources(self) -> list[dict[str, Any]]:
        with self._lock:
            conn = self.connect()
            try:
                rows = conn.execute(
                    """
                    SELECT s.node_id, s.note_id, s.excerpt, s.created_at,
                           n.title AS note_title, n.notebook_id AS notebook_id, b.name AS notebook_name
                    FROM kg_node_sources s
                    JOIN notes n ON n.id = s.note_id
                    JOIN notebooks b ON b.id = n.notebook_id
                    """
                ).fetchall()
            finally:
                conn.close()
        return [dict(r) for r in rows]

    def upsert_kg_node(
        self,
        node_id: str,
        name: str,
        entity_type: str,
        summary: str,
        aliases: list[str],
        embedding_blob: bytes | None = None,
        embedding_dim: int = 0,
    ) -> None:
        ts = now_str()
        with self._lock:
            conn = self.connect()
            try:
                old = conn.execute("SELECT * FROM kg_nodes WHERE id = ?", (node_id,)).fetchone()
                if old:
                    old_aliases = json.loads(old["aliases_json"] or "[]")
                    merged_aliases = list(dict.fromkeys(old_aliases + aliases))[:15]
                    merged_summary = old["summary"]
                    if summary.strip() and (not merged_summary.strip() or len(summary.strip()) > len(merged_summary.strip())):
                        merged_summary = summary.strip()[:400]
                    if embedding_blob is not None:
                        conn.execute(
                            """
                            UPDATE kg_nodes
                            SET entity_type=?, summary=?, aliases_json=?, embedding=?, embedding_dim=?, updated_at=?
                            WHERE id=?
                            """,
                            (
                                entity_type or old["entity_type"],
                                merged_summary,
                                json.dumps(merged_aliases, ensure_ascii=False),
                                embedding_blob,
                                embedding_dim,
                                ts,
                                node_id,
                            ),
                        )
                    else:
                        conn.execute(
                            """
                            UPDATE kg_nodes
                            SET entity_type=?, summary=?, aliases_json=?, updated_at=?
                            WHERE id=?
                            """,
                            (
                                entity_type or old["entity_type"],
                                merged_summary,
                                json.dumps(merged_aliases, ensure_ascii=False),
                                ts,
                                node_id,
                            ),
                        )
                else:
                    conn.execute(
                        """
                        INSERT INTO kg_nodes
                        (id, name, entity_type, summary, aliases_json, community_id, degree, embedding, embedding_dim, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, -1, 0, ?, ?, ?, ?)
                        """,
                        (
                            node_id,
                            name.strip()[:120],
                            entity_type.strip()[:40] or "concept",
                            summary.strip()[:400],
                            json.dumps(list(dict.fromkeys(aliases))[:15], ensure_ascii=False),
                            embedding_blob,
                            embedding_dim,
                            ts,
                            ts,
                        ),
                    )
                conn.commit()
            finally:
                conn.close()

    def add_kg_node_source(self, node_id: str, note_id: int, excerpt: str = "") -> None:
        with self._lock:
            conn = self.connect()
            try:
                conn.execute(
                    "INSERT OR REPLACE INTO kg_node_sources (node_id, note_id, excerpt, created_at) VALUES (?, ?, ?, ?)",
                    (node_id, note_id, excerpt[:240], now_str()),
                )
                conn.commit()
            finally:
                conn.close()

    def insert_kg_edge(
        self,
        source_id: str,
        target_id: str,
        relation: str,
        confidence: str,
        evidence: str,
        weight: float,
        source_note_id: int,
    ) -> int | None:
        with self._lock:
            conn = self.connect()
            try:
                dup = conn.execute(
                    """
                    SELECT id FROM kg_edges
                    WHERE source_id=? AND target_id=? AND relation=? AND source_note_id=?
                    LIMIT 1
                    """,
                    (source_id, target_id, relation, source_note_id),
                ).fetchone()
                if dup:
                    return None
                cur = conn.execute(
                    """
                    INSERT INTO kg_edges (source_id, target_id, relation, confidence, evidence, weight, source_note_id, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (source_id, target_id, relation[:80], confidence, evidence[:300], float(weight), source_note_id, now_str()),
                )
                eid = int(cur.lastrowid)
                conn.commit()
                return eid
            finally:
                conn.close()

    def delete_kg_by_note(self, note_id: int) -> tuple[int, list[str]]:
        """精准清理某篇笔记贡献的边和节点溯源，并删除已无任何来源支撑的孤儿节点。"""
        with self._lock:
            conn = self.connect()
            try:
                edge_cnt = conn.execute("SELECT COUNT(*) FROM kg_edges WHERE source_note_id = ?", (note_id,)).fetchone()[0]
                conn.execute("DELETE FROM kg_edges WHERE source_note_id = ?", (note_id,))
                conn.execute("DELETE FROM kg_node_sources WHERE note_id = ?", (note_id,))
                orphan_rows = conn.execute(
                    """
                    SELECT id FROM kg_nodes
                    WHERE id NOT IN (SELECT DISTINCT node_id FROM kg_node_sources)
                    """
                ).fetchall()
                orphan_ids = [str(r["id"]) for r in orphan_rows]
                if orphan_ids:
                    ph = ",".join("?" for _ in orphan_ids)
                    conn.execute(f"DELETE FROM kg_nodes WHERE id IN ({ph})", orphan_ids)
                conn.commit()
            finally:
                conn.close()
        return int(edge_cnt), orphan_ids

    def update_graph_metrics(
        self,
        node_metrics: list[tuple[int, int, str]],
        communities: list[dict[str, Any]],
        global_map_text: str,
        stats_json: str,
    ) -> None:
        ts = now_str()
        with self._lock:
            conn = self.connect()
            try:
                if node_metrics:
                    conn.executemany(
                        "UPDATE kg_nodes SET community_id = ?, degree = ? WHERE id = ?",
                        node_metrics,
                    )
                conn.execute("DELETE FROM kg_communities")
                for c in communities:
                    conn.execute(
                        """
                        INSERT INTO kg_communities (community_id, label, summary, node_count, top_nodes_json, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            int(c["community_id"]),
                            c["label"],
                            c.get("summary", ""),
                            int(c["node_count"]),
                            json.dumps(c.get("top_nodes", []), ensure_ascii=False),
                            ts,
                        ),
                    )
                old_ver_row = conn.execute("SELECT value FROM kg_global_meta WHERE key = 'graph_version'").fetchone()
                new_ver = (int(old_ver_row["value"]) + 1) if old_ver_row else 1
                conn.execute(
                    "INSERT OR REPLACE INTO kg_global_meta (key, value, updated_at) VALUES ('global_map_text', ?, ?)",
                    (global_map_text, ts),
                )
                conn.execute(
                    "INSERT OR REPLACE INTO kg_global_meta (key, value, updated_at) VALUES ('graph_version', ?, ?)",
                    (str(new_ver), ts),
                )
                conn.execute(
                    "INSERT OR REPLACE INTO kg_global_meta (key, value, updated_at) VALUES ('graph_stats_json', ?, ?)",
                    (stats_json, ts),
                )
                conn.commit()
            finally:
                conn.close()

    def get_communities(self) -> list[dict[str, Any]]:
        with self._lock:
            conn = self.connect()
            try:
                rows = conn.execute("SELECT * FROM kg_communities ORDER BY node_count DESC, community_id ASC").fetchall()
            finally:
                conn.close()
        out = []
        for r in rows:
            d = dict(r)
            d["top_nodes"] = json.loads(d.pop("top_nodes_json", "[]") or "[]")
            out.append(d)
        return out

    def get_global_meta(self, key: str, default: str = "") -> str:
        with self._lock:
            conn = self.connect()
            try:
                row = conn.execute("SELECT value FROM kg_global_meta WHERE key = ?", (key,)).fetchone()
            finally:
                conn.close()
        return str(row["value"]) if row else default

    def set_global_meta(self, key: str, value: str) -> None:
        with self._lock:
            conn = self.connect()
            try:
                conn.execute(
                    "INSERT OR REPLACE INTO kg_global_meta (key, value, updated_at) VALUES (?, ?, ?)",
                    (key, value, now_str()),
                )
                conn.commit()
            finally:
                conn.close()

    def get_node_detail(self, node_id: str) -> dict[str, Any] | None:
        with self._lock:
            conn = self.connect()
            try:
                node = conn.execute("SELECT * FROM kg_nodes WHERE id = ?", (node_id,)).fetchone()
                if not node:
                    return None
                nd = dict(node)
                nd.pop("embedding", None)
                nd["aliases"] = json.loads(nd.pop("aliases_json", "[]") or "[]")
                comm = conn.execute(
                    "SELECT label FROM kg_communities WHERE community_id = ?",
                    (nd["community_id"],),
                ).fetchone()
                nd["community_label"] = comm["label"] if comm else "未分组"

                edges = conn.execute(
                    """
                    SELECT e.id, e.source_id, e.target_id, e.relation, e.confidence, e.evidence, e.weight,
                           e.source_note_id, sn.name AS source_name, tn.name AS target_name,
                           nt.title AS source_note_title
                    FROM kg_edges e
                    JOIN kg_nodes sn ON sn.id = e.source_id
                    JOIN kg_nodes tn ON tn.id = e.target_id
                    LEFT JOIN notes nt ON nt.id = e.source_note_id
                    WHERE e.source_id = ? OR e.target_id = ?
                    ORDER BY e.id DESC
                    """,
                    (node_id, node_id),
                ).fetchall()

                sources = conn.execute(
                    """
                    SELECT n.id, n.title, n.content, n.sync_status, n.updated_at,
                           b.name AS notebook_name, b.color AS notebook_color, s.excerpt
                    FROM kg_node_sources s
                    JOIN notes n ON n.id = s.note_id
                    JOIN notebooks b ON b.id = n.notebook_id
                    WHERE s.node_id = ?
                    ORDER BY n.updated_at DESC
                    """,
                    (node_id,),
                ).fetchall()
            finally:
                conn.close()
        return {
            "node": nd,
            "edges": [dict(e) for e in edges],
            "notes": [
                {
                    "id": r["id"],
                    "title": r["title"] or f"无标题笔记 #{r['id']}",
                    "snippet": (r["excerpt"] or r["content"])[:200],
                    "notebook_name": r["notebook_name"],
                    "notebook_color": r["notebook_color"],
                    "sync_status": r["sync_status"],
                    "updated_at": r["updated_at"],
                }
                for r in sources
            ],
        }

    # ---------------- 会话与消息 ----------------
    def list_sessions(self) -> list[dict[str, Any]]:
        with self._lock:
            conn = self.connect()
            try:
                rows = conn.execute(
                    """
                    SELECT s.id, s.title, s.rolling_summary, s.created_at, s.updated_at,
                           (SELECT COUNT(*) FROM chat_messages m WHERE m.session_id = s.id) AS message_count
                    FROM chat_sessions s
                    ORDER BY s.updated_at DESC, s.id DESC
                    LIMIT 100
                    """
                ).fetchall()
            finally:
                conn.close()
        return [dict(r) for r in rows]

    def get_session(self, session_id: int) -> dict[str, Any] | None:
        with self._lock:
            conn = self.connect()
            try:
                row = conn.execute("SELECT * FROM chat_sessions WHERE id = ?", (session_id,)).fetchone()
            finally:
                conn.close()
        return dict(row) if row else None

    def create_session(self, title: str = "新对话") -> dict[str, Any]:
        ts = now_str()
        clean_title = title.strip()[:80] or "新对话"
        with self._lock:
            conn = self.connect()
            try:
                cur = conn.execute(
                    "INSERT INTO chat_sessions (title, rolling_summary, summarized_up_to_msg_id, created_at, updated_at) VALUES (?, '', 0, ?, ?)",
                    (clean_title, ts, ts),
                )
                sid = int(cur.lastrowid)
                conn.commit()
            finally:
                conn.close()
        return {"id": sid, "title": clean_title, "rolling_summary": "", "summarized_up_to_msg_id": 0, "created_at": ts, "updated_at": ts}

    def rename_session(self, session_id: int, title: str) -> None:
        clean_title = title.strip()[:80]
        if not clean_title:
            raise ValueError("标题不能为空")
        with self._lock:
            conn = self.connect()
            try:
                conn.execute("UPDATE chat_sessions SET title=?, updated_at=? WHERE id=?", (clean_title, now_str(), session_id))
                conn.commit()
            finally:
                conn.close()

    def delete_session(self, session_id: int) -> None:
        with self._lock:
            conn = self.connect()
            try:
                conn.execute("DELETE FROM chat_sessions WHERE id = ?", (session_id,))
                conn.commit()
            finally:
                conn.close()

    def update_session_summary(self, session_id: int, summary: str, up_to_msg_id: int) -> None:
        with self._lock:
            conn = self.connect()
            try:
                conn.execute(
                    "UPDATE chat_sessions SET rolling_summary=?, summarized_up_to_msg_id=?, updated_at=? WHERE id=?",
                    (summary.strip()[:2000], int(up_to_msg_id), now_str(), session_id),
                )
                conn.commit()
            finally:
                conn.close()

    def list_messages(self, session_id: int) -> list[dict[str, Any]]:
        with self._lock:
            conn = self.connect()
            try:
                rows = conn.execute(
                    "SELECT * FROM chat_messages WHERE session_id = ? ORDER BY id ASC",
                    (session_id,),
                ).fetchall()
            finally:
                conn.close()
        items = []
        for r in rows:
            items.append(
                {
                    "id": r["id"],
                    "session_id": r["session_id"],
                    "role": r["role"],
                    "content": r["content"],
                    "reasoning": r["reasoning"],
                    "kg_context": json.loads(r["kg_context_json"] or "{}"),
                    "rag_refs": json.loads(r["rag_refs_json"] or "[]"),
                    "meta": json.loads(r["meta_json"] or "{}"),
                    "picked_note_id": r["picked_note_id"],
                    "created_at": r["created_at"],
                }
            )
        return items

    def add_message(
        self,
        session_id: int,
        role: str,
        content: str,
        reasoning: str = "",
        kg_context: dict[str, Any] | None = None,
        rag_refs: list[dict[str, Any]] | None = None,
        meta: dict[str, Any] | None = None,
    ) -> int:
        ts = now_str()
        with self._lock:
            conn = self.connect()
            try:
                cur = conn.execute(
                    """
                    INSERT INTO chat_messages
                    (session_id, role, content, reasoning, kg_context_json, rag_refs_json, meta_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id,
                        role,
                        content,
                        reasoning,
                        json.dumps(kg_context or {}, ensure_ascii=False),
                        json.dumps(rag_refs or [], ensure_ascii=False),
                        json.dumps(meta or {}, ensure_ascii=False),
                        ts,
                    ),
                )
                mid = int(cur.lastrowid)
                conn.execute("UPDATE chat_sessions SET updated_at = ? WHERE id = ?", (ts, session_id))
                conn.commit()
                return mid
            finally:
                conn.close()

    def get_message_with_prev_user(self, msg_id: int) -> tuple[dict[str, Any] | None, str]:
        with self._lock:
            conn = self.connect()
            try:
                msg = conn.execute("SELECT * FROM chat_messages WHERE id = ?", (msg_id,)).fetchone()
                if not msg:
                    return None, ""
                prev = conn.execute(
                    "SELECT content FROM chat_messages WHERE session_id = ? AND role = 'user' AND id < ? ORDER BY id DESC LIMIT 1",
                    (msg["session_id"], msg_id),
                ).fetchone()
                return dict(msg), (prev["content"] if prev else "")
            finally:
                conn.close()

    def set_message_picked_note(self, msg_id: int, note_id: int) -> None:
        with self._lock:
            conn = self.connect()
            try:
                conn.execute("UPDATE chat_messages SET picked_note_id = ? WHERE id = ?", (note_id, msg_id))
                conn.commit()
            finally:
                conn.close()

    def get_overview_stats(self) -> dict[str, Any]:
        with self._lock:
            conn = self.connect()
            try:
                notebooks = conn.execute("SELECT COUNT(*) FROM notebooks").fetchone()[0]
                notes_total = conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0]
                notes_pending = conn.execute("SELECT COUNT(*) FROM notes WHERE sync_status IN ('pending','dirty')").fetchone()[0]
                chunks_total = conn.execute("SELECT COUNT(*) FROM kb_chunks").fetchone()[0]
                nodes_total = conn.execute("SELECT COUNT(*) FROM kg_nodes").fetchone()[0]
                edges_total = conn.execute("SELECT COUNT(*) FROM kg_edges").fetchone()[0]
                communities_total = conn.execute("SELECT COUNT(*) FROM kg_communities").fetchone()[0]
                sessions_total = conn.execute("SELECT COUNT(*) FROM chat_sessions").fetchone()[0]
            finally:
                conn.close()
        return {
            "notebooks": int(notebooks),
            "notes_total": int(notes_total),
            "notes_pending": int(notes_pending),
            "notes_organized": int(notes_total - notes_pending),
            "chunks_total": int(chunks_total),
            "nodes_total": int(nodes_total),
            "edges_total": int(edges_total),
            "communities_total": int(communities_total),
            "sessions_total": int(sessions_total),
        }
