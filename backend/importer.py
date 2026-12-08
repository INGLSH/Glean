"""朝花夕拾 · Markdown/TXT 导入器与旧版“知库”数据库只读迁移工具。"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any

from .config import LEGACY_KB_DB_CANDIDATE
from .db import Database


def parse_markdown_to_notes(
    text: str,
    filename: str = "导入笔记.md",
    split_mode: str = "whole",
    separator: str = "===QA_SEP===",
) -> list[dict[str, str]]:
    """将 Markdown/TXT 文本解析为 1 篇或多篇待整理笔记。"""
    raw = (text or "").replace("\r\n", "\n").strip()
    if not raw:
        return []

    stem = Path(filename).stem.strip() or "导入笔记"

    if split_mode == "separator" and separator:
        sep = separator.replace("\\n", "\n")
        parts = [p.strip() for p in raw.split(sep) if p.strip()]
        out: list[dict[str, str]] = []
        for idx, p in enumerate(parts, start=1):
            lines = p.splitlines()
            first = lines[0].strip()
            if first.startswith(("Q:", "Q：", "# ", "## ", "### ")):
                title = re.sub(r"^(?:Q[:：]|#{1,3})\s*", "", first).strip()
                body = "\n".join(lines[1:]).strip() or p
                body = re.sub(r"^A[:：]\s*", "", body).strip()
                out.append({"title": title[:200] or f"{stem} #{idx}", "content": body})
            else:
                out.append({"title": first[:80] or f"{stem} #{idx}", "content": p})
        return out

    if split_mode == "heading":
        sections = re.split(r"(?m)(?=^#{1,2}\s+)", raw)
        out = []
        for sec in sections:
            s = sec.strip()
            if not s:
                continue
            lines = s.splitlines()
            first = lines[0].strip()
            if re.match(r"^#{1,2}\s+", first):
                title = re.sub(r"^#{1,2}\s+", "", first).strip()
                body = "\n".join(lines[1:]).strip() or s
                out.append({"title": title[:200], "content": body})
            else:
                out.append({"title": stem[:200], "content": s})
        return out or [{"title": stem[:200], "content": raw}]

    # whole 模式：整篇导入为 1 篇笔记
    first_line = raw.splitlines()[0].strip()
    if re.match(r"^#\s+", first_line):
        title = re.sub(r"^#\s+", "", first_line).strip()[:200]
    else:
        title = stem[:200]
    return [{"title": title, "content": raw}]


def import_legacy_personal_kb(
    db: Database,
    legacy_db_path: str | Path | None = None,
    import_keys: bool = True,
) -> dict[str, Any]:
    """
    只读打开旧版知库 `local_personal_kb/data/personal_kb.db`，
    按原知识库名创建笔记本并将全部片段导入为「待整理」笔记（绝不修改旧库）。
    """
    target = Path(legacy_db_path).expanduser().resolve() if legacy_db_path else LEGACY_KB_DB_CANDIDATE.resolve()
    if not target.is_file():
        raise FileNotFoundError(f"未找到旧版知库数据库文件：{target}")

    uri = f"file:{target.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    try:
        kb_rows = conn.execute("SELECT id, name, description FROM knowledge_bases ORDER BY id ASC").fetchall()
        chunk_rows = conn.execute(
            "SELECT kb_id, title, content, source_type, source_name FROM kb_chunks ORDER BY id ASC"
        ).fetchall()
        setting_rows = conn.execute("SELECT key, value FROM settings").fetchall()
    finally:
        conn.close()

    kb_id_to_notebook: dict[int, int] = {}
    for kb in kb_rows:
        nb_id = db.get_or_create_notebook_by_name(kb["name"], description=kb["description"] or "迁移自旧版知库")
        kb_id_to_notebook[int(kb["id"])] = nb_id

    imported = 0
    skipped = 0
    for ch in chunk_rows:
        content = (ch["content"] or "").strip()
        if not content:
            continue
        nb_id = kb_id_to_notebook.get(int(ch["kb_id"])) or db.get_default_notebook_id()
        _note, created = db.create_note(
            content=content,
            title=(ch["title"] or "").strip(),
            notebook_id=nb_id,
            tags=["旧知库迁移"],
            source_type="legacy_kb",
            source_name=ch["source_name"] or "知库迁移",
            dedup_hash=True,
        )
        if created:
            imported += 1
        else:
            skipped += 1

    keys_imported: list[str] = []
    if import_keys:
        current = db.get_settings()
        old_map = {r["key"]: (r["value"] or "").strip() for r in setting_rows}
        updates: dict[str, str] = {}
        for k in ("deepseek_api_key", "deepseek_base_url", "siliconflow_api_key", "siliconflow_base_url", "embedding_model", "rerank_model"):
            if old_map.get(k) and (not current.get(k, "").strip() or k.endswith("_url") or k.endswith("_model")):
                if k.endswith("_key") and current.get(k, "").strip():
                    continue
                updates[k] = old_map[k]
                if k.endswith("_key"):
                    keys_imported.append(k)
        if updates:
            db.save_settings(updates)

    return {
        "ok": True,
        "source_path": str(target),
        "notebooks_mapped": len(kb_id_to_notebook),
        "imported_notes": imported,
        "skipped_duplicates": skipped,
        "keys_imported": keys_imported,
        "message": f"已从旧版知库导入 {imported} 篇笔记（去重跳过 {skipped} 篇），点击「✨ 整理」即可增量构建图谱与向量库。",
    }
