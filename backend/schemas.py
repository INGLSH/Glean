"""朝花夕拾 · Pydantic v2 请求、响应与 Agent 结构化抽取模型。"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


# ---------------- 笔记本与笔记 ----------------
class NotebookCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=60)
    description: str = Field(default="", max_length=300)
    color: str = Field(default="#1F5663", max_length=20)


class NotebookUpdate(BaseModel):
    name: str = Field(..., min_length=1, max_length=60)
    description: str = Field(default="", max_length=300)
    color: str = Field(default="#1F5663", max_length=20)


class NoteCreate(BaseModel):
    notebook_id: int | None = None
    title: str = Field(default="", max_length=300)
    content: str = Field(..., min_length=1)
    tags: list[str] = Field(default_factory=list)
    source_type: str = Field(default="manual", max_length=40)
    source_name: str = Field(default="", max_length=200)


class NoteUpdate(BaseModel):
    notebook_id: int | None = None
    title: str | None = Field(default=None, max_length=300)
    content: str | None = None
    tags: list[str] | None = None


class ImportMarkdownRequest(BaseModel):
    notebook_id: int | None = None
    filename: str = Field(default="导入笔记.md", max_length=160)
    text: str = Field(..., min_length=1)
    split_mode: Literal["whole", "heading", "separator"] = "whole"
    separator: str = Field(default="===QA_SEP===", max_length=80)
    tags: list[str] = Field(default_factory=list)


# ---------------- 设置与导入 ----------------
class SettingsUpdate(BaseModel):
    settings: dict[str, str | int | float | bool]


class TestKeysRequest(BaseModel):
    deepseek_api_key: str | None = None
    deepseek_base_url: str | None = None
    deepseek_model: str | None = None
    siliconflow_api_key: str | None = None
    siliconflow_base_url: str | None = None
    embedding_model: str | None = None
    rerank_model: str | None = None


class ImportLegacyKbRequest(BaseModel):
    db_path: str | None = None
    import_keys: bool = True


# ---------------- 整理 Agent ----------------
class OrganizeRequest(BaseModel):
    note_ids: list[int] | None = None


class ExtractedEntity(BaseModel):
    id: str = Field(..., min_length=1, max_length=120)
    name: str = Field(..., min_length=1, max_length=120)
    entity_type: str = Field(default="concept", max_length=40)
    summary: str = Field(default="", max_length=400)
    aliases: list[str] = Field(default_factory=list)
    matched_existing_id: str | None = Field(default=None, max_length=120)

    @field_validator("aliases", mode="before")
    @classmethod
    def _clean_aliases(cls, v: object) -> list[str]:
        if not v:
            return []
        if isinstance(v, str):
            v = [v]
        if isinstance(v, list):
            out = []
            for item in v:
                s = str(item).strip()
                if s and s not in out:
                    out.append(s[:80])
            return out[:10]
        return []

    @field_validator("matched_existing_id", mode="before")
    @classmethod
    def _clean_matched_id(cls, v: object) -> str | None:
        if v is None:
            return None
        s = str(v).strip()
        return s if s and s.lower() not in ("null", "none", "") else None


class ExtractedEdge(BaseModel):
    source: str = Field(..., min_length=1, max_length=120)
    target: str = Field(..., min_length=1, max_length=120)
    relation: str = Field(..., min_length=1, max_length=80)
    confidence: Literal["EXTRACTED", "INFERRED", "AMBIGUOUS"] = "EXTRACTED"
    evidence: str = Field(default="", max_length=300)
    weight: float = Field(default=1.0, ge=0.1, le=5.0)

    @field_validator("confidence", mode="before")
    @classmethod
    def _norm_conf(cls, v: object) -> str:
        s = str(v or "EXTRACTED").strip().upper()
        if s in ("EXTRACTED", "INFERRED", "AMBIGUOUS"):
            return s
        return "INFERRED"


class NoteExtractionResult(BaseModel):
    suggested_title: str = Field(default="", max_length=120)
    suggested_tags: list[str] = Field(default_factory=list)
    entities: list[ExtractedEntity] = Field(default_factory=list)
    edges: list[ExtractedEdge] = Field(default_factory=list)

    @field_validator("suggested_tags", mode="before")
    @classmethod
    def _clean_tags(cls, v: object) -> list[str]:
        if not v:
            return []
        if isinstance(v, str):
            v = [x.strip() for x in v.replace("，", ",").split(",")]
        if isinstance(v, list):
            out: list[str] = []
            for x in v:
                s = str(x).strip().lstrip("#")[:30]
                if s and s not in out:
                    out.append(s)
            return out[:6]
        return []


# ---------------- 对话与拾取 ----------------
class SessionCreate(BaseModel):
    title: str = Field(default="新对话", max_length=80)


class SessionUpdate(BaseModel):
    title: str = Field(..., min_length=1, max_length=80)


class ChatStreamRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=8000)
    session_id: int | None = None
    notebook_ids: list[int] | None = None
    enable_kg: bool | None = None
    enable_rag: bool | None = None
    enable_query_rewrite: bool | None = None


class PickNoteRequest(BaseModel):
    notebook_id: int | None = None
    title: str | None = Field(default=None, max_length=300)
    content: str | None = None
    tags: list[str] = Field(default_factory=list)
