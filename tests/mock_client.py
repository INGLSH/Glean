"""朝花夕拾 · 自动化测试专用确定性 MockLLMClient（0 Token 覆盖真实 LangGraph/SQLite/NetworkX 全链路）。"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import AsyncIterator
from typing import Any

import numpy as np

from backend.clients import CloudLLMClient

CONCEPT_BUCKETS = [
    ("langgraph", "stategraph", "状态图", "checkpointer", "sqlitesaver", "记忆"),
    ("rag", "向量", "bge-m3", "rerank", "重排", "切片", "知识库"),
    ("图谱", "graph", "louvain", "社区", "bfs", "实体", "对齐"),
    ("缓存", "cache", "前缀", "prompt", "deepseek", "三明治"),
    ("读书", "朝花夕拾", "心得", "复盘", "笔记", "反思"),
]


def deterministic_embed(text: str, dim: int = 32) -> list[float]:
    """生成稳定、具备语义聚簇特征的测试向量，使同类概念余弦相似度高。"""
    vec = np.zeros(dim, dtype=np.float32)
    low = (text or "").lower()
    # 前 10 维编码语义主题桶
    for idx, words in enumerate(CONCEPT_BUCKETS):
        hits = sum(1 for w in words if w in low)
        if hits:
            vec[idx * 2] += 2.5 * hits
            vec[idx * 2 + 1] += 1.2 * hits
    # 其余维度用字符 2-gram 哈希，保证区分度
    cleaned = re.sub(r"\s+", "", low)
    for i in range(max(0, len(cleaned) - 1)):
        gram = cleaned[i : i + 2]
        h = int(hashlib.md5(gram.encode("utf-8")).hexdigest()[:8], 16)
        bucket = 10 + (h % (dim - 10))
        vec[bucket] += 0.35
    norm = float(np.linalg.norm(vec))
    if norm < 1e-8:
        vec[0] = 1.0
    else:
        vec /= norm
    return vec.tolist()


class MockLLMClient(CloudLLMClient):
    """可记录全部调用轨迹、模拟校验失败重试、真实测试实体对齐与前缀缓存保活的 Mock 客户端。"""

    def __init__(self) -> None:
        self.embed_calls: int = 0
        self.rerank_calls: int = 0
        self.extract_calls: int = 0
        self.rewrite_calls: int = 0
        self.tag_extract_calls: int = 0
        self.summary_calls: int = 0
        self.stream_calls: int = 0
        self.fail_next_extract_times: int = 0
        self.recorded_stream_messages: list[list[dict[str, str]]] = []
        self.recorded_extract_prompts: list[str] = []

    async def embed_texts(self, texts: list[str], settings: dict[str, str]) -> list[list[float]]:
        self.embed_calls += 1
        return [deterministic_embed(t) for t in texts]

    async def rerank_documents(
        self,
        query: str,
        docs: list[str],
        settings: dict[str, str],
        top_n: int,
    ) -> list[tuple[int, float]]:
        self.rerank_calls += 1
        q_vec = np.asarray(deterministic_embed(query), dtype=np.float32)
        q_low = query.lower()
        scored: list[tuple[int, float]] = []
        for idx, doc in enumerate(docs):
            d_vec = np.asarray(deterministic_embed(doc), dtype=np.float32)
            sim = float(np.dot(q_vec, d_vec))
            bonus = 0.25 if any(tok in doc.lower() for tok in re.findall(r"[a-zA-Z0-9_-]{2,}|[\u4e00-\u9fff]{2,}", q_low)) else 0.0
            score = min(0.99, max(0.05, sim * 0.75 + bonus))
            scored.append((idx, score))
        scored.sort(key=lambda x: -x[1])
        return scored[:top_n]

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
        sys_text = messages[0].get("content", "")
        user_text = messages[-1].get("content", "")

        # 1. 追问改写 + 多标签提取 + 意图识别（合并 JSON 模式）
        if ("检索查询分析助手" in sys_text and "【最近对话脉络】" in user_text) or "改写为一句独立" in sys_text:
            self.rewrite_calls += 1
            self.tag_extract_calls += 1
            m = re.search(r"【最新追问】\n([\s\S]+)$", user_text)
            q = m.group(1).strip() if m else user_text.strip()
            rewritten_q = f"LangGraph 与 Prompt Caching 前缀缓存的关系（基于：{q}）" if ("它" in q or "这个" in q or "刚才" in q) else q
            matched_tags = self._mock_pick_tags(user_text, rewritten_q)
            return json.dumps({"search_query": rewritten_q, "matched_tags": matched_tags, "intent": "multi_hop"}, ensure_ascii=False), {
                "prompt_tokens": 55,
                "completion_tokens": 24,
                "prompt_cache_hit_tokens": 0,
                "prompt_cache_miss_tokens": 55,
            }

        # 1.5 独立多标签 + 意图提取（无须改写时与向量化并行执行）
        if "检索标签提取助手" in sys_text or ("检索查询分析助手" in sys_text and "【用户提问】" in user_text):
            self.tag_extract_calls += 1
            m = re.search(r"【用户提问】\n([\s\S]+)$", user_text)
            q = m.group(1).strip() if m else user_text.strip()
            matched_tags = self._mock_pick_tags(user_text, q)
            intent = "global" if ("通览" in q or "全部笔记" in q) else "local"
            return json.dumps({"matched_tags": matched_tags, "intent": intent}, ensure_ascii=False), {
                "prompt_tokens": 42,
                "completion_tokens": 14,
                "prompt_cache_hit_tokens": 0,
                "prompt_cache_miss_tokens": 42,
            }

        # 2. 超长历史摘要压缩
        if "对话记忆压缩助手" in sys_text:
            self.summary_calls += 1
            return "早期讨论要点：用户围绕朝花夕拾的知识图谱增量更新、LangGraph 状态机与 DeepSeek 前缀缓存展开了多轮探讨。", {
                "prompt_tokens": 120,
                "completion_tokens": 40,
                "prompt_cache_hit_tokens": 0,
                "prompt_cache_miss_tokens": 120,
            }

        # 3. 整理 Agent 结构化实体关系抽取
        self.extract_calls += 1
        self.recorded_extract_prompts.append(user_text)
        if self.fail_next_extract_times > 0:
            self.fail_next_extract_times -= 1
            return "NOT A VALID JSON RESPONSE {{{", {"prompt_tokens": 80, "completion_tokens": 10, "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 80}

        # 解析词典里已有的实体，模拟真实跨笔记实体对齐
        existing_glossary: list[dict[str, Any]] = []
        gm = re.search(r"【已有图谱相关实体词典[^\n]*】\n(\[[\s\S]*?\])\n\n【", user_text)
        if gm:
            try:
                existing_glossary = json.loads(gm.group(1))
            except Exception:
                existing_glossary = []

        def find_existing(keywords: list[str]) -> str | None:
            for item in existing_glossary:
                hay = f"{item.get('name', '')} {' '.join(item.get('aliases') or [])}".lower()
                if any(kw.lower() in hay for kw in keywords):
                    return str(item["id"])
            return None

        entities: list[dict[str, Any]] = []
        edges: list[dict[str, Any]] = []
        tags: list[str] = []
        # 仅扫描【笔记正文】段落，避免误匹配旧实体词典或历史标签
        note_section = user_text.split("- 笔记正文：\n", 1)[-1]
        low = note_section.lower()

        if "langgraph" in low or "stategraph" in low or "状态图" in low:
            matched = find_existing(["langgraph", "stategraph", "状态图"])
            entities.append(
                {
                    "id": "e_lg",
                    "name": "LangGraph 状态图",
                    "entity_type": "tool",
                    "summary": "通过 StateGraph 与节点/条件边编排有环 Agent 工作流",
                    "aliases": ["StateGraph", "LangGraph"],
                    "matched_existing_id": matched,
                }
            )
            tags.append("LangGraph")

        if "sqlitesaver" in low or "持久化" in low or "记忆" in low:
            matched = find_existing(["sqlitesaver", "记忆"])
            entities.append(
                {
                    "id": "e_mem",
                    "name": "SqliteSaver 检查点记忆",
                    "entity_type": "method",
                    "summary": "按 thread_id 将多轮状态持久化至 SQLite",
                    "aliases": ["SqliteSaver"],
                    "matched_existing_id": matched,
                }
            )
            tags.append("上下文记忆")

        if "bge-m3" in low or "rerank" in low or "向量" in low or "rag" in low:
            matched = find_existing(["bge-m3", "rag", "两阶段检索"])
            entities.append(
                {
                    "id": "e_rag",
                    "name": "RAG 两阶段检索",
                    "entity_type": "method",
                    "summary": "bge-m3 向量粗排配合 bge-reranker-v2-m3 精排",
                    "aliases": ["RAG", "bge-m3"],
                    "matched_existing_id": matched,
                }
            )
            tags.append("RAG")

        if "缓存" in low or "prompt caching" in low or "三明治" in low:
            matched = find_existing(["缓存", "prompt caching"])
            entities.append(
                {
                    "id": "e_cache",
                    "name": "Prompt Caching 前缀缓存",
                    "entity_type": "principle",
                    "summary": "固定 messages[0] 静态全局地图前缀以命中 1 折缓存",
                    "aliases": ["前缀缓存", "Prompt Caching"],
                    "matched_existing_id": matched,
                }
            )
            tags.append("缓存优化")

        if "知识图谱" in low or "louvain" in low or "实体对齐" in low:
            matched = find_existing(["知识图谱", "实体对齐"])
            entities.append(
                {
                    "id": "e_kg",
                    "name": "增量知识图谱",
                    "entity_type": "concept",
                    "summary": "通过实体对齐与溯源实现仅追加更新的知识网络",
                    "aliases": ["知识图谱", "KG"],
                    "matched_existing_id": matched,
                }
            )
            tags.append("知识图谱")

        if "修订新概念" in low or "独有主题" in low:
            entities.append(
                {
                    "id": "e_custom",
                    "name": "修订后独有主题",
                    "entity_type": "concept",
                    "summary": "笔记修订后新增的概念节点",
                    "aliases": [],
                    "matched_existing_id": None,
                }
            )

        if not entities:
            entities.append(
                {
                    "id": "e_note",
                    "name": "随手心得要点",
                    "entity_type": "concept",
                    "summary": "用户随手记录的核心思考",
                    "aliases": [],
                    "matched_existing_id": None,
                }
            )

        # 两两串联形成合理关系边
        for i in range(len(entities) - 1):
            edges.append(
                {
                    "source": entities[i]["id"],
                    "target": entities[i + 1]["id"],
                    "relation": "协同增强" if i % 2 == 0 else "支撑实现",
                    "confidence": "EXTRACTED" if i == 0 else "INFERRED",
                    "evidence": "笔记明确阐述了两者在个人知识系统中的协作方式。",
                    "weight": 1.0,
                }
            )

        payload = {
            "suggested_title": f"为什么{entities[0]['name']}适合个人知识系统演化？",
            "suggested_tags": tags[:3] or ["知识管理"],
            "entities": entities,
            "edges": edges,
        }
        return json.dumps(payload, ensure_ascii=False), {
            "prompt_tokens": 220,
            "completion_tokens": 140,
            "prompt_cache_hit_tokens": 0,
            "prompt_cache_miss_tokens": 220,
        }

    @staticmethod
    def _mock_pick_tags(user_text: str, query: str) -> list[str]:
        vm = re.search(r"【已有标签词表】\n([^\n]+)", user_text)
        if not vm:
            return []
        vocab = [x.strip() for x in vm.group(1).split("、") if x.strip() and x.strip() != "（无）"]
        ql = query.lower()
        picked: list[str] = []
        synonym_map = {
            "缓存优化": ["缓存", "省钱", "费用", "token", "cache", "折扣"],
            "LangGraph": ["langgraph", "stategraph", "状态图", "工作流"],
            "RAG": ["rag", "向量", "重排", "rerank", "切片"],
            "上下文记忆": ["记忆", "sqlitesaver", "历史", "多轮"],
            "知识图谱": ["图谱", "实体", "关系", "社区", "bfs"],
        }
        for tag in vocab:
            tl = tag.lower()
            if tl in ql or any(kw in ql for kw in synonym_map.get(tag, [])):
                if tag not in picked:
                    picked.append(tag)
        return picked[:4]

    async def chat_stream(
        self,
        messages: list[dict[str, str]],
        settings: dict[str, str],
        *,
        model_override: str | None = None,
        temperature: float = 0.4,
    ) -> AsyncIterator[dict[str, Any]]:
        self.stream_calls += 1
        self.recorded_stream_messages.append([dict(m) for m in messages])

        user_prompt = messages[-1]["content"]
        has_kg = "【知识图谱关联子图】" in user_prompt
        has_rag = "【知识库原文片段】" in user_prompt
        cite = " [1]" if has_rag else ""
        reply = (
            f"这是基于你的个人笔记生成的回答（图谱命中={has_kg}，RAG命中={has_rag}，历史消息数={len(messages) - 2}）{cite}。"
            "已结合全局图谱地图与检索片段完成综合梳理。"
        )
        yield {"type": "delta", "text": reply[:24]}
        yield {"type": "delta", "text": reply[24:]}

        # 模拟 DeepSeek 前缀缓存命中：首轮未命中，后续同前缀轮次命中率约 78%
        total_in = sum(len(m["content"]) for m in messages) // 2 + 120
        hit = int(total_in * 0.78) if self.stream_calls >= 2 else 0
        yield {
            "type": "usage",
            "usage": {
                "prompt_tokens": total_in,
                "completion_tokens": len(reply) // 2,
                "prompt_cache_hit_tokens": hit,
                "prompt_cache_miss_tokens": total_in - hit,
            },
        }
