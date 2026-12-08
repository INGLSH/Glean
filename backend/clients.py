"""朝花夕拾 · DeepSeek 与硅基流动异步 HTTP 客户端封装（支持前缀缓存 usage 解析与 Mock 注入）。"""

from __future__ import annotations

import asyncio
import json
import re
import urllib.parse
from collections.abc import AsyncIterator
from typing import Any

import httpx


def _is_local_url(url: str) -> bool:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


def strip_think_tags(text: str) -> str:
    return re.sub(r"<think>[\s\S]*?</think>", "", text or "", flags=re.IGNORECASE).strip()


def parse_json_object(raw_text: str) -> dict[str, Any]:
    """容错解析模型输出的 JSON（兼容 <think> 思考块与 Markdown 代码围栏）。"""
    cleaned = strip_think_tags(raw_text)
    if not cleaned:
        raise ValueError("模型返回内容为空")
    # 优先尝试直接解析
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # 剥离 ```json ... ``` 围栏
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, flags=re.IGNORECASE)
    if fenced:
        candidate = fenced.group(1).strip()
        obj = json.loads(candidate)
        if isinstance(obj, dict):
            return obj
    # 回退截取最外层花括号
    first = cleaned.find("{")
    last = cleaned.rfind("}")
    if first != -1 and last > first:
        obj = json.loads(cleaned[first : last + 1])
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"无法从响应中提取合法 JSON 对象：{cleaned[:200]}")


class CloudLLMClient:
    """生产级异步客户端：DeepSeek 对话/抽取（SSE + 前缀缓存统计）+ 硅基流动 Embedding/Rerank。"""

    def _make_client(self, url: str, timeout: float) -> httpx.AsyncClient:
        # 本机地址禁用代理，外部地址继承系统/环境配置
        return httpx.AsyncClient(timeout=timeout, trust_env=not _is_local_url(url))

    async def embed_texts(self, texts: list[str], settings: dict[str, str]) -> list[list[float]]:
        if not texts:
            return []
        api_key = settings.get("siliconflow_api_key", "").strip()
        base_url = settings.get("siliconflow_base_url", "https://api.siliconflow.cn/v1").strip().rstrip("/")
        model = settings.get("embedding_model", "BAAI/bge-m3").strip() or "BAAI/bge-m3"
        if not api_key:
            raise RuntimeError("请先在「设置」中填写硅基流动 API Key")

        url = f"{base_url}/embeddings"
        all_vecs: list[list[float]] = []
        batch_size = 32
        async with self._make_client(url, timeout=60.0) as client:
            for i in range(0, len(texts), batch_size):
                batch = [t[:6000] for t in texts[i : i + batch_size]]
                resp = await client.post(
                    url,
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json={"model": model, "input": batch},
                )
                if resp.status_code >= 400:
                    raise RuntimeError(f"硅基流动向量化失败 (HTTP {resp.status_code})：{resp.text[:300]}")
                data = resp.json()
                items = sorted(data.get("data") or [], key=lambda x: x["index"])
                if len(items) != len(batch):
                    raise RuntimeError("硅基流动向量化返回条数不匹配")
                all_vecs.extend(it["embedding"] for it in items)
        return all_vecs

    async def rerank_documents(
        self,
        query: str,
        docs: list[str],
        settings: dict[str, str],
        top_n: int,
    ) -> list[tuple[int, float]]:
        if not docs:
            return []
        api_key = settings.get("siliconflow_api_key", "").strip()
        base_url = settings.get("siliconflow_base_url", "https://api.siliconflow.cn/v1").strip().rstrip("/")
        model = settings.get("rerank_model", "BAAI/bge-reranker-v2-m3").strip() or "BAAI/bge-reranker-v2-m3"
        if not api_key:
            raise RuntimeError("请先在「设置」中填写硅基流动 API Key")

        url = f"{base_url}/rerank"
        clipped = [d[:3500] for d in docs]
        async with self._make_client(url, timeout=35.0) as client:
            resp = await client.post(
                url,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={"model": model, "query": query[:1500], "documents": clipped, "top_n": min(top_n, len(clipped))},
            )
            if resp.status_code >= 400:
                raise RuntimeError(f"硅基流动重排失败 (HTTP {resp.status_code})：{resp.text[:300]}")
            data = resp.json()
            results = data.get("results") or []
            return [(int(it["index"]), float(it["relevance_score"])) for it in results]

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
        api_key = settings.get("deepseek_api_key", "").strip()
        base_url = settings.get("deepseek_base_url", "https://api.deepseek.com").strip().rstrip("/")
        model = (model_override or settings.get("deepseek_model", "deepseek-chat")).strip() or "deepseek-chat"
        if not api_key:
            raise RuntimeError("请先在「设置」中填写 DeepSeek API Key")

        url = f"{base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if json_mode and "reasoner" not in model.lower():
            payload["response_format"] = {"type": "json_object"}
            # 智谱 GLM-4.5+/5.x 默认开启深度思考，会消耗大量 reasoning_tokens 导致短 JSON 被截断，
            # 在结构化 JSON 抽取/标签分析/查询改写场景显式关闭思考以保证速度与完整输出
            if "glm" in model.lower() or "bigmodel.cn" in base_url.lower():
                payload["thinking"] = {"type": "disabled"}

        async with self._make_client(url, timeout=120.0) as client:
            resp = None
            for attempt in range(4):
                resp = await client.post(
                    url,
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json=payload,
                )
                if resp.status_code == 429 and attempt < 3:
                    await asyncio.sleep(2.0 * (2**attempt))
                    continue
                break
            assert resp is not None
            if resp.status_code >= 400:
                raise RuntimeError(f"LLM 调用失败 (HTTP {resp.status_code})：{resp.text[:300]}")
            data = resp.json()
            content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            usage = self._extract_usage(data.get("usage") or {})
            return content, usage

    async def chat_stream(
        self,
        messages: list[dict[str, str]],
        settings: dict[str, str],
        *,
        model_override: str | None = None,
        temperature: float = 0.4,
    ) -> AsyncIterator[dict[str, Any]]:
        api_key = settings.get("deepseek_api_key", "").strip()
        base_url = settings.get("deepseek_base_url", "https://api.deepseek.com").strip().rstrip("/")
        model = (model_override or settings.get("deepseek_model", "deepseek-chat")).strip() or "deepseek-chat"
        if not api_key:
            raise RuntimeError("请先在「设置」中填写 DeepSeek API Key")

        url = f"{base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if "reasoner" not in model.lower():
            payload["temperature"] = temperature

        async with self._make_client(url, timeout=180.0) as client:
            for attempt in range(4):
                async with client.stream(
                    "POST",
                    url,
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json=payload,
                ) as resp:
                    if resp.status_code == 429 and attempt < 3:
                        await resp.aread()
                        await asyncio.sleep(2.5 * (2**attempt))
                        continue
                    if resp.status_code >= 400:
                        err_text = (await resp.aread()).decode("utf-8", errors="replace")
                        raise RuntimeError(f"LLM 流式对话失败 (HTTP {resp.status_code})：{err_text[:300]}")
                    async for line in resp.aiter_lines():
                        s = line.strip()
                        if not s or not s.startswith("data:"):
                            continue
                        data_str = s[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                        except Exception:
                            continue
                        if chunk.get("usage"):
                            yield {"type": "usage", "usage": self._extract_usage(chunk["usage"])}
                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}
                        rc = delta.get("reasoning_content")
                        if rc:
                            yield {"type": "reasoning", "text": rc}
                        txt = delta.get("content")
                        if txt:
                            yield {"type": "delta", "text": txt}
                    break

    async def test_connectivity(self, settings: dict[str, str]) -> dict[str, Any]:
        res: dict[str, Any] = {
            "deepseek_ok": False,
            "deepseek_msg": "未填写 DeepSeek API Key",
            "silicon_ok": False,
            "silicon_msg": "未填写硅基流动 API Key（整理与检索必填）",
        }
        if settings.get("deepseek_api_key", "").strip():
            try:
                _, _ = await self.chat_complete(
                    [{"role": "user", "content": "hi"}],
                    settings,
                    max_tokens=8,
                )
                res["deepseek_ok"] = True
                res["deepseek_msg"] = f"连接成功（{settings.get('deepseek_model', 'deepseek-chat')}）"
            except Exception as exc:
                res["deepseek_msg"] = str(exc)

        if settings.get("siliconflow_api_key", "").strip():
            try:
                vecs = await self.embed_texts(["连通性测试"], settings)
                dim = len(vecs[0]) if vecs else 0
                _ = await self.rerank_documents("测试", ["测试文档片段"], settings, top_n=1)
                res["silicon_ok"] = True
                res["silicon_msg"] = (
                    f"向量({settings.get('embedding_model', 'BAAI/bge-m3')}, {dim}维) + "
                    f"重排({settings.get('rerank_model', 'BAAI/bge-reranker-v2-m3')}) 全部连通"
                )
            except Exception as exc:
                res["silicon_msg"] = str(exc)
        return res

    @staticmethod
    def _extract_usage(raw: dict[str, Any]) -> dict[str, int]:
        prompt_tokens = int(raw.get("prompt_tokens") or 0)
        completion_tokens = int(raw.get("completion_tokens") or 0)
        # 兼容 DeepSeek 字段与 OpenAI prompt_tokens_details.cached_tokens 字段
        hit = int(raw.get("prompt_cache_hit_tokens") or 0)
        if hit == 0 and isinstance(raw.get("prompt_tokens_details"), dict):
            hit = int(raw["prompt_tokens_details"].get("cached_tokens") or 0)
        miss = int(raw.get("prompt_cache_miss_tokens") or max(0, prompt_tokens - hit))
        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "prompt_cache_hit_tokens": hit,
            "prompt_cache_miss_tokens": miss,
        }
