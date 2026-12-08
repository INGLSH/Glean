"""朝花夕拾 · 全局配置与路径解析（兼容源码运行与 PyInstaller 打包）。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

APP_NAME = "朝花夕拾"
APP_VERSION = "1.0.0"
DEFAULT_HOST = os.environ.get("ZHAOHUA_HOST", "127.0.0.1")
DEFAULT_PORT = int(os.environ.get("ZHAOHUA_PORT", "8788"))

if getattr(sys, "frozen", False):
    RESOURCE_DIR = Path(getattr(sys, "_MEIPASS"))
    APP_HOME_DIR = Path(sys.executable).resolve().parent
else:
    RESOURCE_DIR = Path(__file__).resolve().parent.parent
    APP_HOME_DIR = RESOURCE_DIR

STATIC_DIR = RESOURCE_DIR / "static"
DEFAULT_DATA_DIR = Path(os.environ.get("ZHAOHUA_DATA_DIR", str(APP_HOME_DIR / "data")))
LEGACY_KB_DB_CANDIDATE = APP_HOME_DIR.parent / "local_personal_kb" / "data" / "personal_kb.db"

DEFAULT_SETTINGS: dict[str, str] = {
    "deepseek_api_key": "",
    "deepseek_base_url": "https://api.deepseek.com",
    "deepseek_model": "deepseek-chat",
    "organize_model": "deepseek-chat",
    "siliconflow_api_key": "",
    "siliconflow_base_url": "https://api.siliconflow.cn/v1",
    "embedding_model": "BAAI/bge-m3",
    "rerank_model": "BAAI/bge-reranker-v2-m3",
    "top_k": "5",
    "score_threshold": "0.22",
    "kg_hops": "2",
    "kg_max_edges": "18",
    "history_window": "8",
    "summary_trigger_turns": "10",
    "enable_kg": "true",
    "enable_rag": "true",
    "enable_query_rewrite": "true",
    "selected_notebook_ids": "",
    "system_prompt": "",
    "theme": "light",
}

ENV_FALLBACK_KEYS: dict[str, str] = {
    "deepseek_api_key": "DEEPSEEK_API_KEY",
    "deepseek_base_url": "DEEPSEEK_BASE_URL",
    "siliconflow_api_key": "SILICONFLOW_API_KEY",
    "siliconflow_base_url": "SILICONFLOW_BASE_URL",
}

NOTEBOOK_PALETTE = [
    "#1F5663",  # 墨青
    "#B85D3B",  # 朱砂琥珀
    "#5B7A5E",  # 松烟青
    "#7A5C87",  # 丁香紫
    "#9E7B43",  # 枯茶金
    "#4B6584",  # 远山蓝
]


def load_dotenv_map(base_dir: Path | None = None) -> dict[str, str]:
    """轻量读取项目目录 .env 文件，不引入额外强制依赖。"""
    env_map: dict[str, str] = {}
    root = base_dir or APP_HOME_DIR
    env_file = root / ".env"
    if not env_file.is_file():
        return env_map
    try:
        for raw_line in env_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k:
                env_map[k] = v
    except Exception:
        pass
    return env_map


def parse_bool(val: object, default: bool = False) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return default
    return str(val).strip().lower() in ("1", "true", "yes", "on")


def parse_int(val: object, default: int, lo: int, hi: int) -> int:
    try:
        n = int(str(val).strip())
    except Exception:
        n = default
    return max(lo, min(hi, n))


def parse_float(val: object, default: float, lo: float, hi: float) -> float:
    try:
        x = float(str(val).strip())
    except Exception:
        x = default
    return max(lo, min(hi, x))
