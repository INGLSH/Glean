"""朝花夕拾 · 用户操作日志模块（写入 exe/项目同级 log.txt，格式包含时间与操作名）。"""

from __future__ import annotations

import threading
from datetime import datetime
from pathlib import Path

from .config import APP_HOME_DIR


class OperationLogger:
    """线程安全 UTF-8 操作日志记录器，永不因无控制台或磁盘异常阻断主流程。"""

    def __init__(self, log_path: Path | None = None) -> None:
        self.log_path = Path(log_path) if log_path else (APP_HOME_DIR / "log.txt")
        self._lock = threading.Lock()
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass

    def record(self, action: str, detail: str = "") -> None:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        clean_action = (action or "未知操作").replace("\r", " ").replace("\n", " ").strip()
        clean_detail = (detail or "").replace("\r", " ").replace("\n", " ").strip()
        line = f"[{ts}] [{clean_action}] {clean_detail}".rstrip() + "\n"
        with self._lock:
            try:
                with self.log_path.open("a", encoding="utf-8") as f:
                    f.write(line)
            except Exception:
                pass
