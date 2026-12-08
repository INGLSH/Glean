"""朝花夕拾 · 桌面端与本地 Web 统一启动入口（完全兼容 PyInstaller --noconsole 无黑框运行）。"""

from __future__ import annotations

import json
import os
import socket
import sys
import threading
import time
import traceback
import urllib.request
import webbrowser
from pathlib import Path

import uvicorn

# 确保双击 .exe 或从任意工作目录执行时都能正确导入 backend 包
if not getattr(sys, "frozen", False):
    ROOT_DIR = Path(__file__).resolve().parent
    if str(ROOT_DIR) not in sys.path:
        sys.path.insert(0, str(ROOT_DIR))

from backend.config import APP_HOME_DIR, APP_NAME, DEFAULT_HOST, DEFAULT_PORT  # noqa: E402
from backend.oplog import OperationLogger  # noqa: E402
from backend.server import create_app  # noqa: E402

try:
    import webview  # pywebview 独立原生桌面窗口（底层直调 Windows WebView2）
except Exception:
    webview = None

NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def safe_print(msg: str) -> None:
    """兼容 --noconsole 打包模式（stdout 为 None 时绝不抛出异常）。"""
    if sys.stdout is not None:
        try:
            print(msg, flush=True)
        except Exception:
            pass


def is_our_server_running(host: str, port: int) -> bool:
    try:
        req = urllib.request.Request(f"http://{host}:{port}/api/health", method="GET")
        with NO_PROXY_OPENER.open(req, timeout=0.8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return bool(data.get("ready")) and data.get("app") == APP_NAME
    except Exception:
        return False


def wait_server_ready(host: str, port: int, timeout_s: float = 15.0) -> bool:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        if is_our_server_running(host, port):
            return True
        time.sleep(0.06)
    return False


def pick_available_port(host: str, preferred: int) -> int:
    for port in range(preferred, preferred + 30):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    return preferred


class DesktopAPI:
    """暴露给 pywebview 前端的 Windows 原生桌面能力（如文件另存为对话框）。"""

    def __init__(self, oplog: OperationLogger) -> None:
        self._window = None
        self._oplog = oplog

    def bind_window(self, win) -> None:
        self._window = win

    def save_text_file(self, filename: str, content: str, file_type_label: str = "JSON 文件 (*.json)") -> dict:
        if not self._window or webview is None:
            return {"ok": False, "error": "桌面窗口未就绪"}
        try:
            dialog_type = getattr(getattr(webview, "FileDialog", None), "SAVE", getattr(webview, "SAVE_DIALOG", 20))
            result = self._window.create_file_dialog(
                dialog_type,
                save_filename=filename,
                file_types=(file_type_label, "所有文件 (*.*)"),
            )
            if not result:
                return {"ok": False, "cancelled": True}
            save_path = result[0] if isinstance(result, (list, tuple)) else str(result)
            if not save_path:
                return {"ok": False, "cancelled": True}
            Path(save_path).write_text(content or "", encoding="utf-8")
            self._oplog.record("原生另存文件", f"路径={save_path}")
            return {"ok": True, "path": save_path}
        except Exception as exc:
            self._oplog.record("原生另存失败", str(exc))
            return {"ok": False, "error": str(exc)}


def main() -> None:
    oplog = OperationLogger(APP_HOME_DIR / "log.txt")
    headless = "--headless" in sys.argv or "--no-browser" in sys.argv
    is_frozen = getattr(sys, "frozen", False)
    desktop_mode = (is_frozen or "--desktop" in sys.argv) and (not headless) and (webview is not None)

    preferred_port = DEFAULT_PORT
    for arg in sys.argv[1:]:
        if arg.startswith("--port="):
            try:
                preferred_port = int(arg.split("=", 1)[1])
            except ValueError:
                pass

    # 桌面模式下若检测到同端口已有「朝花夕拾」实例运行，直接复用该后端并拉起窗口（避免重复锁库）
    if desktop_mode and is_our_server_running(DEFAULT_HOST, preferred_port):
        url = f"http://{DEFAULT_HOST}:{preferred_port}"
        oplog.record("应用启动", f"复用已有后端实例打开桌面窗口 ({url})")
        api = DesktopAPI(oplog)
        win = webview.create_window(
            f"{APP_NAME} · 个人知识图谱与 RAG 笔记库",
            url,
            width=1340,
            height=860,
            min_size=(960, 620),
            background_color="#F5F1E8",
            text_select=True,
            js_api=api,
        )
        api.bind_window(win)
        webview.start(gui="edgechromium")
        oplog.record("应用退出", "桌面窗口已关闭")
        return

    port = pick_available_port(DEFAULT_HOST, preferred_port)
    url = f"http://{DEFAULT_HOST}:{port}"
    app = create_app(log_path=oplog.log_path)

    # 关键：log_config=None 彻底避免 --noconsole 模式下 uvicorn 访问 None.isatty() 崩溃
    uv_config = uvicorn.Config(
        app,
        host=DEFAULT_HOST,
        port=port,
        log_config=None,
        access_log=False,
        timeout_graceful_shutdown=1,
    )
    server = uvicorn.Server(uv_config)
    # 后台线程启动 uvicorn 时禁用信号注册，防止在非主线程报 ValueError
    server.install_signal_handlers = lambda: None

    if desktop_mode:
        srv_thread = threading.Thread(target=server.run, daemon=True)
        srv_thread.start()
        ready = wait_server_ready(DEFAULT_HOST, port, timeout_s=15.0)
        oplog.record("应用启动", f"桌面窗口模式 ({url}) | 后端就绪={ready}")

        exit_logged = False

        def _record_exit_once() -> None:
            nonlocal exit_logged
            if not exit_logged:
                exit_logged = True
                oplog.record("应用退出", "朝花夕拾桌面端已安全关闭")

        api = DesktopAPI(oplog)
        win = webview.create_window(
            f"{APP_NAME} · 个人知识图谱与 RAG 笔记库",
            url,
            width=1340,
            height=860,
            min_size=(960, 620),
            background_color="#F5F1E8",
            text_select=True,
            js_api=api,
        )
        api.bind_window(win)
        try:
            win.events.closed += _record_exit_once
        except Exception:
            pass

        webview_failed = False
        try:
            webview.start(gui="edgechromium")
        except Exception:
            webview_failed = True
            oplog.record("桌面窗口异常", traceback.format_exc().splitlines()[-1])

        if webview_failed:
            webbrowser.open(url)
            try:
                srv_thread.join()
            except KeyboardInterrupt:
                pass
            _record_exit_once()
        else:
            server.should_exit = True
            server.force_exit = True
            srv_thread.join(timeout=1.5)
            try:
                rt = getattr(app.state, "runtime", None)
                if rt is not None:
                    rt.close()
            except Exception:
                pass
            _record_exit_once()
            # 防止 pythonnet / WebView2 托管线程残留后台僵尸进程
            os._exit(0)
        return

    # 源码开发或 --headless 模式
    safe_print(f"🌸 {APP_NAME} 正在启动：{url}")
    oplog.record("应用启动", f"{'无头服务模式' if headless else '本地Web模式'} ({url})")
    if not headless:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        uvicorn.run(
            app,
            host=DEFAULT_HOST,
            port=port,
            log_config=None if is_frozen else uvicorn.config.LOGGING_CONFIG,
            access_log=False,
        )
    finally:
        oplog.record("应用退出", "本地服务已停止")


if __name__ == "__main__":
    main()
