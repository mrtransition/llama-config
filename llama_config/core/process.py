"""进程管理（方案 5.5 / FR-05）。

- stdout/stderr 直接重定向到日志文件，不使用无人消费的 PIPE。
- 状态机：IDLE → STARTING → RUNNING → STOPPING → IDLE（失败为 FAILED）。
- terminate → 超时 kill → wait；atexit 兜底清理。
"""

from __future__ import annotations

import atexit
import os
import queue
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .command import mask_command
from .config import DEFAULT_PORT, ProcessState

_CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


@dataclass
class ProcessEvent:
    kind: str  # state | log | error | ready
    message: str
    state: ProcessState | None = None


class ProcessManager:
    def __init__(self, log_dir: str | Path | None = None):
        self.log_dir = Path(log_dir) if log_dir else Path.home() / ".llama-config" / "logs"
        self.state: ProcessState = ProcessState.IDLE
        self.process: subprocess.Popen | None = None
        self.log_path: Path | None = None
        self._log_fh = None
        self.events: "queue.Queue[ProcessEvent]" = queue.Queue()
        self._monitor: threading.Thread | None = None
        self._stop_requested = False
        self._ready_at: float | None = None
        atexit.register(self.shutdown)

    # ------------------------------------------------------------------
    # 状态
    # ------------------------------------------------------------------
    @property
    def is_running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    @property
    def pid(self) -> int:
        return self.process.pid if self.process else 0

    def _set_state(self, state: ProcessState, message: str = "") -> None:
        self.state = state
        self.events.put(ProcessEvent("state", message or state.label, state))

    def drain_events(self) -> list[ProcessEvent]:
        items: list[ProcessEvent] = []
        while True:
            try:
                items.append(self.events.get_nowait())
            except queue.Empty:
                return items

    # ------------------------------------------------------------------
    # 启动 / 停止
    # ------------------------------------------------------------------
    def start(
        self,
        argv: list[str],
        *,
        host: str = "127.0.0.1",
        port: int = DEFAULT_PORT,
        ready_timeout: float = 120.0,
    ) -> bool:
        if self.is_running:
            self.events.put(ProcessEvent("error", "已有 llama-server 在运行。"))
            return False
        if not argv:
            self._set_state(ProcessState.FAILED, "启动命令为空")
            return False

        self.log_dir.mkdir(parents=True, exist_ok=True)
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        self.log_path = self.log_dir / f"llama-server-{timestamp}.log"
        try:
            self._log_fh = open(self.log_path, "w", encoding="utf-8", errors="replace")
        except OSError as exc:
            self._set_state(ProcessState.FAILED, f"无法创建日志文件：{exc}")
            return False

        self._log_fh.write("$ " + mask_command(argv) + "\n")
        self._log_fh.flush()
        self._stop_requested = False
        self._set_state(ProcessState.STARTING, "正在启动 llama-server…")

        try:
            self.process = subprocess.Popen(
                argv,
                stdin=subprocess.DEVNULL,
                stdout=self._log_fh,
                stderr=subprocess.STDOUT,
                creationflags=_CREATE_NO_WINDOW,
                cwd=os.getcwd(),
            )
        except (OSError, ValueError) as exc:
            self._set_state(ProcessState.FAILED, f"启动失败：{exc}")
            self._append_log(f"启动失败：{exc}\n")
            self._close_log()
            return False

        self._monitor = threading.Thread(
            target=self._monitor_loop,
            args=(host, port, ready_timeout),
            daemon=True,
            name="llama-server-monitor",
        )
        self._monitor.start()
        return True

    def _monitor_loop(self, host: str, port: int, ready_timeout: float) -> None:
        deadline = time.monotonic() + ready_timeout
        url = f"http://{host}:{port}/health"
        while not self._stop_requested and self.process and self.process.poll() is None:
            if self.state is ProcessState.STARTING and self._health_ok(url):
                self._ready_at = time.monotonic()
                self._set_state(ProcessState.RUNNING, "llama-server 已就绪")
                self.events.put(ProcessEvent("ready", f"服务就绪： http://{host}:{port}"))
                break
            if time.monotonic() > deadline:
                self._set_state(
                    ProcessState.RUNNING,
                    "健康检查超时，但进程仍在运行；请查看日志确认服务端口。",
                )
                self.events.put(ProcessEvent(
                    "log", f"{ready_timeout:.0f}s 内未通过 /health 检查，进程仍在后台运行。"
                ))
                break
            time.sleep(0.5)

        # 等待进程退出
        while self.process is not None:
            code = self.process.poll()
            if code is not None:
                break
            time.sleep(0.4)

        if self.process is not None and self.process.poll() is not None:
            code = self.process.returncode
            if self._stop_requested:
                self._set_state(ProcessState.IDLE, "llama-server 已停止")
            else:
                tail = self.error_tail()
                msg = f"llama-server 意外退出（code={code}）"
                if tail:
                    msg += "：" + tail
                self._set_state(ProcessState.FAILED, msg)
                self.events.put(ProcessEvent("error", msg))
            self._close_log()

    def stop(self, timeout: float = 10.0) -> bool:
        if self.process is None:
            self._set_state(ProcessState.IDLE, "未运行")
            return True
        if self.process.poll() is not None:
            self._close_log()
            self._set_state(ProcessState.IDLE, "未运行")
            return True

        self._stop_requested = True
        self._set_state(ProcessState.STOPPING, "正在停止 llama-server…")
        try:
            self.process.terminate()
        except OSError:
            pass
        try:
            self.process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.events.put(ProcessEvent("log", "terminate 超时，强制 kill。"))
            try:
                self.process.kill()
            except OSError:
                pass
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.events.put(ProcessEvent("error", "进程无法结束，请手动处理。"))
                self._set_state(ProcessState.FAILED, "进程无法结束")
                return False
        self._close_log()
        self.process = None
        self._set_state(ProcessState.IDLE, "llama-server 已停止")
        return True

    def shutdown(self) -> None:
        if self.process is not None and self.process.poll() is None:
            try:
                self.process.terminate()
                self.process.wait(timeout=3)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    self.process.kill()
                except OSError:
                    pass
        self._close_log()

    # ------------------------------------------------------------------
    # 日志
    # ------------------------------------------------------------------
    def _close_log(self) -> None:
        if self._log_fh:
            try:
                self._log_fh.flush()
                self._log_fh.close()
            except OSError:
                pass
            self._log_fh = None

    def _append_log(self, text: str) -> None:
        if self._log_fh:
            try:
                self._log_fh.write(text)
                self._log_fh.flush()
            except OSError:
                pass

    def tail_log(self, lines: int = 40) -> str:
        if not self.log_path or not self.log_path.exists():
            return ""
        try:
            with open(self.log_path, "r", encoding="utf-8", errors="replace") as fh:
                content = fh.readlines()
        except OSError:
            return ""
        return "".join(content[-lines:])

    def error_tail(self, lines: int = 12) -> str:
        text = self.tail_log(80)
        keywords = ("error", "failed", "fatal", "not found", "out of memory",
                    "couldn't", "cannot", "unable")
        hits = [line.strip() for line in text.splitlines()
                if any(k in line.lower() for k in keywords)]
        if not hits:
            return ""
        return " | ".join(hits[-lines:])[:500]

    @staticmethod
    def _health_ok(url: str) -> bool:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                return 200 <= resp.status < 300
        except (urllib.error.URLError, OSError, ValueError):
            return False
