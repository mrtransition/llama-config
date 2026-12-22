"""进程管理（方案 5.5 / FR-05）。

- stdout/stderr 直接重定向到日志文件，不使用无人消费的 PIPE。
- 状态机：IDLE → STARTING → RUNNING → STOPPING → IDLE（失败为 FAILED）。
- terminate → 超时 kill → wait；atexit 兜底清理。
- 所有状态与进程引用由可重入锁保护，监控线程带 generation 校验，避免快速启停时旧线程覆盖新进程状态。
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
        self._lock = threading.RLock()
        self._generation = 0
        atexit.register(self.shutdown)

    # ------------------------------------------------------------------
    # 状态
    # ------------------------------------------------------------------
    @property
    def is_running(self) -> bool:
        with self._lock:
            proc = self.process
            return proc is not None and proc.poll() is None

    @property
    def pid(self) -> int:
        with self._lock:
            return self.process.pid if self.process else 0

    def _set_state(self, state: ProcessState, message: str = "") -> None:
        with self._lock:
            self.state = state
            self.events.put(ProcessEvent("state", message or state.label, state))

    def _is_current(self, generation: int, proc: subprocess.Popen) -> bool:
        return self._generation == generation and self.process is proc

    def drain_events(self) -> list[ProcessEvent]:
        items: list[ProcessEvent] = []
        while True:
            try:
                items.append(self.events.get_nowait())
            except queue.Empty:
                return items

    def _next_log_path(self) -> Path:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        candidate = self.log_dir / f"llama-server-{stamp}.log"
        suffix = 1
        while candidate.exists():
            candidate = self.log_dir / f"llama-server-{stamp}-{suffix}.log"
            suffix += 1
        return candidate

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
        with self._lock:
            if self.state in (ProcessState.STARTING, ProcessState.STOPPING):
                self.events.put(ProcessEvent("error", "正在启动或停止 llama-server，请稍候"))
                return False
            if self.is_running:
                self.events.put(ProcessEvent("error", "已有 llama-server 在运行"))
                return False
            if not argv:
                self._set_state(ProcessState.FAILED, "启动命令为空")
                return False

            if self.process is not None:
                self._close_log()
                self.process = None

            self.log_dir.mkdir(parents=True, exist_ok=True)
            self.log_path = self._next_log_path()
            try:
                self._log_fh = open(self.log_path, "w", encoding="utf-8", errors="replace")
            except OSError as exc:
                self._set_state(ProcessState.FAILED, f"无法创建日志文件：{exc}")
                return False

            self._log_fh.write("$ " + mask_command(argv) + "\n")
            self._log_fh.flush()
            self._stop_requested = False
            self._ready_at = None
            self._generation += 1
            generation = self._generation
            self._set_state(ProcessState.STARTING, "正在启动 llama-server…")

            try:
                proc = subprocess.Popen(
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

            self.process = proc
            self._monitor = threading.Thread(
                target=self._monitor_loop,
                args=(generation, proc, host, port, ready_timeout),
                daemon=True,
                name=f"llama-server-monitor-{generation}",
            )
            self._monitor.start()
            return True

    def _monitor_loop(
        self,
        generation: int,
        proc: subprocess.Popen,
        host: str,
        port: int,
        ready_timeout: float,
    ) -> None:
        deadline = time.monotonic() + ready_timeout
        url = f"http://{host}:{port}/health"
        while True:
            with self._lock:
                if not self._is_current(generation, proc) or self._stop_requested:
                    return
            if proc.poll() is not None:
                break
            with self._lock:
                state = self.state
            if state is ProcessState.STARTING and self._health_ok(url):
                with self._lock:
                    if not self._is_current(generation, proc) or self._stop_requested:
                        return
                    self._ready_at = time.monotonic()
                    self._set_state(ProcessState.RUNNING, "llama-server 已就绪")
                    self.events.put(ProcessEvent("ready", f"服务就绪：http://{host}:{port}"))
                break
            if time.monotonic() > deadline:
                with self._lock:
                    if not self._is_current(generation, proc) or self._stop_requested:
                        return
                    self._set_state(
                        ProcessState.RUNNING,
                        "健康检查超时，但进程仍在运行；请查看日志确认服务端口",
                    )
                    self.events.put(ProcessEvent(
                        "log", f"{ready_timeout:.0f}s 内未通过 /health 检查，进程仍在后台运行"
                    ))
                break
            time.sleep(0.2)

        while True:
            with self._lock:
                if not self._is_current(generation, proc) or self._stop_requested:
                    return
            if proc.poll() is not None:
                break
            time.sleep(0.2)

        with self._lock:
            if not self._is_current(generation, proc) or self._stop_requested:
                return
            code = proc.returncode
            tail = self.error_tail()
            msg = f"llama-server 意外退出（code={code}）"
            if tail:
                msg += "：" + tail
            self._set_state(ProcessState.FAILED, msg)
            self.events.put(ProcessEvent("error", msg))
            self._close_log()

    def stop(self, timeout: float = 10.0) -> bool:
        with self._lock:
            proc = self.process
            if proc is None:
                if self.state is not ProcessState.IDLE:
                    self._set_state(ProcessState.IDLE, "未运行")
                return True
            if proc.poll() is not None:
                self._close_log()
                self.process = None
                self._set_state(ProcessState.IDLE, "未运行")
                return True

            self._stop_requested = True
            self._set_state(ProcessState.STOPPING, "正在停止 llama-server…")

        try:
            proc.terminate()
        except OSError:
            pass
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.events.put(ProcessEvent("log", "terminate 超时，强制 kill"))
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.events.put(ProcessEvent("error", "进程无法结束，请手动处理"))
                with self._lock:
                    if self.process is proc:
                        self._set_state(ProcessState.FAILED, "进程无法结束")
                return False

        with self._lock:
            if self.process is proc:
                self._close_log()
                self.process = None
                self._stop_requested = False
                self._set_state(ProcessState.IDLE, "llama-server 已停止")
        return True

    def shutdown(self) -> None:
        with self._lock:
            proc = self.process
            self._stop_requested = True
            self._generation += 1
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    proc.kill()
                except OSError:
                    pass
        with self._lock:
            self._close_log()
            self.process = None

    # ------------------------------------------------------------------
    # 日志
    # ------------------------------------------------------------------
    def _close_log(self) -> None:
        with self._lock:
            if self._log_fh:
                try:
                    self._log_fh.flush()
                    self._log_fh.close()
                except OSError:
                    pass
                self._log_fh = None

    def _append_log(self, text: str) -> None:
        with self._lock:
            if self._log_fh:
                try:
                    self._log_fh.write(text)
                    self._log_fh.flush()
                except OSError:
                    pass

    def tail_log(self, lines: int = 40) -> str:
        path = self.log_path
        if not path or not path.exists():
            return ""
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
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
