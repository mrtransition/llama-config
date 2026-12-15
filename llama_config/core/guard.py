"""启动前资源守卫与停止后释放校验（方案 5.3）。"""

from __future__ import annotations

import os
import socket
import time

from .config import (
    CheckLevel,
    EstimateResult,
    FitStatus,
    GuardResult,
    HardwareProfile,
    ReleaseReport,
    ResourceSnapshot,
)


def port_in_use(host: str, port: int, timeout: float = 0.3) -> bool:
    """端口是否已有服务在监听（用于启动前快速预检）。

    只做 connect 探测：TIME_WAIT 的旧连接不会误判为占用。
    """

    target = host.strip() or "127.0.0.1"
    if target in ("0.0.0.0", "::", "*"):
        target = "127.0.0.1"
    if target in ("localhost",):
        target = "127.0.0.1"
    try:
        with socket.create_connection((target, int(port)), timeout=timeout):
            return True
    except (OSError, ValueError):
        return False


def _process_rss_gb(pid: int) -> float:
    if not pid:
        return 0.0
    try:
        import psutil  # 可选依赖

        proc = psutil.Process(pid)
        total = proc.memory_info().rss
        for child in proc.children(recursive=True):
            try:
                total += child.memory_info().rss
            except Exception:
                pass
        return total / 1e9
    except Exception:
        pass
    # 标准库回退
    if os.name != "nt":
        try:
            with open(f"/proc/{pid}/status", "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1]) / 1e6
        except (OSError, ValueError):
            pass
    return 0.0


class ResourceGuard:
    def __init__(self, gpu_probe=None):
        if gpu_probe is None:
            from .hardware import gpu_used_mb as gpu_probe
        self._gpu_probe = gpu_probe

    def snapshot(self, pid: int = 0) -> ResourceSnapshot:
        return ResourceSnapshot(
            timestamp=time.time(),
            gpu_used_gb=round(self._gpu_probe() / 1024.0, 3),
            rss_gb=round(_process_rss_gb(pid), 3),
            process_pid=pid,
        )

    def preflight(
        self, est: EstimateResult, hw: HardwareProfile, pid: int = 0
    ) -> GuardResult:
        messages: list[str] = []
        allowed = True
        level = CheckLevel.OK
        baseline = self.snapshot(pid)

        if est.status is FitStatus.OOM:
            allowed = False
            level = CheckLevel.DANGER
            messages.append(
                f"估算峰值 {est.gpu_total_gb:.2f} GB 超出可用内存，启动后很可能 OOM。"
            )
        elif hw.vram_gb and est.gpu_total_gb > hw.vram_gb * 1.02:
            level = CheckLevel.WARN
            messages.append(
                f"估算显存 {est.gpu_total_gb:.2f} GB 超过 {hw.vram_gb:.2f} GB，"
                f"将回退部分层到 CPU。"
            )
        elif est.cpu_weight_gb and hw.ram_gb and est.cpu_weight_gb > hw.ram_gb * 0.8:
            allowed = False
            level = CheckLevel.DANGER
            messages.append(
                f"CPU 侧权重 {est.cpu_weight_gb:.2f} GB 超出系统内存安全阈值。"
            )
        else:
            messages.append(
                f"资源预检通过：估算 {est.gpu_total_gb:.2f} GB"
                + (f" / {hw.vram_gb:.1f} GB 显存" if hw.vram_gb else "（CPU 模式）")
            )
        return GuardResult(allowed=allowed, level=level, messages=messages, baseline=baseline)

    def verify_release(
        self,
        baseline: ResourceSnapshot,
        *,
        current_pid: int = 0,
        tolerance: float = 0.05,
    ) -> ReleaseReport:
        now = self.snapshot(current_pid)
        gpu_delta = baseline.gpu_used_gb - now.gpu_used_gb
        rss_delta = baseline.rss_gb - now.rss_gb
        messages: list[str] = []

        gpu_limit = max(baseline.gpu_used_gb * tolerance, 0.2)
        gpu_ok = now.gpu_used_gb - baseline.gpu_used_gb <= gpu_limit
        rss_ok = True
        if baseline.rss_gb:
            rss_ok = now.rss_gb <= baseline.rss_gb * (1 + tolerance) + 0.1

        if gpu_ok:
            messages.append(
                f"GPU 显存已回到基线（当前 {now.gpu_used_gb:.2f} GB，基线 {baseline.gpu_used_gb:.2f} GB）。"
            )
        else:
            messages.append(
                f"GPU 显存仍比基线高 {-gpu_delta:.2f} GB，可能仍有残留进程。"
            )
        if rss_ok:
            messages.append(f"RSS 已释放（回收 {rss_delta:.2f} GB）。")
        else:
            messages.append("RSS 尚未回到基线，请检查是否还有 llama-server 子进程。")

        return ReleaseReport(
            released=gpu_ok and rss_ok,
            gpu_released_gb=round(max(gpu_delta, 0.0), 3),
            rss_released_gb=round(max(rss_delta, 0.0), 3),
            messages=messages,
        )
