"""硬件检测与 GPU 探测（方案 5 的 Adapters 层）。"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys

from .config import HardwareProfile

_CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def _run(cmd: list[str], timeout: float = 4.0) -> str:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            creationflags=_CREATE_NO_WINDOW,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    if proc.returncode != 0:
        return ""
    return proc.stdout


def _total_ram_gb() -> float:
    if os.name == "nt":
        try:
            import ctypes

            class MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MemoryStatusEx()
            status.dwLength = ctypes.sizeof(MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return status.ullTotalPhys / 1e9
        except Exception:
            pass
    elif sys.platform == "darwin":
        out = _run(["sysctl", "-n", "hw.memsize"])
        try:
            return int(out.strip()) / 1e9
        except ValueError:
            pass
    else:
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        return int(line.split()[1]) / 1e6
        except OSError:
            pass
    return 0.0


def _cpu_name() -> str:
    if os.name == "nt":
        out = _run([
            "powershell", "-NoProfile", "-Command",
            "(Get-CimInstance Win32_Processor | Select-Object -First 1).Name",
        ])
        if out.strip():
            return out.strip()
    if sys.platform == "darwin":
        out = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
        if out.strip():
            return out.strip()
        return "Apple Silicon"
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _nvidia_gpus() -> list[tuple[str, float]]:
    if not shutil.which("nvidia-smi"):
        return []
    out = _run([
        "nvidia-smi",
        "--query-gpu=name,memory.total",
        "--format=csv,noheader,nounits",
    ])
    gpus: list[tuple[str, float]] = []
    for line in out.splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            mib = float(parts[1])
        except ValueError:
            continue
        gpus.append((parts[0], mib / 1024.0))
    return gpus


def _rocm_gpus() -> list[tuple[str, float]]:
    if not shutil.which("rocm-smi"):
        return []
    out = _run(["rocm-smi", "--showproductname", "--showmeminfo", "vram"])
    name = ""
    total = 0.0
    for line in out.splitlines():
        if "Card series" in line or "Card model" in line:
            name = line.split(":", 1)[-1].strip()
        match = re.search(r"VRAM Total Memory \(B\):\s*(\d+)", line)
        if match:
            total = int(match.group(1)) / 1e9
    if total:
        return [(name or "AMD GPU", total)]
    return []


def _apple_gpu() -> list[tuple[str, float]]:
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return []
    out = _run(["system_profiler", "SPDisplaysDataType"], timeout=6)
    name = "Apple Silicon GPU"
    match = re.search(r"Chipset Model:\s*(.+)", out)
    if match:
        name = match.group(1).strip()
    # 统一内存：GPU 可用量取系统内存的一部分
    return [(name, _total_ram_gb() * 0.7)]


def probe_gpus() -> list[tuple[str, float, str]]:
    """返回 [(名称, 显存GB, 后端)]。"""

    result: list[tuple[str, float, str]] = []
    for name, vram in _nvidia_gpus():
        result.append((name, vram, "CUDA"))
    if not result:
        for name, vram in _rocm_gpus():
            result.append((name, vram, "ROCm"))
    if not result:
        for name, vram in _apple_gpu():
            result.append((name, vram, "Metal"))
    return result


def display_adapters() -> list[str]:
    """没有可用计算后端时，至少列出显示适配器名称，便于提示用户。"""

    if os.name == "nt":
        out = _run([
            "powershell", "-NoProfile", "-Command",
            "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name",
        ])
        names = [line.strip() for line in out.splitlines() if line.strip()]
        if names:
            return names
    if sys.platform.startswith("linux") and shutil.which("lspci"):
        out = _run(["lspci"])
        names = []
        for line in out.splitlines():
            if "VGA compatible controller" in line or "3D controller" in line:
                names.append(line.split(":", 2)[-1].strip())
        return names
    return []



def gpu_used_mb() -> float:
    """当前所有 NVIDIA GPU 的已用显存（MB），不可用时返回 0。"""

    if not shutil.which("nvidia-smi"):
        return 0.0
    out = _run([
        "nvidia-smi",
        "--query-gpu=memory.used",
        "--format=csv,noheader,nounits",
    ])
    total = 0.0
    for line in out.splitlines():
        try:
            total += float(line.strip())
        except ValueError:
            continue
    return total


def driver_version(backend: str) -> str:
    """记录 GPU 驱动版本，便于基准复现（开发计划 2.3）。"""

    if backend == "CUDA" and shutil.which("nvidia-smi"):
        out = _run([
            "nvidia-smi",
            "--query-gpu=driver_version",
            "--format=csv,noheader,nounits",
        ])
        lines = [line.strip() for line in out.splitlines() if line.strip()]
        return lines[0] if lines else ""
    if backend == "ROCm" and shutil.which("rocm-smi"):
        out = _run(["rocm-smi", "--showdriverversion"])
        for line in out.splitlines():
            if "driver" in line.lower():
                return line.split(":", 1)[-1].strip()
    return ""


class HardwareDetector:
    def detect(self, selected_index: int = 0) -> HardwareProfile:
        gpus = probe_gpus()
        profile = HardwareProfile(
            ram_gb=round(_total_ram_gb(), 1),
            cpu_cores=os.cpu_count() or 0,
            cpu_name=_cpu_name(),
            os_name=platform.platform(terse=True),
            detected=True,
        )
        if gpus:
            idx = min(max(selected_index, 0), len(gpus) - 1)
            name, vram, backend = gpus[idx]
            profile.gpu_name = name
            profile.vram_gb = round(vram, 1)
            profile.backend = backend
            profile.driver = driver_version(backend)
            profile.gpu_count = len(gpus)
            if len(gpus) > 1:
                profile.notes.append(f"检测到 {len(gpus)} 块 GPU，估算按第 {idx + 1} 块计算。")
        else:
            adapters = display_adapters()
            if adapters:
                profile.gpu_name = adapters[0]
                profile.notes.append(
                    "检测到显示适配器，但未找到 CUDA / ROCm / Metal 运行时；"
                    "将按 CPU 后端估算，安装对应后端后可重新检测。"
                )
            else:
                profile.notes.append("未检测到可用的 CUDA / ROCm / Metal GPU，按 CPU 模式估算。")
        if profile.ram_gb and profile.vram_gb == 0:
            profile.vram_gb = 0.0
        return profile


def gpu_available() -> bool:
    return bool(probe_gpus())
