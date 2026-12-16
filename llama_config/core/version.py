"""llama.cpp 版本探测。

不同版本的 `llama-server` 参数与输出格式有差异，历史库与基准报告需要
记录版本号以便复现（开发计划 2.4 / 四、风险表）。
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess

_CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0

_VERSION_RE = re.compile(
    r"(?:version|build)[:\s]+([0-9][0-9A-Za-z.\-+]+)", re.IGNORECASE
)


def _run(binary: str, args: list[str], timeout: float = 6.0) -> str:
    try:
        proc = subprocess.run(
            [binary, *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            creationflags=_CREATE_NO_WINDOW,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return (proc.stdout or "") + (proc.stderr or "")


def detect_llama_version(server_path: str = "llama-server") -> str:
    """返回可读的 llama.cpp 版本；无法探测时返回空字符串。"""

    binary = shutil.which(server_path) or (server_path if os.path.isfile(server_path) else "")
    if not binary:
        return ""
    for args in (["--version"], ["-v"], ["--help"]):
        text = _run(binary, args)
        if not text:
            continue
        match = _VERSION_RE.search(text)
        if match:
            return match.group(1).strip()
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.lower().startswith(("version", "build")):
                return stripped
    return ""
