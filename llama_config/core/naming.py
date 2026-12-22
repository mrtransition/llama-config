"""模型别名工具：把模型显示名或文件名整理成可用的 `--alias`。"""

from __future__ import annotations

import re
from pathlib import Path

_ALIAS_BAD_CHARS = re.compile(r"[\s,\"'`]+")


def sanitize_alias(name: str, path: str = "") -> str:
    """把模型显示名整理成可用作 `--alias` 的短名称。"""

    text = (name or "").strip()
    if text.lower().endswith(".gguf"):
        text = text[:-5]
    text = _ALIAS_BAD_CHARS.sub("-", text).strip("-")
    return text or Path(path).stem


def suggest_alias(path: str, fallback: str = "") -> str:
    """优先使用模型显示名，否则退回文件名。"""

    return sanitize_alias(fallback, path)
