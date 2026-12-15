"""Ollama 本地缓存识别：把 blobs/sha256-<digest> 还原成模型名。

Ollama 下载的 GGUF 权重存放在 `<root>/models/blobs/sha256-<digest>`，
原始模型名只记录在 `<root>/models/manifests/<registry>/<namespace>/<name>/<tag>`
里。这里做只读扫描，用于给 `--alias` 提供一个友好名称，不依赖 Ollama 服务。
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

_BLOB_RE = re.compile(r"^sha256-([0-9a-fA-F]{64})$")
_MAX_MANIFEST_BYTES = 256 * 1024
_ALIAS_BAD_CHARS = re.compile(r"[\s,\"'`]+")


def blob_digest(path: str | os.PathLike[str]) -> str | None:
    """路径是 Ollama blob 时返回 `sha256:<hex>`，否则返回 None。"""

    p = Path(path)
    if p.parent.name.lower() != "blobs":
        return None
    match = _BLOB_RE.match(p.name)
    if not match:
        return None
    return "sha256:" + match.group(1).lower()


def _models_root(path: Path) -> Path | None:
    # <root>/models/blobs/sha256-xxx
    if path.parent.name.lower() == "blobs" and path.parent.parent.name.lower() == "models":
        return path.parent.parent
    return None


def _manifest_name(manifest_path: Path, manifests_root: Path) -> str:
    parts = list(manifest_path.relative_to(manifests_root).parts)
    if parts and ("." in parts[0] or ":" in parts[0]):
        parts = parts[1:]  # 去掉 registry.ollama.ai 之类的主机名
    if len(parts) >= 3 and parts[0] == "library":
        parts = parts[1:]
    if len(parts) >= 2:
        return "/".join(parts[:-1]) + ":" + parts[-1]
    return parts[0] if parts else ""


def name_for_blob(path: str | os.PathLike[str]) -> str | None:
    """在本地 manifests 中查找该 digest 对应的模型名（如 `qwen2.5-coder:7b`）。"""

    p = Path(path)
    digest = blob_digest(p)
    root = _models_root(p)
    if not digest or not root:
        return None
    manifests_root = root / "manifests"
    if not manifests_root.is_dir():
        return None

    matches: list[str] = []
    for dirpath, _dirnames, filenames in os.walk(manifests_root):
        for filename in filenames:
            manifest_path = Path(dirpath) / filename
            try:
                if manifest_path.stat().st_size > _MAX_MANIFEST_BYTES:
                    continue
                data = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            for layer in data.get("layers", []):
                if not isinstance(layer, dict):
                    continue
                if str(layer.get("digest", "")).lower() != digest:
                    continue
                name = _manifest_name(manifest_path, manifests_root)
                if name:
                    matches.append(name)
                break
    if not matches:
        return None
    # 多个 tag 指向同一个 blob 时，优先较短（通常是主 tag）的名称
    matches.sort(key=lambda n: (n.count("/"), len(n), n))
    return matches[0]


def sanitize_alias(name: str, path: str = "") -> str:
    """把模型显示名整理成可用作 `--alias` 的短名称。"""

    text = (name or "").strip()
    if text.lower().endswith(".gguf"):
        text = text[:-5]
    text = _ALIAS_BAD_CHARS.sub("-", text).strip("-")
    return text or Path(path).stem


def suggest_alias(path: str, fallback: str = "") -> str:
    """优先从 Ollama manifests 还原原始模型名，否则退回文件名。"""

    return name_for_blob(path) or sanitize_alias(fallback, path)
