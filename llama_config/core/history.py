"""最近使用的模型历史（MRU），跨会话保存。

文件放在预设同目录的 `history.json`：

    {"schema_version": 1, "models": ["C:/models/a.gguf", ...]}

记录只用于快速回选，缺失的文件在界面里会被跳过，但不会自动删除记录。
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from .presets import default_presets_path

SCHEMA_VERSION = 1
DEFAULT_LIMIT = 15


def default_history_path() -> Path:
    return default_presets_path().parent / "history.json"


def _norm(path: str) -> str:
    return os.path.normcase(os.path.normpath(path))


class ModelHistory:
    def __init__(self, path: str | Path | None = None, limit: int = DEFAULT_LIMIT):
        self.path = Path(path) if path else default_history_path()
        self.limit = max(1, limit)
        self.models: list[str] = []
        self.last_error: str = ""

    # ------------------------------------------------------------------
    # 读写
    # ------------------------------------------------------------------
    def load(self) -> list[str]:
        try:
            text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            self.models = []
            return self.models
        except OSError as exc:
            self.last_error = f"读取模型历史失败：{exc}"
            return self.models  # 保留内存中的上一份
        try:
            data = json.loads(text)
        except (ValueError, TypeError):
            self.last_error = "模型历史解析失败，已忽略该文件。"
            return self.models
        raw = data.get("models", []) if isinstance(data, dict) else []
        seen: set[str] = set()
        models: list[str] = []
        for item in raw:
            if not isinstance(item, str) or not item.strip():
                continue
            key = _norm(item)
            if key in seen:
                continue
            seen.add(key)
            models.append(item)
        self.models = models[: self.limit]
        self.last_error = ""
        return self.models

    def save(self) -> None:
        payload = {"schema_version": SCHEMA_VERSION, "models": self.models}
        text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".history-", suffix=".json.tmp", dir=str(self.path.parent)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, self.path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        self.last_error = ""

    # ------------------------------------------------------------------
    # 操作
    # ------------------------------------------------------------------
    def add(self, path: str) -> None:
        path = (path or "").strip()
        if not path:
            return
        key = _norm(path)
        self.models = [m for m in self.models if _norm(m) != key]
        self.models.insert(0, path)
        del self.models[self.limit:]
        self.save()

    def remove(self, path: str) -> None:
        key = _norm(path)
        before = len(self.models)
        self.models = [m for m in self.models if _norm(m) != key]
        if len(self.models) != before:
            self.save()

    def clear(self) -> None:
        self.models = []
        self.save()

    def existing(self) -> list[str]:
        return [m for m in self.models if os.path.isfile(m)]
