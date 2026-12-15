"""`llama-server --help` 解析，用于跨版本 flag 兼容校验（方案 M3）。"""

from __future__ import annotations

import os
import re
import shutil
import subprocess

_CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0

_FLAG_RE = re.compile(r"(?<![\w-])(--?[A-Za-z][A-Za-z0-9_-]*)")

# 选项名后面的“值占位符”：[on|off|auto]、TYPE、<path>、N 等。
# 注意必须排除描述文本（如 "Lock model in RAM" 里的 L）。
_VALUE_PLACEHOLDER_RE = re.compile(
    r"^(?:\[[^\]]*\]|<[^>]*>|\{[^}]*\}|[A-Z][A-Z0-9_]*(?![a-z]))"
)


class HelpParser:
    def __init__(self, server_path: str = "llama-server"):
        self.server_path = server_path
        self._flags_cache: dict[str, set[str] | None] = {}
        self._values_cache: dict[str, set[str] | None] = {}

    def resolve_binary(self) -> str | None:
        path = shutil.which(self.server_path)
        if path:
            return path
        if os.path.isfile(self.server_path):
            return self.server_path
        return None

    def _help_text(self) -> str | None:
        binary = self.resolve_binary()
        if not binary:
            return None
        for args in (["--help"], ["-h"]):
            try:
                proc = subprocess.run(
                    [binary, *args],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    creationflags=_CREATE_NO_WINDOW,
                )
            except (OSError, subprocess.SubprocessError):
                continue
            text = proc.stdout + proc.stderr
            if _FLAG_RE.search(text):
                return text
        return None

    def supported_flags(self, refresh: bool = False) -> set[str] | None:
        """返回支持的 flag 集合；无法获取时返回 None（表示不做兼容性校验）。"""

        if not refresh and self.server_path in self._flags_cache:
            return self._flags_cache[self.server_path]
        text = self._help_text()
        flags: set[str] | None = set(_FLAG_RE.findall(text)) if text else None
        self._flags_cache[self.server_path] = flags
        if refresh or self.server_path not in self._values_cache:
            self._values_cache[self.server_path] = (
                self._parse_value_flags(text) if text else None
            )
        return flags

    def value_flags(self, refresh: bool = False) -> set[str] | None:
        """返回需要跟一个取值的 flag 集合；未知时返回 None。

        不同 llama.cpp 版本对同一选项的取值约定不同，典型例子是
        `--flash-attn`：旧版本是布尔开关，新版本要求 `[on|off|auto]`。
        """

        if not refresh and self.server_path in self._values_cache:
            return self._values_cache[self.server_path]
        text = self._help_text()
        if text is not None and (
            refresh or self.server_path not in self._flags_cache
        ):
            self._flags_cache[self.server_path] = set(_FLAG_RE.findall(text))
        values = self._parse_value_flags(text) if text else None
        self._values_cache[self.server_path] = values
        return values

    @staticmethod
    def _parse_value_flags(text: str) -> set[str]:
        """从帮助文本中提取“选项名 + 值占位符”的行。"""

        values: set[str] = set()
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped.startswith("-"):
                continue
            flags: list[str] = []
            pos = 0
            for match in _FLAG_RE.finditer(stripped):
                between = stripped[pos:match.start()]
                # 只收集行首连续的别名（以逗号/空格分隔）
                if between.strip(" ,") != "":
                    break
                flags.append(match.group(1))
                pos = match.end()
            if not flags:
                continue
            remainder = stripped[pos:].strip()
            if remainder and _VALUE_PLACEHOLDER_RE.match(remainder):
                values.update(flags)
        return values
