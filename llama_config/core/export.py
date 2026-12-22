"""配置导出（开发计划 2.5 / 三、交付清单）。

把最终配置导出为可直接复制运行的 llama-server 启动参数，或稳定的 JSON。
预览与进程启动继续共享 `CommandBuilder.build_argv`，避免两套拼接逻辑。
"""

from __future__ import annotations

import json
import shlex
from typing import Any

from .command import CommandBuilder
from .config import LaunchConfig

EXPORT_FORMATS = ("llama-server", "shell", "json")
REDACTED_API_KEY = "<redacted>"


def _export_config(config: LaunchConfig, include_secrets: bool) -> LaunchConfig:
    if include_secrets or not config.api_key.strip():
        return config
    safe = config.copy()
    safe.api_key = REDACTED_API_KEY
    return safe


def export_llama_server(
    config: LaunchConfig,
    *,
    supported_flags: set[str] | None = None,
    value_flags: set[str] | None = None,
    builder: CommandBuilder | None = None,
    include_secrets: bool = False,
) -> str:
    builder = builder or CommandBuilder()
    argv = builder.build_argv(
        _export_config(config, include_secrets),
        supported_flags=supported_flags,
        value_flags=value_flags,
    )
    return shlex.join(argv)


def export_shell_script(
    config: LaunchConfig,
    *,
    supported_flags: set[str] | None = None,
    value_flags: set[str] | None = None,
    builder: CommandBuilder | None = None,
    include_secrets: bool = False,
) -> str:
    command = export_llama_server(
        config,
        supported_flags=supported_flags,
        value_flags=value_flags,
        builder=builder,
        include_secrets=include_secrets,
    )
    return f"#!/usr/bin/env sh\nset -eu\nexec {command}\n"


def export_json(config: LaunchConfig, *, include_secrets: bool = False) -> str:
    data = config.to_dict() if include_secrets else config.to_public_dict()
    payload: dict[str, Any] = {
        "schema_version": 2,
        "format": "llama-server",
        "config": data,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)
