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


def export_llama_server(
    config: LaunchConfig,
    *,
    supported_flags: set[str] | None = None,
    value_flags: set[str] | None = None,
    builder: CommandBuilder | None = None,
) -> str:
    builder = builder or CommandBuilder()
    argv = builder.build_argv(
        config, supported_flags=supported_flags, value_flags=value_flags
    )
    return shlex.join(argv)


def export_shell_script(
    config: LaunchConfig,
    *,
    supported_flags: set[str] | None = None,
    value_flags: set[str] | None = None,
    builder: CommandBuilder | None = None,
) -> str:
    command = export_llama_server(
        config,
        supported_flags=supported_flags,
        value_flags=value_flags,
        builder=builder,
    )
    return f"#!/usr/bin/env sh\nset -eu\nexec {command}\n"


def export_json(config: LaunchConfig) -> str:
    payload: dict[str, Any] = {
        "schema_version": 1,
        "format": "llama-server",
        "config": config.to_dict(),
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)
