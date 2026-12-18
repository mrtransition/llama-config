"""命令行构建（方案 FR-02：预览与 Popen 必须使用同一 argv）。"""

from __future__ import annotations

import shlex

from .config import LaunchConfig


def _fmt_float(value: float) -> str:
    text = f"{float(value):.4f}".rstrip("0").rstrip(".")
    return text or "0"


class CommandBuilder:
    def build_argv(
        self,
        config: LaunchConfig,
        *,
        supported_flags: set[str] | None = None,
        value_flags: set[str] | None = None,
    ) -> list[str]:
        argv: list[str] = [config.server_path or "llama-server"]

        def add(flag: str, value: str | int | float | None = None) -> None:
            if supported_flags is not None and flag not in supported_flags:
                return
            argv.append(flag)
            if value is not None:
                argv.append(str(value))

        if config.model_path:
            add("-m", config.model_path)
        if config.alias.strip():
            add("--alias", config.alias.strip())
        add("--host", config.host)
        add("--port", config.port)
        add("--ctx-size", config.ctx_size)
        add("-ngl", config.ngl)

        add("--temp", _fmt_float(config.temp))
        add("--top-p", _fmt_float(config.top_p))
        add("--repeat-penalty", _fmt_float(config.repeat_penalty))

        if config.sampling == "mirostat":
            add("--mirostat", 2)
            add("--mirostat-lr", _fmt_float(config.mirostat_lr))
            add("--mirostat-ent", _fmt_float(config.mirostat_ent))
        elif config.sampling == "dry":
            add("--dry-multiplier", "0.8")
            add("--dry-base", "1.75")
        else:
            add("--top-k", config.top_k)

        add("--min-p", _fmt_float(config.min_p))
        add("--typical", _fmt_float(config.typical))
        if config.presence_penalty:
            add("--presence-penalty", _fmt_float(config.presence_penalty))
        if config.frequency_penalty:
            add("--frequency-penalty", _fmt_float(config.frequency_penalty))

        add("--cache-type-k", config.cache_type_k)
        add("--cache-type-v", config.cache_type_v)
        # 新版本 llama.cpp 要求 `--flash-attn [on|off|auto]`，
        # 直接写 `--flash-attn` 会把后面的 `-np` 当成它的取值而报错。
        takes_value = value_flags is None or "--flash-attn" in value_flags
        if config.flash_attn:
            if takes_value:
                add("--flash-attn", "on")
            else:
                add("--flash-attn")
        elif takes_value and value_flags is not None:
            # 新版默认 `auto` 可能自动开启；关闭时必须显式传 off。
            add("--flash-attn", "off")
        add("-np", config.parallel)
        add("-b", config.batch_size)
        add("-ub", config.ubatch_size)
        if config.no_mmap or config.mlock:
            # b13408 起 `--no-mmap` / `--mlock` 合并为 `--load-mode MODE`。
            # 已知是旧版帮助时回退到旧开关；无法探测时按新版处理。
            if supported_flags is not None and "--load-mode" not in supported_flags:
                if config.no_mmap:
                    add("--no-mmap")
                if config.mlock:
                    add("--mlock")
            else:
                add("--load-mode", config.load_mode)
        if config.threads:
            add("-t", config.threads)
        if config.tensor_split.strip():
            add("--tensor-split", config.tensor_split.strip())
        return argv

    def preview(self, config: LaunchConfig, **kwargs) -> str:
        """用于 UI 展示；与 `Popen` 共享 build_argv 的结果。"""

        argv = self.build_argv(config, **kwargs)
        if hasattr(shlex, "join"):
            return shlex.join(argv)
        return " ".join(shlex.quote(a) for a in argv)
