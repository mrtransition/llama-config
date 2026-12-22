"""命令行构建（方案 FR-02：预览与 Popen 必须使用同一 argv）。"""

from __future__ import annotations

import os
import shlex
import subprocess

from .config import LaunchConfig


def _fmt_float(value: float) -> str:
    text = f"{float(value):.4f}".rstrip("0").rstrip(".")
    return text or "0"


_SENSITIVE_ARG_FLAGS = {"--api-key"}


def mask_argv(argv: list[str]) -> list[str]:
    masked: list[str] = []
    redact_next = False
    for arg in argv:
        if redact_next:
            masked.append("<redacted>")
            redact_next = False
            continue
        if arg.startswith("--api-key="):
            masked.append("--api-key=<redacted>")
            continue
        masked.append(arg)
        if arg in _SENSITIVE_ARG_FLAGS:
            redact_next = True
    return masked


def _quote_powershell(arg: str) -> str:
    return "'" + arg.replace("'", "''") + "'"


def format_argv(argv: list[str], *, style: str = "auto") -> str:
    """把 argv 格式化为可直接粘贴执行的命令。

    style: auto / posix / cmd / powershell。auto 在 Windows 使用 cmd 兼容格式，
    其余平台使用 POSIX 格式。
    """
    if not argv:
        return ""
    if style == "auto":
        style = "cmd" if os.name == "nt" else "posix"
    if style == "cmd":
        return subprocess.list2cmdline(argv)
    if style == "powershell":
        return "& " + " ".join(_quote_powershell(arg) for arg in argv)
    if style != "posix":
        raise ValueError(f"unsupported command style: {style}")
    if hasattr(shlex, "join"):
        return shlex.join(argv)
    return " ".join(shlex.quote(arg) for arg in argv)


def mask_command(argv: list[str], *, style: str = "auto") -> str:
    return format_argv(mask_argv(argv), style=style)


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
        if config.hf_repo.strip():
            add("-hf", config.hf_repo.strip())
        if config.model_url.strip():
            add("--model-url", config.model_url.strip())
        if config.alias.strip():
            add("--alias", config.alias.strip())
        add("--host", config.host)
        add("--port", config.port)
        if config.api_key.strip():
            add("--api-key", config.api_key.strip())
        if config.threads_http >= 0:
            add("--threads-http", config.threads_http)

        add("--ctx-size", config.ctx_size)
        fit = config.fit.strip().lower()
        if fit and fit != "auto":
            add("--fit", fit)
        add("-ngl", config.ngl)
        rope_scaling = config.rope_scaling.strip().lower()
        if rope_scaling and rope_scaling != "auto":
            add("--rope-scaling", rope_scaling)
        if config.rope_scale > 0:
            add("--rope-scale", _fmt_float(config.rope_scale))
        if config.n_cpu_moe > 0:
            add("--n-cpu-moe", config.n_cpu_moe)
        if config.cpu_moe:
            add("--cpu-moe")

        split_mode = config.split_mode.strip().lower()
        if split_mode and split_mode != "auto":
            add("--split-mode", split_mode)
        if config.main_gpu != 0:
            add("--main-gpu", config.main_gpu)
        if config.tensor_split.strip():
            add("--tensor-split", config.tensor_split.strip())

        if config.load_mode or config.no_mmap or config.mlock:
            # b13408 起 `--no-mmap` / `--mlock` 合并为 `--load-mode MODE`。
            # 已知是旧版帮助时回退到旧开关；无法探测时按新版处理。
            if supported_flags is not None and "--load-mode" not in supported_flags:
                if config.no_mmap:
                    add("--no-mmap")
                if config.mlock:
                    add("--mlock")
            else:
                add("--load-mode", config.effective_load_mode)

        add("--temp", _fmt_float(config.temp))
        add("--top-p", _fmt_float(config.top_p))
        add("--repeat-penalty", _fmt_float(config.repeat_penalty))

        if config.sampling == "mirostat":
            add("--mirostat", int(config.mirostat_version or 2))
            add("--mirostat-lr", _fmt_float(config.mirostat_lr))
            add("--mirostat-ent", _fmt_float(config.mirostat_ent))
        elif config.sampling == "dry":
            add("--dry-multiplier", _fmt_float(config.dry_multiplier))
            add("--dry-base", _fmt_float(config.dry_base))
        else:
            add("--top-k", config.top_k)

        add("--min-p", _fmt_float(config.min_p))
        add("--typical", _fmt_float(config.typical))
        if config.presence_penalty:
            add("--presence-penalty", _fmt_float(config.presence_penalty))
        if config.frequency_penalty:
            add("--frequency-penalty", _fmt_float(config.frequency_penalty))
        if config.repeat_last_n != 64:
            add("--repeat-last-n", config.repeat_last_n)
        if config.samplers.strip():
            add("--samplers", config.samplers.strip())
        if config.n_predict != -1:
            add("-n", config.n_predict)
        if config.grammar.strip():
            add("--grammar", config.grammar.strip())
        if config.json_schema.strip():
            add("--json-schema", config.json_schema.strip())
        if config.seed != -1:
            add("--seed", config.seed)

        add("--cache-type-k", config.cache_type_k)
        add("--cache-type-v", config.cache_type_v)
        if not config.kv_offload:
            add("--no-kv-offload")
        if config.cache_ram != 8192:
            add("--cache-ram", config.cache_ram)
        if config.kv_unified == "on":
            add("--kv-unified")
        elif config.kv_unified == "off":
            add("--no-kv-unified")
        if config.context_shift:
            add("--context-shift")
        if not config.cache_prompt:
            add("--no-cache-prompt")
        if not config.cont_batching:
            add("--no-cont-batching")

        # 新版本 llama.cpp 要求 `--flash-attn [on|off|auto]`，
        # 直接写 `--flash-attn` 会把后面的 `-np` 当成它的取值而报错。
        takes_value = value_flags is None or "--flash-attn" in value_flags
        flash_mode = (
            config.flash_attn_mode or ("on" if config.flash_attn else "off")
        ).strip().lower()
        if flash_mode == "on":
            if takes_value:
                add("--flash-attn", "on")
            else:
                add("--flash-attn")
        elif flash_mode == "off":
            if takes_value and value_flags is not None:
                # 新版默认 `auto` 可能自动开启；关闭时必须显式传 off。
                add("--flash-attn", "off")
        elif flash_mode == "auto" and takes_value:
            add("--flash-attn", "auto")

        add("-np", config.parallel)
        add("-b", config.batch_size)
        add("-ub", config.ubatch_size)
        if config.threads:
            add("-t", config.threads)
        if config.threads_batch:
            add("--threads-batch", config.threads_batch)
        if config.cpu_mask.strip():
            add("--cpu-mask", config.cpu_mask.strip())
        if config.cpu_range.strip():
            add("--cpu-range", config.cpu_range.strip())

        if config.spec_type.strip():
            add("--spec-type", config.spec_type.strip())
        if config.model_draft.strip():
            add("--model-draft", config.model_draft.strip())
        if config.ngl_draft >= 0:
            add("--gpu-layers-draft", config.ngl_draft)
        if config.lora.strip():
            add("--lora", config.lora.strip())
        if config.lora_scaled.strip():
            add("--lora-scaled", config.lora_scaled.strip())
        if config.mmproj.strip():
            add("--mmproj", config.mmproj.strip())
        return argv

    def preview(self, config: LaunchConfig, *, style: str = "auto", **kwargs) -> str:
        """用于 UI 展示；与 `Popen` 共享 build_argv 的结果。"""

        argv = self.build_argv(config, **kwargs)
        return mask_command(argv, style=style)
