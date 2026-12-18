"""启动前参数校验（方案 FR-04）。"""

from __future__ import annotations

import os

from .config import (
    CheckItem,
    CheckLevel,
    EstimateResult,
    FitStatus,
    HardwareProfile,
    LaunchConfig,
    ModelInfo,
    OllamaBaselineEstimate,
    ValidationResult,
)


class Validator:
    def validate(
        self,
        model: ModelInfo,
        config: LaunchConfig,
        hw: HardwareProfile,
        est: EstimateResult,
        ollama: OllamaBaselineEstimate | None = None,
        supported_flags: set[str] | None = None,
    ) -> ValidationResult:
        items: list[CheckItem] = []
        add = lambda lvl, code, msg: items.append(CheckItem(lvl, code, msg))

        # --- 模型 ---
        model_entries = [
            bool(config.model_path.strip()),
            bool(config.hf_repo.strip()),
            bool(config.model_url.strip()),
        ]
        if not any(model_entries):
            add(CheckLevel.DANGER, "model-missing", "尚未选择 GGUF 模型文件（-m 或 -hf / --model-url）。")
        if sum(model_entries) > 1:
            add(
                CheckLevel.WARN,
                "model-entry-conflict",
                "同时指定了多个模型加载入口（-m / -hf / --model-url），通常只保留一个。",
            )
        if config.model_path and not os.path.isfile(config.model_path):
            add(CheckLevel.DANGER, "model-not-found", f"模型文件不存在：{config.model_path}")
        if model.weight_gb <= 0 and config.model_path:
            add(CheckLevel.WARN, "weight-unknown", "无法读取模型体积，显存估算可能不可靠。")

        # --- ctx ---
        if config.ctx_size <= 0:
            add(CheckLevel.DANGER, "ctx-invalid", "上下文长度必须大于 0。")
        elif model.ctx_max and config.ctx_size > model.ctx_max:
            add(
                CheckLevel.DANGER,
                "ctx-over-max",
                f"上下文 {config.ctx_size} 超过模型训练上限 {model.ctx_max}，可能质量下降或异常。",
            )
        elif config.ctx_size > 262144:
            add(CheckLevel.WARN, "ctx-huge", f"上下文 {config.ctx_size} 极大，KV cache 会显著膨胀。")

        # --- ngl ---
        if model.layers and config.ngl > model.layers:
            add(
                CheckLevel.WARN,
                "ngl-over-layers",
                f"-ngl {config.ngl} 超过模型总层数 {model.layers}，超出部分无效。",
            )
        if hw.vram_gb <= 0 and config.ngl > 0:
            add(CheckLevel.WARN, "ngl-no-gpu", "未检测到 GPU，设置 -ngl 不会生效。")

        # --- KV / flash-attn ---
        kt, vt = config.cache_type_k.lower(), config.cache_type_v.lower()
        if kt != vt:
            add(CheckLevel.WARN, "kv-mismatch", "K / V cache 精度不一致，通常不需要这样配置。")
        for name, ct in (("-ctk", kt), ("-ctv", vt)):
            if ct not in {
                "f32", "f16", "bf16", "f8_e4m3",
                "q8_0", "q5_1", "q5_0", "q4_1", "q4_0", "iq4_nl",
            }:
                add(CheckLevel.DANGER, "kv-unknown", f"{name} 精度 {ct} 不受支持。")
        if (kt != "f16" or vt != "f16") and not config.flash_attn:
            add(
                CheckLevel.DANGER,
                "kv-needs-flash",
                "KV cache 量化依赖 Flash Attention，请开启 --flash-attn on 或改回 f16。",
            )
        if "q4_0" in (kt, vt):
            add(
                CheckLevel.WARN,
                "kv-q4-quality",
                "KV q4_0 可显著省显存，但输出质量可能明显变化；仅建议极端显存受限时使用。",
            )

        # --- 并发 ---
        if config.parallel < 1:
            add(CheckLevel.DANGER, "np-invalid", "并发槽位必须 ≥ 1。")
        elif config.parallel > 1:
            add(
                CheckLevel.WARN,
                "np-multiplies-kv",
                f"并发槽位 -np {config.parallel} 会使 KV cache 成倍增长，与省内存目标冲突。",
            )

        # --- 采样 ---
        if config.sampling == "mirostat":
            add(CheckLevel.WARN, "mirostat-overrides", "Mirostat 已启用：Top-K / Top-P / Typical 将被引擎忽略。")
        elif config.sampling == "dry":
            add(CheckLevel.OK, "dry-sampling", "DRY 采样已启用，将使用 DRY 重复抑制预设。")

        # --- 线程 / 批处理 ---
        if config.batch_size <= 0 or config.ubatch_size <= 0:
            add(CheckLevel.DANGER, "batch-invalid", "batch / ubatch 必须大于 0")
        elif config.ubatch_size > config.batch_size:
            add(CheckLevel.WARN, "ubatch-gt-batch", "ubatch 大于 batch，引擎会按 batch 截断")
        if config.threads < 0:
            add(CheckLevel.DANGER, "threads-invalid", "线程数不能为负数")
        elif config.threads > (hw.cpu_cores or 0) > 0:
            add(CheckLevel.WARN, "threads-over-cores", f"线程数 {config.threads} 超过 CPU 核心数 {hw.cpu_cores}")
        if config.threads_batch < 0:
            add(CheckLevel.DANGER, "threads-batch-invalid", "--threads-batch 不能为负数")
        elif config.threads_batch > (hw.cpu_cores or 0) > 0:
            add(
                CheckLevel.WARN,
                "threads-batch-over-cores",
                f"批处理线程数 {config.threads_batch} 超过 CPU 核心数 {hw.cpu_cores}",
            )

        # --- 拆分模式 ---
        if config.split_mode.strip().lower() == "none" and config.tensor_split.strip():
            add(
                CheckLevel.WARN,
                "split-none-tensor",
                "--split-mode none 时 --tensor-split 基本无效，多卡拆分参数不会按预期生效",
            )

        # --- 内存策略 ---
        load_mode = config.effective_load_mode
        if load_mode in ("mlock", "mmap+mlock"):
            add(
                CheckLevel.WARN,
                "mlock-conflict",
                "--load-mode 使用 mlock 会把模型钉在物理 RAM，与省内存目标冲突，可能导致系统换页异常",
            )
        if config.no_mmap and config.mlock:
            add(
                CheckLevel.WARN,
                "mlock-nommap",
                "同时禁用 mmap 并锁定内存通常没有必要，新版会合并为 --load-mode mlock",
            )

        # --- tensor split ---
        if config.tensor_split.strip() and config.split_mode.strip().lower() != "none":
            ok, msg = self._check_tensor_split(config.tensor_split, hw)
            if not ok:
                add(CheckLevel.WARN, "tensor-split", msg)

        # --- 显存 ---
        if est.status is FitStatus.HYBRID:
            add(
                CheckLevel.WARN,
                "vram-hybrid",
                f"估算显存 {est.gpu_total_gb:.2f} GB 超过 {hw.vram_gb:.1f} GB，"
                f"部分层会回退到 CPU，速度下降。",
            )
        elif est.status is FitStatus.OOM:
            add(
                CheckLevel.DANGER,
                "vram-oom",
                f"模型权重约 {model.weight_gb:.1f} GB，接近或超过当前可用内存，无法可靠运行。",
            )

        # --- API 模型名 ---
        alias = config.alias.strip()
        if alias:
            add(
                CheckLevel.OK,
                "alias-set",
                f"对外 API model id：{alias}；/v1/models 返回该名称。",
            )
        elif config.model_path:
            add(
                CheckLevel.OK,
                "alias-default",
                "未设置 --alias：OpenAI 兼容接口的 model id 会回退为模型路径，建议填一个短名称。",
            )

        # --- 服务地址 ---
        if not config.host.strip():
            add(CheckLevel.DANGER, "host-empty", "监听地址不能为空。")
        if not 1 <= config.port <= 65535:
            add(
                CheckLevel.DANGER,
                "port-invalid",
                f"端口 {config.port} 不合法，应在 1–65535 之间。",
            )
        elif config.port < 1024:
            add(
                CheckLevel.WARN,
                "port-privileged",
                f"端口 {config.port} 属于系统保留端口，普通用户可能无权限监听。",
            )

        # --- 与 Ollama 基线的机会提示 ---
        if ollama and ollama.exceeds_vram and est.fits:
            add(
                CheckLevel.OK,
                "ollama-oom-opportunity",
                f"Ollama 典型默认估算 {ollama.gpu_total_gb:.2f} GB 已超过显存，"
                f"会 OOM 或自动降级 ctx；本配置可运行。",
            )

        # --- --help 能力校验 ---
        if supported_flags:
            used = self._used_flags(config, supported_flags)
            missing = sorted(flag for flag in used if flag not in supported_flags)
            if missing:
                add(
                    CheckLevel.WARN,
                    "flags-unsupported",
                    "当前 llama-server 版本可能不支持：" + ", ".join(missing),
                )

        if not items:
            add(CheckLevel.OK, "all-clear", "未发现参数冲突，可以启动。")
        else:
            items.sort(key=lambda i: {"danger": 0, "warn": 1, "ok": 2}[i.level.value])
        return ValidationResult(items)

    @staticmethod
    def _check_tensor_split(value: str, hw: HardwareProfile) -> tuple[bool, str]:
        try:
            parts = [float(p.strip()) for p in value.split(",") if p.strip()]
        except ValueError:
            return False, f"tensor-split 无法解析：{value}"
        if not parts:
            return False, "tensor-split 为空。"
        if hw.gpu_count > 1 and len(parts) != hw.gpu_count:
            return False, f"tensor-split 有 {len(parts)} 段，但检测到 {hw.gpu_count} 块 GPU。"
        if abs(sum(parts) - 1.0) > 0.05 and sum(parts) > 1.0:
            return False, f"tensor-split 总和为 {sum(parts):.2f}，建议归一化到 1.0。"
        return True, ""

    @staticmethod
    def _used_flags(
        config: LaunchConfig, supported_flags: set[str] | None = None
    ) -> list[str]:
        flags = ["-m", "--host", "--port", "--ctx-size", "-ngl",
                 "--cache-type-k", "--cache-type-v", "--flash-attn", "-np",
                 "-b", "-ub", "--temp", "--top-p", "--repeat-penalty"]
        if config.hf_repo.strip():
            flags.append("-hf")
        if config.model_url.strip():
            flags.append("--model-url")
        if config.alias.strip():
            flags.append("--alias")
        if config.api_key.strip():
            flags.append("--api-key")
        if config.threads_http >= 0:
            flags.append("--threads-http")
        fit = config.fit.strip().lower()
        if fit and fit != "auto":
            flags.append("--fit")
        rope_scaling = config.rope_scaling.strip().lower()
        if rope_scaling and rope_scaling != "auto":
            flags.append("--rope-scaling")
        if config.rope_scale > 0:
            flags.append("--rope-scale")
        if config.n_cpu_moe > 0:
            flags.append("--n-cpu-moe")
        if config.cpu_moe:
            flags.append("--cpu-moe")
        split_mode = config.split_mode.strip().lower()
        if split_mode and split_mode != "auto":
            flags.append("--split-mode")
        if config.main_gpu != 0:
            flags.append("--main-gpu")

        if config.sampling == "mirostat":
            flags += ["--mirostat", "--mirostat-lr", "--mirostat-ent"]
        elif config.sampling == "dry":
            flags += ["--dry-multiplier", "--dry-base"]
        else:
            flags += ["--top-k"]
        flags += ["--min-p", "--typical", "--presence-penalty", "--frequency-penalty"]
        if config.repeat_last_n != 64:
            flags.append("--repeat-last-n")
        if config.samplers.strip():
            flags.append("--samplers")
        if config.n_predict != -1:
            flags.append("-n")
        if config.grammar.strip():
            flags.append("--grammar")
        if config.json_schema.strip():
            flags.append("--json-schema")
        if config.seed != -1:
            flags.append("--seed")

        if not config.kv_offload:
            flags.append("--no-kv-offload")
        if config.cache_ram != 8192:
            flags.append("--cache-ram")
        if config.kv_unified == "on":
            flags.append("--kv-unified")
        elif config.kv_unified == "off":
            flags.append("--no-kv-unified")
        if config.context_shift:
            flags.append("--context-shift")
        if not config.cache_prompt:
            flags.append("--no-cache-prompt")
        if not config.cont_batching:
            flags.append("--no-cont-batching")

        if config.load_mode or config.no_mmap or config.mlock:
            if supported_flags is not None and "--load-mode" not in supported_flags:
                if config.no_mmap:
                    flags.append("--no-mmap")
                if config.mlock:
                    flags.append("--mlock")
            else:
                flags.append("--load-mode")
        if config.tensor_split.strip():
            flags.append("--tensor-split")
        if config.threads:
            flags.append("-t")
        if config.threads_batch:
            flags.append("--threads-batch")
        if config.cpu_mask.strip():
            flags.append("--cpu-mask")
        if config.cpu_range.strip():
            flags.append("--cpu-range")
        if config.spec_type.strip():
            flags.append("--spec-type")
        if config.model_draft.strip():
            flags.append("--model-draft")
        if config.ngl_draft >= 0:
            flags.append("--gpu-layers-draft")
        if config.lora.strip():
            flags.append("--lora")
        if config.lora_scaled.strip():
            flags.append("--lora-scaled")
        if config.mmproj.strip():
            flags.append("--mmproj")
        return flags
