"""显存估算（方案 3 / FR-03）。

估算公式与原型保持一致，便于 UI 对照：

    weight_gpu = weight_gb * ngl/layers
    kv_total   = ctx/1024 * kv_per_1k * kv_factor * parallel
    kv_gpu     = kv_total * ngl/layers
    overhead   = flash_attn ? 0.22 : 0.35
    gpu_total  = weight_gpu + kv_gpu + overhead

估算值带有 `建议值` 语义，真实峰值以 BenchmarkHarness 实测为准。
"""

from __future__ import annotations

from .config import (
    EstimateResult,
    FitStatus,
    HardwareProfile,
    LaunchConfig,
    ModelInfo,
    OllamaBaselineEstimate,
)

KV_FACTORS: dict[str, float] = {
    "f32": 2.0,
    "f16": 1.0,
    "bf16": 1.0,
    "f8_e4m3": 0.5,
    "q8_0": 0.5,
    "q5_1": 0.375,
    "q5_0": 0.3125,
    "q4_1": 0.3125,
    "q4_0": 0.25,
    "iq4_nl": 0.28125,
}

# 与 b13408 `--cache-type-k/v` 的 allowed values 对齐，供 UI 下拉使用。
KV_OPTIONS: tuple[str, ...] = (
    "f16", "bf16", "f8_e4m3", "q8_0", "q5_1", "q5_0", "q4_1", "q4_0", "iq4_nl",
)

KV_LABELS: dict[str, str] = {
    "f16": "f16 · 质量优先",
    "bf16": "bf16 · 与 f16 占用相同",
    "f8_e4m3": "f8_e4m3 · KV 约减半",
    "q8_0": "q8_0 · KV 约减半，质量影响可忽略",
    "iq4_nl": "iq4_nl · KV 约 1/4，质量可能变化",
    "q4_0": "q4_0 · KV 约 1/4，质量可能明显变化",
}

FLASH_OVERHEAD_GB = 0.22
NO_FLASH_OVERHEAD_GB = 0.35


def kv_factor(cache_type: str) -> float:
    return KV_FACTORS.get((cache_type or "f16").lower(), 1.0)


def calibration_factor_from(measured_gb: float, estimated_gb: float) -> float:
    """由实测峰值 / 静态估算值推导校准系数，并限制在合理区间。"""

    if measured_gb <= 0 or estimated_gb <= 0:
        return 1.0
    return min(max(measured_gb / estimated_gb, 0.6), 1.6)


class VramEstimator:
    def __init__(
        self,
        calibration_factor: float = 1.0,
        calibration_samples: int = 0,
    ):
        self.calibration_factor = min(max(float(calibration_factor or 1.0), 0.6), 1.6)
        self.calibration_samples = max(0, int(calibration_samples or 0))

    def estimate(
        self,
        model: ModelInfo,
        config: LaunchConfig,
        hw: HardwareProfile,
        *,
        ctx: int | None = None,
        ngl: int | None = None,
        cache_type: str | None = None,
        parallel: int | None = None,
        flash_attn: bool | None = None,
        with_recommendation: bool = True,
    ) -> EstimateResult:
        ctx = config.ctx_size if ctx is None else ctx
        ngl = config.ngl if ngl is None else ngl
        ct = cache_type if cache_type is not None else config.cache_type_k
        parallel = config.parallel if parallel is None else parallel
        flash = config.flash_attn if flash_attn is None else flash_attn

        layers = model.layers if model.layers > 0 else 0
        if ngl < 0:  # -ngl -1 / 999：全部层
            ratio = 1.0
            ngl_effective = layers or -1
        elif layers:
            ratio = min(max(ngl, 0) / layers, 1.0)
            ngl_effective = ngl
        else:
            # 层数未知时无法拆分，按全量 GPU 处理
            ratio = 1.0 if ngl != 0 else 0.0
            ngl_effective = ngl

        factor = kv_factor(ct)
        kv_total = (max(ctx, 0) / 1024.0) * model.kv_per_1k_gb * factor * max(parallel, 1)
        weight_gpu = model.weight_gb * ratio
        kv_gpu = kv_total * ratio
        overhead = FLASH_OVERHEAD_GB if flash else NO_FLASH_OVERHEAD_GB
        raw_total = weight_gpu + kv_gpu + overhead
        gpu_total = raw_total * self.calibration_factor
        cpu_weight = max(0.0, model.weight_gb - weight_gpu)

        # 置信区间：未解析元数据时误差更大；有实测校准样本后收敛。
        base_error = 0.12 if model.parsed else 0.28
        error = base_error
        if self.calibration_samples:
            error = max(0.06, base_error * (0.7 ** min(self.calibration_samples, 5)))
        gpu_total_lo = max(0.0, gpu_total * (1.0 - error))
        gpu_total_hi = gpu_total * (1.0 + error)
        confidence = (0.72 if model.parsed else 0.4) + min(self.calibration_samples, 5) * 0.04
        confidence = round(min(confidence, 0.95), 2)

        vram = hw.vram_gb
        notes: list[str] = []
        if not model.parsed:
            notes.append("模型元数据未完整解析，权重/KV 估算为粗略值。")
        if vram <= 0:
            status = FitStatus.HYBRID
            notes.append("未检测到 GPU，按纯 CPU/HYBRID 模式估算。")
        elif model.weight_gb > vram + hw.ram_gb * 0.8:
            status = FitStatus.OOM
        elif gpu_total > vram:
            status = FitStatus.HYBRID
        else:
            status = FitStatus.FULL_GPU

        rec, lo, hi = (self._recommend_ngl(
            model, config, hw, ctx=ctx, cache_type=ct, parallel=parallel, flash=flash
        ) if with_recommendation else (-1, -1, -1))

        return EstimateResult(
            ctx=ctx,
            ngl=ngl_effective,
            kv_factor=factor,
            parallel=max(parallel, 1),
            weight_gpu_gb=round(weight_gpu, 3),
            kv_gpu_gb=round(kv_gpu, 3),
            overhead_gb=round(overhead, 3),
            gpu_total_gb=round(gpu_total, 3),
            cpu_weight_gb=round(cpu_weight, 3),
            kv_total_gb=round(kv_total, 3),
            status=status,
            recommended_ngl=rec,
            recommended_lo=lo,
            recommended_hi=hi,
            notes=notes,
            gpu_total_raw_gb=round(raw_total, 3),
            gpu_total_lo_gb=round(gpu_total_lo, 3),
            gpu_total_hi_gb=round(gpu_total_hi, 3),
            confidence=confidence,
            calibration_factor=round(self.calibration_factor, 3),
            calibration_samples=self.calibration_samples,
        )

    def _recommend_ngl(
        self,
        model: ModelInfo,
        config: LaunchConfig,
        hw: HardwareProfile,
        *,
        ctx: int,
        cache_type: str,
        parallel: int,
        flash: bool,
    ) -> tuple[int, int, int]:
        layers = model.layers
        if not hw.vram_gb:
            return 0, 0, 0
        if layers <= 0:
            # 层数未知：全量卸载或 0
            probe = self.estimate(
                model, config, hw, ctx=ctx, ngl=-1,
                cache_type=cache_type, parallel=parallel, flash_attn=flash,
                with_recommendation=False,
            )
            best = -1 if probe.gpu_total_gb <= hw.vram_gb * 0.92 else 0
            return best, best, best

        budget = hw.vram_gb * 0.92
        best = 0
        for i in range(0, layers + 1):
            est = self.estimate(
                model, config, hw, ctx=ctx, ngl=i,
                cache_type=cache_type, parallel=parallel, flash_attn=flash,
                with_recommendation=False,
            )
            if est.gpu_total_gb <= budget:
                best = i
        lo = max(0, best - 2)
        hi = min(layers, best + 2)
        return best, lo, hi

    def max_ctx_for_ngl(
        self,
        model: ModelInfo,
        config: LaunchConfig,
        hw: HardwareProfile,
        *,
        ngl: int,
        cache_type: str | None = None,
        parallel: int | None = None,
        flash_attn: bool | None = None,
    ) -> int:
        """在给定 ngl 下，显存预算内可支持的最大 ctx（向上取整到 512）。"""

        if hw.vram_gb <= 0:
            return model.ctx_max or 0
        ct = cache_type if cache_type is not None else config.cache_type_k
        parallel = config.parallel if parallel is None else parallel
        flash = config.flash_attn if flash_attn is None else flash_attn
        layers = model.layers or 1
        ratio = 1.0 if ngl < 0 else min(max(ngl, 0) / layers, 1.0)
        overhead = FLASH_OVERHEAD_GB if flash else NO_FLASH_OVERHEAD_GB
        free = hw.vram_gb * 0.92 / self.calibration_factor - model.weight_gb * ratio - overhead
        per_1k = model.kv_per_1k_gb * kv_factor(ct) * max(parallel, 1) * ratio
        if per_1k <= 0 or free <= 0:
            return 0
        max_ctx = int((free / per_1k) * 1024)
        max_ctx = (max_ctx // 512) * 512
        if model.ctx_max:
            max_ctx = min(max_ctx, model.ctx_max)
        return max(max_ctx, 0)

    def ollama_baseline(
        self, model: ModelInfo, ctx: int, hw: HardwareProfile
    ) -> OllamaBaselineEstimate:
        """Ollama 典型默认：f16 KV、np=2、全量 GPU。"""

        parallel = 2
        kv_total = (max(ctx, 0) / 1024.0) * model.kv_per_1k_gb * 1.0 * parallel
        gpu_total = model.weight_gb + kv_total + NO_FLASH_OVERHEAD_GB
        return OllamaBaselineEstimate(
            ctx=ctx,
            parallel=parallel,
            kv_total_gb=round(kv_total, 3),
            gpu_total_gb=round(gpu_total, 3),
            exceeds_vram=bool(hw.vram_gb) and gpu_total > hw.vram_gb,
        )

    @staticmethod
    def savings_pct(baseline_gb: float, mine_gb: float) -> float:
        if baseline_gb <= 0:
            return 0.0
        return (baseline_gb - mine_gb) / baseline_gb * 100.0
