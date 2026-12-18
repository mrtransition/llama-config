"""推荐解释（开发计划 2.1 / 2.5 / 三、交付清单）。

把显存账本、瓶颈判断、参数取舍、置信度与风险整理成可读、可序列化的结构，
供 CLI `--json` 与 Tkinter 薄展示层共用。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .config import (
    EstimateResult,
    FitStatus,
    HardwareProfile,
    LaunchConfig,
    ModelInfo,
    PolicyRecommendation,
    ValidationResult,
)
from .estimator import VramEstimator


@dataclass
class RecommendationExplanation:
    objective: str = "max_tps"
    summary: str = ""
    config: LaunchConfig = field(default_factory=LaunchConfig)
    estimate: EstimateResult = field(default_factory=EstimateResult)
    ledger: list[str] = field(default_factory=list)
    bottleneck: str = ""
    tradeoffs: list[str] = field(default_factory=list)
    risks: list[str] = field(default_factory=list)
    confidence: float = 0.0
    confidence_label: str = "low"
    feasible: bool = True
    changes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "objective": self.objective,
            "summary": self.summary,
            "feasible": self.feasible,
            "config": self.config.to_dict(),
            "estimate": self.estimate.to_dict(),
            "ledger": list(self.ledger),
            "bottleneck": self.bottleneck,
            "tradeoffs": list(self.tradeoffs),
            "risks": list(self.risks),
            "confidence": round(self.confidence, 2),
            "confidence_label": self.confidence_label,
            "changes": dict(self.changes),
        }


def _confidence_label(value: float) -> str:
    if value >= 0.75:
        return "high"
    if value >= 0.5:
        return "medium"
    return "low"


class RecommendationExplainer:
    def __init__(self, estimator: VramEstimator | None = None):
        self.estimator = estimator or VramEstimator()

    def explain(
        self,
        model: ModelInfo,
        hardware: HardwareProfile,
        base_config: LaunchConfig,
        *,
        objective: str = "max_tps",
        policy: PolicyRecommendation | None = None,
        validation: ValidationResult | None = None,
    ) -> RecommendationExplanation:
        config = base_config.copy()
        if policy is not None:
            applied = {k: v for k, v in policy.changes.items() if hasattr(config, k)}
            for key, value in applied.items():
                setattr(config, key, value)

        estimate = self.estimator.estimate(model, config, hardware)
        ledger = self._ledger(model, hardware, config, estimate)
        bottleneck = self._bottleneck(hardware, estimate)
        tradeoffs = self._tradeoffs(base_config, config, objective)
        risks = self._risks(model, hardware, estimate, config, validation)

        confidence = estimate.confidence
        if validation is not None and validation.blocked:
            confidence -= 0.15
        if estimate.calibration_samples >= 3:
            confidence += 0.08
        confidence = min(max(confidence, 0.05), 0.98)

        feasible = True if policy is None else policy.feasible
        if estimate.status is FitStatus.OOM:
            feasible = False

        summary = self._summary(config, estimate, feasible, objective)
        return RecommendationExplanation(
            objective=objective,
            summary=summary,
            config=config,
            estimate=estimate,
            ledger=ledger,
            bottleneck=bottleneck,
            tradeoffs=tradeoffs,
            risks=risks,
            confidence=round(confidence, 2),
            confidence_label=_confidence_label(confidence),
            feasible=feasible,
            changes=(policy.changes if policy else {}),
        )

    @staticmethod
    def _ledger(
        model: ModelInfo,
        hardware: HardwareProfile,
        config: LaunchConfig,
        estimate: EstimateResult,
    ) -> list[str]:
        lines = [
            f"权重 GPU 部分：{estimate.weight_gpu_gb:.2f} GB（-ngl {config.ngl}/{model.layers or '?'}）",
            f"KV cache：{estimate.kv_gpu_gb:.2f} GB"
            f"（ctx {config.ctx_size} · {config.cache_type_k} · np={config.parallel}）",
            f"compute / overhead：{estimate.overhead_gb:.2f} GB"
            f"（flash-attn {'开' if config.flash_attn else '关'}）",
            f"合计：{estimate.gpu_total_gb:.2f} GB"
            f"（置信区间 {estimate.gpu_total_lo_gb:.2f}–{estimate.gpu_total_hi_gb:.2f} GB，"
            f"置信度 {estimate.confidence_label}）",
        ]
        if estimate.cpu_weight_gb > 0:
            lines.append(f"CPU 侧权重：{estimate.cpu_weight_gb:.2f} GB")
        if hardware.vram_gb:
            lines.append(f"可用显存：{hardware.vram_gb:.1f} GB")
        else:
            lines.append("可用显存：未检测到 GPU，按 CPU / 系统内存估算")
        if estimate.calibration_samples:
            lines.append(
                f"已用 {estimate.calibration_samples} 条实测样本校准，"
                f"系数 {estimate.calibration_factor:.2f}"
            )
        return lines

    @staticmethod
    def _bottleneck(hardware: HardwareProfile, estimate: EstimateResult) -> str:
        if hardware.vram_gb <= 0:
            return "CPU / 系统内存"
        if estimate.status is FitStatus.OOM:
            return "模型体积（超过可用内存）"
        if estimate.status is FitStatus.HYBRID:
            return "显存（部分层回退 CPU）"
        return "GPU 吞吐（显存可容纳）"

    @staticmethod
    def _tradeoffs(
        before: LaunchConfig, after: LaunchConfig, objective: str
    ) -> list[str]:
        notes: list[str] = []
        if before.cache_type_k != after.cache_type_k:
            if after.cache_type_k == "q8_0":
                notes.append("KV 改为 q8_0：显存约减半，质量影响通常可忽略。")
            elif after.cache_type_k == "q4_0":
                notes.append("KV 改为 q4_0：显存约压缩到 1/4，但质量可能明显变化。")
            else:
                notes.append(
                    f"KV 从 {before.cache_type_k} 改为 {after.cache_type_k}。"
                )
        if before.parallel != after.parallel:
            notes.append(
                f"并发槽位 {before.parallel} → {after.parallel}："
                "降低并发以换取 KV 显存。"
            )
        if before.ctx_size != after.ctx_size:
            notes.append(
                f"上下文 {before.ctx_size} → {after.ctx_size}："
                "牺牲长上下文能力以适配显存。"
            )
        if before.ngl != after.ngl:
            notes.append(
                f"-ngl {before.ngl} → {after.ngl}："
                "部分层留在 CPU，吞吐通常下降。"
            )
        if not before.flash_attn and after.flash_attn:
            notes.append("开启 Flash Attention：降低 compute buffer，并允许 KV 量化。")
        if objective == "max_tps":
            notes.append("吞吐目标下优先保证 GPU 层数与上下文不要互相挤压。")
        elif objective == "min_vram":
            notes.append("显存目标下优先压缩 KV 与并发，其次才降低 ngl。")
        elif objective == "max_ctx_under_vram_limit":
            notes.append("上下文目标下先固定显存预算，再尽量放大 ctx。")
        return notes

    @staticmethod
    def _risks(
        model: ModelInfo,
        hardware: HardwareProfile,
        estimate: EstimateResult,
        config: LaunchConfig,
        validation: ValidationResult | None,
    ) -> list[str]:
        risks: list[str] = []
        if not model.parsed:
            risks.append("GGUF 元数据未完整解析，权重 / KV 估算为粗略值。")
        if estimate.calibration_samples <= 0:
            risks.append("尚无实测校准样本，显存估算可能偏离真实峰值。")
        if hardware.vram_gb <= 0:
            risks.append("未检测到 CUDA / ROCm / Metal GPU，结果按 CPU 模式给出。")
        if config.cache_type_k in ("q4_0", "iq4_nl"):
            risks.append(f"{config.cache_type_k} KV 可能影响输出质量，需人工确认。")
        if estimate.status is FitStatus.HYBRID:
            risks.append("部分层回退 CPU，吞吐会明显低于全 GPU。")
        if estimate.status is FitStatus.OOM:
            risks.append("估算已超出可用内存，启动可能 OOM。")
        if validation is not None:
            for item in validation.items:
                if item.level.value == "danger":
                    risks.append(f"校验阻断：{item.message}")
        return risks

    @staticmethod
    def _summary(
        config: LaunchConfig,
        estimate: EstimateResult,
        feasible: bool,
        objective: str,
    ) -> str:
        status = {
            FitStatus.FULL_GPU: "可全量放入 GPU",
            FitStatus.HYBRID: "需要 CPU 混合运行",
            FitStatus.OOM: "可能无法运行",
        }[estimate.status]
        if not feasible:
            status = "当前硬件下不可行"
        return (
            f"{objective} 推荐：ctx {config.ctx_size} · -ngl {config.ngl} · "
            f"{config.cache_type_k} KV · np={config.parallel} · "
            f"flash-attn {'开' if config.flash_attn else '关'}；估算 "
            f"{estimate.gpu_total_gb:.2f} GB（{status}）。"
        )
