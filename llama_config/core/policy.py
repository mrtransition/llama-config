"""省内存策略推荐（方案 5.2 / FR-08）。

原则：不引入质量风险的优化默认推荐（q8_0 KV、flash-attn、np=1、显式 ctx）；
可能影响质量的选项（q4_0 KV）只提示、不默认替换。
"""

from __future__ import annotations

from .config import (
    FitStatus,
    HardwareProfile,
    LaunchConfig,
    ModelInfo,
    PolicyRecommendation,
)
from .estimator import VramEstimator, kv_factor


class MemoryPolicyEngine:
    def __init__(self, estimator: VramEstimator | None = None):
        self.estimator = estimator or VramEstimator()

    def recommend(
        self,
        model: ModelInfo,
        hw: HardwareProfile,
        config: LaunchConfig,
        goal: str = "memory",
    ) -> PolicyRecommendation:
        if not config.model_path:
            return PolicyRecommendation(
                goal=goal,
                message="请先选择模型文件，再生成省内存推荐。",
                feasible=False,
            )

        if hw.vram_gb <= 0:
            return PolicyRecommendation(
                goal=goal,
                message="未检测到可用的 CUDA / ROCm / Metal GPU，将以 CPU 模式运行；"
                        "省内存重点仍然是显式 ctx 与 q8_0 KV。",
                steps=[
                    "CPU 模式下 KV cache 占用系统内存，建议保持单并发与较小 ctx。",
                    "如后续接入 GPU，可重新检测硬件生成推荐。",
                ],
                projected_gpu_total_gb=0.0,
                quality_risk="none",
                feasible=True,
            )

        original = self.estimator.estimate(model, config, hw)
        cand = config.copy()
        steps: list[str] = []
        quality_risk = "none"

        want_memory = goal == "memory"
        allow_q8 = goal in ("memory", "balanced")

        # 1) flash-attn 是 V cache 量化的前提，也是免费收益
        if not cand.flash_attn:
            cand.flash_attn = True
            steps.append("开启 Flash Attention：降低 compute buffer，并允许 KV 量化。")

        # 2) 单并发
        est = self.estimator.estimate(model, cand, hw)
        if cand.parallel > 1 and (want_memory or est.status is not FitStatus.FULL_GPU):
            cand.parallel = 1
            steps.append(f"并发槽位从 {config.parallel} 降到 1：避免 KV cache 成倍复制。")
            est = self.estimator.estimate(model, cand, hw)

        # 3) KV q8_0
        ct = cand.cache_type_k.lower()
        if want_memory and ct not in ("q8_0", "q4_0"):
            cand.cache_type_k = cand.cache_type_v = "q8_0"
            quality_risk = "low"
            steps.append("KV cache 改为 q8_0：显存约减半，质量影响可忽略。")
            est = self.estimator.estimate(model, cand, hw)
        elif allow_q8 and est.status is not FitStatus.FULL_GPU and ct == "f16":
            cand.cache_type_k = cand.cache_type_v = "q8_0"
            quality_risk = "low"
            steps.append("显存超限，KV cache 改为 q8_0。")
            est = self.estimator.estimate(model, cand, hw)

        # 4) 超限：降 ngl
        if hw.vram_gb and est.status is not FitStatus.FULL_GPU:
            if est.recommended_ngl != cand.ngl:
                cand.ngl = est.recommended_ngl
                steps.append(f"GPU 卸载层数调整为 -ngl {cand.ngl}，把剩余层留在 CPU。")
                est = self.estimator.estimate(model, cand, hw)

        # 5) 仍超限：压缩 ctx 到当前 ngl 下的可行上限
        if hw.vram_gb and est.status is not FitStatus.FULL_GPU and not want_memory:
            pass
        if hw.vram_gb and est.gpu_total_gb > hw.vram_gb * 0.98:
            max_ctx = self.estimator.max_ctx_for_ngl(
                model, cand, hw, ngl=cand.ngl,
                cache_type=cand.cache_type_k, parallel=cand.parallel,
                flash_attn=cand.flash_attn,
            )
            if max_ctx and max_ctx < cand.ctx_size:
                new_ctx = max(max_ctx, 512)
                steps.append(
                    f"上下文从 {cand.ctx_size} 降到 {new_ctx}：这是当前显存下的可行上限（估算）。"
                )
                cand.ctx_size = new_ctx
                est = self.estimator.estimate(model, cand, hw)

        feasible = True
        if hw.vram_gb and est.status is FitStatus.OOM:
            feasible = False
            steps.append(
                "模型权重本身已接近可用内存上限：该模型在当前硬件上无法以可接受速度运行，"
                "建议换更小的量化或模型。"
            )
        elif hw.vram_gb and est.status is FitStatus.HYBRID and cand.ngl == 0:
            feasible = False
            steps.append("即使关闭 GPU 卸载，权重也无法放入可用内存。")

        changes = self._diff(config, cand)
        before, after = original.gpu_total_gb, est.gpu_total_gb
        if not changes:
            if est.status is FitStatus.FULL_GPU:
                message = (
                    f"当前已是省内存推荐配置（{cand.cache_type_k} KV · np={cand.parallel} · "
                    f"flash-attn {'开' if cand.flash_attn else '关'}），估算 {after:.2f} GB。"
                )
            else:
                message = f"当前配置仍超出显存预算，估算 {after:.2f} GB；请考虑更换模型或量化。"
        else:
            message = f"预计显存从 {before:.2f} GB 降至 {after:.2f} GB。"
            if quality_risk == "low":
                message += " q8_0 KV 质量影响可忽略。"
            if hw.vram_gb and after > hw.vram_gb:
                message += f" 仍高于 {hw.vram_gb:.1f} GB 显存，属于 HYBRID 运行。"

        # q4_0 仅作为显式提示
        if want_memory and hw.vram_gb and after > hw.vram_gb and cand.cache_type_k != "q4_0":
            steps.append(
                "可进一步选择 q4_0 KV 换取约 72% KV 压缩，但质量可能明显变化，需手动确认。"
            )

        return PolicyRecommendation(
            goal=goal,
            message=message,
            changes=changes,
            projected_gpu_total_gb=round(after, 3),
            quality_risk=quality_risk,
            feasible=feasible,
            steps=steps,
        )

    @staticmethod
    def _diff(before: LaunchConfig, after: LaunchConfig) -> dict[str, object]:
        changes: dict[str, object] = {}
        for name in before.__dataclass_fields__:
            if name in ("model_path", "model_name", "server_path", "host", "port"):
                continue
            old, new = getattr(before, name), getattr(after, name)
            if old != new:
                changes[name] = new
        # K/V 精度保持一致时成对修改
        if "cache_type_k" in changes:
            changes["cache_type_v"] = after.cache_type_v
        return changes

    @staticmethod
    def quality_note(cache_type: str) -> tuple[str, str]:
        """返回 (等级, 说明)，供 UI 标注。"""

        if cache_type in ("q4_0", "iq4_nl"):
            return "high", "质量可能明显变化，仅在极端显存受限时使用。"
        if kv_factor(cache_type) < 1.0:
            return "low", "KV 精度降低，质量影响可忽略。"
        return "none", "f16 KV，质量优先。"
