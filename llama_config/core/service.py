"""应用服务层：把 core 模块组合成 UI 可直接消费的状态。"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from typing import Any

from .benchmark import BenchmarkHarness, BenchmarkResult, OllamaBaselineRecorder
from .command import CommandBuilder
from .config import (
    EstimateResult,
    HardwareProfile,
    LaunchConfig,
    ModelInfo,
    OllamaBaselineEstimate,
    PolicyRecommendation,
    ValidationResult,
)
from .estimator import VramEstimator
from .gguf import read_gguf
from .guard import ResourceGuard
from .hardware import HardwareDetector
from .help_parser import HelpParser
from .history import ModelHistory
from .ollama_local import suggest_alias
from .policy import MemoryPolicyEngine
from .presets import Preset, PresetStore
from .process import ProcessManager
from .validator import Validator


@dataclass
class AppState:
    config: LaunchConfig
    model: ModelInfo
    hardware: HardwareProfile
    estimate: EstimateResult
    ollama: OllamaBaselineEstimate
    validation: ValidationResult
    recommendation: PolicyRecommendation
    preview: str
    savings_pct: float = 0.0
    supported_flags: set[str] | None = None
    value_flags: set[str] | None = None
    notes: list[str] = field(default_factory=list)


class AppService:
    def __init__(
        self,
        *,
        preset_path: str | None = None,
        history_path: str | None = None,
        server_path: str = "llama-server",
    ):
        self.config = LaunchConfig(server_path=server_path)
        self.model = ModelInfo()
        self.hardware = HardwareProfile()
        self.estimator = VramEstimator()
        self.validator = Validator()
        self.policy = MemoryPolicyEngine(self.estimator)
        self.command = CommandBuilder()
        self.presets = PresetStore(preset_path)
        self.presets.load()
        self.history = ModelHistory(
            history_path or self.presets.path.parent / "history.json"
        )
        self.history.load()
        self.guard = ResourceGuard()
        self.process = ProcessManager()
        self.benchmark = BenchmarkHarness()
        self.ollama = OllamaBaselineRecorder()
        self.help = HelpParser(server_path)
        self.last_benchmark: BenchmarkResult | None = None
        self.ollama_baseline: BenchmarkResult | None = None
        self.supported_flags: set[str] | None = None
        self.value_flags: set[str] | None = None

    # ------------------------------------------------------------------
    # 硬件 / 模型
    # ------------------------------------------------------------------
    def detect_hardware(self) -> HardwareProfile:
        self.hardware = HardwareDetector().detect()
        return self.hardware

    def load_model(self, path: str) -> ModelInfo:
        self.model = read_gguf(path)
        self.config.model_path = path
        self.config.model_name = self.model.display_name
        self.config.alias = suggest_alias(path, self.model.display_name)
        self.config.ctx_size = self._default_ctx(self.model)
        self.config.ngl = 0
        try:
            self.history.add(path)
        except OSError:
            # 历史写入失败不应阻断模型加载
            pass
        return self.model

    @staticmethod
    def _default_ctx(model: ModelInfo) -> int:
        if model.ctx_max:
            # 默认取训练上限与 32k 的较小值，避免一上来就爆显存
            return min(model.ctx_max, 32768)
        return 4096

    def refresh_flags(self) -> set[str] | None:
        self.supported_flags = self.help.supported_flags(refresh=True)
        self.value_flags = self.help.value_flags(refresh=True)
        return self.supported_flags

    def ensure_flags(self) -> None:
        """惰性加载 `--help` 能力信息，保证预览与实际启动使用同一套判断。"""

        if self.supported_flags is None:
            self.supported_flags = self.help.supported_flags() or None
        if self.value_flags is None:
            self.value_flags = self.help.value_flags()

    def compute_sha256(self) -> str:
        if not self.model.path or not os.path.isfile(self.model.path):
            return ""
        digest = hashlib.sha256()
        with open(self.model.path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                digest.update(chunk)
        self.model.sha256 = digest.hexdigest()
        return self.model.sha256

    # ------------------------------------------------------------------
    # 状态计算
    # ------------------------------------------------------------------
    def evaluate(self, goal: str = "memory") -> AppState:
        est = self.estimator.estimate(self.model, self.config, self.hardware)
        ollama = self.estimator.ollama_baseline(
            self.model, self.config.ctx_size, self.hardware
        )
        validation = self.validator.validate(
            self.model, self.config, self.hardware, est, ollama,
            supported_flags=self.supported_flags,
        )
        rec = self.policy.recommend(self.model, self.hardware, self.config, goal=goal)
        preview = self.command.preview(
            self.config,
            supported_flags=self.supported_flags,
            value_flags=self.value_flags,
        )
        savings = self.estimator.savings_pct(ollama.gpu_total_gb, est.gpu_total_gb)
        return AppState(
            config=self.config,
            model=self.model,
            hardware=self.hardware,
            estimate=est,
            ollama=ollama,
            validation=validation,
            recommendation=rec,
            preview=preview,
            savings_pct=savings,
            supported_flags=self.supported_flags,
            value_flags=self.value_flags,
            notes=est.notes,
        )

    # ------------------------------------------------------------------
    # 预设
    # ------------------------------------------------------------------
    def all_presets(self) -> list[Preset]:
        return list(self.presets.presets) + PresetStore.builtin_presets()

    def presets_for_current_model(self) -> list[Preset]:
        key = self.presets.model_key_for(self.config)
        return [p for p in self.all_presets() if p.model_key == key]

    def apply_preset(self, preset: Preset) -> None:
        keep_path = self.config.model_path
        keep_name = self.config.model_name
        self.config = preset.config.copy()
        if keep_path:
            self.config.model_path = keep_path
        if keep_name:
            self.config.model_name = keep_name

    def save_current_preset(self, profile: str) -> Preset:
        key = self.presets.model_key_for(self.config)
        return self.presets.upsert(key, profile, self.config)

    # ------------------------------------------------------------------
    # 资源守卫 / 基准
    # ------------------------------------------------------------------
    def preflight(self):
        est = self.estimator.estimate(self.model, self.config, self.hardware)
        return self.guard.preflight(est, self.hardware, pid=self.process.pid)

    def server_url(self) -> str:
        return f"http://{self.config.host}:{self.config.port}"

    def run_benchmark(
        self,
        *,
        max_tokens: int = 128,
        cold_start: bool = True,
        startup_seconds: float = 0.0,
        progress=None,
    ) -> BenchmarkResult:
        if self.model.path and not self.model.sha256:
            try:
                self.compute_sha256()
            except OSError:
                pass
        result = self.benchmark.run(
            self.config,
            max_tokens=max_tokens,
            cold_start=cold_start,
            model=self.model,
            base_url=self.server_url(),
            pid=self.process.pid,
            startup_seconds=startup_seconds,
            progress=progress,
        )
        self.last_benchmark = result
        return result

    def run_ollama_baseline(self, model_name: str, *, progress=None) -> BenchmarkResult:
        result = self.ollama.record(
            model_name,
            max_tokens=128,
            num_ctx=self.config.ctx_size,
            progress=progress,
        )
        self.ollama_baseline = result
        return result

    def comparison(self):
        if not self.last_benchmark or not self.ollama_baseline:
            return None
        if self.last_benchmark.metrics.error or self.ollama_baseline.metrics.error:
            return None
        return self.benchmark.compare_with_baseline(
            self.last_benchmark, self.ollama_baseline
        )
