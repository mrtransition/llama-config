"""自动调参 MVP（开发计划 2.2）。

- 网格搜索 + 估算剪枝，候选数 ≤ 50。
- 可注入 `TrialRunner`，默认实现使用子进程隔离启动 llama-server，
  捕获启动失败 / OOM，并在每次试验后停止进程回滚。
- 最终推荐配置需通过稳定性复测。
"""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from .benchmark import DEFAULT_PROMPTS, BenchmarkHarness
from .command import CommandBuilder
from .config import (
    BenchmarkMetrics,
    BenchmarkResult,
    EstimateResult,
    FitStatus,
    HardwareProfile,
    LaunchConfig,
    ModelInfo,
)
from .db import HistoryDB
from .estimator import VramEstimator
from .process import ProcessManager

OBJECTIVES = ("max_tps", "min_vram", "max_ctx_under_vram_limit")
OBJECTIVE_ALIASES = {
    "max_tokens_per_sec": "max_tps",
    "throughput": "max_tps",
    "min_memory": "min_vram",
    "memory": "min_vram",
    "max_ctx": "max_ctx_under_vram_limit",
    "context": "max_ctx_under_vram_limit",
}

_OOM_KEYWORDS = (
    "out of memory", "outofmemory", "oom", "cuda error", "cuda out",
    "failed to allocate", "unable to allocate", "not enough memory",
    "allocation failed", "ggml_backend_cuda_buffer_type_alloc_buffer",
)


def normalize_objective(objective: str) -> str:
    value = (objective or "max_tps").strip().lower()
    value = OBJECTIVE_ALIASES.get(value, value)
    if value not in OBJECTIVES:
        raise ValueError(f"不支持的 objective: {objective}")
    return value


def looks_like_oom(text: str) -> bool:
    lowered = (text or "").lower()
    return any(keyword in lowered for keyword in _OOM_KEYWORDS)


@dataclass
class TrialResult:
    status: str = "ok"  # ok | failed | oom | timeout
    ttft_ms: float = 0.0
    tokens_per_second: float = 0.0
    gpu_peak_gb: float = 0.0
    rss_peak_gb: float = 0.0
    startup_seconds: float = 0.0
    duration_s: float = 0.0
    error: str = ""


class TrialRunner(Protocol):
    def run(self, config: LaunchConfig) -> TrialResult:  # pragma: no cover - protocol
        ...


@dataclass
class Trial:
    config: LaunchConfig
    estimate: EstimateResult
    status: str = "ok"
    ttft_ms: float = 0.0
    tokens_per_second: float = 0.0
    gpu_peak_gb: float = 0.0
    rss_peak_gb: float = 0.0
    startup_seconds: float = 0.0
    duration_s: float = 0.0
    error: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    @property
    def effective_vram_gb(self) -> float:
        return self.gpu_peak_gb if self.gpu_peak_gb > 0 else self.estimate.gpu_total_gb

    def to_dict(self) -> dict[str, Any]:
        return {
            "ctx": self.config.ctx_size,
            "ngl": self.config.ngl,
            "kv": self.config.cache_type_k,
            "parallel": self.config.parallel,
            "flash_attn": self.config.flash_attn,
            "status": self.status,
            "ttft_ms": round(self.ttft_ms, 1),
            "tokens_per_second": round(self.tokens_per_second, 2),
            "gpu_peak_gb": round(self.gpu_peak_gb, 3),
            "rss_peak_gb": round(self.rss_peak_gb, 3),
            "startup_seconds": round(self.startup_seconds, 2),
            "duration_s": round(self.duration_s, 2),
            "estimated_gpu_gb": round(self.estimate.gpu_total_gb, 3),
            "estimated_raw_gpu_gb": round(self.estimate.gpu_total_raw_gb, 3),
            "estimated_lo_gb": round(self.estimate.gpu_total_lo_gb, 3),
            "estimated_hi_gb": round(self.estimate.gpu_total_hi_gb, 3),
            "error": self.error,
        }


@dataclass
class SearchSpace:
    ctx_sizes: list[int] = field(default_factory=list)
    ngl_values: list[int] = field(default_factory=list)
    kv_types: list[str] = field(default_factory=lambda: ["q8_0", "f16"])
    flash_options: list[bool] = field(default_factory=lambda: [True])
    parallel_values: list[int] = field(default_factory=lambda: [1])

    @classmethod
    def default(
        cls,
        model: ModelInfo,
        hw: HardwareProfile,
        base: LaunchConfig,
        *,
        objective: str = "max_tps",
        estimator: VramEstimator | None = None,
    ) -> "SearchSpace":
        estimator = estimator or VramEstimator()
        objective = normalize_objective(objective)
        layers = model.layers

        ctx_pool = [base.ctx_size, 4096, 8192, 16384, 32768, 65536]
        if objective == "max_ctx_under_vram_limit":
            ctx_pool = sorted(ctx_pool, reverse=True)
        ctxs: list[int] = []
        for ctx in ctx_pool:
            if ctx <= 0:
                continue
            if model.ctx_max and ctx > model.ctx_max:
                continue
            if ctx not in ctxs:
                ctxs.append(ctx)
        if not ctxs:
            ctxs = [base.ctx_size or 4096]

        if layers > 0:
            probe = estimator.estimate(model, base, hw)
            rec = probe.recommended_ngl if probe.recommended_ngl >= 0 else layers
            ngls = []
            for value in (layers, rec, max(0, rec - 4), 0):
                if 0 <= value <= layers and value not in ngls:
                    ngls.append(value)
        else:
            ngls = [base.ngl]

        kv_types = ["q8_0", "f16"]
        if objective == "min_vram":
            kv_types.append("q4_0")

        flash_options = [True]
        if objective != "max_tps":
            flash_options = [True, False]

        parallel_values = [1]
        if base.parallel > 1:
            parallel_values.append(base.parallel)

        return cls(
            ctx_sizes=ctxs,
            ngl_values=ngls,
            kv_types=kv_types,
            flash_options=flash_options,
            parallel_values=parallel_values,
        )


def _config_key(cfg: LaunchConfig) -> tuple[Any, ...]:
    return (
        cfg.ctx_size,
        cfg.ngl,
        cfg.cache_type_k,
        cfg.cache_type_v,
        cfg.flash_attn,
        cfg.parallel,
    )


def generate_candidates(
    base: LaunchConfig,
    space: SearchSpace,
    *,
    max_candidates: int = 50,
) -> list[LaunchConfig]:
    """笛卡尔积 + 去重，硬上限 50（开发计划 2.2）。"""

    limit = max(1, min(int(max_candidates), 50))
    seen: set[tuple[Any, ...]] = set()
    candidates: list[LaunchConfig] = []
    for ctx in space.ctx_sizes:
        for ngl in space.ngl_values:
            for kv in space.kv_types:
                for flash in space.flash_options:
                    for parallel in space.parallel_values:
                        # KV 量化依赖 Flash Attention，跳过无效组合。
                        if kv != "f16" and not flash:
                            continue
                        cfg = base.copy()
                        cfg.ctx_size = int(ctx)
                        cfg.ngl = int(ngl)
                        cfg.cache_type_k = kv
                        cfg.cache_type_v = kv
                        cfg.flash_attn = bool(flash)
                        cfg.parallel = int(parallel)
                        key = _config_key(cfg)
                        if key in seen:
                            continue
                        seen.add(key)
                        candidates.append(cfg)
                        if len(candidates) >= limit:
                            return candidates
    return candidates


def _candidate_sort_key(
    cfg: LaunchConfig,
    estimate: EstimateResult,
    objective: str,
) -> tuple[Any, ...]:
    full = 0 if estimate.status is FitStatus.FULL_GPU else 1
    if objective == "min_vram":
        return (full, estimate.gpu_total_gb, -cfg.ctx_size)
    if objective == "max_ctx_under_vram_limit":
        return (full, -cfg.ctx_size, estimate.gpu_total_gb)
    return (full, -cfg.ngl, cfg.ctx_size, estimate.gpu_total_gb)


def _score(trial: Trial, objective: str) -> float:
    if objective == "min_vram":
        return -trial.effective_vram_gb
    if objective == "max_ctx_under_vram_limit":
        return float(trial.config.ctx_size)
    return trial.tokens_per_second


@dataclass
class OptimizationResult:
    objective: str = "max_tps"
    best_config: LaunchConfig | None = None
    best_trial: Trial | None = None
    trials: list[Trial] = field(default_factory=list)
    stable: bool = False
    elapsed_s: float = 0.0
    notes: list[str] = field(default_factory=list)

    @property
    def succeeded(self) -> bool:
        return self.best_config is not None and self.stable

    def to_dict(self) -> dict[str, Any]:
        return {
            "objective": self.objective,
            "stable": self.stable,
            "elapsed_s": round(self.elapsed_s, 2),
            "notes": list(self.notes),
            "best": self.best_trial.to_dict() if self.best_trial else None,
            "best_config": self.best_config.to_dict() if self.best_config else None,
            "trials": [t.to_dict() for t in self.trials],
        }


class AutoOptimizer:
    def __init__(
        self,
        runner: TrialRunner,
        *,
        estimator: VramEstimator | None = None,
        db: HistoryDB | None = None,
        llama_version: str = "",
    ):
        self.runner = runner
        self.estimator = estimator or VramEstimator()
        self.db = db
        self.llama_version = llama_version

    def optimize(
        self,
        model: ModelInfo,
        hardware: HardwareProfile,
        base: LaunchConfig,
        *,
        objective: str = "max_tps",
        budget_s: float = 600.0,
        max_candidates: int = 50,
        stability_runs: int = 1,
        space: SearchSpace | None = None,
        on_progress: Callable[[str], None] | None = None,
    ) -> OptimizationResult:
        objective = normalize_objective(objective)
        started = time.monotonic()
        notes: list[str] = []
        space = space or SearchSpace.default(
            model, hardware, base, objective=objective, estimator=self.estimator
        )
        candidates = generate_candidates(base, space, max_candidates=max_candidates)

        # 先用估算器剪枝（OOM / 超预算），并为候选排序。
        scored: list[tuple[LaunchConfig, EstimateResult]] = []
        for cfg in candidates:
            estimate = self.estimator.estimate(model, cfg, hardware)
            if estimate.status is FitStatus.OOM:
                continue
            if (
                objective == "max_ctx_under_vram_limit"
                and hardware.vram_gb
                and estimate.gpu_total_gb > hardware.vram_gb * 0.98
            ):
                continue
            scored.append((cfg, estimate))
        scored.sort(key=lambda item: _candidate_sort_key(item[0], item[1], objective))
        if not scored:
            notes.append("剪枝后没有可行候选：模型可能超出当前硬件。")
            return OptimizationResult(
                objective=objective,
                trials=[],
                stable=False,
                elapsed_s=time.monotonic() - started,
                notes=notes,
            )

        trials: list[Trial] = []
        for index, (cfg, estimate) in enumerate(scored, start=1):
            if time.monotonic() - started >= budget_s:
                notes.append(f"预算 {budget_s:.0f}s 用尽，剩余候选已跳过。")
                break
            if on_progress:
                on_progress(
                    f"[{index}/{len(scored)}] ctx={cfg.ctx_size} ngl={cfg.ngl} "
                    f"kv={cfg.cache_type_k} flash={cfg.flash_attn}"
                )
            try:
                result = self.runner.run(cfg)
            except Exception as exc:  # 子进程异常也必须回滚
                result = TrialResult(status="failed", error=str(exc))
            trial = Trial(
                config=cfg,
                estimate=estimate,
                status=result.status,
                ttft_ms=result.ttft_ms,
                tokens_per_second=result.tokens_per_second,
                gpu_peak_gb=result.gpu_peak_gb,
                rss_peak_gb=result.rss_peak_gb,
                startup_seconds=result.startup_seconds,
                duration_s=result.duration_s,
                error=result.error,
            )
            trials.append(trial)
            self._record(model, hardware, trial, objective, result)

        ok_trials = [t for t in trials if t.ok]
        if not ok_trials:
            notes.append("所有候选试验均失败，未得到可用配置。")
            return OptimizationResult(
                objective=objective,
                trials=trials,
                stable=False,
                elapsed_s=time.monotonic() - started,
                notes=notes,
            )

        ok_trials.sort(key=lambda t: _score(t, objective), reverse=True)
        best: Trial | None = None
        stable = False
        for candidate in ok_trials:
            if time.monotonic() - started >= budget_s and best is not None:
                notes.append("预算用尽，稳定性复测未完整执行。")
                break
            confirmations: list[Trial] = []
            confirmed = True
            for run_index in range(max(1, stability_runs)):
                try:
                    result = self.runner.run(candidate.config)
                except Exception as exc:
                    result = TrialResult(status="failed", error=str(exc))
                if result.status != "ok":
                    confirmed = False
                    notes.append(
                        f"稳定性复测失败（第 {run_index + 1} 次）：{result.error or result.status}"
                    )
                    break
                confirmations.append(Trial(
                    config=candidate.config,
                    estimate=candidate.estimate,
                    status=result.status,
                    ttft_ms=result.ttft_ms,
                    tokens_per_second=result.tokens_per_second,
                    gpu_peak_gb=result.gpu_peak_gb,
                    rss_peak_gb=result.rss_peak_gb,
                    startup_seconds=result.startup_seconds,
                    duration_s=result.duration_s,
                ))
            if confirmed:
                trials.extend(confirmations)
                if confirmations:
                    candidate = _merge_trials(candidate, confirmations)
                best = candidate
                stable = True
                break

        if best is None:
            notes.append("候选配置均未通过稳定性复测。")

        return OptimizationResult(
            objective=objective,
            best_config=best.config if best else None,
            best_trial=best,
            trials=trials,
            stable=stable,
            elapsed_s=time.monotonic() - started,
            notes=notes,
        )

    def _record(
        self,
        model: ModelInfo,
        hardware: HardwareProfile,
        trial: Trial,
        objective: str,
        result: TrialResult,
    ) -> None:
        if self.db is None:
            return
        metrics = BenchmarkMetrics(
            label="trial",
            ttft_ms=result.ttft_ms,
            tokens_per_second=result.tokens_per_second,
            gpu_peak_gb=result.gpu_peak_gb,
            rss_peak_gb=result.rss_peak_gb,
            startup_seconds=result.startup_seconds,
            error="" if result.status == "ok" else (result.error or result.status),
        )
        benchmark = BenchmarkResult(metrics=metrics)
        status = "success" if result.status == "ok" else result.status
        self.db.record(
            model=model,
            hardware=hardware,
            config=trial.config,
            result=benchmark,
            objective=objective,
            llama_version=self.llama_version,
            estimated_gpu_gb=(
                trial.estimate.gpu_total_raw_gb or trial.estimate.gpu_total_gb
            ),
            status=status,
            error=metrics.error,
        )


def _median(values: list[float]) -> float:
    values = sorted(v for v in values if v > 0)
    if not values:
        return 0.0
    return values[len(values) // 2]


def _merge_trials(primary: Trial, confirmations: list[Trial]) -> Trial:
    all_trials = [primary, *confirmations]
    merged = dataclasses.replace(primary)
    merged.ttft_ms = _median([t.ttft_ms for t in all_trials])
    merged.tokens_per_second = _median([t.tokens_per_second for t in all_trials])
    merged.gpu_peak_gb = max(t.gpu_peak_gb for t in all_trials)
    merged.rss_peak_gb = max(t.rss_peak_gb for t in all_trials)
    merged.startup_seconds = _median([t.startup_seconds for t in all_trials])
    return merged


class SubprocessTrialRunner:
    """默认 runner：子进程隔离启动 llama-server → 基准 → 停止回滚。"""

    def __init__(
        self,
        model: ModelInfo,
        *,
        server_path: str = "llama-server",
        prompts: list[str] | None = None,
        max_tokens: int = 64,
        startup_timeout: float = 120.0,
        request_timeout: float = 180.0,
        log_dir: str | None = None,
        supported_flags: set[str] | None = None,
        value_flags: set[str] | None = None,
        harness: BenchmarkHarness | None = None,
        builder: CommandBuilder | None = None,
    ):
        self.model = model
        self.server_path = server_path
        self.prompts = prompts or DEFAULT_PROMPTS
        self.max_tokens = max_tokens
        self.startup_timeout = startup_timeout
        self.request_timeout = request_timeout
        self.log_dir = log_dir
        self.supported_flags = supported_flags
        self.value_flags = value_flags
        self.harness = harness or BenchmarkHarness()
        self.builder = builder or CommandBuilder()

    def run(self, config: LaunchConfig) -> TrialResult:
        config = config.copy()
        config.server_path = self.server_path
        argv = self.builder.build_argv(
            config,
            supported_flags=self.supported_flags,
            value_flags=self.value_flags,
        )
        started = time.monotonic()
        manager = ProcessManager(log_dir=self.log_dir)
        result = TrialResult()
        try:
            ok = manager.start(
                argv,
                host=config.host,
                port=config.port,
                ready_timeout=self.startup_timeout,
            )
            if not ok:
                result.status = "failed"
                result.error = self._event_error(manager) or "llama-server 启动失败"
                return result

            ready_deadline = time.monotonic() + self.startup_timeout
            ready_at = None
            while time.monotonic() < ready_deadline:
                if not manager.is_running:
                    break
                if manager.state.value == "RUNNING":
                    ready_at = time.monotonic()
                    break
                time.sleep(0.25)
            if not manager.is_running:
                tail = manager.error_tail() or manager.tail_log(20)
                result.status = "oom" if looks_like_oom(tail) else "failed"
                result.error = (tail or "进程在就绪前退出")[:500]
                return result
            if ready_at is not None:
                result.startup_seconds = round(ready_at - started, 2)

            benchmark = self.harness.run(
                config,
                prompts=self.prompts,
                max_tokens=self.max_tokens,
                model=self.model,
                base_url=f"http://{config.host}:{config.port}",
                pid=manager.pid,
                startup_seconds=result.startup_seconds,
                timeout=self.request_timeout,
            )
            metrics = benchmark.metrics
            result.ttft_ms = metrics.ttft_ms
            result.tokens_per_second = metrics.tokens_per_second
            result.gpu_peak_gb = metrics.gpu_peak_gb
            result.rss_peak_gb = metrics.rss_peak_gb
            if metrics.error:
                text = metrics.error + "\n" + (manager.error_tail() or "")
                result.status = "oom" if looks_like_oom(text) else "failed"
                result.error = metrics.error[:500]
            elif not manager.is_running:
                tail = manager.error_tail() or ""
                result.status = "oom" if looks_like_oom(tail) else "failed"
                result.error = (tail or "进程在基准期间退出")[:500]
            else:
                result.status = "ok"
            return result
        finally:
            result.duration_s = round(time.monotonic() - started, 2)
            manager.stop(timeout=10.0)

    @staticmethod
    def _event_error(manager: ProcessManager) -> str:
        messages = [e.message for e in manager.drain_events() if e.kind in ("error", "state")]
        return " | ".join(messages)[:500]
