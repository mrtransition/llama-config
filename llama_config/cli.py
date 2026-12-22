"""命令行闭环：estimate / recommend / benchmark / quality / recipe / plugins / models / history / audit / export。

所有子命令支持 `--json`，stdout 只输出结果，进度与提示写到 stderr，
便于脚本化与后续 Tkinter 薄展示层复用同一套 core。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import tomllib
from pathlib import Path
from typing import Any

from . import __version__
from .core.ai_audit import OpenAICompatAuditAdapter, build_audit_context
from .core.benchmark import (
    DEFAULT_PROMPTS,
    BenchmarkHarness,
    aggregate_results,
    result_to_dict,
    save_result,
)
from .core.command import CommandBuilder
from .core.config import (
    DEFAULT_PORT,
    BenchmarkResult,
    HardwareProfile,
    LaunchConfig,
    ModelInfo,
)
from .core.db import HistoryDB, hardware_key, model_key
from .core.estimator import VramEstimator, KV_FACTORS
from .core.export import (
    export_cmd_script,
    export_json,
    export_llama_server,
    export_powershell_script,
    export_shell_script,
)
from .core.gguf import read_gguf
from .core.guard import port_in_use
from .core.hardware import HardwareDetector
from .core.help_parser import HelpParser
from .core.optimizer import (
    AutoOptimizer,
    SubprocessTrialRunner,
    normalize_objective,
)
from .core.policy import MemoryPolicyEngine
from .core.plugins import PluginError, load_registry
from .core.process import ProcessManager
from .core.quality import (
    DEFAULT_MAX_DROP,
    load_quality_report,
    quality_guard,
    quality_to_dict,
    run_quality,
    save_quality,
)
from .core.recommendation import RecommendationExplainer
from .core.recipe import (
    RecipeError,
    apply_recipe,
    build_recipe,
    load_recipe,
    recipe_from_dict,
    recipe_to_dict,
    save_recipe,
    validate_recipe,
)
from .core.service import AppService
from .core.upgrade import (
    UPGRADE_DOC,
    diagnose_unsupported_model,
    server_upgrade_status,
    upgrade_server,
)
from .core.validator import Validator
from .core.version import detect_llama_version


def _progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def parse_budget(text: str) -> float:
    text = (text or "").strip().lower()
    if not text:
        return 600.0
    units = {"s": 1.0, "m": 60.0, "h": 3600.0}
    if text[-1] in units:
        try:
            return max(1.0, float(text[:-1]) * units[text[-1]])
        except ValueError:
            pass
    try:
        return max(1.0, float(text))
    except ValueError:
        raise argparse.ArgumentTypeError(f"无法解析预算：{text}（示例 30s / 10m / 1h）")


def _default_ctx(model: ModelInfo) -> int:
    if model.ctx_max:
        return min(model.ctx_max, 32768)
    return 4096


def _normalize_config(data: dict[str, Any]) -> LaunchConfig:
    if isinstance(data.get("config"), dict):
        data = data["config"]
    elif isinstance(data.get("presets"), list) and data["presets"]:
        data = data["presets"][0].get("config", {})
    elif isinstance(data.get("models"), dict):
        for model_table in data["models"].values():
            profiles = model_table.get("profiles", {}) if isinstance(model_table, dict) else {}
            if isinstance(profiles, dict) and profiles:
                data = next(iter(profiles.values()))
                break
    values: dict[str, Any] = {}
    for key, value in data.items():
        name = str(key).replace("-", "_")
        if name in LaunchConfig.__dataclass_fields__:
            values[name] = value
    return LaunchConfig.from_dict(values)


def load_config_file(path: str) -> LaunchConfig:
    text = Path(path).read_text(encoding="utf-8")
    if path.lower().endswith(".toml"):
        data = tomllib.loads(text)
    else:
        data = json.loads(text)
    return _normalize_config(data)


def build_config(args: argparse.Namespace, model: ModelInfo) -> LaunchConfig:
    config_path = getattr(args, "config", None)
    config = load_config_file(config_path) if config_path else LaunchConfig()
    config.server_path = getattr(args, "server", None) or config.server_path or "llama-server"
    config.model_path = model.path
    config.model_name = model.display_name
    if not config.alias:
        from .core.naming import suggest_alias

        config.alias = suggest_alias(model.path, model.display_name)

    ctx = getattr(args, "ctx", None)
    if ctx is not None:
        config.ctx_size = int(ctx)
    elif not config_path:
        config.ctx_size = _default_ctx(model)

    ngl = getattr(args, "ngl", None)
    if ngl is not None:
        config.ngl = int(ngl)
    elif not config_path and model.layers:
        config.ngl = model.layers

    kv = getattr(args, "kv", None)
    if kv:
        config.cache_type_k = config.cache_type_v = kv

    parallel = getattr(args, "parallel", None)
    if parallel is not None:
        config.parallel = max(1, int(parallel))

    flash = getattr(args, "flash", None)
    if flash is not None:
        config.flash_attn = bool(flash)

    for attr in ("host", "port"):
        value = getattr(args, attr, None)
        if value is not None:
            setattr(config, attr, value)
    return config


def _estimator_for(db: HistoryDB, model: ModelInfo, hw: HardwareProfile) -> VramEstimator:
    factor, samples = db.calibration(
        model_key_value=model_key(model), hardware_key_value=hardware_key(hw)
    )
    return VramEstimator(factor, samples)


def _server_flags(server: str) -> tuple[set[str] | None, set[str] | None]:
    helper = HelpParser(server)
    if not helper.resolve_binary():
        return None, None
    return helper.supported_flags(), helper.value_flags()


def _open_db(args: argparse.Namespace) -> HistoryDB:
    return HistoryDB(getattr(args, "db", None))


def _emit_json(payload: Any) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _diagnose_failure_advice(trials, model: ModelInfo, server_path: str):
    for trial in trials:
        error = getattr(trial, "error", "")
        if not error:
            continue
        advice = diagnose_unsupported_model(
            error, model_arch=model.arch, server_path=server_path
        )
        if advice is not None:
            return advice
    return None


def _estimate_payload(explanation) -> dict[str, Any]:
    return explanation.to_dict()


# ---------------------------------------------------------------------------
# estimate
# ---------------------------------------------------------------------------
def cmd_estimate(args: argparse.Namespace) -> int:
    hw = HardwareDetector().detect()
    model = read_gguf(args.model)
    config = build_config(args, model)
    db = _open_db(args)
    estimator = _estimator_for(db, model, hw)
    explainer = RecommendationExplainer(estimator)
    explanation = explainer.explain(model, hw, config, objective="max_tps")
    flags, values = _server_flags(config.server_path)
    preview = CommandBuilder().preview(
        config, supported_flags=flags, value_flags=values
    )

    if args.json:
        payload = _estimate_payload(explanation)
        payload["preview"] = preview
        payload["model"] = model.to_dict()
        payload["hardware"] = hw.__dict__
        _emit_json(payload)
        db.close()
        return 0

    print(f"模型：{model.display_name}  [{model.arch or '?'} / {model.quant}]")
    print(
        f"硬件：{hw.gpu_name}  VRAM {hw.vram_gb:.1f} GB · "
        f"RAM {hw.ram_gb:.1f} GB · {hw.cpu_cores} 核"
    )
    if hw.driver or hw.os_name:
        print(f"环境：{hw.os_name or '?'} · 驱动 {hw.driver or '?'}")
    print(f"配置：ctx {config.ctx_size} · -ngl {config.ngl} · "
          f"{config.cache_type_k} KV · np={config.parallel} · "
          f"flash-attn {'开' if config.flash_attn else '关'}")
    print("显存账本：")
    for line in explanation.ledger:
        print(f"  - {line}")
    print(f"状态：{explanation.estimate.status.value} · 瓶颈：{explanation.bottleneck}")
    print(
        f"推荐 -ngl：{explanation.estimate.recommended_ngl}"
        f"（区间 {explanation.estimate.recommended_lo}–{explanation.estimate.recommended_hi}）"
    )
    for note in explanation.estimate.notes:
        print(f"  ! {note}")
    for risk in explanation.risks:
        print(f"  ! {risk}")
    print(f"预览：{preview}")
    db.close()
    return 0


# ---------------------------------------------------------------------------
# recommend
# ---------------------------------------------------------------------------
def cmd_recommend(args: argparse.Namespace) -> int:
    objective = normalize_objective(args.objective)
    hw = HardwareDetector().detect()
    model = read_gguf(args.model)
    config = build_config(args, model)
    db = _open_db(args)
    estimator = _estimator_for(db, model, hw)

    goal = "memory" if objective in ("min_vram", "max_ctx_under_vram_limit") else "balanced"
    policy = MemoryPolicyEngine(estimator).recommend(model, hw, config, goal=goal)
    validator = Validator()
    base_estimate = estimator.estimate(model, config, hw)
    validation = validator.validate(model, config, hw, base_estimate)
    explainer = RecommendationExplainer(estimator)
    explanation = explainer.explain(
        model, hw, config, objective=objective, policy=policy, validation=validation
    )
    flags, values = _server_flags(config.server_path)

    if args.auto:
        if not flags and config.server_path:
            _progress("警告：未在 PATH 中找到 llama-server，自动调参可能全部失败。")
        if port_in_use(config.host, config.port):
            _progress(
                f"端口 {config.port} 已被占用，请先停止占用进程或换一个 --port。"
            )
            db.close()
            return 2
        runner = SubprocessTrialRunner(
            model,
            server_path=config.server_path,
            supported_flags=flags,
            value_flags=values,
        )
        optimizer = AutoOptimizer(
            runner,
            estimator=estimator,
            db=db,
            llama_version=detect_llama_version(config.server_path),
        )
        result = optimizer.optimize(
            model,
            hw,
            config,
            objective=objective,
            budget_s=parse_budget(args.budget),
            max_candidates=args.max_candidates,
            stability_runs=args.stability_runs,
            on_progress=_progress,
        )
        advice = None
        if not result.succeeded:
            advice = _diagnose_failure_advice(result.trials, model, config.server_path)
            if advice is not None:
                result.notes.append(advice.message())
        payload = result.to_dict()
        if advice is not None:
            payload["upgrade_advice"] = advice.to_dict()
        if result.best_config is not None:
            best_explanation = explainer.explain(
                model, hw, result.best_config, objective=objective, validation=validation
            )
            payload["explanation"] = best_explanation.to_dict()
            payload["preview"] = CommandBuilder().preview(
                result.best_config, supported_flags=flags, value_flags=values
            )
        if args.json:
            _emit_json(payload)
            db.close()
            return 0 if result.succeeded else 1
        print(f"自动调参：{objective} · 预算 {args.budget} · 稳定性复测 {args.stability_runs} 次")
        print(
            f"最佳配置：{'稳定通过' if result.stable else '未通过稳定性复测'}"
            f" · 用时 {result.elapsed_s:.1f}s"
        )
        if result.best_trial:
            trial = result.best_trial
            print(
                f"  ctx {trial.config.ctx_size} · -ngl {trial.config.ngl} · "
                f"{trial.config.cache_type_k} KV · np={trial.config.parallel} · "
                f"flash-attn {'开' if trial.config.flash_attn else '关'}"
            )
            print(
                f"  TTFT {trial.ttft_ms:.0f} ms · {trial.tokens_per_second:.2f} tok/s · "
                f"显存峰值 {trial.gpu_peak_gb:.2f} GB"
            )
            print(f"  预览：{payload.get('preview', '')}")
        for note in result.notes:
            print(f"  ! {note}")
        for note in explanation.tradeoffs:
            print(f"  · {note}")
        db.close()
        return 0 if result.succeeded else 1

    if args.json:
        payload = explanation.to_dict()
        payload["policy_message"] = policy.message
        payload["policy_steps"] = policy.steps
        payload["validation"] = [
            {"level": item.level.value, "code": item.code, "message": item.message}
            for item in validation.items
        ]
        payload["preview"] = CommandBuilder().preview(
            explanation.config,
            supported_flags=flags,
            value_flags=values,
        )
        payload["model"] = model.to_dict()
        payload["hardware"] = hw.__dict__
        _emit_json(payload)
        db.close()
        return 0

    print(explanation.summary)
    if policy.message:
        print(f"策略：{policy.message}")
    print("显存账本：")
    for line in explanation.ledger:
        print(f"  - {line}")
    print(f"瓶颈：{explanation.bottleneck}")
    if explanation.changes:
        print("参数取舍：")
        for note in explanation.tradeoffs:
            print(f"  · {note}")
    if policy.steps:
        print("调整步骤：")
        for step in policy.steps:
            print(f"  - {step}")
    if explanation.risks:
        print("风险提示：")
        for risk in explanation.risks:
            print(f"  ! {risk}")
    print(
        f"置信度：{explanation.confidence:.2f}（{explanation.confidence_label}）"
    )
    print(
        "预览："
        + CommandBuilder().preview(
            explanation.config, supported_flags=flags, value_flags=values
        )
    )
    db.close()
    return 0


# ---------------------------------------------------------------------------
# benchmark
# ---------------------------------------------------------------------------
def _wait_ready(manager: ProcessManager, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not manager.is_running:
            return False
        if manager.state.value == "RUNNING":
            return True
        time.sleep(0.25)
    return manager.is_running


def cmd_benchmark(args: argparse.Namespace) -> int:
    hw = HardwareDetector().detect()
    model = read_gguf(args.model)
    config = build_config(args, model)
    db = _open_db(args)
    estimator = _estimator_for(db, model, hw)
    estimate = estimator.estimate(model, config, hw)
    flags, values = _server_flags(config.server_path)
    registry = load_registry(
        getattr(args, "plugin", None),
        entry_points=not getattr(args, "no_entry_points", False),
    )
    if args.prompt:
        prompts = args.prompt
    else:
        prompts = registry.prompt_set(getattr(args, "prompt_set", "default")).prompts
    for metric_name in getattr(args, "metric", None) or []:
        registry.metric_collector(metric_name)
    harness = BenchmarkHarness()
    repeat = max(1, args.repeat)
    warmup = max(0, args.warmup)

    manager: ProcessManager | None = None
    startup_seconds = 0.0
    if not args.url:
        if port_in_use(config.host, config.port):
            _progress(f"端口 {config.port} 已被占用。")
            db.close()
            return 2
        argv = CommandBuilder().build_argv(
            config, supported_flags=flags, value_flags=values
        )
        manager = ProcessManager()
        started = time.monotonic()
        ok = manager.start(
            argv,
            host=config.host,
            port=config.port,
            ready_timeout=args.startup_timeout,
        )
        if not ok:
            _progress("llama-server 启动失败：" + " | ".join(
                event.message for event in manager.drain_events()
            ))
            db.close()
            return 1
        if not _wait_ready(manager, args.startup_timeout):
            _progress("llama-server 在超时前未就绪。")
            advice = diagnose_unsupported_model(
                manager.tail_log(160),
                model_arch=model.arch,
                server_path=config.server_path,
            )
            if advice:
                _progress(advice.message())
            manager.stop(timeout=10)
            db.close()
            return 1
        startup_seconds = round(time.monotonic() - started, 2)
        base_url = f"http://{config.host}:{config.port}"
        pid = manager.pid
    else:
        base_url = args.url
        pid = 0

    results: list[BenchmarkResult] = []
    try:
        for index in range(warmup + repeat):
            counted = index >= warmup
            if warmup and index < warmup:
                _progress(f"预热 {index + 1}/{warmup}…")
            else:
                _progress(
                    f"基准 {index - warmup + 1}/{repeat}…"
                )
            result = harness.run(
                config,
                prompts=prompts,
                max_tokens=args.max_tokens,
                model=model,
                base_url=base_url,
                pid=pid,
                startup_seconds=startup_seconds,
                progress=None,
                timeout=args.request_timeout,
                plugin_registry=registry,
                metric_collectors=list(getattr(args, "metric", None) or []),
                hardware=hw.__dict__,
            )
            if result.metrics.error:
                merged = result
                results = [result]
                _progress(f"基准失败：{result.metrics.error}")
                break
            if counted:
                results.append(result)
    finally:
        if manager is not None:
            manager.stop(timeout=10)

    merged = aggregate_results(results) if results else BenchmarkResult()
    merged.config_summary = {
        "ctx": config.ctx_size,
        "ngl": config.ngl,
        "kv": config.cache_type_k,
        "parallel": config.parallel,
        "flash_attn": config.flash_attn,
        "batch": config.batch_size,
        "ubatch": config.ubatch_size,
        "sampling": config.sampling,
        "config": config.to_public_dict(),
    }
    llama_version = detect_llama_version(config.server_path) if not args.url else ""
    merged.llama_version = llama_version
    merged.hardware = hw.__dict__
    if not merged.metrics.error:
        db.record(
            model=model,
            hardware=hw,
            config=config,
            result=merged,
            objective="",
            llama_version=llama_version,
            estimated_gpu_gb=estimate.gpu_total_raw_gb or estimate.gpu_total_gb,
        )

    if args.out:
        save_result(merged, args.out)
        _progress(f"报告已写入 {args.out}")

    if args.json:
        payload = result_to_dict(merged)
        payload["llama_version"] = llama_version
        payload["estimate"] = estimate.to_dict()
        _emit_json(payload)
        db.close()
        return 0 if not merged.metrics.error else 1

    metrics = merged.metrics
    print(f"基准：{model.display_name}")
    print(
        f"  样本 {len(merged.samples)} 条 · TTFT {metrics.ttft_ms:.0f} ± "
        f"{metrics.ttft_std_ms:.0f} ms · {metrics.tokens_per_second:.2f} ± "
        f"{metrics.tokens_per_second_std:.2f} tok/s"
    )
    print(
        f"  显存峰值 {metrics.gpu_peak_gb:.2f} GB · RSS {metrics.rss_peak_gb:.2f} GB · "
        f"启动 {metrics.startup_seconds:.1f}s"
    )
    print(f"  估算 {estimate.gpu_total_gb:.2f} GB · 已写入历史库 {db.path}")
    if llama_version:
        print(f"  llama.cpp 版本：{llama_version}")
    for name, data in (merged.plugin_metrics or {}).items():
        print(f"  插件指标 {name}：{json.dumps(data, ensure_ascii=False)}")
    if metrics.error:
        print(f"  错误：{metrics.error}")
    db.close()
    return 0 if not metrics.error else 1


# ---------------------------------------------------------------------------
# history
# ---------------------------------------------------------------------------
def cmd_history(args: argparse.Namespace) -> int:
    mk = model_key(read_gguf(args.model)) if args.model else None
    db = _open_db(args)
    hk = None
    if args.current_hardware:
        hk = hardware_key(HardwareDetector().detect())
    elif args.hardware_key:
        hk = args.hardware_key

    if args.history_command == "best":
        if not args.model:
            _progress("history best 需要 --model。")
            db.close()
            return 2
        record = db.best(
            objective=normalize_objective(args.objective),
            model_key_value=mk,
            hardware_key_value=hk,
        )
        if record is None:
            if args.json:
                _emit_json({"record": None})
            else:
                print("没有匹配的历史记录。")
            db.close()
            return 1
        if args.json:
            _emit_json(record.to_dict())
        else:
            print(
                f"最佳记录 #{record.id} {record.created_at}："
                f"ctx {record.ctx} · -ngl {record.ngl} · {record.kv} KV · "
                f"np={record.parallel}"
            )
            print(
                f"  TTFT {record.ttft_ms:.0f} ms · {record.tokens_per_second:.2f} tok/s · "
                f"显存 {record.gpu_peak_gb:.2f} GB · 版本 {record.llama_version or '?'}"
            )
        db.close()
        return 0

    records = db.list_records(
        model_key_value=mk, hardware_key_value=hk, limit=args.limit
    )
    if args.json:
        _emit_json({"records": [record.to_dict() for record in records]})
    else:
        if not records:
            print("没有历史记录。")
        for record in records:
            print(
                f"#{record.id} {record.created_at} · {record.model_name or '?'} · "
                f"ctx {record.ctx} · -ngl {record.ngl} · {record.kv} · np={record.parallel} · "
                f"{record.tokens_per_second:.2f} tok/s · {record.gpu_peak_gb:.2f} GB · "
                f"{record.status}"
            )
    db.close()
    return 0


# ---------------------------------------------------------------------------
# audit
# ---------------------------------------------------------------------------
def _apply_overrides(config: LaunchConfig, args: argparse.Namespace) -> None:
    if args.ctx is not None:
        config.ctx_size = int(args.ctx)
    if args.ngl is not None:
        config.ngl = int(args.ngl)
    if args.kv:
        config.cache_type_k = config.cache_type_v = args.kv
    if args.parallel is not None:
        config.parallel = max(1, int(args.parallel))
    if args.flash is not None:
        config.flash_attn = bool(args.flash)
    if args.host is not None:
        config.host = args.host
    if args.port is not None:
        config.port = args.port


def _benchmark_summary(record) -> dict[str, Any]:
    return {
        "source": "history",
        "created_at": record.created_at,
        "objective": record.objective,
        "llama_version": record.llama_version,
        "ctx": record.ctx,
        "ngl": record.ngl,
        "kv": record.kv,
        "parallel": record.parallel,
        "flash_attn": record.flash_attn,
        "ttft_ms": round(record.ttft_ms, 2),
        "tokens_per_second": round(record.tokens_per_second, 2),
        "gpu_peak_gb": round(record.gpu_peak_gb, 3),
        "rss_peak_gb": round(record.rss_peak_gb, 3),
        "startup_seconds": record.startup_seconds,
        "estimated_gpu_gb": record.estimated_gpu_gb,
        "status": record.status,
    }


def cmd_audit(args: argparse.Namespace) -> int:
    objective = normalize_objective(args.objective)
    hw = HardwareDetector().detect()
    model = read_gguf(args.model)
    db = _open_db(args)

    record = None
    if args.from_history:
        record = db.best(
            objective=objective,
            model_key_value=model_key(model),
            hardware_key_value=hardware_key(hw) if args.current_hardware else None,
        )
        if record is None:
            _progress("历史库中没有匹配记录；请先运行 benchmark，或去掉 --from-history。")
            db.close()
            return 1
        config = LaunchConfig.from_dict(record.config)
        config.server_path = args.server or config.server_path or "llama-server"
        config.model_path = model.path
        config.model_name = model.display_name
        _apply_overrides(config, args)
    else:
        config = build_config(args, model)

    estimator = _estimator_for(db, model, hw)
    estimate = estimator.estimate(model, config, hw)
    validation = Validator().validate(model, config, hw, estimate)

    if record is None:
        record = db.best(
            objective=objective,
            model_key_value=model_key(model),
            hardware_key_value=hardware_key(hw),
        )
    benchmark = _benchmark_summary(record) if record else None
    context = build_audit_context(
        model,
        hw,
        config,
        estimate,
        validation,
        objective=objective,
        benchmark=benchmark,
    )

    ai_result = None
    if args.ai:
        adapter = OpenAICompatAuditAdapter(
            args.ai_endpoint,
            model=args.ai_model,
            timeout=args.ai_timeout,
            allow_remote=args.allow_remote_ai,
            api_key=args.ai_api_key,
        )
        ai_result = adapter.audit(context)

    counts = validation.level_counts()
    if args.json:
        _emit_json(
            {
                "model": model.to_dict(),
                "hardware": hw.__dict__,
                "config": config.to_public_dict(),
                "estimate": estimate.to_dict(),
                "validation": [
                    {"level": item.level.value, "code": item.code, "message": item.message}
                    for item in validation.items
                ],
                "deterministic": {"blocked": validation.blocked, "counts": counts},
                "benchmark": benchmark,
                "ai": ai_result.to_dict() if ai_result else None,
                "advisory": True,
            }
        )
    else:
        print(f"审计：{model.display_name} [{model.arch or '?'} / {model.quant}]")
        print(
            f"配置：ctx {config.ctx_size} · -ngl {config.ngl} · "
            f"{config.cache_type_k} KV · np={config.parallel} · "
            f"flash-attn {'开' if config.flash_attn else '关'}"
        )
        print(f"显存估算：{estimate.gpu_total_gb:.2f} GB · 状态 {estimate.status.value}")
        print(
            f"确定性校验：{counts['danger']} danger · {counts['warn']} warn · "
            f"{counts['ok']} ok"
        )
        for item in validation.items:
            print(f"  [{item.level.value}] {item.code}: {item.message}")
        if ai_result is None:
            print("AI 审计：未启用（加 --ai 让本地模型分析参数合理性）")
        elif ai_result.status == "ok":
            print(
                f"AI 审计：{ai_result.verdict} · 置信度 {ai_result.confidence:.2f} · "
                f"{ai_result.elapsed_s:.1f}s"
            )
            if ai_result.summary:
                print(f"  {ai_result.summary}")
            for finding in ai_result.findings:
                print(f"  [{finding.severity}] {finding.code}: {finding.message}")
                if finding.suggestion:
                    print(f"      建议：{finding.suggestion}")
                if finding.evidence:
                    print(f"      依据：{finding.evidence}")
        else:
            print(f"AI 审计：{ai_result.status} — {ai_result.error}")
        print(
            "结论："
            + ("确定性校验存在阻断项" if validation.blocked else "确定性校验通过")
            + "；AI 结果仅建议，不改变放行"
        )

    db.close()
    if validation.blocked:
        return 1
    if args.strict_ai and ai_result and ai_result.status == "ok" and ai_result.has_danger:
        return 1
    return 0


# ---------------------------------------------------------------------------
# export
# ---------------------------------------------------------------------------
def cmd_export(args: argparse.Namespace) -> int:
    model = read_gguf(args.model)
    config = build_config(args, model)
    flags, values = _server_flags(config.server_path)
    if args.format == "json":
        text = export_json(config, include_secrets=args.include_secrets)
    elif args.format == "shell":
        text = export_shell_script(
            config,
            supported_flags=flags,
            value_flags=values,
            include_secrets=args.include_secrets,
        )
    elif args.format == "powershell":
        text = export_powershell_script(
            config,
            supported_flags=flags,
            value_flags=values,
            include_secrets=args.include_secrets,
        )
    elif args.format == "cmd":
        text = export_cmd_script(
            config,
            supported_flags=flags,
            value_flags=values,
            include_secrets=args.include_secrets,
        )
    else:
        text = export_llama_server(
            config,
            supported_flags=flags,
            value_flags=values,
            include_secrets=args.include_secrets,
        )

    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        _progress(f"已写入 {args.out}")
    if args.json:
        _emit_json({"format": args.format, "output": text})
    else:
        print(text)
    return 0


# ---------------------------------------------------------------------------
# upgrade
# ---------------------------------------------------------------------------
def _print_upgrade_status(status) -> None:
    print("llama-server 升级检查")
    print(f"  路径：{status.binary or '未找到'}")
    print(f"  版本：{status.version or '未知'}")
    print(f"  安装来源：{status.install_source}")
    if status.update_available is True:
        print(f"  可用更新：{status.latest_version or '有'}")
        print(f"  升级命令：{status.update_command_text}")
    elif status.update_available is False:
        print("  可用更新：无")
    elif status.install_source == "winget":
        detail = "；".join(status.notes) or "无法检查"
        print(f"  可用更新：未知（{detail}）")
    for note in status.notes:
        if note not in ("非 WinGet 安装，需要按升级文档手动更新",):
            print(f"  提示：{note}")


def cmd_upgrade(args: argparse.Namespace) -> int:
    status = server_upgrade_status(args.server, check_updates=args.check)
    if args.check:
        if args.json:
            _emit_json(status.to_dict())
        else:
            _print_upgrade_status(status)
        return 0
    if status.install_source != "winget":
        message = (
            f"当前 llama-server 安装来源为 {status.install_source}，无法自动升级；"
            f"请按 {UPGRADE_DOC} 手动更新。"
        )
        if args.json:
            _emit_json({"ok": False, "message": message, "status": status.to_dict()})
        else:
            print(message)
        return 1
    if not args.yes:
        if not sys.stdin.isatty():
            message = "升级需要确认：请追加 --yes，或先运行 --check 查看状态。"
            if args.json:
                _emit_json({"ok": False, "message": message, "status": status.to_dict()})
            else:
                print(message)
            return 1
        answer = input(
            f"即将执行：{status.update_command_text}\n确认升级 llama-server？[y/N] "
        ).strip().lower()
        if answer not in ("y", "yes"):
            print("已取消升级。")
            return 1
    result = upgrade_server(args.server)
    if args.json:
        _emit_json(result.to_dict())
    else:
        if result.ok:
            print(result.message)
        else:
            _progress(result.message)
        if result.output_tail:
            print(result.output_tail)
    return 0 if result.ok else 1


# ---------------------------------------------------------------------------
# quality
# ---------------------------------------------------------------------------
def cmd_quality(args: argparse.Namespace) -> int:
    hw = HardwareDetector().detect()
    model = read_gguf(args.model)
    config = build_config(args, model)
    flags, values = _server_flags(config.server_path)

    manager: ProcessManager | None = None
    startup_seconds = 0.0
    if not args.url:
        if port_in_use(config.host, config.port):
            _progress(f"端口 {config.port} 已被占用。")
            return 2
        argv = CommandBuilder().build_argv(
            config, supported_flags=flags, value_flags=values
        )
        manager = ProcessManager()
        started = time.monotonic()
        ok = manager.start(
            argv,
            host=config.host,
            port=config.port,
            ready_timeout=args.startup_timeout,
        )
        if not ok:
            _progress("llama-server 启动失败。" + " | ".join(
                event.message for event in manager.drain_events()
            ))
            return 1
        if not _wait_ready(manager, args.startup_timeout):
            _progress("llama-server 在超时前未就绪。")
            manager.stop(timeout=10)
            return 1
        startup_seconds = round(time.monotonic() - started, 2)
        base_url = f"http://{config.host}:{config.port}"
    else:
        base_url = args.url

    try:
        report = run_quality(
            base_url,
            label=model.display_name,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
            progress=_progress,
        )
    finally:
        if manager is not None:
            manager.stop(timeout=10)

    guard = None
    if args.baseline:
        baseline = load_quality_report(args.baseline)
        guard = quality_guard(report, baseline, max_drop=args.max_drop)
        report.guard = guard

    if args.out:
        save_quality(report, args.out)
        _progress(f"质量报告已写入：{args.out}")

    if args.json:
        payload = quality_to_dict(report)
        payload["model"] = model.to_dict()
        payload["hardware"] = hw.__dict__
        payload["startup_seconds"] = startup_seconds
        _emit_json(payload)
    else:
        print(f"质量护栏：{model.display_name} · {report.task_set}")
        print(
            f"  正确 {report.correct}/{report.total} · "
            f"准确率 {report.accuracy:.1%}"
        )
        for task in report.tasks:
            if not task.correct:
                print(
                    f"  ✗ {task.category}/{task.task_id}: 期望 {task.expected} "
                    f"实际 {task.answer or '?'}"
                    + (f"（{task.error}）" if task.error else "")
                )
        if guard is not None:
            print(f"  护栏：{guard['message']} → "
                  + ("通过" if guard["passed"] else "未通过"))
        if report.error:
            print(f"  错误：{report.error}")

    if report.error:
        return 1
    if guard is not None and not guard["passed"]:
        return 3
    return 0


# ---------------------------------------------------------------------------
# recipe
# ---------------------------------------------------------------------------
def cmd_recipe_create(args: argparse.Namespace) -> int:
    hw = HardwareDetector().detect()
    model = read_gguf(args.model)
    config = build_config(args, model)
    db = _open_db(args)
    estimator = _estimator_for(db, model, hw)
    estimate = estimator.estimate(model, config, hw)
    benchmark = None
    if args.benchmark:
        from .core.benchmark import load_result
        benchmark = load_result(args.benchmark)
    quality = load_quality_report(args.quality) if args.quality else None
    recipe = build_recipe(
        config,
        model=model,
        hardware=hw,
        estimate=estimate,
        benchmark=benchmark,
        quality=quality,
        name=args.name or model.display_name,
        description=args.description or "",
        include_secrets=args.include_secrets,
        generator_version=__version__,
    )
    save_recipe(recipe, args.out)
    db.close()
    payload = recipe_to_dict(recipe)
    payload["saved_to"] = str(Path(args.out))
    if args.json:
        _emit_json(payload)
    else:
        print(f"配方已保存：{Path(args.out).resolve()}")
        print(f"  名称：{recipe.name}")
        print(
            f"  模型：{recipe.model.get('display_name')} "
            f"[{recipe.model.get('arch') or '?'} / {recipe.model.get('quant') or '?'}]"
        )
        print(
            f"  配置：ctx {config.ctx_size} · -ngl {config.ngl} · "
            f"{config.cache_type_k} KV · np={config.parallel}"
        )
        if benchmark is not None:
            print(
                f"  基准：TTFT {benchmark.metrics.ttft_ms:.0f} ms · "
                f"{benchmark.metrics.tokens_per_second:.2f} tok/s"
            )
        if quality is not None:
            print(f"  质量：{quality.correct}/{quality.total} ({quality.accuracy:.1%})")
    return 0


def cmd_recipe_show(args: argparse.Namespace) -> int:
    recipe = load_recipe(args.path)
    issues = validate_recipe(recipe)
    if args.json:
        payload = recipe_to_dict(recipe)
        payload["issues"] = issues
        _emit_json(payload)
        return 0
    print(f"配方：{recipe.name or recipe.model.get('display_name') or '(未命名)'}")
    if recipe.description:
        print(f"  说明：{recipe.description}")
    print(f"  创建时间：{recipe.created_at or '未知'}")
    model = recipe.model
    print(
        f"  模型：{model.get('display_name') or '(未命名)'} "
        f"[{model.get('arch') or '?'} / {model.get('quant') or '?'}] "
        f"sha256={model.get('sha256') or '未记录'}"
    )
    cfg = recipe.config
    print(
        f"  配置：ctx {cfg.get('ctx_size')} · -ngl {cfg.get('ngl')} · "
        f"{cfg.get('cache_type_k')} KV · np={cfg.get('parallel')} · "
        f"flash-attn={'on' if cfg.get('flash_attn') else 'off'}"
    )
    estimate = recipe.estimate
    if estimate:
        print(
            f"  估算：{estimate.get('gpu_total_gb', 0):.2f} GB · "
            f"{estimate.get('status', '?')}"
        )
    benchmark = recipe.benchmark
    metrics = benchmark.get("metrics") if isinstance(benchmark, dict) else None
    if isinstance(metrics, dict):
        print(
            f"  基准：TTFT {metrics.get('ttft_ms', 0):.0f} ms · "
            f"{metrics.get('tokens_per_second', 0):.2f} tok/s · "
            f"显存峰值 {metrics.get('gpu_peak_gb', 0):.2f} GB"
        )
    quality = recipe.quality
    if isinstance(quality, dict) and quality:
        print(
            f"  质量：{quality.get('correct', 0)}/{quality.get('total', 0)} "
            f"({float(quality.get('accuracy', 0)):.1%})"
        )
        guard = quality.get("guard")
        if isinstance(guard, dict) and guard.get("message"):
            print(f"  护栏：{guard['message']}")
    if issues:
        print("  校验问题：")
        for issue in issues:
            print(f"    - {issue}")
    return 0


def cmd_recipe_validate(args: argparse.Namespace) -> int:
    data = json.loads(Path(args.path).read_text(encoding="utf-8"))
    issues = validate_recipe(recipe_from_dict(data))
    if args.json:
        _emit_json({"valid": not issues, "issues": issues, "path": str(args.path)})
    else:
        if issues:
            print("配方校验失败：")
            for issue in issues:
                print(f"  - {issue}")
        else:
            print("配方校验通过。")
    return 0 if not issues else 1


def cmd_recipe_apply(args: argparse.Namespace) -> int:
    recipe = load_recipe(args.path)
    model = None
    alias = None
    if args.model:
        model = read_gguf(args.model)
        if not recipe.config.get("alias"):
            from .core.naming import suggest_alias

            alias = suggest_alias(args.model, model.display_name)
    config = apply_recipe(
        recipe,
        model_path=args.model,
        model_name=model.display_name if model else None,
        server_path=args.server,
        host=args.host,
        port=args.port,
        alias=alias,
    )
    data = config.to_dict() if args.include_secrets else config.to_public_dict()
    payload: dict[str, Any] = {
        "schema_version": 2,
        "format": "llama-server",
        "config": data,
    }
    if args.out:
        target = Path(args.out)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        payload["saved_to"] = str(target)
        _progress(f"配置已写入：{args.out}")
    if args.json:
        _emit_json(payload)
    else:
        flags, values = _server_flags(config.server_path)
        print(export_llama_server(
            config,
            supported_flags=flags,
            value_flags=values,
            include_secrets=args.include_secrets,
        ))
    return 0


# ---------------------------------------------------------------------------
# plugins / models
# ---------------------------------------------------------------------------
def cmd_plugins(args: argparse.Namespace) -> int:
    registry = load_registry(
        args.plugin,
        entry_points=not args.no_entry_points,
    )
    info = registry.describe()
    if args.json:
        _emit_json(info)
    else:
        print("已加载插件：" + (", ".join(info["loaded_plugins"]) or "(无)"))
        print("Prompt 集：")
        for item in info["prompt_sets"]:
            print(
                f"  - {item['name']} ({item['prompt_count']} 条, "
                f"{item['source']}): {item['description']}"
            )
        print("指标采集器：")
        for item in info["metric_collectors"]:
            print(f"  - {item['name']}: {item['description']}")
        if not info["metric_collectors"]:
            print("  (无)")
        print("模型来源：")
        for item in info["model_sources"]:
            print(f"  - {item['name']}: {item['description']}")
    for error in info.get("errors", []):
        _progress(f"插件警告：{error}")
    return 0


def cmd_models(args: argparse.Namespace) -> int:
    registry = load_registry(
        args.plugin,
        entry_points=not args.no_entry_points,
    )
    source = registry.model_source(args.source)
    if args.model_dir and hasattr(source, "directories"):
        source.directories = list(args.model_dir)
    raw_candidates = source.search(query=args.query, limit=max(1, args.limit))
    candidates: list[dict[str, Any]] = []
    for item in raw_candidates or []:
        if hasattr(item, "to_dict"):
            candidates.append(item.to_dict())
        elif isinstance(item, dict):
            candidates.append(dict(item))
    if args.json:
        _emit_json({
            "source": args.source,
            "query": args.query,
            "models": candidates,
        })
    else:
        print(f"模型来源：{args.source} · 共 {len(candidates)} 个")
        for item in candidates:
            location = item.get("path") or item.get("url") or ""
            print(
                f"  - {item.get('name') or item.get('id')} "
                f"[{item.get('id')}] {location}"
            )
    return 0


# ---------------------------------------------------------------------------
# parser
# ---------------------------------------------------------------------------
def _add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", required=True, help="GGUF 模型路径")
    parser.add_argument("--server", default="llama-server", help="llama-server 路径")
    parser.add_argument("--config", help="JSON / TOML 配置文件")
    parser.add_argument("--ctx", type=int, help="上下文长度")
    parser.add_argument("--ngl", type=int, help="GPU 卸载层数")
    parser.add_argument("--kv", choices=sorted(KV_FACTORS), help="KV cache 精度")
    parser.add_argument("--parallel", type=int, help="并发槽位")
    parser.add_argument("--flash", dest="flash", action="store_true", default=None)
    parser.add_argument("--no-flash", dest="flash", action="store_false")
    parser.add_argument("--host", default=None, help="监听地址")
    parser.add_argument("--port", type=int, default=None, help="服务端口")
    parser.add_argument("--db", help="SQLite 历史库路径")
    parser.add_argument("--json", action="store_true", help="输出 JSON")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llama-config",
        description="llama.cpp 显存估算、自动调参、基准、历史与配置导出",
    )
    parser.add_argument("--version", action="version", version=f"llama-config {__version__}")
    parser.add_argument("--check", action="store_true", help="环境自检（无 GUI）")
    sub = parser.add_subparsers(dest="command")

    estimate = sub.add_parser("estimate", help="显存账本与置信区间")
    _add_model_args(estimate)
    estimate.set_defaults(func=cmd_estimate)

    recommend = sub.add_parser("recommend", help="推荐配置与解释")
    _add_model_args(recommend)
    recommend.add_argument(
        "--objective",
        default="max_tps",
        help="max_tps / min_vram / max_ctx_under_vram_limit",
    )
    recommend.add_argument("--auto", action="store_true", help="运行自动调参（需 llama-server）")
    recommend.add_argument("--budget", default="10m", help="自动调参预算，如 30s / 10m / 1h")
    recommend.add_argument("--max-candidates", type=int, default=50, help="候选上限（≤50）")
    recommend.add_argument("--stability-runs", type=int, default=1, help="稳定性复测次数")
    recommend.set_defaults(func=cmd_recommend)

    benchmark = sub.add_parser("benchmark", help="运行基准并写入历史库")
    _add_model_args(benchmark)
    benchmark.add_argument("--url", help="已有 llama-server 地址；省略则自行启动")
    benchmark.add_argument("--repeat", type=int, default=3, help="重复次数（默认 3）")
    benchmark.add_argument("--warmup", type=int, default=1, help="预热次数（默认 1）")
    benchmark.add_argument("--max-tokens", type=int, default=128)
    benchmark.add_argument("--prompt", action="append", help="自定义提示词，可重复")
    benchmark.add_argument("--startup-timeout", type=float, default=120.0)
    benchmark.add_argument("--request-timeout", type=float, default=300.0)
    benchmark.add_argument("--prompt-set", default="default", help="prompt 集名称（默认 default）")
    benchmark.add_argument("--plugin", action="append", default=[], help="插件文件路径，可重复")
    benchmark.add_argument("--metric", action="append", default=[], help="插件指标采集器名称，可重复")
    benchmark.add_argument("--no-entry-points", action="store_true", help="不自动发现 entry point 插件")
    benchmark.add_argument("--out", help="基准报告 JSON 输出路径")
    benchmark.set_defaults(func=cmd_benchmark)

    history = sub.add_parser("history", help="查询历史库")
    history.add_argument(
        "history_command",
        nargs="?",
        choices=("list", "best"),
        default="list",
        help="list（默认）或 best",
    )
    history.add_argument("--model", help="按模型筛选")
    history.add_argument("--hardware-key", help="按硬件指纹筛选")
    history.add_argument("--current-hardware", action="store_true", help="只看当前硬件")
    history.add_argument("--objective", default="max_tps", help="best 的目标")
    history.add_argument("--limit", type=int, default=20, help="list 返回条数")
    history.add_argument("--json", action="store_true")
    history.add_argument("--db")
    history.set_defaults(func=cmd_history)

    audit = sub.add_parser(
        "audit", help="审计最终参数（确定性校验 + 可选 AI 合理性分析）"
    )
    _add_model_args(audit)
    audit.add_argument(
        "--from-history", action="store_true", help="以历史库最佳配置为审计对象"
    )
    audit.add_argument(
        "--objective",
        default="max_tps",
        help="max_tps / min_vram / max_ctx_under_vram_limit",
    )
    audit.add_argument(
        "--current-hardware",
        action="store_true",
        help="--from-history 时只匹配当前硬件",
    )
    audit.add_argument(
        "--ai", action="store_true", help="调用本地 OpenAI 兼容端点分析参数合理性"
    )
    audit.add_argument(
        "--ai-endpoint",
        default=f"http://127.0.0.1:{DEFAULT_PORT}/v1/chat/completions",
        help="OpenAI 兼容 chat/completions 地址（默认本地 llama-server）",
    )
    audit.add_argument("--ai-model", default="local", help="发给端点的模型名")
    audit.add_argument("--ai-timeout", type=float, default=60.0, help="AI 请求超时秒数")
    audit.add_argument("--ai-api-key", default="", help="可选 Bearer token")
    audit.add_argument(
        "--allow-remote-ai",
        action="store_true",
        help="允许把脱敏配置发给非 localhost 端点",
    )
    audit.add_argument(
        "--strict-ai",
        action="store_true",
        help="AI 报 danger 时返回非零（默认仅建议）",
    )
    audit.set_defaults(func=cmd_audit)

    export = sub.add_parser("export", help="导出 llama-server 启动参数")
    _add_model_args(export)
    export.add_argument(
        "--format",
        choices=("llama-server", "shell", "powershell", "cmd", "json"),
        default="llama-server",
    )
    export.add_argument(
        "--include-secrets",
        action="store_true",
        help="在导出结果中包含 API key（默认脱敏）",
    )
    export.add_argument("--out", help="写入文件而不是 stdout")
    export.set_defaults(func=cmd_export)

    upgrade = sub.add_parser("upgrade", help="检查/升级 llama-server（Windows / WinGet）")
    upgrade.add_argument("--server", default="llama-server", help="llama-server 路径")
    upgrade.add_argument("--check", action="store_true", help="只检查版本与可用更新")
    upgrade.add_argument("--yes", "-y", action="store_true", help="跳过确认直接升级")
    upgrade.add_argument("--json", action="store_true", help="输出 JSON")
    upgrade.set_defaults(func=cmd_upgrade)

    quality = sub.add_parser("quality", help="运行固定任务质量护栏")
    _add_model_args(quality)
    quality.add_argument("--url", help="已有 llama-server 地址；省略则自行启动")
    quality.add_argument("--max-tokens", type=int, default=8)
    quality.add_argument("--timeout", type=float, default=120.0)
    quality.add_argument("--baseline", help="基线质量报告 JSON 或含 quality 的配方")
    quality.add_argument(
        "--max-drop", type=float, default=DEFAULT_MAX_DROP,
        help="相对基线允许的最大准确率下降（默认 0.05）",
    )
    quality.add_argument("--startup-timeout", type=float, default=120.0)
    quality.add_argument("--out", help="质量报告 JSON 输出路径")
    quality.set_defaults(func=cmd_quality)

    recipe = sub.add_parser("recipe", help="创建 / 查看 / 校验 / 应用配置配方")
    recipe_sub = recipe.add_subparsers(dest="recipe_command", required=True)
    recipe_create = recipe_sub.add_parser("create", help="生成脱敏配方与报告")
    _add_model_args(recipe_create)
    recipe_create.add_argument("--name", help="配方名称")
    recipe_create.add_argument("--description", default="", help="配方说明")
    recipe_create.add_argument("--benchmark", help="基准报告 JSON 路径")
    recipe_create.add_argument("--quality", help="质量报告 JSON 路径")
    recipe_create.add_argument(
        "--include-secrets", action="store_true",
        help="在配方中包含 API key 与本地路径（默认脱敏）",
    )
    recipe_create.add_argument("--out", required=True, help="配方 JSON 输出路径")
    recipe_create.set_defaults(func=cmd_recipe_create)

    recipe_show = recipe_sub.add_parser("show", help="查看配方摘要")
    recipe_show.add_argument("path")
    recipe_show.add_argument("--json", action="store_true")
    recipe_show.set_defaults(func=cmd_recipe_show)

    recipe_validate = recipe_sub.add_parser("validate", help="校验配方结构")
    recipe_validate.add_argument("path")
    recipe_validate.add_argument("--json", action="store_true")
    recipe_validate.set_defaults(func=cmd_recipe_validate)

    recipe_apply = recipe_sub.add_parser("apply", help="把配方应用为本地 LaunchConfig")
    recipe_apply.add_argument("path")
    recipe_apply.add_argument("--model", help="本地 GGUF 模型路径")
    recipe_apply.add_argument("--server", default=None, help="llama-server 路径")
    recipe_apply.add_argument("--host", default=None)
    recipe_apply.add_argument("--port", type=int, default=None)
    recipe_apply.add_argument("--out", help="写出配置 JSON")
    recipe_apply.add_argument("--json", action="store_true")
    recipe_apply.add_argument(
        "--include-secrets", action="store_true", help="输出中包含 API key"
    )
    recipe_apply.set_defaults(func=cmd_recipe_apply)

    plugins = sub.add_parser("plugins", help="列出已加载插件能力")
    plugins.add_argument("--plugin", action="append", default=[], help="插件文件路径")
    plugins.add_argument("--no-entry-points", action="store_true")
    plugins.add_argument("--json", action="store_true")
    plugins.set_defaults(func=cmd_plugins)

    models = sub.add_parser("models", help="通过模型来源查找 GGUF")
    models.add_argument("--source", default="local", help="模型来源名称")
    models.add_argument("--query", default="", help="搜索关键字")
    models.add_argument("--limit", type=int, default=20)
    models.add_argument("--model-dir", action="append", default=[], help="本地来源目录")
    models.add_argument("--plugin", action="append", default=[], help="插件文件路径")
    models.add_argument("--no-entry-points", action="store_true")
    models.add_argument("--json", action="store_true")
    models.set_defaults(func=cmd_models)

    sub.add_parser("gui", help="启动 Tkinter 界面")
    return parser


def _run_check() -> int:
    service = AppService()
    service.detect_hardware()
    status = server_upgrade_status("llama-server")
    print(f"GPU: {service.hardware.gpu_name}")
    print(f"VRAM: {service.hardware.vram_gb:.1f} GB")
    print(f"RAM: {service.hardware.ram_gb:.1f} GB")
    print(f"CPU: {service.hardware.cpu_cores} cores")
    print(f"OS: {service.hardware.os_name or '未知'}")
    print(f"驱动: {service.hardware.driver or '未知'}")
    print(f"llama-server: {status.binary or '未找到'}")
    print(f"llama.cpp 版本: {status.version or '未知'}")
    print(f"安装来源: {status.install_source}")
    print(f"预设存储: {service.presets.path}")
    print(f"历史库: {HistoryDB().path}")
    return 0


def _run_gui() -> int:
    from .ui.main_window import run

    run()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        if args.check:
            return _run_check()
        return _run_gui()
    if args.command == "gui":
        return _run_gui()
    try:
        return int(args.func(args))
    except (
        OSError, ValueError, FileNotFoundError, argparse.ArgumentTypeError, PluginError
    ) as exc:
        _progress(f"错误：{exc}")
        return 1
