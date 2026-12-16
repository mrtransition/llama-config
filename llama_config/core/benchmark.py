"""基准采集与 Ollama 基线对比（方案 5.1 / FR-07）。"""

from __future__ import annotations

import json
import statistics
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable

from .config import (
    BenchmarkMetrics,
    BenchmarkResult,
    ComparisonReport,
    ComparisonRow,
    LaunchConfig,
    ModelInfo,
)
from .guard import _process_rss_gb
from .hardware import gpu_used_mb

DEFAULT_PROMPTS = [
    "用一句话解释什么是 KV cache。",
    "Write a Python function that reverses a linked list.",
    "简述 Flash Attention 对显存占用的影响。",
]


class _PeakSampler:
    """运行中采样显存 / RSS 峰值。"""

    def __init__(self, pid: int = 0, interval: float = 0.25):
        self.pid = pid
        self.interval = interval
        self.gpu_peak = 0.0
        self.rss_peak = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.gpu_peak = max(self.gpu_peak, gpu_used_mb() / 1024.0)
            if self.pid:
                self.rss_peak = max(self.rss_peak, _process_rss_gb(self.pid))
            self._stop.wait(self.interval)

    def stop(self) -> tuple[float, float]:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        return round(self.gpu_peak, 3), round(self.rss_peak, 3)


def _post_json(url: str, payload: dict[str, Any], timeout: float = 300.0):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    return urllib.request.urlopen(req, timeout=timeout)


@dataclass
class CompletionSample:
    ttft_ms: float = 0.0
    tokens: int = 0
    total_seconds: float = 0.0
    tokens_per_second: float = 0.0
    prompt_tokens: int = 0
    error: str = ""


def stream_completion(
    base_url: str,
    prompt: str,
    max_tokens: int,
    temperature: float = 0.7,
    timeout: float = 300.0,
) -> CompletionSample:
    """调用 llama-server /completion 的流式接口，测 TTFT 与吞吐。"""

    url = base_url.rstrip("/") + "/completion"
    payload = {
        "prompt": prompt,
        "n_predict": max_tokens,
        "temperature": temperature,
        "stream": True,
        "cache_prompt": False,
    }
    sample = CompletionSample()
    started = time.perf_counter()
    first_token_at: float | None = None
    final: dict[str, Any] = {}

    try:
        with _post_json(url, payload, timeout=timeout) as resp:
            ctype = resp.headers.get("Content-Type", "")
            if "text/event-stream" not in ctype:
                body = json.loads(resp.read().decode("utf-8", errors="replace"))
                first_token_at = time.perf_counter()
                sample.tokens = int(body.get("tokens_predicted") or 0)
                sample.error = ""
                final = body
            else:
                for raw in resp:
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    chunk = line[5:].strip()
                    if not chunk or chunk == "[DONE]":
                        continue
                    try:
                        obj = json.loads(chunk)
                    except json.JSONDecodeError:
                        continue
                    if obj.get("content"):
                        if first_token_at is None:
                            first_token_at = time.perf_counter()
                        sample.tokens += 1
                    timings = obj.get("timings")
                    if timings:
                        final = obj
                    if obj.get("stop"):
                        final = obj
    except (urllib.error.URLError, OSError, ValueError, json.JSONDecodeError) as exc:
        sample.error = str(exc)
        return sample

    elapsed = time.perf_counter() - started
    sample.total_seconds = elapsed
    sample.ttft_ms = (first_token_at - started) * 1000 if first_token_at else 0.0
    timings = final.get("timings") or {}
    if timings.get("predicted_per_second"):
        sample.tokens_per_second = float(timings["predicted_per_second"])
    elif elapsed > 0 and sample.tokens:
        sample.tokens_per_second = sample.tokens / elapsed
    sample.prompt_tokens = int(timings.get("prompt_n") or 0)
    if timings.get("predicted_n"):
        sample.tokens = int(timings["predicted_n"])
    return sample


class BenchmarkHarness:
    def run(
        self,
        config: LaunchConfig,
        prompts: list[str] | None = None,
        max_tokens: int = 128,
        cold_start: bool = True,
        *,
        model: ModelInfo | None = None,
        base_url: str | None = None,
        pid: int = 0,
        startup_seconds: float = 0.0,
        progress: Callable[[str], None] | None = None,
        timeout: float = 300.0,
    ) -> BenchmarkResult:
        prompts = prompts or DEFAULT_PROMPTS
        base_url = base_url or f"http://{config.host}:{config.port}"
        model = model or ModelInfo(path=config.model_path, name=config.model_name)

        result = BenchmarkResult(
            config_summary={
                "ctx": config.ctx_size,
                "ngl": config.ngl,
                "kv": config.cache_type_k,
                "parallel": config.parallel,
                "flash_attn": config.flash_attn,
                "batch": config.batch_size,
                "ubatch": config.ubatch_size,
                "sampling": config.sampling,
            },
            model_sha256=model.sha256,
            cold_start=cold_start,
            prompts=list(prompts),
            max_tokens=max_tokens,
        )

        sampler = _PeakSampler(pid=pid)
        sampler.start()
        samples: list[BenchmarkMetrics] = []
        try:
            for index, prompt in enumerate(prompts):
                if progress:
                    progress(f"基准采集 {index + 1}/{len(prompts)}…")
                sample = stream_completion(base_url, prompt, max_tokens, config.temp, timeout=timeout)
                if sample.error:
                    result.metrics = BenchmarkMetrics(
                        label="mine", error=sample.error,
                        startup_seconds=startup_seconds,
                    )
                    return result
                samples.append(BenchmarkMetrics(
                    label="mine",
                    ttft_ms=round(sample.ttft_ms, 1),
                    tokens_per_second=round(sample.tokens_per_second, 2),
                    generated_tokens=sample.tokens,
                    prompt_tokens=sample.prompt_tokens,
                    startup_seconds=startup_seconds,
                ))
        finally:
            gpu_peak, rss_peak = sampler.stop()

        result.samples = samples
        if samples:
            result.metrics = BenchmarkMetrics(
                label="mine",
                ttft_ms=self._median([s.ttft_ms for s in samples]),
                tokens_per_second=self._median([s.tokens_per_second for s in samples]),
                gpu_peak_gb=gpu_peak,
                rss_peak_gb=rss_peak,
                startup_seconds=startup_seconds,
                generated_tokens=int(sum(s.generated_tokens for s in samples) / len(samples)),
                prompt_tokens=int(sum(s.prompt_tokens for s in samples) / len(samples)),
            )
        return result

    @staticmethod
    def _median(values: list[float]) -> float:
        values = sorted(v for v in values if v > 0)
        if not values:
            return 0.0
        return round(values[len(values) // 2], 2)

    def compare_with_baseline(
        self, result: BenchmarkResult, baseline: BenchmarkResult
    ) -> ComparisonReport:
        mine, base = result.metrics, baseline.metrics
        rows = [
            ComparisonRow("TTFT", mine.ttft_ms, base.ttft_ms, "ms", lower_is_better=True),
            ComparisonRow("生成吞吐", mine.tokens_per_second, base.tokens_per_second, "tok/s"),
            ComparisonRow("显存峰值", mine.gpu_peak_gb, base.gpu_peak_gb, "GB", lower_is_better=True),
            ComparisonRow("RSS 峰值", mine.rss_peak_gb, base.rss_peak_gb, "GB", lower_is_better=True),
            ComparisonRow("启动到可服务", mine.startup_seconds, base.startup_seconds, "s", lower_is_better=True),
        ]
        notes: list[str] = []
        if base.gpu_peak_gb:
            save = (base.gpu_peak_gb - mine.gpu_peak_gb) / base.gpu_peak_gb * 100
            notes.append(
                f"显存峰值{'降低' if save >= 0 else '升高'} {abs(save):.1f}%"
                + ("（达到 ≥20% 目标）" if save >= 20 else "")
            )
        if base.tokens_per_second:
            ratio = mine.tokens_per_second / base.tokens_per_second * 100
            notes.append(f"吞吐为基线的 {ratio:.1f}%" + ("（≥95% 达标）" if ratio >= 95 else "（低于 95%）"))
        if base.ttft_ms:
            ttft = (mine.ttft_ms - base.ttft_ms) / base.ttft_ms * 100
            notes.append(f"TTFT 变化 {ttft:+.1f}%" + ("（≤10% 达标）" if ttft <= 10 else "（劣化超过 10%）"))
        if baseline.ollama_version:
            notes.append(f"基线 Ollama 版本：{baseline.ollama_version}")
        if baseline.model_sha256:
            notes.append(f"基线模型 SHA256：{baseline.model_sha256[:16]}…")

        memory_ok = bool(base.gpu_peak_gb) and (
            (base.gpu_peak_gb - mine.gpu_peak_gb) / base.gpu_peak_gb >= 0.20
        )
        throughput_ok = bool(base.tokens_per_second) and (
            mine.tokens_per_second >= base.tokens_per_second * 0.95
        )
        ttft_ok = bool(base.ttft_ms) and mine.ttft_ms <= base.ttft_ms * 1.10
        parts = []
        parts.append("显存达标" if memory_ok else "显存未达标")
        parts.append("吞吐达标" if throughput_ok else "吞吐未达标")
        parts.append("TTFT 达标" if ttft_ok else "TTFT 未达标")
        return ComparisonReport(rows=rows, notes=notes, verdict=" · ".join(parts))


class OllamaBaselineRecorder:
    """记录 Ollama 基线（版本 / digest / 指标），便于复现与对比。"""

    def __init__(self, base_url: str = "http://127.0.0.1:11434"):
        self.base_url = base_url.rstrip("/")

    def version(self) -> str:
        try:
            with urllib.request.urlopen(self.base_url + "/api/version", timeout=3) as resp:
                return str(json.loads(resp.read().decode("utf-8")).get("version", ""))
        except Exception:
            return ""

    def model_digest(self, model_name: str) -> str:
        try:
            req = urllib.request.Request(
                self.base_url + "/api/tags", method="GET"
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            for item in data.get("models", []):
                if item.get("name") == model_name:
                    return str(item.get("digest", ""))
        except Exception:
            pass
        return ""

    def record(
        self,
        model_name: str,
        prompts: list[str] | None = None,
        max_tokens: int = 128,
        num_ctx: int = 4096,
        keep_alive: str = "5m",
        progress: Callable[[str], None] | None = None,
    ) -> BenchmarkResult:
        prompts = prompts or DEFAULT_PROMPTS
        result = BenchmarkResult(
            config_summary={
                "backend": "ollama",
                "num_ctx": num_ctx,
                "keep_alive": keep_alive,
                "kv": "f16",
                "parallel": "default",
            },
            ollama_version=self.version(),
            model_sha256=self.model_digest(model_name),
            prompts=list(prompts),
            max_tokens=max_tokens,
        )
        samples: list[BenchmarkMetrics] = []
        sampler = _PeakSampler(pid=0)
        sampler.start()
        try:
            for i, prompt in enumerate(prompts):
                if progress:
                    progress(f"Ollama 基线采集 {i + 1}/{len(prompts)}…")
                payload = {
                    "model": model_name,
                    "prompt": prompt,
                    "stream": True,
                    "keep_alive": keep_alive,
                    "options": {"num_ctx": num_ctx, "num_predict": max_tokens, "temperature": 0.7},
                }
                sample = self._stream_generate(payload)
                if sample.error:
                    result.metrics = BenchmarkMetrics(label="ollama", error=sample.error)
                    return result
                samples.append(BenchmarkMetrics(
                    label="ollama",
                    ttft_ms=round(sample.ttft_ms, 1),
                    tokens_per_second=round(sample.tokens_per_second, 2),
                    generated_tokens=sample.tokens,
                    prompt_tokens=sample.prompt_tokens,
                ))
        finally:
            gpu_peak, rss_peak = sampler.stop()
        result.samples = samples
        if samples:
            result.metrics = BenchmarkMetrics(
                label="ollama",
                ttft_ms=BenchmarkHarness._median([s.ttft_ms for s in samples]),
                tokens_per_second=BenchmarkHarness._median([s.tokens_per_second for s in samples]),
                gpu_peak_gb=gpu_peak,
                rss_peak_gb=rss_peak,
                generated_tokens=int(sum(s.generated_tokens for s in samples) / len(samples)),
                prompt_tokens=int(sum(s.prompt_tokens for s in samples) / len(samples)),
            )
        return result

    def _stream_generate(self, payload: dict[str, Any]) -> CompletionSample:
        sample = CompletionSample()
        started = time.perf_counter()
        first = None
        count = 0
        final: dict[str, Any] = {}
        try:
            with _post_json(self.base_url + "/api/generate", payload) as resp:
                for raw in resp:
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if obj.get("response"):
                        if first is None:
                            first = time.perf_counter()
                        count += 1
                    if obj.get("done"):
                        final = obj
        except Exception as exc:
            sample.error = str(exc)
            return sample
        elapsed = time.perf_counter() - started
        sample.ttft_ms = (first - started) * 1000 if first else 0.0
        sample.tokens = int(final.get("eval_count") or count)
        eval_ns = final.get("eval_duration")
        if eval_ns:
            sample.tokens_per_second = sample.tokens / (int(eval_ns) / 1e9)
        elif elapsed > 0:
            sample.tokens_per_second = sample.tokens / elapsed
        sample.prompt_tokens = int(final.get("prompt_eval_count") or 0)
        return sample


def aggregate_results(results: list[BenchmarkResult], label: str = "mine") -> BenchmarkResult:
    """合并多次基准，报告均值 / 中位数 / 方差。"""

    if not results:
        return BenchmarkResult()
    base = results[0]
    samples = [sample for result in results for sample in result.samples]
    merged = BenchmarkResult(
        config_summary=dict(base.config_summary),
        model_sha256=base.model_sha256,
        ollama_version=base.ollama_version,
        cold_start=base.cold_start,
        prompts=list(base.prompts),
        max_tokens=base.max_tokens,
        samples=samples,
    )
    ttft = [s.ttft_ms for s in samples if s.ttft_ms > 0]
    tps = [s.tokens_per_second for s in samples if s.tokens_per_second > 0]
    startup = [
        r.metrics.startup_seconds for r in results if r.metrics.startup_seconds > 0
    ]
    merged.metrics = BenchmarkMetrics(
        label=label,
        ttft_ms=round(statistics.median(ttft), 2) if ttft else 0.0,
        tokens_per_second=round(statistics.median(tps), 2) if tps else 0.0,
        ttft_std_ms=round(statistics.pstdev(ttft), 2) if len(ttft) > 1 else 0.0,
        tokens_per_second_std=(
            round(statistics.pstdev(tps), 2) if len(tps) > 1 else 0.0
        ),
        gpu_peak_gb=round(max((r.metrics.gpu_peak_gb for r in results), default=0.0), 3),
        rss_peak_gb=round(max((r.metrics.rss_peak_gb for r in results), default=0.0), 3),
        startup_seconds=round(statistics.median(startup), 2) if startup else 0.0,
        generated_tokens=(
            int(sum(s.generated_tokens for s in samples) / len(samples)) if samples else 0
        ),
        prompt_tokens=(
            int(sum(s.prompt_tokens for s in samples) / len(samples)) if samples else 0
        ),
        error=next((r.metrics.error for r in results if r.metrics.error), ""),
    )
    return merged


def result_to_dict(result: BenchmarkResult) -> dict[str, Any]:
    return {
        "config_summary": result.config_summary,
        "model_sha256": result.model_sha256,
        "ollama_version": result.ollama_version,
        "cold_start": result.cold_start,
        "prompts": result.prompts,
        "max_tokens": result.max_tokens,
        "metrics": result.metrics.__dict__,
        "samples": [s.__dict__ for s in result.samples],
    }


def save_result(result: BenchmarkResult, path: str) -> None:
    payload = result_to_dict(result)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)


def load_result(path: str) -> BenchmarkResult:
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    return BenchmarkResult(
        config_summary=data.get("config_summary", {}),
        model_sha256=data.get("model_sha256", ""),
        ollama_version=data.get("ollama_version", ""),
        cold_start=data.get("cold_start", True),
        prompts=data.get("prompts", []),
        max_tokens=data.get("max_tokens", 0),
        metrics=BenchmarkMetrics(**data.get("metrics", {})),
        samples=[BenchmarkMetrics(**s) for s in data.get("samples", [])],
    )
