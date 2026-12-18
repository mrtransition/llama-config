"""核心数据模型：不依赖 GUI 的纯数据结构。"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

DEFAULT_PORT = 18080


# ---------------------------------------------------------------------------
# 模型 / 硬件
# ---------------------------------------------------------------------------


@dataclass
class ModelInfo:
    """GGUF 模型的关键元数据。

    `parsed` 为 False 表示元数据未解析成功，`VramEstimator` 只能使用
    粗略估算，UI 需要显式标注这一点（方案 5.4）。
    """

    path: str = ""
    name: str = ""
    arch: str = ""
    layers: int = 0
    quant: str = ""
    ctx_max: int = 0
    weight_gb: float = 0.0
    kv_per_1k_gb: float = 0.12
    sha256: str = ""
    parsed: bool = False
    source: str = "unparsed"
    notes: list[str] = field(default_factory=list)

    @property
    def display_name(self) -> str:
        return self.name or os.path.basename(self.path) or "未选择模型"

    @property
    def size_bytes(self) -> int:
        try:
            return os.path.getsize(self.path)
        except OSError:
            return 0

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelInfo":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class HardwareProfile:
    gpu_name: str = "未检测到 GPU"
    vram_gb: float = 0.0
    ram_gb: float = 0.0
    cpu_cores: int = 0
    cpu_name: str = ""
    backend: str = "CPU"
    driver: str = ""
    os_name: str = ""
    gpu_count: int = 0
    detected: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def vram_label(self) -> str:
        return f"{self.vram_gb:.0f} GB" if self.vram_gb else "—"

    @property
    def ram_label(self) -> str:
        return f"{self.ram_gb:.0f} GB" if self.ram_gb else "—"


# ---------------------------------------------------------------------------
# 启动配置
# ---------------------------------------------------------------------------


@dataclass
class LaunchConfig:
    """一次 `llama-server` 启动的完整配置（对应方案第 6 节 schema）。"""

    model_path: str = ""
    model_name: str = ""

    # 常用层
    ctx_size: int = 4096
    ngl: int = 0
    cache_type_k: str = "q8_0"
    cache_type_v: str = "q8_0"
    flash_attn: bool = True
    flash_attn_mode: str = ""  # "" = 由 flash_attn 推导；on | off | auto
    parallel: int = 1
    temp: float = 0.70
    top_p: float = 0.95
    repeat_penalty: float = 1.05

    # 进阶层
    sampling: str = "default"  # default | mirostat | dry
    threads: int = 0  # 0 = llama.cpp 自动
    threads_batch: int = 0  # 0 = 与 threads 相同
    batch_size: int = 2048
    ubatch_size: int = 512
    cpu_mask: str = ""
    cpu_range: str = ""

    # 专家层：模型加载与设备
    hf_repo: str = ""
    model_url: str = ""
    load_mode: str = ""  # "" = auto / 兼容旧 no_mmap+mlock；mmap | none | mlock | mmap+mlock | dio
    fit: str = ""  # "" = auto；on | off
    split_mode: str = ""  # "" = auto；none | layer | row | tensor
    main_gpu: int = 0
    n_cpu_moe: int = 0
    cpu_moe: bool = False
    rope_scaling: str = ""  # "" = auto；none | linear | yarn
    rope_scale: float = 0.0

    # 专家层：采样与生成
    top_k: int = 40
    min_p: float = 0.05
    typical: float = 1.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    repeat_last_n: int = 64
    mirostat_version: int = 2
    mirostat_lr: float = 0.1
    mirostat_ent: float = 5.0
    dry_multiplier: float = 0.8
    dry_base: float = 1.75
    samplers: str = ""
    n_predict: int = -1
    grammar: str = ""
    json_schema: str = ""
    seed: int = -1

    # 专家层：上下文 / KV / 缓存
    tensor_split: str = ""
    kv_offload: bool = True
    cache_ram: int = 8192
    kv_unified: str = ""  # "" = default；on | off
    cache_prompt: bool = True
    context_shift: bool = False

    # 专家层：服务与扩展
    no_mmap: bool = False
    mlock: bool = False
    api_key: str = ""
    threads_http: int = -1
    cont_batching: bool = True
    spec_type: str = ""
    model_draft: str = ""
    ngl_draft: int = -1
    lora: str = ""
    lora_scaled: str = ""
    mmproj: str = ""

    # 服务
    server_path: str = "llama-server"
    host: str = "127.0.0.1"
    port: int = DEFAULT_PORT
    alias: str = ""

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LaunchConfig":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    def copy(self) -> "LaunchConfig":
        return dataclasses.replace(self)

    @property
    def sampling_label(self) -> str:
        return {
            "default": "默认（Top-K / Top-P / Typical）",
            "mirostat": "Mirostat 2（自适应）",
            "dry": "DRY（重复抑制预设）",
        }.get(self.sampling, self.sampling)

    @property
    def effective_load_mode(self) -> str:
        """把显式 load_mode 与旧版 `--no-mmap` / `--mlock` 统一成新版值。"""

        if self.load_mode:
            return self.load_mode
        if self.no_mmap and self.mlock:
            return "mlock"
        if self.no_mmap:
            return "none"
        if self.mlock:
            return "mmap+mlock"
        return "auto"

    @property
    def has_load_override(self) -> bool:
        return bool(self.load_mode or self.no_mmap or self.mlock)


# ---------------------------------------------------------------------------
# 估算 / 校验 / 策略
# ---------------------------------------------------------------------------


class FitStatus(str, Enum):
    FULL_GPU = "FULL_GPU"
    HYBRID = "HYBRID"
    OOM = "OOM"

    @property
    def label(self) -> str:
        return self.value


@dataclass
class EstimateResult:
    # 输入摘要
    ctx: int = 0
    ngl: int = 0
    kv_factor: float = 1.0
    parallel: int = 1

    # 显存分解（GB）
    weight_gpu_gb: float = 0.0
    kv_gpu_gb: float = 0.0
    overhead_gb: float = 0.0
    gpu_total_gb: float = 0.0

    # CPU 侧
    cpu_weight_gb: float = 0.0
    kv_total_gb: float = 0.0

    status: FitStatus = FitStatus.OOM
    recommended_ngl: int = 0
    recommended_lo: int = 0
    recommended_hi: int = 0
    notes: list[str] = field(default_factory=list)

    # 置信区间与校准（v0.1 显存账本要求可解释、可校准）
    gpu_total_raw_gb: float = 0.0
    gpu_total_lo_gb: float = 0.0
    gpu_total_hi_gb: float = 0.0
    confidence: float = 0.0
    calibration_factor: float = 1.0
    calibration_samples: int = 0

    @property
    def fits(self) -> bool:
        return self.status is not FitStatus.OOM

    @property
    def confidence_label(self) -> str:
        if self.confidence >= 0.75:
            return "high"
        if self.confidence >= 0.5:
            return "medium"
        return "low"

    def to_dict(self) -> dict[str, Any]:
        data = dataclasses.asdict(self)
        data["status"] = self.status.value
        data["fits"] = self.fits
        data["confidence_label"] = self.confidence_label
        return data


@dataclass
class OllamaBaselineEstimate:
    """Ollama 典型默认的粗略估算：f16 KV、np=2、全量 GPU。"""

    ctx: int = 0
    parallel: int = 2
    kv_total_gb: float = 0.0
    gpu_total_gb: float = 0.0
    exceeds_vram: bool = False


class CheckLevel(str, Enum):
    OK = "ok"
    WARN = "warn"
    DANGER = "danger"


@dataclass
class CheckItem:
    level: CheckLevel
    code: str
    message: str


@dataclass
class ValidationResult:
    items: list[CheckItem] = field(default_factory=list)

    @property
    def blocked(self) -> bool:
        return any(i.level is CheckLevel.DANGER for i in self.items)

    @property
    def has_danger(self) -> bool:
        return self.blocked

    @property
    def danger_count(self) -> int:
        return sum(1 for i in self.items if i.level is CheckLevel.DANGER)

    def level_counts(self) -> dict[str, int]:
        counts = {"ok": 0, "warn": 0, "danger": 0}
        for item in self.items:
            counts[item.level.value] += 1
        return counts


@dataclass
class PolicyRecommendation:
    goal: str = "memory"
    message: str = ""
    changes: dict[str, Any] = field(default_factory=dict)
    projected_gpu_total_gb: float = 0.0
    quality_risk: str = "none"  # none | low | high
    feasible: bool = True
    steps: list[str] = field(default_factory=list)

    @property
    def has_changes(self) -> bool:
        return bool(self.changes)


# ---------------------------------------------------------------------------
# 进程 / 资源 / 基准
# ---------------------------------------------------------------------------


class ProcessState(str, Enum):
    IDLE = "IDLE"
    STARTING = "STARTING"
    RUNNING = "RUNNING"
    STOPPING = "STOPPING"
    FAILED = "FAILED"

    @property
    def label(self) -> str:
        return {
            "IDLE": "未运行",
            "STARTING": "启动中",
            "RUNNING": "运行中",
            "STOPPING": "停止中",
            "FAILED": "启动失败",
        }[self.value]


@dataclass
class ResourceSnapshot:
    timestamp: float = 0.0
    gpu_used_gb: float = 0.0
    rss_gb: float = 0.0
    process_pid: int = 0


@dataclass
class GuardResult:
    allowed: bool = True
    level: CheckLevel = CheckLevel.OK
    messages: list[str] = field(default_factory=list)
    baseline: ResourceSnapshot | None = None


@dataclass
class ReleaseReport:
    released: bool = True
    gpu_released_gb: float = 0.0
    rss_released_gb: float = 0.0
    messages: list[str] = field(default_factory=list)


@dataclass
class BenchmarkMetrics:
    label: str = ""
    ttft_ms: float = 0.0
    tokens_per_second: float = 0.0
    gpu_peak_gb: float = 0.0
    rss_peak_gb: float = 0.0
    startup_seconds: float = 0.0
    generated_tokens: int = 0
    prompt_tokens: int = 0
    ttft_std_ms: float = 0.0
    tokens_per_second_std: float = 0.0
    error: str = ""


@dataclass
class BenchmarkResult:
    config_summary: dict[str, Any] = field(default_factory=dict)
    model_sha256: str = ""
    ollama_version: str = ""
    cold_start: bool = True
    prompts: list[str] = field(default_factory=list)
    max_tokens: int = 0
    metrics: BenchmarkMetrics = field(default_factory=BenchmarkMetrics)
    samples: list[BenchmarkMetrics] = field(default_factory=list)

    def median(self, field_name: str) -> float:
        values = [getattr(s, field_name) for s in self.samples]
        values = [v for v in values if isinstance(v, (int, float)) and v > 0]
        if not values:
            return 0.0
        values.sort()
        return values[len(values) // 2]


@dataclass
class ComparisonRow:
    metric: str
    mine: float
    baseline: float
    unit: str = ""
    lower_is_better: bool = False

    @property
    def delta_pct(self) -> float:
        if not self.baseline:
            return 0.0
        return (self.mine - self.baseline) / self.baseline * 100.0

    @property
    def good(self) -> bool:
        if not self.baseline:
            return True
        return self.delta_pct <= 0 if self.lower_is_better else self.delta_pct >= 0


@dataclass
class ComparisonReport:
    rows: list[ComparisonRow] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    verdict: str = ""
