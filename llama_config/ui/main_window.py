"""主窗口：llama-config v0.6 的可视化配置界面。"""

from __future__ import annotations

import os
import queue
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk

from ..core.benchmark import load_result, save_result
from ..core.config import DEFAULT_PORT, CheckLevel, FitStatus, ProcessState
from ..core.estimator import KV_OPTIONS, kv_factor
from ..core.gguf import scan_directory
from ..core.guard import port_in_use
from ..core.service import AppService, AppState
from ..core.upgrade import diagnose_unsupported_model, upgrade_server
from .theme import (
    COLORS,
    LABEL_TO_THEME,
    THEME_LABELS,
    THEMES,
    CompareBar,
    Card,
    Collapsible,
    Meter,
    ScrollFrame,
    Tooltip,
    button,
    checkbutton,
    entry,
    label,
    load_theme_name,
    save_theme_name,
    setup_theme,
)

MODEL_SCAN_DIRS = [
    os.environ.get("LLAMA_MODELS", ""),
    os.path.expanduser("~/models"),
    os.path.expanduser("~/.cache/llama.cpp"),
    os.getcwd(),
]

GOALS = [
    ("memory", "省内存优先"),
    ("balanced", "均衡"),
    ("quality", "质量优先"),
]

METRIC_HELP_SECTIONS = [
    ("硬件概览", [
        ("GPU", "检测到的显卡名称与后端（CUDA / ROCm / Metal / CPU）。多卡时合并显示。"),
        ("VRAM", "显卡显存总量；显存条和适配判断都以它为上限。"),
        ("系统内存", "主机 RAM；CPU 权重、mmap page cache 和系统进程都会占用。"),
        ("CPU", "逻辑核心数。线程设为 0 表示交给 llama.cpp 自动决定。"),
    ]),
    ("显存估算", [
        ("适配状态", "FULL_GPU 表示估算可全量驻留 GPU；HYBRID 表示部分层在 CPU；OOM 表示估算超出显存。"),
        ("显存条", "绿色是当前配置估算，红色虚线是 92% 显存预算；超过虚线会提示风险。"),
        ("权重 GPU", "模型权重中卸载到 GPU 的部分，随 -ngl 变化。"),
        ("KV GPU（含并发）", "KV cache 在 GPU 上的占用，随 ctx、KV 精度和并发槽位变化。"),
        ("GPU 总估算", "权重 GPU + KV GPU + compute / overhead；这是建议值，不是实测峰值。"),
        ("CPU 权重", "留在 CPU 的权重；越多通常越慢，但能降低显存压力。"),
        ("推荐 -ngl", "在 92% 显存预算内建议卸载到 GPU 的层数。"),
    ]),
    ("推荐与对比", [
        ("省内存推荐", "根据目标模式生成的参数调整建议；不会自动修改参数，需点“一键应用推荐”。"),
        ("Ollama 典型", "按 f16 KV、np=2、常驻的典型默认估算的显存基线。"),
        ("显存节省", "当前配置相对 Ollama 典型基线的显存节省比例。"),
    ]),
    ("基准指标", [
        ("TTFT", "首 token 延迟（Time To First Token），越低越好。"),
        ("tokens/s", "生成吞吐，越高越好；与模型、上下文、硬件和采样参数相关。"),
        ("显存峰值", "基准期间全局 GPU 显存峰值，可能包含其它进程。"),
        ("标准差 / 样本", "多次重复之间的波动；标准差越大，结果越不稳定。"),
    ]),
    ("校验与复现", [
        ("danger", "确定性校验的阻断项，默认阻止启动；确认后可强制启动。"),
        ("warn", "风险提示，不阻断启动，但建议结合估算和实测确认。"),
        ("ok", "未发现已知冲突。"),
        ("驱动 / OS / 版本", "影响兼容性与复现；基准历史会记录这些信息。"),
    ]),
]

PARAM_DOC_FILENAME = "llama-server 参数.md"

PARAM_TIPS = {
    "model_path": (
        "对应 -m / --model：GGUF 模型路径。路径不存在或写错会直接启动失败；"
        "与 -hf、--model-url 是不同加载入口，一般不要同时混用。"
    ),
    "hf_repo": (
        "对应 -hf / --hf-repo：从 Hugging Face 仓库加载模型（user/model[:quant]）。"
        "与 -m、--model-url 是并列加载入口，不要混用；本工具的体积估算主要针对本地 -m 文件。"
    ),
    "model_url": (
        "对应 -mu / --model-url：从 URL 加载模型。与 -m、-hf 是不同加载入口，"
        "一般不同时混用覆盖；路径/网络错误会导致启动失败。"
    ),
    "ctx_size": (
        "对应 -c / --ctx-size：上下文窗口 token 数，0 = 使用模型原生上限。"
        "调低省 KV 内存、可提高并发，但长对话会被截断；调高保留更长记忆，"
        "但 KV 缓存占用暴涨，并与 -np、KV 精度共同决定最大并发。"
        "可用 --rope-scaling / --rope-scale 扩展上下文；模型不支持超长外推时硬拉大 ctx 会掉质量；"
        "--fit on 在内存紧张时会自动压低它。"
    ),
    "ngl": (
        "对应 -ngl / --n-gpu-layers / --gpu-layers：放到 VRAM 的 transformer 层数，"
        "可填数值、auto 或 all。调低/0 → 更多层走 CPU，更慢但省显存；调高/all → 尽量放 GPU，"
        "速度高但容易爆 VRAM。显存不够时配 --fit on 自动下调；与 --split-mode、--tensor-split "
        "一起做多卡分摊；MoE 模型可用 --n-cpu-moe / --cpu-moe 把专家留在 CPU，与 ngl 互补；"
        "draft 模型用 -ngld / --gpu-layers-draft 独立控制。"
    ),
    "kv": (
        "对应 -ctk / --cache-type-k 与 -ctv / --cache-type-v：KV cache 存储类型（f16、q8_0、q4_0 等）。"
        "高精度（f16/bf16）质量更好、内存更大；量化 KV 省显存/内存，代价是轻微质量下降，"
        "部分低精度要求 Flash Attention。某些后端 / Flash Attention 组合不支持全部 cache type，"
        "可用 -fa on/off/auto 影响。当前控件会同时设置 K / V 两路精度。"
    ),
    "flash_attn": (
        "对应 -fa / --flash-attn（on / off / auto）：开启更快、KV 内存更友好；关闭用于兼容更老"
        "或不支持的后端；auto 交给引擎判断。不是所有 cache type、GPU 后端都兼容 Flash Attention，"
        "量化 KV 通常以它为前提。"
    ),
    "parallel": (
        "对应 -np / --parallel：并发 slot 数量（-1 自动）。调低 → 同时只能少量请求排队；"
        "调高 → 支持更多用户，但总 KV 内存需求成倍上升，容易与 ctx-size、KV 精度产生资源冲突。"
        "可与 --cont-batching 配合提升利用率，但更长的批处理不等于更高的 np。"
    ),
    "temp": (
        "对应 --temp / --temperature：控制分布平滑度。0 附近接近贪心确定输出，越高越随机、发散。"
        "低 → 稳定、可复现，适合代码和事实；高 → 创意、多样，但更容易胡言乱语。"
        "开启 Mirostat 后会接管熵控制，传统 top-p / top-k / typical 会被绕过（取决于 samplers 顺序）。"
    ),
    "top_p": (
        "对应 --top-p：核采样，累积概率到 p 为止，1.0 关闭。低 p 只取高概率头部、更确定；"
        "高 p 允许更多长尾候选。开启 Mirostat 时按文档说明会被忽略。"
    ),
    "repeat_penalty": (
        "对应 --repeat-penalty：对重复序列整体惩罚。太高容易断句、破坏列表或模板等合理重复；"
        "太低容易循环复读。DRY（--dry-multiplier 等）是另一套重复抑制，可叠加但没必要同时开很重。"
    ),
    "sampling": (
        "采样策略入口：default 使用 Top-K / Top-P / Typical / Min-P 流水线；mirostat 启动自适应熵控制"
        "（--mirostat 1/2 接管，忽略 top-k/top-p/typical 过滤）；dry 启用 DRY 重复抑制预设"
        "（--dry-multiplier / --dry-base）。samplers 顺序很重要，不是简单同时生效。"
    ),
    "threads": (
        "对应 -t / --threads：生成阶段 CPU 线程数，0 表示自动。太低 CPU 利用不足，prefill / 解码慢；"
        "太高会造成超线程争抢和上下文切换开销，反而变慢。可用 --cpu-mask / --cpu-range 绑定亲和；"
        "大量计算已在 GPU 时线程收益会变小。"
    ),
    "threads_batch": (
        "对应 -tb / --threads-batch：prompt 批处理阶段线程数，0 表示与 -t 相同。"
        "调太低批处理慢，调太高同样会争抢 CPU；与 --cpu-mask / --cpu-range 配合控制亲和。"
    ),
    "cpu_mask": (
        "对应 -C / --cpu-mask：CPU 亲和位图（十六进制字符串）。与 --cpu-range 互补，二选一即可；"
        "用于限制线程运行在哪些 CPU 上，可能降低跨 NUMA / 核迁移开销。"
    ),
    "cpu_range": (
        "对应 -Cr / --cpu-range：CPU 亲和范围（lo-hi，例如 0-7）。与 --cpu-mask 互补；"
        "用于把推理线程绑定到指定核心范围。"
    ),
    "batch_size": (
        "对应 -b / --batch-size：逻辑批处理大小。越大通常吞吐越高，但峰值内存更敏感；"
        "需要与 --ubatch-size 和上下文一起权衡。"
    ),
    "ubatch_size": (
        "对应 -ub / --ubatch-size：物理批处理大小。线性影响 CPU compute buffer 与瞬时显存；"
        "大于 batch 时引擎会按 batch 截断。"
    ),
    "alias": (
        "对应 --alias：对外暴露的 API model id（OpenAI 兼容接口 /v1/models 返回此名）。"
        "留空时回退为模型路径；建议填短名称，方便客户端调用。"
    ),
    "host": (
        "对应 --host：监听地址。127.0.0.1 仅本机可访问；0.0.0.0 对外监听，"
        "公网或局域网使用时请同时配置 --api-key 并注意防火墙。"
    ),
    "port": (
        "对应 --port：监听端口，默认 18080。端口被占用或越界时启动失败；"
        "系统保留端口（<1024）可能没有监听权限。"
    ),
    "load_mode": (
        "对应 -lm / --load-mode：模型加载方式。auto = 引擎默认（mmap，遇到不支持设备再调整）；"
        "mmap = 延迟加载、启动快，内存压力大时可能换页变慢；none = 不使用特殊加载模式；"
        "mlock = 锁定到 RAM 防换页，但占用内存且需要权限；mmap+mlock = 两者组合；"
        "dio = 条件允许时使用 DirectIO。mlock 与省内存目标冲突。"
    ),
    "fit": (
        "对应 --fit [on|off]：内存自动协调器。on 会尝试下调未显式设置的参数（例如 ctx）以适配显存；"
        "off 由用户自行负责；auto 表示不额外传值，交给引擎默认。"
    ),
    "split_mode": (
        "对应 -sm / --split-mode：多 GPU 拆分方式。none = 单卡；layer = 按层流水并行；"
        "row = 按行并行；tensor = 实验性张量并行。none 时 --tensor-split 基本无效；"
        "不同模式性能特征不同，不要混用多种拆分意图。"
    ),
    "main_gpu": (
        "对应 -mg / --main-gpu：主 GPU 索引。split-mode=none 时指定使用哪张卡；"
        "split-mode=row 时决定中间结果与 KV 放在哪张卡；默认 0。"
    ),
    "tensor_split": (
        "对应 --tensor-split：多卡权重/显存切分比例，例如 0.6,0.4。与 --split-mode 配合使用；"
        "split-mode=none 时基本无效；分段数通常应与 GPU 数量一致并归一化到约 1.0。"
    ),
    "n_cpu_moe": (
        "对应 -ncmoe / --n-cpu-moe：把前 N 层的 MoE 专家权重留在 CPU（仅 MoE 模型）。"
        "与 -ngl 互补而非互斥，可把注意力等部分放 GPU、专家放内存来平衡显存与速度。"
    ),
    "cpu_moe": (
        "对应 -cmoe / --cpu-moe：把所有 MoE 专家权重保留在 CPU。适合显存不足以放专家权重的 MoE 模型；"
        "与 -ngl 互补，会降低速度但能显著减轻显存压力。"
    ),
    "rope_scaling": (
        "对应 --rope-scaling：RoPE 频率缩放方式（none / linear / yarn）。用于扩展上下文；"
        "模型本身不支持超长外推时，单纯扩大 ctx 或随意缩放会降低质量。"
    ),
    "rope_scale": (
        "对应 --rope-scale：RoPE 上下文缩放倍数（例如 2 表示扩展到 2 倍）。与 --rope-scaling 配合；"
        "需确认模型训练/外推能力，过大可能严重掉质量。"
    ),
    "top_k": (
        "对应 --top-k：只保留概率最高的 k 个 token，0 关闭。k 小 → 候选池窄、输出保守；"
        "k 大 → 候选多，但可能引入低概率垃圾 token，常与 top-p 配合使用。"
        "开启 Mirostat 时按说明会被忽略。"
    ),
    "min_p": (
        "对应 --min-p：相对概率阈值，token 概率必须 ≥ min-p × 最高概率，0 关闭。"
        "用于排除“概率不算低但明显弱于第一名很多”的 token。"
    ),
    "typical": (
        "对应 --typical / --typical-p：locally typical sampling，1.0 关闭。"
        "倾向保留与整体分布信息匹配的 token，而不是单纯概率最高；开启 Mirostat 时会被忽略。"
    ),
    "presence_penalty": (
        "对应 --presence-penalty：只要 token 已出现过就施加惩罚，越出现越倾向于不重复。"
        "太高会破坏模板、列表等合理重复；太低对复读抑制有限。"
    ),
    "frequency_penalty": (
        "对应 --frequency-penalty：按 token 出现次数累加惩罚，出现越多惩罚越强。"
        "与 presence / repeat-penalty 叠加时注意总强度不要过高。"
    ),
    "repeat_last_n": (
        "对应 --repeat-last-n：重复惩罚只看最近 N 个 token，默认 64，0 关闭。"
        "越大覆盖的重复范围越长，但也会增加计算；与 repeat-penalty 配合。"
    ),
    "mirostat_version": (
        "对应 --mirostat：0 关闭，1 = Mirostat v1，2 = Mirostat v2。"
        "选择“采样策略 = Mirostat”时生效；开启后会接管熵控制，top-k / top-p / typical 过滤被忽略。"
    ),
    "mirostat_lr": (
        "对应 --mirostat-lr：Mirostat 学习率，控制向目标熵收敛的速度。"
        "越高反应越快但可能抖动；越低越平滑但适应更慢。"
    ),
    "mirostat_ent": (
        "对应 --mirostat-ent：Mirostat 目标熵 τ。越高输出越发散、更有创意；越低越集中、保守。"
    ),
    "dry_multiplier": (
        "对应 --dry-multiplier：DRY 重复抑制强度；0 关闭。只在采样策略选择 DRY 时生效；"
        "与 repeat-penalty / presence / frequency 可叠加，但不要同时开很重。"
    ),
    "dry_base": (
        "对应 --dry-base：DRY 的指数基数，默认 1.75。与 dry-multiplier 一起控制重复抑制曲线；"
        "只在采样策略选择 DRY 时生效。"
    ),
    "samplers": (
        "对应 --samplers（别名 --sampler-seq / --sampling-seq）：采样器执行顺序，分号分隔。"
        "顺序很重要：前一步过滤后的分布会传给后一步，不是所有采样器简单同时生效。"
    ),
    "n_predict": (
        "对应 -n / --n-predict / --predict：最大生成 token 数，-1 = 不限制。"
        "太大可能无限生成、超时并占用资源；太小会截断回答。"
    ),
    "grammar": (
        "对应 --grammar：BNF 风格语法约束生成。强约束会覆盖自然采样随机性，适合结构化输出；"
        "与自由创作场景冲突，复杂语法也会影响速度。"
    ),
    "json_schema": (
        "对应 -j / --json-schema：JSON Schema 约束生成（例如 {\"type\":\"object\"}）。"
        "会强制输出结构，常用于工具调用/结构化抽取；与自由文本创作冲突。"
    ),
    "seed": (
        "对应 -s / --seed：随机种子，-1 表示随机。固定 seed + greedy / 低 temp 更容易复现；"
        "高 temp 下即使固定 seed 也可能因运行差异不同。"
    ),
    "kv_offload": (
        "对应 -kvo / --kv-offload（关闭时传 --no-kv-offload）：是否把 KV cache 卸载到主机内存。"
        "开启能救显存，代价是速度下降；默认开启，关闭后 KV 留在设备上更吃显存。"
    ),
    "cache_ram": (
        "对应 -cram / --cache-ram：prompt 缓存最大内存，单位 MiB（帮助默认 8192；0 禁用，-1 无限制）。"
        "缓存可复用相同前缀、提升多轮/相同 system prompt 吞吐，但会占用主机内存。"
    ),
    "kv_unified": (
        "对应 -kvu / --kv-unified（关闭时 --no-kv-unified）：所有序列共享一个统一 KV buffer。"
        "可提高并发槽位间 KV 利用率；default 表示不传，由引擎按并行配置决定。"
    ),
    "cache_prompt": (
        "对应 --cache-prompt / --no-cache-prompt：是否开启 prompt 前缀缓存，默认开启。"
        "复用多轮或相同 system prompt 可提升吞吐，代价是消耗内存；关闭后每次重新计算前缀。"
    ),
    "context_shift": (
        "对应 --context-shift / --no-context-shift：无限生成时滑动上下文窗口，默认关闭。"
        "开启可避免 KV 无限膨胀，但会丢掉远端历史；关闭时超长生成可能停止或报错。"
    ),
    "api_key": (
        "对应 --api-key：API 鉴权 key；多个 key 可用逗号分隔。"
        "留空表示不鉴权；对外监听（0.0.0.0）时强烈建议设置。"
    ),
    "threads_http": (
        "对应 --threads-http：处理 HTTP 请求的线程数，-1 = 自动。它与推理线程 -t / -tb 是两回事，"
        "高并发 HTTP 请求时可单独调整。"
    ),
    "cont_batching": (
        "对应 -cb / --cont-batching（关闭时 --no-cont-batching）：连续批处理，默认开启，"
        "可提升 GPU 利用率。它不是并发槽位 np；如果模型/后端不支持可尝试关闭。"
    ),
    "spec_type": (
        "对应 --spec-type：推测解码类型，none 关闭；常见 draft-simple / draft-eagle3 / draft-mtp / "
        "ngram-* 等。推测解码用 draft 预测、主模型校验，提升吞吐但需额外内存/模型。"
    ),
    "model_draft": (
        "对应 --model-draft / -md：推测解码的 draft 模型路径。和 --spec-type 配合；"
        "需要额外加载小模型并占用内存，不使用推测解码时留空。"
    ),
    "ngl_draft": (
        "对应 --gpu-layers-draft / -ngld：draft 模型放到 VRAM 的层数，独立于主模型 -ngl；"
        "-1 = 自动 / 不传。可填数值、auto 或 all（由命令行接受）。"
    ),
    "lora": (
        "对应 --lora：LoRA 适配器文件路径；多个适配器可用逗号分隔。会与基础模型一起生效，"
        "注意额外内存和与底座的兼容性。"
    ),
    "lora_scaled": (
        "对应 --lora-scaled：带权重的 LoRA 适配器，格式 FNAME:SCALE（多个用逗号分隔）。"
        "scale 太高可能覆盖底座能力；与 --lora 一样会增加加载开销。"
    ),
    "mmproj": (
        "对应 -mm / --mmproj：多模态投影器文件路径，仅 vision / 多模态模型需要。"
        "使用 -hf 自动下载时通常可省略；路径错误会导致加载失败。"
    ),
}


class MainWindow:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.service = AppService()
        self.state: AppState | None = None
        self._suspend = False
        self._refresh_job: str | None = None
        self._event_job: str | None = None
        self._toast_window: tk.Toplevel | None = None
        self._bench_queue: "queue.Queue[tuple[str, object]]" = queue.Queue()
        self._bench_running = False
        self._baseline_snapshot = None
        self._started_at: float | None = None
        self._ready_startup_seconds = 0.0
        self._preset_map: dict[str, object] = {}
        self._last_validation_blocked = False
        self._upgrade_prompted = False
        self._theme_name = load_theme_name()
        self._current_page = "config"
        self._vars_traced = False

        self._create_vars()
        setup_theme(root, self._theme_name)
        root.title("llama-config v0.6 · 省内存 / 高效配置")
        root.geometry("1500x960")
        root.minsize(1180, 720)
        root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._build_topbar()
        self._build_layout()
        self._sync_vars_from_config()
        self._discover_models()
        self._detect_hardware(initial=True)
        self._refresh_presets()
        self._refresh()
        self._poll_events()
        self.root.after(120, self.root.focus_set)

    # ==================================================================
    # 变量
    # ==================================================================
    def _create_vars(self) -> None:
        self.theme_var = tk.StringVar(value=THEME_LABELS[self._theme_name])
        self.goal_var = tk.StringVar(value="memory")
        self.model_var = tk.StringVar()
        self.alias_var = tk.StringVar()
        self.preset_var = tk.StringVar()
        self.status_var = tk.StringVar(value="● 未运行")
        self.model_meta_var = tk.StringVar(value="—")

        self.ctx_var = tk.StringVar(value="4096")
        self.ngl_var = tk.DoubleVar(value=0)
        self.ngl_pill_var = tk.StringVar(value="0")
        self.kv_var = tk.StringVar(value="q8_0")
        self.np_var = tk.StringVar(value="1")
        self.flash_mode_var = tk.StringVar(value="on")
        self.temp_var = tk.DoubleVar(value=0.70)
        self.temp_pill_var = tk.StringVar(value="0.70")
        self.top_p_var = tk.DoubleVar(value=0.95)
        self.top_p_pill_var = tk.StringVar(value="0.95")
        self.repeat_var = tk.DoubleVar(value=1.05)
        self.repeat_pill_var = tk.StringVar(value="1.05")

        self.sampling_var = tk.StringVar(value="default")
        self.threads_var = tk.StringVar(value="0")
        self.threads_batch_var = tk.StringVar(value="0")
        self.cpu_mask_var = tk.StringVar(value="")
        self.cpu_range_var = tk.StringVar(value="")
        self.port_var = tk.StringVar(value=str(DEFAULT_PORT))
        self.host_var = tk.StringVar(value="127.0.0.1")
        self.batch_var = tk.StringVar(value="2048")
        self.ubatch_var = tk.StringVar(value="512")

        self.hf_repo_var = tk.StringVar(value="")
        self.model_url_var = tk.StringVar(value="")
        self.load_mode_var = tk.StringVar(value="auto")
        self.fit_var = tk.StringVar(value="auto")
        self.split_mode_var = tk.StringVar(value="auto")
        self.main_gpu_var = tk.StringVar(value="0")
        self.n_cpu_moe_var = tk.StringVar(value="0")
        self.cpu_moe_var = tk.BooleanVar(value=False)
        self.rope_scaling_var = tk.StringVar(value="auto")
        self.rope_scale_var = tk.StringVar(value="0")

        self.top_k_var = tk.StringVar(value="40")
        self.min_p_var = tk.StringVar(value="0.05")
        self.typical_var = tk.StringVar(value="1.0")
        self.presence_var = tk.StringVar(value="0.0")
        self.frequency_var = tk.StringVar(value="0.0")
        self.repeat_last_n_var = tk.StringVar(value="64")
        self.mirostat_version_var = tk.StringVar(value="2")
        self.mirostat_lr_var = tk.StringVar(value="0.1")
        self.mirostat_ent_var = tk.StringVar(value="5.0")
        self.dry_multiplier_var = tk.StringVar(value="0.8")
        self.dry_base_var = tk.StringVar(value="1.75")
        self.samplers_var = tk.StringVar(value="")
        self.n_predict_var = tk.StringVar(value="-1")
        self.grammar_var = tk.StringVar(value="")
        self.json_schema_var = tk.StringVar(value="")
        self.seed_var = tk.StringVar(value="-1")
        self.tensor_split_var = tk.StringVar(value="")

        self.kv_offload_var = tk.BooleanVar(value=True)
        self.cache_ram_var = tk.StringVar(value="8192")
        self.kv_unified_var = tk.StringVar(value="default")
        self.cache_prompt_var = tk.BooleanVar(value=True)
        self.context_shift_var = tk.BooleanVar(value=False)

        self.no_mmap_var = tk.BooleanVar(value=False)
        self.mlock_var = tk.BooleanVar(value=False)
        self.api_key_var = tk.StringVar(value="")
        self.threads_http_var = tk.StringVar(value="-1")
        self.cont_batching_var = tk.BooleanVar(value=True)

        self.spec_type_var = tk.StringVar(value="")
        self.model_draft_var = tk.StringVar(value="")
        self.ngl_draft_var = tk.StringVar(value="-1")
        self.lora_var = tk.StringVar(value="")
        self.lora_scaled_var = tk.StringVar(value="")
        self.mmproj_var = tk.StringVar(value="")

        self.hw_gpu_var = tk.StringVar(value="—")
        self.hw_vram_var = tk.StringVar(value="—")
        self.hw_ram_var = tk.StringVar(value="—")
        self.hw_cpu_var = tk.StringVar(value="—")

        self.fit_badge_var = tk.StringVar(value="—")
        self.vram_text_var = tk.StringVar(value="—")
        self.vram_pct_var = tk.StringVar(value="—")
        self.weight_gpu_var = tk.StringVar(value="—")
        self.kv_gpu_var = tk.StringVar(value="—")
        self.gpu_total_var = tk.StringVar(value="—")
        self.cpu_weight_var = tk.StringVar(value="—")
        self.rec_line_var = tk.StringVar(value="推荐 -ngl —")

        self.policy_var = tk.StringVar(value="正在计算推荐策略…")
        self.policy_steps_var = tk.StringVar(value="")
        self.ollama_val_var = tk.StringVar(value="—")
        self.mine_val_var = tk.StringVar(value="—")
        self.save_pill_var = tk.StringVar(value="—")
        self.compare_hint_var = tk.StringVar(value="")
        self.ctx_hint_var = tk.StringVar(value="模型训练上限 —")
        self.ngl_hint_var = tk.StringVar(value="—")
        self.kv_hint_var = tk.StringVar(value="省内存首选 q8_0；启用需 Flash Attention。")
        self.batch_hint_var = tk.StringVar(value="峰值内存敏感；越大吞吐越高。")
        self.ubatch_hint_var = tk.StringVar(value="线性影响 CPU compute buffer 与瞬时显存。")
        self.tensor_hint_var = tk.StringVar(value="例如 0.6,0.4")
        self.alias_hint_var = tk.StringVar(
            value="对外 model id；留空则回退为模型路径。"
        )
        self.port_hint_var = tk.StringVar(
            value="修改后确认端口未被占用；运行中不可改。"
        )

        self.mine_ttft_var = tk.StringVar(value="—")
        self.mine_tps_var = tk.StringVar(value="—")
        self.mine_vram_var = tk.StringVar(value="—")
        self.ollama_ttft_var = tk.StringVar(value="—")
        self.ollama_tps_var = tk.StringVar(value="—")
        self.ollama_vram_var = tk.StringVar(value="—")
        self.bench_hint_var = tk.StringVar(
            value="启动服务后点击“运行基准”，固定 prompt 集与生成长度。"
        )
        self.release_var = tk.StringVar(value="")
        self.log_hint_var = tk.StringVar(value="")
        self.cold_start_var = tk.BooleanVar(value=True)

    # ==================================================================
    # 顶栏
    # ==================================================================
    def _build_topbar(self) -> None:
        bar = tk.Frame(self.root, bg=COLORS["sidebar"], padx=18, pady=9)
        bar.grid(row=0, column=0, columnspan=2, sticky="ew")
        bar.grid_columnconfigure(1, weight=1)

        brand = tk.Frame(bar, bg=COLORS["sidebar"])
        brand.grid(row=0, column=0, sticky="w")
        logo = tk.Canvas(
            brand, width=30, height=30, bg=COLORS["sidebar"],
            highlightthickness=0, bd=0,
        )
        logo.create_polygon(
            15, 2, 26, 13, 22, 28, 8, 28, 4, 13,
            fill=COLORS["accent"], outline="",
        )
        logo.create_oval(10, 11, 20, 21, fill=COLORS["white"], outline="")
        logo.create_oval(13, 14, 17, 18, fill=COLORS["accent"], outline="")
        logo.pack(side="left")
        label(brand, "llama-config", size=13, bold=True, bg="sidebar").pack(
            side="left", padx=(8, 0)
        )
        label(brand, "v0.6 · 省内存 / 高效配置", size=8, color="muted", bg="sidebar").pack(
            side="left", padx=(8, 0), pady=(3, 0)
        )

        self.status_pill = tk.Frame(bar, bg=COLORS["panel2"], padx=10, pady=3)
        self.status_pill.grid(row=0, column=1, sticky="w", padx=(18, 0))
        self.status_label = label(self.status_pill, "", size=8, color="muted", bg="panel2")
        self.status_label.pack()
        self.status_label.configure(textvariable=self.status_var)

        controls = tk.Frame(bar, bg=COLORS["sidebar"])
        controls.grid(row=0, column=2, sticky="e")

        label(controls, "目标模式", size=8, color="muted", bg="sidebar").pack(
            side="left", padx=(0, 5)
        )
        goal = ttk.Combobox(
            controls,
            textvariable=self.goal_var,
            values=[g[1] for g in GOALS],
            state="readonly",
            width=11,
            font=("TkDefaultFont", 9),
        )
        goal.pack(side="left", padx=(0, 12))
        goal.set("省内存优先")
        self.goal_combo = goal
        goal.bind("<<ComboboxSelected>>", lambda _e: self._schedule_refresh())

        label(controls, "预设", size=8, color="muted", bg="sidebar").pack(
            side="left", padx=(0, 5)
        )
        self.preset_combo = ttk.Combobox(
            controls, textvariable=self.preset_var, state="readonly", width=22,
            font=("TkDefaultFont", 9),
        )
        self.preset_combo.pack(side="left", padx=(0, 10))
        self.preset_combo.bind("<<ComboboxSelected>>", self._on_preset_selected)

        self._btn(controls, "指标说明", self._show_metric_help, small=True).pack(
            side="left", padx=(0, 6)
        )
        self._btn(controls, "参数文档", self._show_parameter_docs, small=True).pack(
            side="left", padx=(0, 6)
        )
        self._btn(controls, "检测硬件", self._detect_hardware, small=True).pack(
            side="left", padx=(0, 6)
        )
        self._btn(controls, "保存预设", self._save_preset, primary=True, small=True).pack(
            side="left"
        )

        label(controls, "主题", size=8, color="muted", bg="sidebar").pack(
            side="left", padx=(12, 5)
        )
        theme_combo = ttk.Combobox(
            controls,
            textvariable=self.theme_var,
            values=list(THEME_LABELS.values()),
            state="readonly",
            width=5,
            font=("TkDefaultFont", 9),
        )
        theme_combo.pack(side="left")
        theme_combo.bind("<<ComboboxSelected>>", self._on_theme_selected)
        self.theme_combo = theme_combo

        tk.Frame(self.root, bg=COLORS["border"], height=1).grid(
            row=1, column=0, columnspan=2, sticky="ew"
        )

    def _btn(self, parent, text, command, *, primary=False, small=False):
        return button(parent, text, command, primary=primary, small=small)

    def _help_mark(self, parent, tip, doc_flag=None, *, bg="panel"):
        mark = tk.Label(
            parent, text="?", font=("TkDefaultFont", 7, "bold"),
            fg=COLORS["accent"], bg=COLORS[bg], cursor="hand2", padx=1,
        )
        Tooltip(mark, self._with_doc_hint(tip, doc_flag))
        if doc_flag:
            mark.bind("<Button-1>", lambda _e: self._show_parameter_docs(doc_flag))
        return mark

    @staticmethod
    def _with_doc_hint(tip, doc_flag=None):
        if not doc_flag:
            return tip
        return tip + "\n\n点击 ? 可打开完整参数文档并定位到此参数。"

    def _param_label(self, parent, text, tip, doc_flag=None, *, bg="panel",
                     size=8, color="muted"):
        holder = tk.Frame(parent, bg=COLORS[bg])
        full_tip = self._with_doc_hint(tip, doc_flag)
        name = label(holder, text, size=size, color=color, bg=bg)
        name.pack(side="left")
        Tooltip(name, full_tip)
        mark = self._help_mark(holder, tip, doc_flag, bg=bg)
        mark.pack(side="left", padx=(3, 0))
        return holder

    def _check_param(self, parent, text, variable, tip, doc_flag=None):
        holder = tk.Frame(parent, bg=COLORS["panel"])
        full_tip = self._with_doc_hint(tip, doc_flag)
        cb = checkbutton(holder, text, variable)
        cb.pack(side="left")
        Tooltip(cb, full_tip)
        mark = self._help_mark(holder, tip, doc_flag)
        mark.pack(side="left", padx=(2, 0))
        return holder

    def _metric_label(self, parent, text, tip, *, bg="panel", size=8, color="muted"):
        holder = tk.Frame(parent, bg=COLORS[bg])
        name = label(holder, text, size=size, color=color, bg=bg)
        name.pack(side="left")
        Tooltip(name, tip)
        mark = self._help_mark(holder, tip, bg=bg)
        mark.pack(side="left", padx=(3, 0))
        return holder

    def _tip(self, widget, text: str) -> None:
        Tooltip(widget, text)

    @staticmethod
    def _parameter_doc_path() -> Path | None:
        candidates: list[Path] = []
        meipass = getattr(sys, "_MEIPASS", "")
        if meipass:
            candidates.append(Path(meipass) / "docs" / PARAM_DOC_FILENAME)
        candidates.append(
            Path(__file__).resolve().parents[2] / "docs" / PARAM_DOC_FILENAME
        )
        candidates.append(Path.cwd() / "docs" / PARAM_DOC_FILENAME)
        for path in candidates:
            if path.is_file():
                return path
        return None

    @staticmethod
    def _bind_text_wheel(text: tk.Text) -> None:
        def scroll(units: int):
            text.yview_scroll(units, "units")
            return "break"

        def on_wheel(event):
            delta = event.delta
            if delta:
                units = int(-delta / 120 * 3) or (-3 if delta > 0 else 3)
            else:
                units = -3
            return scroll(units)

        text.bind("<MouseWheel>", on_wheel)
        text.bind("<Button-4>", lambda _e: scroll(-3))
        text.bind("<Button-5>", lambda _e: scroll(3))

    @staticmethod
    def _fallback_parameter_doc() -> str:
        lines = ["# llama-server 参数", "", "## 参数速查", ""]
        for key, tip in PARAM_TIPS.items():
            lines.extend([f"### {key}", tip, ""])
        return "\n".join(lines)

    def _show_parameter_docs(self, focus: str | None = None) -> None:
        path = self._parameter_doc_path()
        if path is not None:
            try:
                content = path.read_text(encoding="utf-8")
            except OSError:
                content = self._fallback_parameter_doc()
        else:
            content = self._fallback_parameter_doc()

        win = tk.Toplevel(self.root)
        win.title("llama-server 完整参数文档")
        win.configure(bg=COLORS["bg"])
        win.geometry("780x760")
        win.minsize(560, 420)
        win.transient(self.root)

        header = tk.Frame(win, bg=COLORS["bg"])
        header.pack(fill="x", padx=12, pady=(10, 0))
        if path is not None:
            source = label(
                header, f"文档：{path.name}（点击参数旁的 ? 或参数标题可定位）",
                size=8, color="muted", bg="bg",
            )
        else:
            source = label(
                header, "未找到 docs 原文件，显示内置参数速查。",
                size=8, color="warn", bg="bg",
            )
        source.pack(side="left")

        footer = tk.Frame(win, bg=COLORS["bg"])
        footer.pack(side="bottom", fill="x", padx=12, pady=(0, 12))
        button(footer, "关闭", win.destroy, small=True).pack(side="right")

        body = tk.Frame(win, bg=COLORS["bg"])
        body.pack(fill="both", expand=True, padx=12, pady=10)
        text = tk.Text(
            body, bg=COLORS["panel"], fg=COLORS["text2"], relief="flat", bd=0,
            highlightthickness=1, highlightbackground=COLORS["border"],
            wrap="word", padx=16, pady=12, spacing1=2, spacing3=2,
            font=("TkDefaultFont", 9),
        )
        scroll = ttk.Scrollbar(body, orient="vertical", command=text.yview)
        text.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        text.pack(side="left", fill="both", expand=True)
        self._bind_text_wheel(text)

        text.tag_configure(
            "h1", foreground=COLORS["accent"],
            font=("TkDefaultFont", 12, "bold"), spacing1=10, spacing3=5,
        )
        text.tag_configure(
            "h2", foreground=COLORS["accent"],
            font=("TkDefaultFont", 10, "bold"), spacing1=12, spacing3=4,
        )
        text.tag_configure(
            "h3", foreground=COLORS["text"],
            font=("TkDefaultFont", 9, "bold"), spacing1=9, spacing3=2,
        )
        text.tag_configure(
            "focus", background=COLORS["accent_bg"], foreground=COLORS["accent"],
        )
        for line in content.splitlines():
            if line.startswith("### "):
                text.insert("end", line[4:] + "\n", "h3")
            elif line.startswith("## "):
                text.insert("end", line[3:] + "\n", "h2")
            elif line.startswith("# "):
                text.insert("end", line[2:] + "\n", "h1")
            else:
                text.insert("end", line + "\n")
        if focus:
            idx = text.search(focus, "1.0", stopindex="end", nocase=True)
            if idx:
                end = f"{idx}+{len(focus)}c"
                text.tag_add("focus", idx, end)
                text.mark_set("insert", idx)
                text.see(idx)
        text.configure(state="disabled")

    def _show_metric_help(self) -> None:
        win = tk.Toplevel(self.root)
        win.title("指标说明")
        win.configure(bg=COLORS["bg"])
        win.geometry("640x680")
        win.minsize(500, 420)
        win.transient(self.root)

        footer = tk.Frame(win, bg=COLORS["bg"])
        footer.pack(side="bottom", fill="x", padx=12, pady=(0, 12))
        button(footer, "关闭", win.destroy, small=True).pack(side="right")
        button(
            footer, "完整参数文档", lambda: self._show_parameter_docs(), small=True
        ).pack(side="left")

        body = tk.Frame(win, bg=COLORS["bg"])
        body.pack(fill="both", expand=True, padx=12, pady=12)
        text = tk.Text(
            body, bg=COLORS["panel"], fg=COLORS["text2"], relief="flat", bd=0,
            highlightthickness=1, highlightbackground=COLORS["border"],
            wrap="word", padx=16, pady=12, spacing1=2, spacing3=2,
        )
        scroll = ttk.Scrollbar(body, orient="vertical", command=text.yview)
        text.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        text.pack(side="left", fill="both", expand=True)
        self._bind_text_wheel(text)

        text.tag_configure(
            "h", foreground=COLORS["accent"],
            font=("TkDefaultFont", 10, "bold"), spacing1=9, spacing3=3,
        )
        text.tag_configure(
            "b", foreground=COLORS["text2"], font=("TkDefaultFont", 9),
            lmargin1=8, lmargin2=8,
        )
        text.tag_configure(
            "n", foreground=COLORS["muted"], font=("TkDefaultFont", 8),
            lmargin1=8, lmargin2=8, spacing3=2,
        )
        for title, items in METRIC_HELP_SECTIONS:
            text.insert("end", title + "\n", "h")
            for name, desc in items:
                text.insert("end", f"{name}：", "b")
                text.insert("end", desc + "\n", "n")
        text.configure(state="disabled")

    # ==================================================================
    # 布局
    # ==================================================================
    MAX_PAGE_WIDTH = 1080

    def _build_layout(self) -> None:
        if self._theme_name == "classic":
            self._build_classic_layout()
            return
        self._wrap = 920
        self.root.grid_rowconfigure(2, weight=1)
        self.root.grid_columnconfigure(0, weight=0)
        self.root.grid_columnconfigure(1, weight=1)

        self._build_sidebar()

        self.page_host = tk.Frame(self.root, bg=COLORS["bg"])
        self.page_host.grid(row=2, column=1, sticky="nsew")
        self.page_host.grid_rowconfigure(0, weight=1)
        self.page_host.grid_columnconfigure(0, weight=1)
        self._pages: dict[str, ScrollFrame] = {}
        self._page_wraps: dict[str, tk.Frame] = {}

        config_page = self._make_page("config")
        self._page_heading(
            config_page, "配置",
            "选择模型、上下文与卸载策略；估算、对比与校验在左侧页面实时更新。",
        )
        self._build_common(config_page)
        self._build_advanced(config_page)
        self._build_expert(config_page)

        estimate_page = self._make_page("estimate")
        self._page_heading(
            estimate_page, "显存估算",
            "权重 + KV × 并发 + overhead · 92% 显存预算，全部在本机计算。",
        )
        self._build_hardware_card(estimate_page)
        self._build_estimate_card(estimate_page)
        self._build_policy_card(estimate_page)

        compare_page = self._make_page("compare")
        self._page_heading(
            compare_page, "对比与校验",
            "同模型 / 同上下文，对比 Ollama 典型默认，并在启动前做静态检查。",
        )
        self._build_compare_card(compare_page)
        self._build_validation_card(compare_page)

        run_page = self._make_page("run")
        self._page_heading(
            run_page, "运行与基准",
            "预览命令行、启动 llama-server，采集基准并与基线对比。",
        )
        self._build_command_card(run_page)
        self._build_benchmark_card(run_page)

        self._build_statusline()
        self._trace_vars()
        self._show_page(self._current_page)

    def _build_classic_layout(self) -> None:
        self._wrap = 350
        self._pages = {}
        self._page_wraps = {}
        self._nav_items = {}
        self.root.grid_rowconfigure(2, weight=1)
        self.root.grid_columnconfigure(0, weight=1)
        self.root.grid_columnconfigure(1, weight=0)

        left = ScrollFrame(self.root, bg="bg")
        left.grid(row=2, column=0, sticky="nsew", padx=(8, 0), pady=2)
        self.left = left

        right_wrap = tk.Frame(self.root, bg=COLORS["bg"], width=452)
        right_wrap.grid(row=2, column=1, sticky="ns", padx=(8, 10), pady=2)
        right_wrap.grid_propagate(False)
        right = ScrollFrame(right_wrap, bg="bg")
        right.pack(fill="both", expand=True)
        self.right = right

        self._build_common(left.inner)
        self._build_advanced(left.inner)
        self._build_expert(left.inner)

        self._build_hardware_card(right.inner)
        self._build_estimate_card(right.inner)
        self._build_policy_card(right.inner)
        self._build_compare_card(right.inner)
        self._build_validation_card(right.inner)
        self._build_command_card(right.inner)
        self._build_benchmark_card(right.inner)

        self._build_statusline()
        self._trace_vars()

    def _pack_card(self, card: tk.Frame, *, last: bool = False) -> None:
        if self._theme_name == "classic":
            card.pack(fill="x", padx=(0, 12), pady=(10, 14 if last else 0))
        else:
            card.pack(fill="x", pady=(0, 14))

    def _build_sidebar(self) -> None:
        nav = tk.Frame(self.root, bg=COLORS["sidebar"], width=84)
        nav.grid(row=2, column=0, sticky="nsw")
        nav.grid_propagate(False)
        tk.Frame(self.root, bg=COLORS["border"], width=1).grid(
            row=2, column=0, sticky="nse"
        )

        items = tk.Frame(nav, bg=COLORS["sidebar"])
        items.pack(fill="x", pady=(16, 0))
        self._nav_items: dict[str, tuple[tk.Frame, tk.Label, tk.Label]] = {}
        for key, icon, text in (
            ("config", "◈", "配置"),
            ("estimate", "▤", "估算"),
            ("compare", "⇄", "对比"),
            ("run", "▶", "运行"),
        ):
            item = tk.Frame(items, bg=COLORS["sidebar"], cursor="hand2")
            item.pack(fill="x", padx=12, pady=(0, 6))
            ic = label(item, icon, size=15, color="muted", bg="sidebar", cursor="hand2")
            ic.pack(pady=(9, 0))
            tx = label(item, text, size=8, color="muted", bg="sidebar", cursor="hand2")
            tx.pack(pady=(2, 9))
            for widget in (item, ic, tx):
                widget.bind("<Button-1>", lambda _e, k=key: self._show_page(k))
            self._nav_items[key] = (item, ic, tx)

        bottom = tk.Frame(nav, bg=COLORS["sidebar"])
        bottom.pack(side="bottom", pady=16)
        docs = tk.Frame(bottom, bg=COLORS["sidebar"], cursor="hand2")
        docs.pack(pady=(0, 12))
        docs_icon = label(docs, "?", size=12, bold=True, color="muted", bg="sidebar",
                          cursor="hand2")
        docs_icon.pack()
        docs_tx = label(docs, "文档", size=8, color="muted", bg="sidebar", cursor="hand2")
        docs_tx.pack(pady=(2, 0))
        for widget in (docs, docs_icon, docs_tx):
            widget.bind("<Button-1>", lambda _e: self._show_parameter_docs())

        avatar = tk.Canvas(
            bottom, width=32, height=32, bg=COLORS["sidebar"],
            highlightthickness=0, bd=0, cursor="hand2",
        )
        avatar.create_oval(1, 1, 31, 31, fill="#D9A441", outline="")
        avatar.create_text(16, 16, text="M", fill=COLORS["white"],
                           font=("TkDefaultFont", 10, "bold"))
        avatar.pack()
        avatar.bind("<Button-1>", lambda _e: self._show_metric_help())

    def _make_page(self, key: str) -> tk.Frame:
        page = ScrollFrame(self.page_host, bg="bg")
        page.grid(row=0, column=0, sticky="nsew")
        wrap = tk.Frame(page.inner, bg=COLORS["bg"])
        wrap.pack(fill="x", padx=40, pady=(30, 30))

        def _fit(event, wrap=wrap):
            pad = max(32, (event.width - self.MAX_PAGE_WIDTH) // 2)
            wrap.pack_configure(padx=pad)

        page.canvas.bind("<Configure>", _fit, add="+")
        self._pages[key] = page
        self._page_wraps[key] = wrap
        return wrap

    def _page_heading(self, parent, title: str, subtitle: str) -> None:
        label(parent, title, size=19, bold=True, bg="bg").pack(anchor="w")
        label(parent, subtitle, size=9, color="muted", bg="bg").pack(
            anchor="w", pady=(5, 22)
        )

    def _on_theme_selected(self, _event=None) -> None:
        key = LABEL_TO_THEME.get(self.theme_var.get(), "modern")
        self._switch_theme(key)

    def _switch_theme(self, key: str) -> None:
        if key not in THEMES or key == self._theme_name:
            self.theme_var.set(THEME_LABELS[self._theme_name])
            return
        self._collect_config()
        self._theme_name = key
        self.theme_var.set(THEME_LABELS[key])
        save_theme_name(key)
        if self._refresh_job:
            try:
                self.root.after_cancel(self._refresh_job)
            except tk.TclError:
                pass
            self._refresh_job = None
        setup_theme(self.root, key)
        self._rebuild_ui()

    def _rebuild_ui(self) -> None:
        page = self._current_page
        self._toast_window = None
        for child in self.root.winfo_children():
            child.destroy()
        self._nav_items = {}
        self._pages = {}
        self._page_wraps = {}
        self._build_topbar()
        self._build_layout()
        layers = self.service.model.layers or 64
        self.ngl_scale.configure(to=max(layers, 1))
        self._show_page(page)
        self._refresh_presets()
        self._refresh()
        if self._bench_running and hasattr(self, "bench_btn"):
            self.bench_btn.configure(state="disabled")
        self.root.after(120, self.root.focus_set)

    def _show_page(self, key: str) -> None:
        if not self._pages:
            return
        if key not in self._pages:
            key = "config"
        self._current_page = key
        for name, page in self._pages.items():
            active = name == key
            page.grid() if active else page.grid_remove()
            item, ic, tx = self._nav_items[name]
            bg = COLORS["accent_bg"] if active else COLORS["sidebar"]
            fg = COLORS["accent"] if active else COLORS["muted"]
            item.configure(bg=bg)
            ic.configure(bg=bg, fg=fg)
            tx.configure(
                bg=bg, fg=fg, font=("TkDefaultFont", 8, "bold" if active else "normal")
            )
        self._current_page = key

    def _build_statusline(self) -> None:
        outer = tk.Frame(self.root, bg=COLORS["border"])
        outer.grid(row=3, column=0, columnspan=2, sticky="ew")
        bar = tk.Frame(outer, bg=COLORS["sidebar"], padx=18, pady=5)
        bar.pack(fill="x", pady=(1, 0))
        bar.grid_columnconfigure(0, weight=1)
        self.log_label = label(bar, "", size=8, color="muted", bg="sidebar")
        self.log_label.grid(row=0, column=0, sticky="w")
        self.log_label.configure(textvariable=self.log_hint_var)
        self.pid_label = label(bar, "", size=8, color="muted", bg="sidebar")
        self.pid_label.grid(row=0, column=1, sticky="e")

    # ------------------------------------------------------------------
    # 左侧：常用
    # ------------------------------------------------------------------
    def _build_common(self, parent) -> None:
        section = self._section(parent, "常用配置", "省内存的主要杠杆都在这一层")

        row = tk.Frame(section, bg=COLORS["panel"])
        row.pack(fill="x", padx=20, pady=(2, 12))
        self._param_label(
            row, "模型路径（GGUF）  -m / --model",
            PARAM_TIPS["model_path"], "--model",
        ).pack(anchor="w", pady=(0, 4))
        line = tk.Frame(row, bg=COLORS["panel"])
        line.pack(fill="x")
        self.model_combo = ttk.Combobox(
            line, textvariable=self.model_var, state="normal", width=60,
            font=("Consolas", 9),
        )
        self.model_combo.pack(side="left", fill="x", expand=True)
        self.model_combo.bind("<<ComboboxSelected>>", self._on_model_selected)
        self.model_combo.bind("<Return>", self._on_model_selected)
        self._btn(line, "浏览…", self._browse_model, small=True).pack(side="left", padx=(6, 0))
        label(
            row,
            "最近使用的模型会排在最前；也扫描 ~/models、当前目录与 LLAMA_MODELS，可直接输入路径回车。",
            size=8, color="muted2",
        ).pack(anchor="w", pady=(4, 0))

        form = tk.Frame(section, bg=COLORS["panel"])
        form.pack(fill="x", padx=20, pady=(0, 6))
        for col in (0, 1):
            form.grid_columnconfigure(col, weight=1, uniform="form")

        # ctx
        ctx_box = self._field(
            form, 0, 0, "上下文长度  -c / --ctx-size", self.ctx_hint_var,
            tip=PARAM_TIPS["ctx_size"], doc_flag="--ctx-size",
        )
        self.ctx_spin = tk.Spinbox(
            ctx_box, textvariable=self.ctx_var, from_=0, to=10_000_000,
            increment=512, width=14, bg=COLORS["panel3"], fg=COLORS["text"],
            buttonbackground=COLORS["panel2"], insertbackground=COLORS["text"],
            relief="flat", highlightthickness=1, highlightbackground=COLORS["border"],
            highlightcolor=COLORS["accent"], font=("Consolas", 9),
        )
        self.ctx_spin.pack(fill="x")

        # ngl
        ngl_box = self._field(
            form, 0, 1, "GPU 卸载层数  -ngl / --n-gpu-layers", self.ngl_hint_var,
            tip=PARAM_TIPS["ngl"], doc_flag="-ngl",
        )
        ngl_line = tk.Frame(ngl_box, bg=COLORS["panel"])
        ngl_line.pack(fill="x")
        self.ngl_scale = ttk.Scale(
            ngl_line, from_=0, to=64, orient="horizontal", variable=self.ngl_var,
            command=lambda _v: self._update_pills(),
        )
        self.ngl_scale.pack(side="left", fill="x", expand=True)
        self._pill(ngl_line, self.ngl_pill_var).pack(side="left", padx=(8, 0))

        # KV
        kv_box = self._field(
            form, 1, 0, "KV cache 精度  -ctk / -ctv", self.kv_hint_var,
            tip=PARAM_TIPS["kv"], doc_flag="--cache-type-k",
        )
        self.kv_combo = ttk.Combobox(
            kv_box, textvariable=self.kv_var, state="readonly", width=36,
            values=list(KV_OPTIONS),
            font=("TkDefaultFont", 9),
        )
        self.kv_combo.pack(fill="x")

        np_box = self._field(
            form, 1, 1, "并发槽位  -np / --parallel", None,
            tip=PARAM_TIPS["parallel"], doc_flag="-np",
        )
        self.np_combo = ttk.Combobox(
            np_box, textvariable=self.np_var, state="readonly", width=12,
            values=["1", "2", "4"],
            font=("TkDefaultFont", 9),
        )
        self.np_combo.pack(fill="x")
        label(np_box, "每增加一个 slot 复制一份 KV。", size=8, color="muted2").pack(
            anchor="w", pady=(4, 0)
        )

        flash_box = self._field(
            form, 2, 0, "Flash Attention  -fa / --flash-attn", None,
            tip=PARAM_TIPS["flash_attn"], doc_flag="--flash-attn", span=2,
        )
        self.flash_combo = ttk.Combobox(
            flash_box, textvariable=self.flash_mode_var, state="readonly", width=12,
            values=["on", "off", "auto"], font=("TkDefaultFont", 9),
        )
        self.flash_combo.pack(fill="x")

        temp_box = self._field(
            form, 3, 0, "温度  --temp / --temperature", None,
            tip=PARAM_TIPS["temp"], doc_flag="--temperature",
        )
        self._slider_row(temp_box, self.temp_var, 0.0, 2.0, self.temp_pill_var, ".2f")
        top_p_box = self._field(
            form, 3, 1, "Top-P  --top-p", None,
            tip=PARAM_TIPS["top_p"], doc_flag="--top-p",
        )
        self._slider_row(top_p_box, self.top_p_var, 0.0, 1.0, self.top_p_pill_var, ".2f")
        repeat_box = self._field(
            form, 4, 0, "重复惩罚  --repeat-penalty", None,
            tip=PARAM_TIPS["repeat_penalty"], doc_flag="--repeat-penalty",
        )
        self._slider_row(repeat_box, self.repeat_var, 0.8, 1.5, self.repeat_pill_var, ".2f")

        preset_row = tk.Frame(section, bg=COLORS["panel"])
        preset_row.pack(fill="x", padx=20, pady=(2, 18))
        label(preset_row, "预设文件（开放格式）", size=8, color="muted").pack(side="left")
        self._btn(preset_row, "导出 JSON", self._export_presets, small=True).pack(
            side="right"
        )
        self._btn(preset_row, "导入 JSON", self._import_presets, small=True).pack(
            side="right", padx=(0, 6)
        )
        self._btn(
            preset_row, "完整参数文档", self._show_parameter_docs, small=True
        ).pack(side="right", padx=(0, 6))

    # ------------------------------------------------------------------
    # 左侧：进阶 / 专家
    # ------------------------------------------------------------------
    def _build_advanced(self, parent) -> None:
        collapse = Collapsible(
            parent, "进阶参数", "采样策略 / 批处理 / 线程 / 服务", open_=True
        )
        collapse.pack(fill="x", pady=(0, 14))
        form = tk.Frame(collapse.body, bg=COLORS["panel"])
        form.pack(fill="x", padx=18, pady=(0, 16))
        for col in (0, 1):
            form.grid_columnconfigure(col, weight=1, uniform="form")

        sampling_box = self._field(
            form, 0, 0, "采样策略", None,
            tip=PARAM_TIPS["sampling"], doc_flag="--mirostat",
        )
        self.sampling_combo = ttk.Combobox(
            sampling_box, textvariable=self.sampling_var, state="readonly", width=32,
            values=["default", "mirostat", "dry"], font=("TkDefaultFont", 9),
        )
        self.sampling_combo.pack(fill="x")
        label(sampling_box, "Mirostat 会覆盖 Top-K / Top-P / Typical。",
              size=8, color="muted2").pack(anchor="w", pady=(4, 0))

        threads_box = self._field(
            form, 0, 1, "CPU 线程  -t / --threads", None,
            tip=PARAM_TIPS["threads"], doc_flag="--threads",
        )
        self._spin(threads_box, self.threads_var, 0, 512, 1)

        threads_batch_box = self._field(
            form, 1, 0, "Prompt 批处理线程  -tb / --threads-batch", None,
            tip=PARAM_TIPS["threads_batch"], doc_flag="--threads-batch",
        )
        self._spin(threads_batch_box, self.threads_batch_var, 0, 512, 1)

        threads_http_box = self._field(
            form, 1, 1, "HTTP 线程  --threads-http", None,
            tip=PARAM_TIPS["threads_http"], doc_flag="--threads-http",
        )
        self._spin(threads_http_box, self.threads_http_var, -1, 512, 1)

        batch_box = self._field(
            form, 2, 0, "Batch size  -b", self.batch_hint_var,
            tip=PARAM_TIPS["batch_size"], doc_flag="-b",
        )
        self._spin(batch_box, self.batch_var, 1, 1_000_000, 64)

        ubatch_box = self._field(
            form, 2, 1, "UBatch size  -ub", self.ubatch_hint_var,
            tip=PARAM_TIPS["ubatch_size"], doc_flag="-ub",
        )
        self._spin(ubatch_box, self.ubatch_var, 1, 1_000_000, 32)

        alias_box = self._field(
            form, 3, 0, "API 模型名  --alias", self.alias_hint_var,
            tip=PARAM_TIPS["alias"], doc_flag="--alias",
        )
        alias_entry = entry(alias_box, self.alias_var, width=24)
        alias_entry.pack(fill="x")
        alias_entry.bind("<FocusOut>", lambda _e: self._schedule_refresh())

        host_box = self._field(
            form, 3, 1, "监听地址  --host", None,
            tip=PARAM_TIPS["host"], doc_flag="--host",
        )
        host_entry = entry(host_box, self.host_var, width=24)
        host_entry.pack(fill="x")
        host_entry.bind("<FocusOut>", lambda _e: self._schedule_refresh())
        host_entry.bind("<Return>", lambda _e: self._schedule_refresh())

        port_box = self._field(
            form, 4, 0, "服务端口  --port", self.port_hint_var,
            tip=PARAM_TIPS["port"], doc_flag="--port",
        )
        self.port_entry = entry(port_box, self.port_var, width=12)
        self.port_entry.pack(fill="x")
        self.port_entry.bind("<FocusOut>", lambda _e: self._schedule_refresh())
        self.port_entry.bind("<Return>", lambda _e: self._schedule_refresh())

        api_box = self._field(
            form, 4, 1, "API Key  --api-key", None,
            tip=PARAM_TIPS["api_key"], doc_flag="--api-key",
        )
        api_entry = entry(api_box, self.api_key_var, width=24)
        api_entry.pack(fill="x")
        api_entry.bind("<FocusOut>", lambda _e: self._schedule_refresh())

        cpu_mask_box = self._field(
            form, 5, 0, "CPU 亲和掩码  -C / --cpu-mask", None,
            tip=PARAM_TIPS["cpu_mask"], doc_flag="--cpu-mask",
        )
        entry(cpu_mask_box, self.cpu_mask_var, width=16).pack(fill="x")
        cpu_range_box = self._field(
            form, 5, 1, "CPU 亲和范围  -Cr / --cpu-range", None,
            tip=PARAM_TIPS["cpu_range"], doc_flag="--cpu-range",
        )
        entry(cpu_range_box, self.cpu_range_var, width=16).pack(fill="x")

        cont_holder = self._check_param(
            form, "连续批处理（默认开启）  -cb / --cont-batching",
            self.cont_batching_var, PARAM_TIPS["cont_batching"], "--cont-batching",
        )
        cont_holder.grid(row=6, column=0, columnspan=2, sticky="w", pady=(0, 8))

    def _build_expert(self, parent) -> None:
        collapse = Collapsible(
            parent, "专家参数", "按 llama-server 参数文档补齐，默认折叠", open_=False
        )
        collapse.pack(fill="x", pady=(0, 14))
        form = tk.Frame(collapse.body, bg=COLORS["panel"])
        form.pack(fill="x", padx=18, pady=(0, 16))
        for col in (0, 1):
            form.grid_columnconfigure(col, weight=1, uniform="form")

        row = 0

        def group(title):
            nonlocal row
            label(
                form, f"▎{title}", size=8, bold=True, color="accent",
                bg="panel",
            ).grid(row=row, column=0, columnspan=2, sticky="w", pady=(8, 5))
            row += 1

        def add_row(*specs):
            nonlocal row
            for col, spec in enumerate(specs):
                key, text, var = spec[0], spec[1], spec[2]
                doc = spec[3] if len(spec) > 3 else None
                kind = spec[4] if len(spec) > 4 else "entry"
                values = spec[5] if len(spec) > 5 else None
                span = spec[6] if len(spec) > 6 else 1
                hint = spec[7] if len(spec) > 7 else None
                if kind == "check":
                    holder = self._check_param(
                        form, text, var, PARAM_TIPS[key], doc
                    )
                    holder.grid(
                        row=row, column=col, columnspan=span, sticky="w",
                        padx=(0 if col == 0 else 8, 0), pady=(0, 8),
                    )
                    continue
                box = self._field(
                    form, row, col, text, hint,
                    tip=PARAM_TIPS[key], doc_flag=doc, span=span,
                )
                if kind == "combo":
                    combo = ttk.Combobox(
                        box, textvariable=var, state="readonly", width=16,
                        values=values or [], font=("TkDefaultFont", 9),
                    )
                    combo.pack(fill="x")
                else:
                    entry(box, var, width=16).pack(fill="x")
            row += 1

        group("模型加载与设备")
        add_row(
            ("hf_repo", "HF 仓库  -hf / --hf-repo", self.hf_repo_var, "--hf-repo"),
            ("model_url", "模型 URL  -mu / --model-url", self.model_url_var, "--model-url"),
        )
        add_row(
            ("load_mode", "加载方式  -lm / --load-mode", self.load_mode_var,
             "--load-mode", "combo", ["auto", "mmap", "none", "mlock", "mmap+mlock", "dio"]),
            ("fit", "内存自动适配  --fit", self.fit_var,
             "--fit", "combo", ["auto", "on", "off"]),
        )
        add_row(
            ("split_mode", "多卡拆分  -sm / --split-mode", self.split_mode_var,
             "--split-mode", "combo", ["auto", "none", "layer", "row", "tensor"]),
            ("main_gpu", "主 GPU 索引  -mg / --main-gpu", self.main_gpu_var, "--main-gpu"),
        )
        add_row(
            ("tensor_split", "Tensor split  --tensor-split", self.tensor_split_var,
             "--tensor-split", "entry", None, 1, self.tensor_hint_var),
            ("rope_scaling", "RoPE 缩放方式  --rope-scaling", self.rope_scaling_var,
             "--rope-scaling", "combo", ["auto", "none", "linear", "yarn"]),
        )
        add_row(
            ("rope_scale", "RoPE 缩放倍数  --rope-scale", self.rope_scale_var, "--rope-scale"),
            ("n_cpu_moe", "MoE 留 CPU 层数  --n-cpu-moe", self.n_cpu_moe_var, "--n-cpu-moe"),
        )
        add_row(
            ("cpu_moe", "所有 MoE 专家留 CPU  -cmoe / --cpu-moe",
             self.cpu_moe_var, "--cpu-moe", "check"),
        )

        group("采样与生成")
        add_row(
            ("top_k", "Top-K  --top-k", self.top_k_var, "--top-k"),
            ("min_p", "Min-P  --min-p", self.min_p_var, "--min-p"),
        )
        add_row(
            ("typical", "Typical  --typical / --typical-p", self.typical_var, "--typical"),
            ("presence_penalty", "Presence penalty  --presence-penalty",
             self.presence_var, "--presence-penalty"),
        )
        add_row(
            ("frequency_penalty", "Frequency penalty  --frequency-penalty",
             self.frequency_var, "--frequency-penalty"),
            ("repeat_last_n", "重复惩罚范围  --repeat-last-n",
             self.repeat_last_n_var, "--repeat-last-n"),
        )
        add_row(
            ("mirostat_version", "Mirostat 版本  --mirostat", self.mirostat_version_var,
             "--mirostat", "combo", ["1", "2"]),
            ("mirostat_lr", "Mirostat LR  --mirostat-lr",
             self.mirostat_lr_var, "--mirostat-lr"),
        )
        add_row(
            ("mirostat_ent", "Mirostat Ent  --mirostat-ent",
             self.mirostat_ent_var, "--mirostat-ent"),
            ("dry_multiplier", "DRY multiplier  --dry-multiplier",
             self.dry_multiplier_var, "--dry-multiplier"),
        )
        add_row(
            ("dry_base", "DRY base  --dry-base", self.dry_base_var, "--dry-base"),
            ("n_predict", "最大生成 token  -n / --n-predict",
             self.n_predict_var, "--n-predict"),
        )
        add_row(
            ("samplers", "采样器顺序  --samplers / --sampling-seq",
             self.samplers_var, "--samplers", "entry", None, 2),
        )
        add_row(
            ("seed", "随机种子  -s / --seed", self.seed_var, "--seed"),
            ("ngl_draft", "Draft GPU 层数  -ngld / --gpu-layers-draft",
             self.ngl_draft_var, "--gpu-layers-draft"),
        )
        add_row(
            ("grammar", "语法约束  --grammar", self.grammar_var,
             "--grammar", "entry", None, 2),
        )
        add_row(
            ("json_schema", "JSON Schema  --json-schema", self.json_schema_var,
             "--json-schema", "entry", None, 2),
        )

        group("上下文 / KV / 缓存")
        add_row(
            ("kv_offload", "KV 卸载到主机内存（默认开启）  -kvo / --kv-offload",
             self.kv_offload_var, "--kv-offload", "check"),
            ("cache_prompt", "Prompt 前缀缓存（默认开启）  --cache-prompt",
             self.cache_prompt_var, "--cache-prompt", "check"),
        )
        add_row(
            ("context_shift", "上下文滑动（默认关闭）  --context-shift",
             self.context_shift_var, "--context-shift", "check"),
        )
        add_row(
            ("cache_ram", "Prompt 缓存上限 MiB  --cache-ram",
             self.cache_ram_var, "--cache-ram"),
            ("kv_unified", "统一 KV 共享  --kv-unified", self.kv_unified_var,
             "--kv-unified", "combo", ["default", "on", "off"]),
        )

        group("扩展：推测解码 / LoRA / 多模态")
        add_row(
            ("spec_type", "推测解码类型  --spec-type", self.spec_type_var, "--spec-type"),
            ("model_draft", "Draft 模型  --model-draft", self.model_draft_var, "--model-draft"),
        )
        add_row(
            ("lora", "LoRA 路径  --lora", self.lora_var, "--lora"),
            ("lora_scaled", "LoRA 带权重  --lora-scaled", self.lora_scaled_var, "--lora-scaled"),
        )
        add_row(
            ("mmproj", "多模态投影器  -mm / --mmproj", self.mmproj_var, "--mmproj"),
        )

    # ------------------------------------------------------------------
    # 右侧卡片
    # ------------------------------------------------------------------
    def _build_hardware_card(self, parent) -> None:
        card = Card(parent, "硬件概览", "自动检测")
        self._pack_card(card)
        for name, var, tip in (
            ("GPU", self.hw_gpu_var, "检测到的显卡名称与后端；多卡时合并显示。"),
            ("VRAM", self.hw_vram_var, "显卡显存总量；显存条和适配判断以它为上限。"),
            ("系统内存", self.hw_ram_var, "主机 RAM；CPU 权重与 mmap page cache 会占用。"),
            ("CPU", self.hw_cpu_var, "逻辑核心数；线程 0 表示交给 llama.cpp 自动决定。"),
        ):
            row = tk.Frame(card.body, bg=COLORS["panel"])
            row.pack(fill="x", pady=2)
            self._metric_label(row, name, tip).pack(side="left")
            value = label(row, "", size=9, bold=True)
            value.pack(side="right")
            value.configure(textvariable=var, anchor="e")
            self._tip(value, tip)
        tk.Frame(card.body, bg=COLORS["border"], height=1).pack(fill="x", pady=(7, 6))
        label(card.body, "", size=8, color="muted2", wraplength=self._wrap, justify="left").pack(
            anchor="w"
        )
        card.body.winfo_children()[-1].configure(textvariable=self.model_meta_var)
        self.hw_note_label = label(
            card.body, "", size=8, color="muted2", wraplength=self._wrap, justify="left"
        )
        self.hw_note_label.pack(anchor="w", pady=(4, 0))

    def _build_estimate_card(self, parent) -> None:
        card = Card(parent, "本工具配置估算", "权重 + KV × 并发 + overhead")
        self._pack_card(card)

        row = tk.Frame(card.body, bg=COLORS["panel"])
        row.pack(fill="x")
        fit_tip = (
            "FULL_GPU：估算可全量驻留 GPU；HYBRID：部分层留在 CPU；"
            "OOM：估算超出显存。"
        )
        self._metric_label(row, "适配状态", fit_tip).pack(side="left")
        self.fit_badge = tk.Label(
            row, text="—", font=("TkDefaultFont", 8, "bold"),
            bg=COLORS["ok_bg"], fg=COLORS["ok"], padx=8, pady=2,
        )
        self.fit_badge.pack(side="right")
        self.fit_badge.configure(textvariable=self.fit_badge_var)
        self._tip(self.fit_badge, fit_tip)

        self.vram_meter = Meter(card.body, height=10)
        self.vram_meter.pack(fill="x", pady=(8, 4))
        meter_tip = (
            "绿色是当前配置估算，红色虚线是 92% 显存预算；"
            "超过虚线说明显存余量偏小。"
        )
        self._tip(self.vram_meter, meter_tip)
        meta = tk.Frame(card.body, bg=COLORS["panel"])
        meta.pack(fill="x")
        vram_text = label(meta, "", size=8, color="muted")
        vram_text.pack(side="left")
        vram_text.configure(textvariable=self.vram_text_var)
        self._tip(vram_text, "当前配置估算显存 / 显卡显存总量。")
        vram_pct = label(meta, "", size=8, color="muted")
        vram_pct.pack(side="right")
        vram_pct.configure(textvariable=self.vram_pct_var)
        self._tip(vram_pct, "当前配置估算占显卡显存的比例。")

        grid = tk.Frame(card.body, bg=COLORS["panel"])
        grid.pack(fill="x", pady=(7, 0))
        for col in (0, 1):
            grid.grid_columnconfigure(col, weight=1, uniform="est")
        cells = [
            (
                "权重 GPU", self.weight_gpu_var,
                "模型权重中卸载到 GPU 的部分，随 -ngl 变化。",
            ),
            (
                "KV GPU（含并发）", self.kv_gpu_var,
                "KV cache 在 GPU 上的占用，随 ctx、KV 精度和并发槽位变化。",
            ),
            (
                "GPU 总估算", self.gpu_total_var,
                "权重 GPU + KV GPU + compute / overhead；建议值，以实测为准。",
            ),
            (
                "CPU 权重", self.cpu_weight_var,
                "留在 CPU 的权重；越多通常越慢，但能降低显存压力。",
            ),
        ]
        for i, (name, var, tip) in enumerate(cells):
            box = tk.Frame(grid, bg=COLORS["panel3"], padx=8, pady=5,
                           highlightthickness=1, highlightbackground=COLORS["border"])
            box.grid(row=i // 2, column=i % 2, sticky="ew", padx=(0 if i % 2 == 0 else 4, 0),
                     pady=(0, 4))
            self._metric_label(
                box, name, tip, bg="panel3", size=7
            ).pack(anchor="w")
            value = label(box, "", size=9, bold=True, bg="panel3")
            value.pack(anchor="w")
            value.configure(textvariable=var)
            self._tip(value, tip)

        self.rec_line = tk.Label(
            card.body, text="", font=("TkDefaultFont", 9),
            bg=COLORS["accent_bg"], fg=COLORS["accent"], anchor="w", justify="left",
            padx=10, pady=7, wraplength=self._wrap,
        )
        self.rec_line.pack(fill="x", pady=(4, 0))
        self.rec_line.configure(textvariable=self.rec_line_var)
        self._tip(
            self.rec_line,
            "在 92% 显存预算内建议的 -ngl；括号内为推荐区间。",
        )

    def _build_policy_card(self, parent) -> None:
        card = Card(parent, "省内存推荐", "MemoryPolicyEngine")
        self._pack_card(card)
        self.policy_label = tk.Label(
            card.body, text="", font=("TkDefaultFont", 9), bg=COLORS["ok_bg"],
            fg=COLORS["ok"], anchor="w", justify="left", padx=10, pady=8, wraplength=self._wrap,
        )
        self.policy_label.pack(fill="x")
        self.policy_label.configure(textvariable=self.policy_var)
        self._tip(
            self.policy_label,
            "根据目标模式生成的参数调整建议；不会自动修改参数，需点“一键应用推荐”。",
        )
        self.policy_steps = label(
            card.body, "", size=8, color="muted", wraplength=self._wrap, justify="left"
        )
        self.policy_steps.pack(fill="x", pady=(6, 0))
        self.policy_steps.configure(textvariable=self.policy_steps_var)
        self._tip(self.policy_steps, "推荐策略的具体调整步骤与代价说明。")
        self.apply_policy_btn = self._btn(
            card.body, "一键应用推荐", self._apply_policy, small=True
        )
        self.apply_policy_btn.pack(anchor="w", pady=(7, 0))
        self._tip(self.apply_policy_btn, "把推荐参数写入左侧配置；不会自动启动服务。")

    def _build_compare_card(self, parent) -> None:
        card = Card(parent, "对比 Ollama 默认", "同模型 / 同 ctx / 典型默认")
        self._pack_card(card)

        top = tk.Frame(card.body, bg=COLORS["panel"])
        top.pack(fill="x")
        ollama_tip = "按 f16 KV、np=2、常驻的典型默认估算的显存基线。"
        self._metric_label(
            top, "Ollama 典型（f16 KV · np=2 · 常驻）", ollama_tip
        ).pack(side="left")
        ollama_val = label(top, "", size=8)
        ollama_val.pack(side="right")
        ollama_val.configure(textvariable=self.ollama_val_var)
        self._tip(ollama_val, ollama_tip)

        self.compare_baseline = CompareBar(card.body, height=7, color=COLORS["violet"])
        self.compare_baseline.pack(fill="x", pady=(3, 2))
        self._tip(self.compare_baseline, "Ollama 典型默认的估算显存；红色虚线是显存上限。")
        self.compare_mine = CompareBar(card.body, height=7, color=COLORS["ok"])
        self.compare_mine.pack(fill="x", pady=(0, 3))
        self._tip(self.compare_mine, "本工具当前配置的估算显存；红色虚线是显存上限。")

        row = tk.Frame(card.body, bg=COLORS["panel"])
        row.pack(fill="x", pady=(4, 0))
        mine_tip = "按当前左侧参数估算的显存占用。"
        self._metric_label(row, "本工具当前配置", mine_tip).pack(side="left")
        mine_val = label(row, "", size=8)
        mine_val.pack(side="right")
        mine_val.configure(textvariable=self.mine_val_var)
        self._tip(mine_val, mine_tip)

        save_row = tk.Frame(card.body, bg=COLORS["panel"])
        save_row.pack(fill="x", pady=(6, 0))
        save_tip = "当前配置相对 Ollama 典型基线的显存节省比例。"
        self._metric_label(save_row, "显存节省", save_tip).pack(side="left")
        self.save_pill = tk.Label(
            save_row, text="—", font=("TkDefaultFont", 8, "bold"),
            bg=COLORS["ok_bg"], fg=COLORS["ok"], padx=8, pady=2,
        )
        self.save_pill.pack(side="right")
        self.save_pill.configure(textvariable=self.save_pill_var)
        self._tip(self.save_pill, save_tip)

        hint = label(card.body, "", size=8, color="muted", wraplength=self._wrap, justify="left")
        hint.pack(fill="x", pady=(6, 0))
        hint.configure(textvariable=self.compare_hint_var)

    def _build_validation_card(self, parent) -> None:
        card = Card(parent, "配置校验", "启动前静态检查")
        self._pack_card(card)
        hint = label(
            card.body,
            "danger = 阻断启动；warn = 仅提示；ok = 未发现已知冲突。",
            size=8, color="muted2", wraplength=self._wrap, justify="left",
        )
        hint.pack(anchor="w", pady=(0, 6))
        self._tip(
            hint,
            "danger 是确定性阻断项；warn 是风险提示；ok 表示当前规则未发现问题。",
        )
        self.validation_body = tk.Frame(card.body, bg=COLORS["panel"])
        self.validation_body.pack(fill="x")

    def _build_command_card(self, parent) -> None:
        card = Card(parent, "命令行预览")
        self._pack_card(card)
        head = tk.Frame(card.body, bg=COLORS["panel"])
        head.pack(fill="x")
        label(head, "预览与实际 Popen 使用同一 argv", size=8, color="muted2").pack(side="left")
        self._btn(head, "复制", self._copy_command, small=True).pack(side="right")

        self.cmd_text = tk.Text(
            card.body, height=5, bg=COLORS["panel3"], fg=COLORS["text2"], relief="flat",
            bd=0, highlightthickness=1, highlightbackground=COLORS["border"],
            font=("Consolas", 9), wrap="word", padx=10, pady=8,
        )
        self.cmd_text.pack(fill="x", pady=(6, 0))
        self.cmd_text.configure(state="disabled")

        actions = tk.Frame(card.body, bg=COLORS["panel"])
        actions.pack(fill="x", pady=(8, 0))
        self.start_btn = self._btn(actions, "启动 llama-server", self._start_server, primary=True)
        self.start_btn.pack(side="left")
        self.stop_btn = self._btn(actions, "停止", self._stop_server)
        self.stop_btn.pack(side="left", padx=(6, 0))
        self.stop_btn.configure(state="disabled")
        self._btn(actions, "查看日志", self._show_log, small=True).pack(side="right")

        self.release_label = label(
            card.body, "", size=8, color="ok", wraplength=self._wrap, justify="left"
        )
        self.release_label.configure(textvariable=self.release_var)
        self._tip(
            self.release_label,
            "停止后对比启动前基线：GPU 显存与主要 RSS 是否回到 ±5%。",
        )

    def _build_benchmark_card(self, parent) -> None:
        card = Card(parent, "基准对比")
        self._pack_card(card, last=True)
        self.bench_btn = self._btn(card.body, "运行基准", self._run_benchmark, small=True)
        self.bench_btn.pack(anchor="e")

        cols = tk.Frame(card.body, bg=COLORS["panel"])
        cols.pack(fill="x", pady=(2, 0))
        for col in (0, 1):
            cols.grid_columnconfigure(col, weight=1, uniform="bench")

        mine = self._bench_col(cols, 0, "本工具", "当前配置", COLORS["ok"],
                               self.mine_ttft_var, self.mine_tps_var, self.mine_vram_var)
        ollama = self._bench_col(cols, 1, "Ollama 默认", "基线", COLORS["violet"],
                                 self.ollama_ttft_var, self.ollama_tps_var,
                                 self.ollama_vram_var)

        actions = tk.Frame(card.body, bg=COLORS["panel"])
        actions.pack(fill="x", pady=(8, 0))
        checkbutton(actions, "冷启动", self.cold_start_var).pack(side="left", padx=(0, 8))
        self._btn(actions, "采集 Ollama 基线", self._run_ollama_baseline, small=True).pack(
            side="left"
        )
        self._btn(actions, "导入基线", self._import_baseline, small=True).pack(
            side="left", padx=(5, 0)
        )
        self._btn(actions, "保存报告", self._save_report, small=True).pack(
            side="left", padx=(5, 0)
        )

        hint = label(card.body, "", size=8, color="muted2", wraplength=self._wrap, justify="left")
        hint.pack(fill="x", pady=(7, 0))
        hint.configure(textvariable=self.bench_hint_var)

    def _bench_col(self, parent, col, who, tag, color, ttft_var, tps_var, vram_var):
        box = tk.Frame(parent, bg=COLORS["panel3"], padx=9, pady=7,
                       highlightthickness=1, highlightbackground=COLORS["border"])
        box.grid(row=0, column=col, sticky="nsew", padx=(0 if col == 0 else 5, 0))
        head = tk.Frame(box, bg=COLORS["panel3"])
        head.pack(fill="x")
        label(head, who, size=8, color="text2", bg="panel3").pack(side="left")
        label(head, tag, size=7, color="muted2", bg="panel3").pack(side="right")
        tips = {
            "TTFT": "首 token 延迟（Time To First Token），越低越好。",
            "tokens/s": "生成吞吐，越高越好；受模型、上下文和硬件影响。",
            "显存峰值": "基准期间全局 GPU 显存峰值，可能包含其它进程。",
        }
        for name, var in (("TTFT", ttft_var), ("tokens/s", tps_var), ("显存峰值", vram_var)):
            row = tk.Frame(box, bg=COLORS["panel3"])
            row.pack(fill="x", pady=2)
            self._metric_label(
                row, name, tips[name], bg="panel3", size=8
            ).pack(side="left")
            value = label(row, "", size=8, color="text2", bg="panel3")
            value.pack(side="right")
            value.configure(textvariable=var)
            self._tip(value, tips[name])
        return box

    # ==================================================================
    # 控件的辅助构造
    # ==================================================================
    def _section(self, parent, title, hint=""):
        section = tk.Frame(
            parent, bg=COLORS["panel"],
            highlightthickness=1, highlightbackground=COLORS["border"],
        )
        section.pack(fill="x", pady=(0, 14))
        head = tk.Frame(section, bg=COLORS["panel"])
        head.pack(fill="x", padx=20, pady=(16, 6))
        label(head, title, size=12, bold=True).pack(side="left")
        if hint:
            label(head, hint, size=8, color="muted").pack(side="right")
        return section

    def _field(self, parent, row, col, text, hint_var, *, tip=None,
               doc_flag=None, span=1):
        box = tk.Frame(parent, bg=COLORS["panel"])
        box.grid(row=row, column=col, sticky="ew", columnspan=span,
                 padx=(0 if col == 0 else 8, 0), pady=(0, 10))
        if tip:
            self._param_label(box, text, tip, doc_flag).pack(anchor="w", pady=(0, 4))
        else:
            label(box, text, size=8, color="muted").pack(anchor="w", pady=(0, 4))
        if hint_var is not None:
            hint = label(box, "", size=8, color="muted2", wraplength=300, justify="left")
            hint.pack(side="bottom", anchor="w", pady=(3, 0))
            hint.configure(textvariable=hint_var)
        return box

    def _slider_row(self, parent, var, from_, to, pill_var, fmt) -> None:
        row = tk.Frame(parent, bg=COLORS["panel"])
        row.pack(fill="x")
        scale = ttk.Scale(row, from_=from_, to=to, orient="horizontal", variable=var,
                          command=lambda _v: self._update_pills())
        scale.pack(side="left", fill="x", expand=True)
        pill = self._pill(row, pill_var)
        pill.pack(side="left", padx=(8, 0))
        var.trace_add("write", lambda *_: self._update_pills())

    def _pill(self, parent, var):
        return tk.Label(
            parent, textvariable=var, font=("Consolas", 8), fg=COLORS["text2"],
            bg=COLORS["panel3"], padx=8, pady=2, highlightthickness=1,
            highlightbackground=COLORS["border"],
        )

    def _spin(self, parent, var, from_, to, increment):
        spin = tk.Spinbox(
            parent, textvariable=var, from_=from_, to=to, increment=increment,
            width=16, bg=COLORS["panel3"], fg=COLORS["text"],
            buttonbackground=COLORS["panel2"], insertbackground=COLORS["text"],
            relief="flat", highlightthickness=1, highlightbackground=COLORS["border"],
            highlightcolor=COLORS["accent"], font=("Consolas", 9),
        )
        spin.pack(fill="x")
        return spin

    # ==================================================================
    # 变量同步
    # ==================================================================
    def _trace_vars(self) -> None:
        if self._vars_traced:
            return
        self._vars_traced = True
        vars_to_watch = [
            self.ctx_var, self.kv_var, self.np_var, self.flash_mode_var,
            self.temp_var, self.top_p_var, self.repeat_var, self.sampling_var,
            self.threads_var, self.threads_batch_var, self.batch_var,
            self.ubatch_var, self.top_k_var, self.min_p_var, self.typical_var,
            self.presence_var, self.frequency_var, self.mirostat_lr_var,
            self.mirostat_ent_var, self.tensor_split_var, self.ngl_var,
            self.alias_var, self.host_var, self.port_var, self.model_var,
            self.threads_batch_var, self.cpu_mask_var, self.cpu_range_var,
            self.hf_repo_var, self.model_url_var, self.load_mode_var,
            self.fit_var, self.split_mode_var, self.main_gpu_var,
            self.n_cpu_moe_var, self.cpu_moe_var, self.rope_scaling_var,
            self.rope_scale_var, self.repeat_last_n_var,
            self.mirostat_version_var, self.dry_multiplier_var,
            self.dry_base_var, self.samplers_var, self.n_predict_var,
            self.grammar_var, self.json_schema_var, self.seed_var,
            self.kv_offload_var, self.cache_ram_var, self.kv_unified_var,
            self.cache_prompt_var, self.context_shift_var, self.api_key_var,
            self.threads_http_var, self.cont_batching_var, self.spec_type_var,
            self.model_draft_var, self.ngl_draft_var, self.lora_var,
            self.lora_scaled_var, self.mmproj_var,
        ]
        for var in vars_to_watch:
            var.trace_add("write", lambda *_: self._on_var_changed())
        self.temp_var.trace_add("write", lambda *_: self._update_pills())
        self.top_p_var.trace_add("write", lambda *_: self._update_pills())
        self.repeat_var.trace_add("write", lambda *_: self._update_pills())
        self.ngl_var.trace_add("write", lambda *_: self._update_pills())

    def _update_pills(self) -> None:
        try:
            self.ngl_pill_var.set(str(int(round(self.ngl_var.get()))))
        except (tk.TclError, ValueError):
            pass
        try:
            self.temp_pill_var.set(f"{self.temp_var.get():.2f}")
            self.top_p_pill_var.set(f"{self.top_p_var.get():.2f}")
            self.repeat_pill_var.set(f"{self.repeat_var.get():.2f}")
        except (tk.TclError, ValueError):
            pass

    def _on_var_changed(self) -> None:
        if self._suspend:
            return
        self._schedule_refresh()

    def _schedule_refresh(self) -> None:
        if self._refresh_job:
            self.root.after_cancel(self._refresh_job)
        self._refresh_job = self.root.after(140, self._refresh)

    def _goal_key(self) -> str:
        labels = {label: key for key, label in GOALS}
        return labels.get(self.goal_var.get(), "memory")

    @staticmethod
    def _to_int(var: tk.StringVar, default: int) -> int:
        try:
            return int(float(var.get()))
        except (ValueError, tk.TclError):
            return default

    @staticmethod
    def _to_float(var: tk.StringVar, default: float) -> float:
        try:
            return float(var.get())
        except (ValueError, tk.TclError):
            return default

    def _collect_config(self) -> None:
        cfg = self.service.config
        cfg.ctx_size = max(0, self._to_int(self.ctx_var, cfg.ctx_size))
        cfg.ngl = int(round(self.ngl_var.get()))
        cfg.cache_type_k = self.kv_var.get() or cfg.cache_type_k
        cfg.cache_type_v = cfg.cache_type_k
        flash_mode = self.flash_mode_var.get().strip().lower() or "on"
        cfg.flash_attn_mode = flash_mode
        cfg.flash_attn = flash_mode != "off"
        try:
            cfg.parallel = max(1, int(self.np_var.get()))
        except ValueError:
            cfg.parallel = 1
        cfg.temp = round(self.temp_var.get(), 2)
        cfg.top_p = round(self.top_p_var.get(), 2)
        cfg.repeat_penalty = round(self.repeat_var.get(), 2)
        cfg.sampling = self.sampling_var.get() or "default"
        cfg.threads = max(0, self._to_int(self.threads_var, cfg.threads))
        cfg.threads_batch = max(0, self._to_int(
            self.threads_batch_var, cfg.threads_batch
        ))
        cfg.cpu_mask = self.cpu_mask_var.get().strip()
        cfg.cpu_range = self.cpu_range_var.get().strip()
        cfg.batch_size = max(1, self._to_int(self.batch_var, cfg.batch_size))
        cfg.ubatch_size = max(1, self._to_int(self.ubatch_var, cfg.ubatch_size))
        cfg.top_k = self._to_int(self.top_k_var, cfg.top_k)
        cfg.min_p = self._to_float(self.min_p_var, cfg.min_p)
        cfg.typical = self._to_float(self.typical_var, cfg.typical)
        cfg.presence_penalty = self._to_float(self.presence_var, cfg.presence_penalty)
        cfg.frequency_penalty = self._to_float(self.frequency_var, cfg.frequency_penalty)
        cfg.repeat_last_n = self._to_int(self.repeat_last_n_var, cfg.repeat_last_n)
        cfg.mirostat_version = self._to_int(
            self.mirostat_version_var, cfg.mirostat_version
        )
        cfg.mirostat_lr = self._to_float(self.mirostat_lr_var, cfg.mirostat_lr)
        cfg.mirostat_ent = self._to_float(self.mirostat_ent_var, cfg.mirostat_ent)
        cfg.dry_multiplier = self._to_float(
            self.dry_multiplier_var, cfg.dry_multiplier
        )
        cfg.dry_base = self._to_float(self.dry_base_var, cfg.dry_base)
        cfg.samplers = self.samplers_var.get().strip()
        cfg.n_predict = self._to_int(self.n_predict_var, cfg.n_predict)
        cfg.grammar = self.grammar_var.get().strip()
        cfg.json_schema = self.json_schema_var.get().strip()
        cfg.seed = self._to_int(self.seed_var, cfg.seed)
        cfg.tensor_split = self.tensor_split_var.get().strip()

        cfg.hf_repo = self.hf_repo_var.get().strip()
        cfg.model_url = self.model_url_var.get().strip()
        cfg.fit = self.fit_var.get().strip().lower()
        if cfg.fit == "auto":
            cfg.fit = ""
        cfg.split_mode = self.split_mode_var.get().strip().lower()
        if cfg.split_mode == "auto":
            cfg.split_mode = ""
        cfg.main_gpu = self._to_int(self.main_gpu_var, cfg.main_gpu)
        cfg.n_cpu_moe = self._to_int(self.n_cpu_moe_var, cfg.n_cpu_moe)
        cfg.cpu_moe = bool(self.cpu_moe_var.get())
        cfg.rope_scaling = self.rope_scaling_var.get().strip().lower()
        if cfg.rope_scaling == "auto":
            cfg.rope_scaling = ""
        cfg.rope_scale = self._to_float(self.rope_scale_var, cfg.rope_scale)

        load_mode = self.load_mode_var.get().strip().lower()
        cfg.load_mode = "" if load_mode == "auto" else load_mode
        if cfg.load_mode == "none":
            cfg.no_mmap, cfg.mlock = True, False
        elif cfg.load_mode == "mlock":
            cfg.no_mmap, cfg.mlock = True, True
        elif cfg.load_mode == "mmap+mlock":
            cfg.no_mmap, cfg.mlock = False, True
        else:
            cfg.no_mmap, cfg.mlock = False, False

        cfg.kv_offload = bool(self.kv_offload_var.get())
        cfg.cache_ram = self._to_int(self.cache_ram_var, cfg.cache_ram)
        kv_unified = self.kv_unified_var.get().strip().lower()
        cfg.kv_unified = "" if kv_unified == "default" else kv_unified
        cfg.cache_prompt = bool(self.cache_prompt_var.get())
        cfg.context_shift = bool(self.context_shift_var.get())

        cfg.alias = self.alias_var.get().strip()
        cfg.host = self.host_var.get().strip()
        cfg.port = self._to_int(self.port_var, cfg.port)
        cfg.api_key = self.api_key_var.get().strip()
        cfg.threads_http = self._to_int(self.threads_http_var, cfg.threads_http)
        cfg.cont_batching = bool(self.cont_batching_var.get())

        cfg.spec_type = self.spec_type_var.get().strip()
        cfg.model_draft = self.model_draft_var.get().strip()
        cfg.ngl_draft = self._to_int(self.ngl_draft_var, cfg.ngl_draft)
        cfg.lora = self.lora_var.get().strip()
        cfg.lora_scaled = self.lora_scaled_var.get().strip()
        cfg.mmproj = self.mmproj_var.get().strip()
        cfg.model_path = self.model_var.get().strip()

    def _sync_vars_from_config(self) -> None:
        cfg = self.service.config
        self._suspend = True
        try:
            self.model_var.set(cfg.model_path)
            self.alias_var.set(cfg.alias)
            self.port_var.set(str(cfg.port))
            self.host_var.set(cfg.host)
            self.ctx_var.set(str(cfg.ctx_size))
            self.ngl_var.set(cfg.ngl)
            self.kv_var.set(cfg.cache_type_k)
            self.np_var.set(str(cfg.parallel))
            flash_mode = cfg.flash_attn_mode or ("on" if cfg.flash_attn else "off")
            self.flash_mode_var.set(flash_mode)
            self.temp_var.set(cfg.temp)
            self.top_p_var.set(cfg.top_p)
            self.repeat_var.set(cfg.repeat_penalty)
            self.sampling_var.set(cfg.sampling)
            self.threads_var.set(str(cfg.threads))
            self.threads_batch_var.set(str(cfg.threads_batch))
            self.cpu_mask_var.set(cfg.cpu_mask)
            self.cpu_range_var.set(cfg.cpu_range)
            self.batch_var.set(str(cfg.batch_size))
            self.ubatch_var.set(str(cfg.ubatch_size))
            self.top_k_var.set(str(cfg.top_k))
            self.min_p_var.set(str(cfg.min_p))
            self.typical_var.set(str(cfg.typical))
            self.presence_var.set(str(cfg.presence_penalty))
            self.frequency_var.set(str(cfg.frequency_penalty))
            self.repeat_last_n_var.set(str(cfg.repeat_last_n))
            self.mirostat_version_var.set(str(cfg.mirostat_version))
            self.mirostat_lr_var.set(str(cfg.mirostat_lr))
            self.mirostat_ent_var.set(str(cfg.mirostat_ent))
            self.dry_multiplier_var.set(str(cfg.dry_multiplier))
            self.dry_base_var.set(str(cfg.dry_base))
            self.samplers_var.set(cfg.samplers)
            self.n_predict_var.set(str(cfg.n_predict))
            self.grammar_var.set(cfg.grammar)
            self.json_schema_var.set(cfg.json_schema)
            self.seed_var.set(str(cfg.seed))
            self.tensor_split_var.set(cfg.tensor_split)

            self.hf_repo_var.set(cfg.hf_repo)
            self.model_url_var.set(cfg.model_url)
            self.load_mode_var.set(cfg.effective_load_mode)
            self.fit_var.set(cfg.fit or "auto")
            self.split_mode_var.set(cfg.split_mode or "auto")
            self.main_gpu_var.set(str(cfg.main_gpu))
            self.n_cpu_moe_var.set(str(cfg.n_cpu_moe))
            self.cpu_moe_var.set(cfg.cpu_moe)
            self.rope_scaling_var.set(cfg.rope_scaling or "auto")
            self.rope_scale_var.set(str(cfg.rope_scale))

            self.kv_offload_var.set(cfg.kv_offload)
            self.cache_ram_var.set(str(cfg.cache_ram))
            self.kv_unified_var.set(cfg.kv_unified or "default")
            self.cache_prompt_var.set(cfg.cache_prompt)
            self.context_shift_var.set(cfg.context_shift)

            self.no_mmap_var.set(cfg.no_mmap)
            self.mlock_var.set(cfg.mlock)
            self.api_key_var.set(cfg.api_key)
            self.threads_http_var.set(str(cfg.threads_http))
            self.cont_batching_var.set(cfg.cont_batching)

            self.spec_type_var.set(cfg.spec_type)
            self.model_draft_var.set(cfg.model_draft)
            self.ngl_draft_var.set(str(cfg.ngl_draft))
            self.lora_var.set(cfg.lora)
            self.lora_scaled_var.set(cfg.lora_scaled)
            self.mmproj_var.set(cfg.mmproj)
        finally:
            self._suspend = False
        self._update_pills()

    # ==================================================================
    # 刷新
    # ==================================================================
    def _refresh(self) -> None:
        self._refresh_job = None
        self._collect_config()
        try:
            state = self.service.evaluate(self._goal_key())
        except Exception as exc:  # 输入非法时不让 UI 崩溃
            self.log_hint_var.set(f"配置计算失败：{exc}")
            return
        self.state = state
        est = state.estimate
        hw = state.hardware

        if not state.model.path:
            self.ctx_hint_var.set("选择模型后显示训练上限。")
        elif state.model.ctx_max:
            self.ctx_hint_var.set(f"模型训练上限 {state.model.ctx_max}。")
        else:
            self.ctx_hint_var.set("模型训练上限未知（元数据未解析）。")
        if state.model.layers:
            where = "右侧" if self._theme_name == "classic" else "「估算」页"
            self.ngl_hint_var.set(f"模型共 {state.model.layers} 层；{where}给出推荐区间。")
        else:
            self.ngl_hint_var.set("模型层数未知；-ngl 仅作粗略控制。")
        ct = state.config.cache_type_k
        if ct in ("f16", "bf16"):
            self.kv_hint_var.set(f"{ct} 质量优先，但 KV 占用最高。")
        elif ct == "f8_e4m3":
            self.kv_hint_var.set("f8_e4m3：KV 约减半，需 Flash Attention。")
        elif ct == "q8_0":
            self.kv_hint_var.set("q8_0：KV 约减半，质量影响可忽略，推荐默认。")
        elif ct in ("q4_0", "iq4_nl"):
            self.kv_hint_var.set(f"{ct}：KV 约 1/4，质量可能明显变化。")
        else:
            self.kv_hint_var.set(f"{ct}：KV 系数 {kv_factor(ct):.2f}。")

        self.hw_gpu_var.set(hw.gpu_name or "—")
        self.hw_vram_var.set(hw.vram_label)
        self.hw_ram_var.set(hw.ram_label)
        self.hw_cpu_var.set(
            f"{hw.cpu_cores} 核" + (f" · {hw.cpu_name[:56]}" if hw.cpu_name else "")
        )
        if state.model.path:
            self.model_meta_var.set(
                f"{state.model.display_name} · {state.model.quant} · "
                f"{state.model.layers or '?'} 层 · 训练上限 "
                f"{state.model.ctx_max or '?'} ctx · 权重 {state.model.weight_gb:.2f} GB"
                + ("" if state.model.parsed else " · 元数据未解析，估算为粗略值")
            )
        else:
            self.model_meta_var.set("尚未选择模型：请在上方选择或浏览 GGUF 文件。")
        self.hw_note_label.configure(
            text=(" ".join(hw.notes) if hw.notes else "后端：" + hw.backend)
        )

        status = est.status
        self.fit_badge_var.set(status.label)
        if status is FitStatus.FULL_GPU:
            self.fit_badge.configure(bg=COLORS["ok_bg"], fg=COLORS["ok"])
        elif status is FitStatus.HYBRID:
            self.fit_badge.configure(bg=COLORS["warn_bg"], fg=COLORS["warn"])
        else:
            self.fit_badge.configure(bg=COLORS["danger_bg"], fg=COLORS["danger"])

        limit = hw.vram_gb or max(est.gpu_total_gb, state.ollama.gpu_total_gb, 0.001)
        pct = min(100, est.gpu_total_gb / limit * 100) if limit else 0
        self.vram_meter.set(est.gpu_total_gb, hw.vram_gb, state.ollama.gpu_total_gb)
        self.vram_text_var.set(
            f"{est.gpu_total_gb:.2f} GB / {hw.vram_gb:.0f} GB"
            if hw.vram_gb else f"{est.gpu_total_gb:.2f} GB（无 GPU）"
        )
        self.vram_pct_var.set(f"{pct:.0f}%")
        self.weight_gpu_var.set(f"{est.weight_gpu_gb:.2f} GB")
        self.kv_gpu_var.set(f"{est.kv_gpu_gb:.2f} GB")
        self.gpu_total_var.set(f"{est.gpu_total_gb:.2f} GB")
        self.cpu_weight_var.set(f"{est.cpu_weight_gb:.2f} GB")

        rec = est.recommended_ngl
        lo, hi = est.recommended_lo, est.recommended_hi
        if hw.vram_gb:
            tail = " · 当前上下文下可全量驻留 GPU" if rec == state.model.layers and rec > 0 \
                else " · 更高层数可能触发 CPU 卸载"
            self.rec_line_var.set(f"推荐 -ngl {rec}（建议区间 {lo}–{hi}）{tail}")
        else:
            self.rec_line_var.set("未检测到 GPU：当前为 CPU / HYBRID 运行。")

        # 策略
        policy = state.recommendation
        self.policy_var.set(policy.message)
        if policy.quality_risk == "high":
            self.policy_label.configure(bg=COLORS["danger_bg"], fg=COLORS["danger"])
        elif policy.quality_risk == "low":
            self.policy_label.configure(bg=COLORS["ok_bg"], fg=COLORS["ok"])
        else:
            self.policy_label.configure(bg=COLORS["accent_bg"], fg=COLORS["accent"])
        self.policy_steps_var.set(" ".join(f"· {s}" for s in policy.steps[:4]))
        self.apply_policy_btn.configure(state="normal" if policy.has_changes else "disabled")

        # 对比
        has_model = bool(state.model.path)
        baseline = state.ollama.gpu_total_gb
        mine = est.gpu_total_gb
        if not has_model:
            self.ollama_val_var.set("—")
            self.mine_val_var.set("—")
            self.compare_baseline.set(0, hw.vram_gb)
            self.compare_mine.set(0, hw.vram_gb)
            self.save_pill.configure(bg=COLORS["panel3"], fg=COLORS["muted"])
            self.save_pill_var.set("—")
            self.compare_hint_var.set("选择模型后给出与 Ollama 典型默认的显存对比。")
        else:
            self.ollama_val_var.set(
                f"{baseline:.2f} GB" + (" · 超限" if state.ollama.exceeds_vram else "")
            )
            over = " · 超限" if hw.vram_gb and est.gpu_total_gb > hw.vram_gb else ""
            self.mine_val_var.set(f"{mine:.2f} GB{over}")
            self.compare_baseline.set(baseline, hw.vram_gb)
            self.compare_mine.set(mine, hw.vram_gb)
            save = state.savings_pct
            if save > 0:
                self.save_pill.configure(bg=COLORS["ok_bg"], fg=COLORS["ok"])
                self.save_pill_var.set(f"节省 {save:.1f}%")
            elif save > -5:
                self.save_pill.configure(bg=COLORS["warn_bg"], fg=COLORS["warn"])
                self.save_pill_var.set(f"持平 / 略高 {abs(save):.1f}%")
            else:
                self.save_pill.configure(bg=COLORS["danger_bg"], fg=COLORS["danger"])
                self.save_pill_var.set(f"高于基线 {abs(save):.1f}%")

            if state.ollama.exceeds_vram and est.gpu_total_gb <= hw.vram_gb:
                hint = (f"Ollama 典型默认在 {hw.vram_gb:.0f} GB 显存下会 OOM 或自动降级 ctx；"
                        f"本配置可运行 {state.config.ctx_size} 上下文，属于内存受限场景的可用方案。")
            elif save >= 20:
                hint = "同条件、同 ctx 下，本配置显存峰值更低，主要来自 KV 量化与单并发。"
            elif save > 0:
                hint = "显存略低；可考虑进一步开启 q8_0 KV 或降低并发槽位。"
            else:
                hint = "当前配置显存不低于 Ollama 典型默认；建议检查 KV 精度、并发槽位与 Flash Attention。"
            self.compare_hint_var.set(hint)

        self._render_validation(state)
        self._update_command(state)
        self._update_status_label()

    def _render_validation(self, state: AppState) -> None:
        for child in self.validation_body.winfo_children():
            child.destroy()
        items = state.validation.items
        if not items:
            items = []
        for item in items:
            color = {
                CheckLevel.OK: COLORS["ok"],
                CheckLevel.WARN: COLORS["warn"],
                CheckLevel.DANGER: COLORS["danger"],
            }[item.level]
            bg = {
                CheckLevel.OK: COLORS["ok_bg"],
                CheckLevel.WARN: COLORS["warn_bg"],
                CheckLevel.DANGER: COLORS["danger_bg"],
            }[item.level]
            row = tk.Frame(self.validation_body, bg=bg)
            row.pack(fill="x", pady=(0, 4))
            tk.Frame(row, bg=color, width=3).pack(side="left", fill="y")
            if item.level is CheckLevel.OK:
                prefix = "✓ "
            elif item.level is CheckLevel.WARN:
                prefix = "! "
            else:
                prefix = "× "
            text = tk.Label(
                row, text=prefix + item.message, bg=bg, fg=color,
                font=("TkDefaultFont", 8), anchor="w", justify="left",
                wraplength=max(200, self._wrap - 30), padx=7, pady=5,
            )
            text.pack(side="left", fill="x", expand=True)
        self._last_validation_blocked = state.validation.blocked

    def _update_command(self, _state: AppState) -> None:
        self.service.ensure_flags()
        preview = self.service.command.preview(
            self.service.config,
            supported_flags=self.service.supported_flags,
            value_flags=self.service.value_flags,
        )
        self.cmd_text.configure(state="normal")
        self.cmd_text.delete("1.0", "end")
        self.cmd_text.insert("1.0", preview)
        self.cmd_text.configure(state="disabled")

    def _update_status_label(self) -> None:
        proc = self.service.process
        process_state = proc.state
        color = {
            ProcessState.IDLE: COLORS["muted"],
            ProcessState.STARTING: COLORS["warn"],
            ProcessState.RUNNING: COLORS["ok"],
            ProcessState.STOPPING: COLORS["warn"],
            ProcessState.FAILED: COLORS["danger"],
        }[process_state]
        pill_bg = {
            ProcessState.IDLE: COLORS["panel2"],
            ProcessState.STARTING: COLORS["warn_bg"],
            ProcessState.RUNNING: COLORS["ok_bg"],
            ProcessState.STOPPING: COLORS["warn_bg"],
            ProcessState.FAILED: COLORS["danger_bg"],
        }[process_state]
        self.status_var.set(f"● {process_state.label}")
        self.status_pill.configure(bg=pill_bg)
        self.status_label.configure(fg=color, bg=pill_bg)
        running = proc.is_running
        if running and proc.pid:
            self.pid_label.configure(text=f"PID {proc.pid} · {self.service.server_url()}")
        else:
            self.pid_label.configure(text="")
        try:
            self.port_entry.configure(state="disabled" if running else "normal")
        except (tk.TclError, AttributeError):
            pass

    # ==================================================================
    # 模型 / 硬件 / 预设
    # ==================================================================
    def _model_choices(self) -> list[str]:
        paths: list[str] = []
        seen: set[str] = set()

        def push(path: str) -> None:
            key = os.path.normcase(os.path.normpath(path))
            if key not in seen:
                seen.add(key)
                paths.append(path)

        current = self.service.config.model_path
        if current:
            push(current)
        # 最近使用优先，其次是扫描到的模型
        for path in self.service.history.models:
            if os.path.isfile(path):
                push(path)
        for directory in MODEL_SCAN_DIRS:
            if not directory or not os.path.isdir(directory):
                continue
            for path in scan_directory(directory):
                push(path)
        return paths

    def _refresh_model_choices(self) -> list[str]:
        paths = self._model_choices()
        self.model_combo.configure(values=paths)
        return paths

    def _discover_models(self) -> None:
        paths = self._refresh_model_choices()
        if paths and not self.service.config.model_path:
            # 历史里最近一次使用的模型排在最前，启动即恢复上次选择
            self._load_model(paths[0])

    def _on_model_selected(self, _event=None) -> None:
        path = self.model_var.get().strip()
        if path and path != self.service.config.model_path:
            self._load_model(path)

    def _browse_model(self) -> None:
        initial = os.path.expanduser("~/models")
        path = filedialog.askopenfilename(
            title="选择 GGUF 模型",
            initialdir=initial if os.path.isdir(initial) else os.getcwd(),
            filetypes=[("GGUF 模型", "*.gguf"), ("所有文件", "*.*")],
        )
        if path:
            values = list(self.model_combo.cget("values"))
            if path not in values:
                values.insert(0, path)
                self.model_combo.configure(values=values)
            self._load_model(path)

    def _load_model(self, path: str) -> None:
        if not os.path.isfile(path):
            self._toast("模型文件不存在")
            return
        self.root.configure(cursor="watch")
        self.root.update_idletasks()
        try:
            model = self.service.load_model(path)
            self.service.config.ctx_size = min(model.ctx_max, 32768) if model.ctx_max else 4096
            probe = self.service.estimator.estimate(
                model, self.service.config, self.service.hardware
            )
            self.service.config.ngl = probe.recommended_ngl
            self.service.config.model_name = model.display_name
            layers = model.layers or 64
            self.ngl_scale.configure(to=max(layers, 1))
            self.model_var.set(path)
            self._sync_vars_from_config()
            self._refresh_model_choices()
            self._refresh_presets()
            self._refresh()
            self._toast(
                f"已加载 {model.display_name}"
                + ("" if model.parsed else "（元数据未解析，使用粗略估算）")
            )
        finally:
            self.root.configure(cursor="")

    def _detect_hardware(self, initial: bool = False) -> None:
        if not initial:
            self.root.configure(cursor="watch")
            self.root.update_idletasks()
        try:
            hw = self.service.detect_hardware()
            self._refresh()
            if not initial:
                self._toast(
                    f"硬件已检测：{hw.gpu_name} · {hw.vram_label} 显存 · "
                    f"{hw.ram_label} 内存 · {hw.cpu_cores} 核"
                )
        finally:
            self.root.configure(cursor="")

    def _refresh_presets(self) -> None:
        presets = self.service.all_presets()
        labels: list[str] = []
        self._preset_map = {}
        for preset in presets:
            text = f"{preset.profile}"
            if preset.source == "builtin":
                text = f"[内置] {preset.profile}"
            if text in self._preset_map:
                text = f"{text} · {preset.model_key}"
            self._preset_map[text] = preset
            labels.append(text)
        self.preset_combo.configure(values=labels)
        if self.preset_var.get() not in self._preset_map:
            self.preset_var.set("")
        if self.service.presets.last_error:
            self.log_hint_var.set(self.service.presets.last_error)

    def _on_preset_selected(self, _event=None) -> None:
        preset = self._preset_map.get(self.preset_var.get())
        if not preset:
            return
        self.service.apply_preset(preset)
        self.service.config.model_name = (
            self.service.model.display_name or preset.model_key
        )
        layers = self.service.model.layers or 64
        self.ngl_scale.configure(to=max(layers, 1))
        self._sync_vars_from_config()
        self._refresh()
        self._toast(f"已应用预设：{preset.profile}")

    def _save_preset(self) -> None:
        if not self.service.config.model_path:
            self._toast("请先选择模型再保存预设")
            return
        name = simpledialog.askstring(
            "保存预设", "预设名称：", initialvalue="我的省内存配置", parent=self.root
        )
        if not name:
            return
        try:
            self.service.save_current_preset(name.strip())
        except Exception as exc:
            messagebox.showerror("保存失败", str(exc), parent=self.root)
            return
        self._refresh_presets()
        self._toast(f"预设已保存：{name}")

    def _apply_policy(self) -> None:
        if not self.state:
            return
        changes = self.state.recommendation.changes
        if not changes:
            self._toast("当前已是推荐配置")
            return
        for name, value in changes.items():
            if hasattr(self.service.config, name):
                setattr(self.service.config, name, value)
        self._sync_vars_from_config()
        self._refresh()
        self._toast("已应用省内存推荐配置")

    def _export_presets(self) -> None:
        path = filedialog.asksaveasfilename(
            title="导出预设（JSON）",
            defaultextension=".json",
            filetypes=[("JSON", "*.json")],
            initialfile="llama-config-presets.json",
        )
        if not path:
            return
        try:
            self.service.presets.export_json(path)
        except Exception as exc:
            messagebox.showerror("导出失败", str(exc), parent=self.root)
            return
        self._toast("预设已导出")

    def _import_presets(self) -> None:
        path = filedialog.askopenfilename(
            title="导入预设（JSON）",
            filetypes=[("JSON", "*.json"), ("所有文件", "*.*")],
        )
        if not path:
            return
        try:
            count = self.service.presets.import_json(path)
        except Exception as exc:
            messagebox.showerror("导入失败", str(exc), parent=self.root)
            return
        self._refresh_presets()
        self._toast(f"已导入 {count} 个预设")

    # ==================================================================
    # 进程
    # ==================================================================
    def _copy_command(self) -> None:
        text = self.cmd_text.get("1.0", "end-1c")
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self._toast("命令行已复制")

    def _start_server(self) -> None:
        if self.service.process.is_running or self.service.process.state in (
            ProcessState.STARTING, ProcessState.STOPPING
        ):
            return
        self._upgrade_prompted = False
        self._collect_config()
        state = self.service.evaluate(self._goal_key())
        self.state = state
        if not state.config.model_path:
            messagebox.showwarning("无法启动", "请先选择 GGUF 模型文件。", parent=self.root)
            return
        if not 1 <= state.config.port <= 65535:
            messagebox.showerror(
                "端口不合法",
                f"端口 {state.config.port} 超出 1–65535 范围，请在“进阶参数”中修改。",
                parent=self.root,
            )
            return
        if port_in_use(state.config.host, state.config.port):
            messagebox.showerror(
                "端口被占用",
                f"{state.config.host}:{state.config.port} 已有服务在监听。\n\n"
                "请修改“进阶参数 → 服务端口”后重试。",
                parent=self.root,
            )
            return
        guard = self.service.preflight()
        if state.validation.blocked or not guard.allowed:
            danger = [i.message for i in state.validation.items
                      if i.level is CheckLevel.DANGER]
            detail = "\n".join(danger + guard.messages)
            if not messagebox.askyesno(
                "发现阻断级问题",
                f"{detail}\n\n仍要强制启动吗？（不推荐）",
                parent=self.root,
            ):
                return
        self.service.ensure_flags()
        self._update_command(state)
        argv = self.service.command.build_argv(
            self.service.config,
            supported_flags=self.service.supported_flags,
            value_flags=self.service.value_flags,
        )
        self._baseline_snapshot = guard.baseline
        self._ready_startup_seconds = 0.0
        started = self.service.process.start(
            argv, host=self.service.config.host, port=self.service.config.port
        )
        if not started:
            messages = [e.message for e in self.service.process.drain_events()
                        if e.kind in ("state", "error")]
            messagebox.showerror(
                "启动失败",
                (messages[-1] if messages else "无法启动 llama-server")
                + "\n\n" + self.service.process.error_tail(),
                parent=self.root,
            )
            return
        self._started_at = time.monotonic()
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.release_var.set("")
        self.release_label.pack_forget()
        self._toast("正在启动 llama-server…")

    def _stop_server(self) -> None:
        if not self.service.process.is_running and self.service.process.state is not ProcessState.STARTING:
            return
        self.stop_btn.configure(state="disabled")
        ok = self.service.process.stop()
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self._update_status_label()
        if ok and self._baseline_snapshot is not None:
            report = self.service.guard.verify_release(self._baseline_snapshot)
            self.release_var.set(" · ".join(report.messages))
            self.release_label.pack(fill="x", pady=(7, 0))
            self._toast("已停止" + ("，资源已回到基线" if report.released else "，请检查残留进程"))
        else:
            self._toast("已停止 llama-server")

    def _show_log(self) -> None:
        empty_text = "暂无日志（尚未启动过）。"
        tail = self.service.process.tail_log(200) or empty_text
        top = tk.Toplevel(self.root)
        top.title("llama-server 日志")
        top.geometry("860x560")
        top.configure(bg=COLORS["bg"])
        body = tk.Frame(top, bg=COLORS["bg"])
        body.pack(fill="both", expand=True, padx=10, pady=10)
        text = tk.Text(
            body, bg=COLORS["panel3"], fg=COLORS["text2"],
            insertbackground=COLORS["text"], relief="flat", bd=0,
            highlightthickness=1, highlightbackground=COLORS["border"],
            font=("Consolas", 9), wrap="word", padx=10, pady=8,
        )
        scroll = ttk.Scrollbar(body, orient="vertical", command=text.yview)
        text.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        text.pack(side="left", fill="both", expand=True)
        self._bind_text_wheel(text)
        text.insert("1.0", tail)
        text.configure(state="disabled")
        text.see("end")

        state: dict[str, object] = {"last": tail, "job": None, "alive": True}

        def refresh() -> None:
            if not state["alive"]:
                return
            try:
                if not top.winfo_exists():
                    return
            except tk.TclError:
                state["alive"] = False
                return
            latest = self.service.process.tail_log(200) or empty_text
            if latest != state["last"]:
                first = text.yview()[0]
                at_bottom = text.yview()[1] >= 0.999
                state["last"] = latest
                text.configure(state="normal")
                text.delete("1.0", "end")
                text.insert("1.0", latest)
                text.configure(state="disabled")
                if at_bottom:
                    text.see("end")
                else:
                    text.yview_moveto(first)
            state["job"] = top.after(600, refresh)

        def on_close() -> None:
            state["alive"] = False
            job = state["job"]
            if job is not None:
                try:
                    top.after_cancel(job)
                except tk.TclError:
                    pass
            top.destroy()

        top.protocol("WM_DELETE_WINDOW", on_close)
        top.bind(
            "<Destroy>",
            lambda event: state.update(alive=False)
            if str(event.widget) == str(top) else None,
        )
        refresh()

    def _poll_events(self) -> None:
        for event in self.service.process.drain_events():
            if event.kind == "state" and event.state is ProcessState.RUNNING:
                if self._started_at:
                    self._ready_startup_seconds = time.monotonic() - self._started_at
                self._toast("llama-server 已就绪")
            elif event.kind == "error":
                self._toast("llama-server 出错，查看日志获取详情")
                self.log_hint_var.set(event.message[:160])
                advice = diagnose_unsupported_model(
                    event.message,
                    model_arch=self.service.model.arch,
                    server_path=self.service.config.server_path,
                )
                if advice:
                    self._handle_upgrade_advice(advice)
            elif event.kind in ("log", "ready"):
                self.log_hint_var.set(event.message[:160])
        state = self.service.process.state
        if state in (ProcessState.RUNNING, ProcessState.STARTING):
            self.start_btn.configure(state="disabled")
            self.stop_btn.configure(state="normal")
        elif state in (ProcessState.IDLE, ProcessState.FAILED):
            self.start_btn.configure(state="normal")
            self.stop_btn.configure(state="disabled")
        else:
            self.start_btn.configure(state="disabled")
            self.stop_btn.configure(state="disabled")
        if state is ProcessState.RUNNING and self.log_hint_var.get().startswith("正在"):
            self.log_hint_var.set("服务已就绪，可运行基准。")
        self._update_status_label()
        self._event_job = self.root.after(350, self._poll_events)

    def _handle_upgrade_advice(self, advice) -> None:
        if self._upgrade_prompted:
            return
        self._upgrade_prompted = True
        message = advice.message()
        if advice.install_source == "winget":
            if messagebox.askyesno(
                "llama-server 需要升级",
                message + "\n\n是否现在通过 WinGet 升级？",
                parent=self.root,
            ):
                self._start_upgrade()
        else:
            messagebox.showwarning(
                "llama-server 需要升级",
                message,
                parent=self.root,
            )

    def _start_upgrade(self) -> None:
        self._toast("正在通过 WinGet 升级 llama-server…")
        self.log_hint_var.set("正在升级 llama-server…")

        def work() -> None:
            result = upgrade_server(self.service.config.server_path)
            self.root.after(0, lambda: self._on_upgrade_finished(result))

        threading.Thread(target=work, daemon=True, name="llama-server-upgrade").start()

    def _on_upgrade_finished(self, result) -> None:
        self._toast(result.message)
        self.log_hint_var.set(result.message[:160])
        if result.ok:
            messagebox.showinfo(
                "升级完成",
                result.message + "\n\n请重新点击“启动服务”。",
                parent=self.root,
            )
            return
        detail = result.message
        if result.output_tail:
            detail += "\n\n" + result.output_tail
        messagebox.showerror("升级失败", detail, parent=self.root)

    # ==================================================================
    # 基准
    # ==================================================================
    def _run_benchmark(self) -> None:
        if self._bench_running:
            return
        if not (self.service.process.is_running and self.service.process.state is ProcessState.RUNNING):
            self._toast("请先启动 llama-server 并等待就绪")
            return
        self._bench_running = True
        self.bench_btn.configure(state="disabled")
        self.bench_hint_var.set("正在采集基准…")
        while True:
            try:
                self._bench_queue.get_nowait()
            except queue.Empty:
                break
        self._set_bench_values(self.mine_ttft_var, self.mine_tps_var, self.mine_vram_var,
                               "…", "…", "…")
        self._set_bench_values(self.ollama_ttft_var, self.ollama_tps_var,
                               self.ollama_vram_var, "…", "…", "…")

        def work():
            try:
                result = self.service.run_benchmark(
                    cold_start=self.cold_start_var.get(),
                    startup_seconds=self._ready_startup_seconds,
                    progress=lambda msg: self._bench_queue.put(("progress", msg)),
                )
                self._bench_queue.put(("done", result))
            except Exception as exc:
                self._bench_queue.put(("error", exc))

        threading.Thread(target=work, daemon=True).start()
        self.root.after(200, self._poll_benchmark)

    def _poll_benchmark(self) -> None:
        try:
            while True:
                kind, payload = self._bench_queue.get_nowait()
                if kind == "progress":
                    self.bench_hint_var.set(str(payload))
                elif kind == "done":
                    self._bench_running = False
                    self.bench_btn.configure(state="normal")
                    self._on_benchmark_done(payload)
                    return
                elif kind == "error":
                    self._bench_running = False
                    self.bench_btn.configure(state="normal")
                    self.bench_hint_var.set(f"基准采集失败：{payload}")
                    return
        except queue.Empty:
            pass
        if self._bench_running:
            self.root.after(200, self._poll_benchmark)

    def _on_benchmark_done(self, result) -> None:
        metrics = result.metrics
        if metrics.error:
            self.bench_hint_var.set(
                f"基准采集失败：{metrics.error}。请确认 /completion 可用且服务已就绪。"
            )
            return
        self._set_bench_values(
            self.mine_ttft_var, self.mine_tps_var, self.mine_vram_var,
            f"{metrics.ttft_ms:.0f} ms",
            f"{metrics.tokens_per_second:.1f} tok/s",
            f"{metrics.gpu_peak_gb:.2f} GB" if metrics.gpu_peak_gb else "—",
        )
        baseline = self.service.ollama_baseline
        if baseline and not baseline.metrics.error:
            bm = baseline.metrics
            self._set_bench_values(
                self.ollama_ttft_var, self.ollama_tps_var, self.ollama_vram_var,
                f"{bm.ttft_ms:.0f} ms",
                f"{bm.tokens_per_second:.1f} tok/s",
                f"{bm.gpu_peak_gb:.2f} GB" if bm.gpu_peak_gb else "（未采样）",
            )
            report = self.service.comparison()
            if report:
                parts = []
                for row in report.rows:
                    if not row.baseline:
                        continue
                    parts.append(f"{row.metric} {row.delta_pct:+.1f}%")
                self.bench_hint_var.set(
                    f"{report.verdict} · " + " / ".join(parts)
                    + (" ｜ " + "；".join(report.notes) if report.notes else "")
                )
                return
        if not baseline:
            self.bench_hint_var.set(
                f"采集完成：TTFT {metrics.ttft_ms:.0f} ms · "
                f"{metrics.tokens_per_second:.1f} tok/s。"
                "点击“采集 Ollama 基线”生成对比。"
            )
        else:
            self.bench_hint_var.set(
                f"采集完成：TTFT {metrics.ttft_ms:.0f} ms · "
                f"{metrics.tokens_per_second:.1f} tok/s（基线采集失败或为空）。"
            )

    def _set_bench_values(self, *pairs) -> None:
        for i in range(0, len(pairs), 2):
            pairs[i].set(pairs[i + 1])

    def _run_ollama_baseline(self) -> None:
        if self._bench_running:
            return
        name = simpledialog.askstring(
            "采集 Ollama 基线",
            "Ollama 模型名（例如 qwen2.5-coder:7b）：",
            initialvalue=self.service.model.display_name or "",
            parent=self.root,
        )
        if not name:
            return
        self._bench_running = True
        self.bench_btn.configure(state="disabled")
        self.bench_hint_var.set("正在查询 Ollama 并采集基线…")
        while True:
            try:
                self._bench_queue.get_nowait()
            except queue.Empty:
                break

        def work():
            try:
                result = self.service.run_ollama_baseline(
                    name.strip(),
                    progress=lambda msg: self._bench_queue.put(("progress", msg)),
                )
                self._bench_queue.put(("ollama", result))
            except Exception as exc:
                self._bench_queue.put(("error", exc))

        threading.Thread(target=work, daemon=True).start()
        self.root.after(200, self._poll_ollama)

    def _poll_ollama(self) -> None:
        try:
            while True:
                kind, payload = self._bench_queue.get_nowait()
                if kind == "progress":
                    self.bench_hint_var.set(str(payload))
                elif kind == "ollama":
                    self._bench_running = False
                    self.bench_btn.configure(state="normal")
                    self._on_ollama_done(payload)
                    return
                elif kind == "error":
                    self._bench_running = False
                    self.bench_btn.configure(state="normal")
                    self.bench_hint_var.set(f"Ollama 基线采集失败：{payload}")
                    return
        except queue.Empty:
            pass
        if self._bench_running:
            self.root.after(200, self._poll_ollama)

    def _on_ollama_done(self, result) -> None:
        metrics = result.metrics
        if metrics.error:
            self.bench_hint_var.set(
                f"Ollama 基线采集失败：{metrics.error}。请确认 Ollama 已启动（11434）。"
            )
            return
        self._set_bench_values(
            self.ollama_ttft_var, self.ollama_tps_var, self.ollama_vram_var,
            f"{metrics.ttft_ms:.0f} ms",
            f"{metrics.tokens_per_second:.1f} tok/s",
            "（未采样）",
        )
        self.bench_hint_var.set(
            f"Ollama {result.ollama_version or ''} 基线已采集："
            f"TTFT {metrics.ttft_ms:.0f} ms · {metrics.tokens_per_second:.1f} tok/s。"
            "运行本工具基准后自动生成对比。"
        )
        if self.service.last_benchmark:
            self._on_benchmark_done(self.service.last_benchmark)

    def _save_report(self) -> None:
        if not self.service.last_benchmark:
            self._toast("还没有可保存的基准结果")
            return
        path = filedialog.asksaveasfilename(
            title="保存基准报告",
            defaultextension=".json",
            filetypes=[("JSON", "*.json")],
            initialfile="llama-config-benchmark.json",
        )
        if not path:
            return
        save_result(self.service.last_benchmark, path)
        self._toast("基准报告已保存")

    def _import_baseline(self) -> None:
        path = filedialog.askopenfilename(
            title="导入 Ollama 基线报告",
            filetypes=[("JSON", "*.json"), ("所有文件", "*.*")],
        )
        if not path:
            return
        try:
            result = load_result(path)
        except Exception as exc:
            messagebox.showerror("导入失败", str(exc), parent=self.root)
            return
        self.service.ollama_baseline = result
        bm = result.metrics
        if not bm.error:
            self._set_bench_values(
                self.ollama_ttft_var, self.ollama_tps_var, self.ollama_vram_var,
                f"{bm.ttft_ms:.0f} ms",
                f"{bm.tokens_per_second:.1f} tok/s",
                f"{bm.gpu_peak_gb:.2f} GB" if bm.gpu_peak_gb else "（未采样）",
            )
        self._toast("Ollama 基线已导入")

    # ==================================================================
    # 杂项
    # ==================================================================
    def _toast(self, message: str) -> None:
        if self._toast_window is not None:
            try:
                self._toast_window.destroy()
            except tk.TclError:
                pass
            self._toast_window = None
        top = tk.Toplevel(self.root)
        top.overrideredirect(True)
        top.configure(bg=COLORS["border2"])
        label(top, message, size=9, bg="panel2", padx=12, pady=8).pack(padx=1, pady=1)
        top.update_idletasks()
        width = top.winfo_width()
        height = top.winfo_height()
        x = self.root.winfo_rootx() + self.root.winfo_width() - width - 26
        y = self.root.winfo_rooty() + self.root.winfo_height() - height - 40
        top.geometry(f"+{x}+{y}")
        top.attributes("-topmost", True)
        self._toast_window = top
        self.root.after(2600, lambda: self._destroy_toast(top))

    def _destroy_toast(self, top) -> None:
        try:
            top.destroy()
        except tk.TclError:
            pass
        if self._toast_window is top:
            self._toast_window = None

    def _on_close(self) -> None:
        if self.service.process.is_running:
            if not messagebox.askyesno(
                "退出", "llama-server 仍在运行，停止并退出？", parent=self.root
            ):
                return
            self.service.process.stop()
        else:
            self.service.process.shutdown()
        if self._event_job:
            self.root.after_cancel(self._event_job)
        self.root.destroy()


def run() -> None:
    root = tk.Tk()
    MainWindow(root)
    root.mainloop()
