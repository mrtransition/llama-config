"""主窗口：llama-config v0.5 的可视化配置界面。"""

from __future__ import annotations

import os
import queue
import threading
import time
import tkinter as tk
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

        self._create_vars()
        setup_theme(root)
        root.title("llama-config v0.5 · 省内存 / 高效配置")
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

    # ==================================================================
    # 变量
    # ==================================================================
    def _create_vars(self) -> None:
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
        self.flash_var = tk.BooleanVar(value=True)
        self.temp_var = tk.DoubleVar(value=0.70)
        self.temp_pill_var = tk.StringVar(value="0.70")
        self.top_p_var = tk.DoubleVar(value=0.95)
        self.top_p_pill_var = tk.StringVar(value="0.95")
        self.repeat_var = tk.DoubleVar(value=1.05)
        self.repeat_pill_var = tk.StringVar(value="1.05")

        self.sampling_var = tk.StringVar(value="default")
        self.threads_var = tk.StringVar(value="0")
        self.port_var = tk.StringVar(value=str(DEFAULT_PORT))
        self.batch_var = tk.StringVar(value="2048")
        self.ubatch_var = tk.StringVar(value="512")

        self.top_k_var = tk.StringVar(value="40")
        self.min_p_var = tk.StringVar(value="0.05")
        self.typical_var = tk.StringVar(value="1.0")
        self.presence_var = tk.StringVar(value="0.0")
        self.frequency_var = tk.StringVar(value="0.0")
        self.mirostat_lr_var = tk.StringVar(value="0.1")
        self.mirostat_ent_var = tk.StringVar(value="5.0")
        self.tensor_split_var = tk.StringVar(value="")
        self.no_mmap_var = tk.BooleanVar(value=False)
        self.mlock_var = tk.BooleanVar(value=False)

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
        bar = tk.Frame(self.root, bg=COLORS["panel"], padx=18, pady=9)
        bar.grid(row=0, column=0, columnspan=2, sticky="ew")
        bar.grid_columnconfigure(1, weight=1)

        brand = tk.Frame(bar, bg=COLORS["panel"])
        brand.grid(row=0, column=0, sticky="w")
        label(brand, "llama-config", size=13, bold=True).pack(side="left")
        label(brand, "v0.5 · 省内存 / 高效配置", size=8, color="muted").pack(
            side="left", padx=(8, 0), pady=(3, 0)
        )

        controls = tk.Frame(bar, bg=COLORS["panel"])
        controls.grid(row=0, column=2, sticky="e")

        label(controls, "目标模式", size=8, color="muted").pack(side="left", padx=(0, 5))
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

        label(controls, "预设", size=8, color="muted").pack(side="left", padx=(0, 5))
        self.preset_combo = ttk.Combobox(
            controls, textvariable=self.preset_var, state="readonly", width=24,
            font=("TkDefaultFont", 9),
        )
        self.preset_combo.pack(side="left", padx=(0, 8))
        self.preset_combo.bind("<<ComboboxSelected>>", self._on_preset_selected)

        self._btn(controls, "指标说明", self._show_metric_help).pack(side="left", padx=(0, 6))
        self._btn(controls, "检测硬件", self._detect_hardware).pack(side="left", padx=(0, 6))
        self._btn(controls, "保存预设", self._save_preset).pack(side="left", padx=(0, 10))

        self.status_label = label(controls, "", size=8, color="muted")
        self.status_label.pack(side="left")
        self.status_label.configure(textvariable=self.status_var)

        tk.Frame(self.root, bg=COLORS["border"], height=1).grid(
            row=1, column=0, columnspan=2, sticky="ew"
        )

    def _btn(self, parent, text, command, *, primary=False, small=False):
        return button(parent, text, command, primary=primary, small=small)

    def _metric_label(self, parent, text, tip, *, bg="panel", size=8, color="muted"):
        holder = tk.Frame(parent, bg=COLORS[bg])
        name = label(holder, text, size=size, color=color, bg=bg)
        name.pack(side="left")
        mark = tk.Label(
            holder, text="?", font=("TkDefaultFont", 7, "bold"),
            fg=COLORS["accent"], bg=COLORS[bg], cursor="hand2", padx=1,
        )
        mark.pack(side="left", padx=(3, 0))
        Tooltip(name, tip)
        Tooltip(mark, tip)
        return holder

    def _tip(self, widget, text: str) -> None:
        Tooltip(widget, text)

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

        body = tk.Frame(win, bg=COLORS["bg"])
        body.pack(fill="both", expand=True, padx=12, pady=12)
        text = tk.Text(
            body, bg=COLORS["panel"], fg=COLORS["text2"], relief="flat", bd=0,
            highlightthickness=1, highlightbackground=COLORS["border"],
            wrap="word", padx=16, pady=12, spacing1=2, spacing3=2,
        )
        scroll = ttk.Scrollbar(body, orient="vertical", command=text.yview)
        text.configure(yscrollcommand=scroll.set)
        text.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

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
    def _build_layout(self) -> None:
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

    def _build_statusline(self) -> None:
        bar = tk.Frame(self.root, bg=COLORS["panel"], padx=18, pady=5)
        bar.grid(row=3, column=0, columnspan=2, sticky="ew")
        bar.grid_columnconfigure(0, weight=1)
        self.log_label = label(bar, "", size=8, color="muted2", bg="panel")
        self.log_label.grid(row=0, column=0, sticky="w")
        self.log_label.configure(textvariable=self.log_hint_var)
        self.pid_label = label(bar, "", size=8, color="muted2", bg="panel")
        self.pid_label.grid(row=0, column=1, sticky="e")

    # ------------------------------------------------------------------
    # 左侧：常用
    # ------------------------------------------------------------------
    def _build_common(self, parent) -> None:
        section = self._section(parent, "常用配置", "省内存的主要杠杆都在这一层")

        row = tk.Frame(section, bg=COLORS["panel"])
        row.pack(fill="x", padx=14, pady=(0, 10))
        label(row, "模型路径（GGUF）", size=8, color="muted").pack(anchor="w", pady=(0, 4))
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
        form.pack(fill="x", padx=14, pady=(0, 4))
        for col in (0, 1):
            form.grid_columnconfigure(col, weight=1, uniform="form")

        # ctx
        ctx_box = self._field(form, 0, 0, "上下文长度  --ctx-size", self.ctx_hint_var)
        self.ctx_spin = tk.Spinbox(
            ctx_box, textvariable=self.ctx_var, from_=0, to=10_000_000,
            increment=512, width=14, bg=COLORS["panel3"], fg=COLORS["text"],
            buttonbackground=COLORS["panel2"], insertbackground=COLORS["text"],
            relief="flat", highlightthickness=1, highlightbackground=COLORS["border"],
            highlightcolor=COLORS["accent"], font=("Consolas", 9),
        )
        self.ctx_spin.pack(fill="x")

        # ngl
        ngl_box = self._field(form, 0, 1, "GPU 卸载层数  -ngl", self.ngl_hint_var)
        ngl_line = tk.Frame(ngl_box, bg=COLORS["panel"])
        ngl_line.pack(fill="x")
        self.ngl_scale = ttk.Scale(
            ngl_line, from_=0, to=64, orient="horizontal", variable=self.ngl_var,
            command=lambda _v: self._update_pills(),
        )
        self.ngl_scale.pack(side="left", fill="x", expand=True)
        self._pill(ngl_line, self.ngl_pill_var).pack(side="left", padx=(8, 0))

        # KV
        kv_box = self._field(form, 1, 0, "KV cache 精度  -ctk / -ctv", self.kv_hint_var)
        self.kv_combo = ttk.Combobox(
            kv_box, textvariable=self.kv_var, state="readonly", width=36,
            values=list(KV_OPTIONS),
            font=("TkDefaultFont", 9),
        )
        self.kv_combo.pack(fill="x")

        np_box = self._field(form, 1, 1, "并发槽位  -np", None)
        self.np_combo = ttk.Combobox(
            np_box, textvariable=self.np_var, state="readonly", width=12,
            values=["1", "2", "4"],
            font=("TkDefaultFont", 9),
        )
        self.np_combo.pack(fill="x")
        label(np_box, "每增加一个 slot 复制一份 KV。", size=8, color="muted2").pack(
            anchor="w", pady=(4, 0)
        )

        flash = tk.Frame(form, bg=COLORS["panel3"], highlightthickness=1,
                         highlightbackground="#25463a")
        flash.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(4, 6))
        checkbutton(
            flash,
            "Flash Attention  --flash-attn · 降低 compute buffer，V cache 量化前提",
            self.flash_var,
        ).pack(fill="x", padx=8, pady=4)

        temp_box = self._field(form, 3, 0, "温度  --temp", None)
        self._slider_row(temp_box, self.temp_var, 0.0, 2.0, self.temp_pill_var, ".2f")
        top_p_box = self._field(form, 3, 1, "Top-P  --top-p", None)
        self._slider_row(top_p_box, self.top_p_var, 0.0, 1.0, self.top_p_pill_var, ".2f")
        repeat_box = self._field(form, 4, 0, "重复惩罚  --repeat-penalty", None)
        self._slider_row(repeat_box, self.repeat_var, 0.8, 1.5, self.repeat_pill_var, ".2f")

        preset_row = tk.Frame(section, bg=COLORS["panel"])
        preset_row.pack(fill="x", padx=14, pady=(0, 12))
        label(preset_row, "预设文件（开放格式）", size=8, color="muted").pack(side="left")
        self._btn(preset_row, "导出 JSON", self._export_presets, small=True).pack(
            side="right"
        )
        self._btn(preset_row, "导入 JSON", self._import_presets, small=True).pack(
            side="right", padx=(0, 6)
        )

    # ------------------------------------------------------------------
    # 左侧：进阶 / 专家
    # ------------------------------------------------------------------
    def _build_advanced(self, parent) -> None:
        section = tk.Frame(parent, bg=COLORS["panel"])
        section.pack(fill="x", padx=14, pady=(2, 8))
        collapse = Collapsible(section, "进阶参数", "采样策略 / 批处理 / 线程", open_=True)
        collapse.pack(fill="x", padx=12, pady=10)
        form = tk.Frame(collapse.body, bg=COLORS["panel"])
        form.pack(fill="x", padx=2, pady=(0, 8))
        for col in (0, 1):
            form.grid_columnconfigure(col, weight=1, uniform="form")

        sampling_box = self._field(form, 0, 0, "采样策略", None)
        self.sampling_combo = ttk.Combobox(
            sampling_box, textvariable=self.sampling_var, state="readonly", width=32,
            values=["default", "mirostat", "dry"], font=("TkDefaultFont", 9),
        )
        self.sampling_combo.pack(fill="x")
        label(sampling_box, "Mirostat 会覆盖 Top-K / Top-P / Typical。",
              size=8, color="muted2").pack(anchor="w", pady=(4, 0))

        threads_box = self._field(form, 0, 1, "CPU 线程  -t", None)
        self._spin(threads_box, self.threads_var, 0, 512, 1)

        batch_box = self._field(form, 1, 0, "Batch size  -b", self.batch_hint_var)
        self._spin(batch_box, self.batch_var, 1, 1_000_000, 64)

        ubatch_box = self._field(form, 1, 1, "UBatch size  -ub", self.ubatch_hint_var)
        self._spin(ubatch_box, self.ubatch_var, 1, 1_000_000, 32)

        alias_box = self._field(
            form, 2, 0, "API 模型名  --alias", self.alias_hint_var
        )
        alias_entry = entry(alias_box, self.alias_var, width=24)
        alias_entry.pack(fill="x")
        alias_entry.bind("<FocusOut>", lambda _e: self._schedule_refresh())

        port_box = self._field(form, 2, 1, "服务端口  --port", self.port_hint_var)
        self.port_entry = entry(port_box, self.port_var, width=12)
        self.port_entry.pack(fill="x")
        self.port_entry.bind("<FocusOut>", lambda _e: self._schedule_refresh())
        self.port_entry.bind("<Return>", lambda _e: self._schedule_refresh())

    def _build_expert(self, parent) -> None:
        section = tk.Frame(parent, bg=COLORS["panel"])
        section.pack(fill="x", padx=14, pady=(0, 14))
        collapse = Collapsible(section, "专家参数", "完整 flag，默认折叠", open_=False)
        collapse.pack(fill="x", padx=12, pady=10)
        form = tk.Frame(collapse.body, bg=COLORS["panel"])
        form.pack(fill="x", padx=2, pady=(0, 8))
        for col in (0, 1):
            form.grid_columnconfigure(col, weight=1, uniform="form")

        specs = [
            ("Top-K", self.top_k_var, "-1"),
            ("Min-P", self.min_p_var, "0.05"),
            ("Typical", self.typical_var, "1.0"),
            ("Presence penalty", self.presence_var, "0.0"),
            ("Frequency penalty", self.frequency_var, "0.0"),
            ("Mirostat LR", self.mirostat_lr_var, "0.1"),
            ("Mirostat Ent", self.mirostat_ent_var, "5.0"),
        ]
        for i, (name, var, _hint) in enumerate(specs):
            box = self._field(form, i // 2, i % 2, name, None)
            entry(box, var, width=16).pack(fill="x")

        ts_box = self._field(form, len(specs) // 2, len(specs) % 2,
                             "Tensor split", self.tensor_hint_var)
        entry(ts_box, self.tensor_split_var, width=16).pack(fill="x")

        check_row = tk.Frame(form, bg=COLORS["panel"])
        check_row.grid(row=(len(specs) // 2) + 1, column=0, columnspan=2, sticky="ew", pady=4)
        checkbutton(check_row, "禁用 mmap  --load-mode none", self.no_mmap_var).pack(
            side="left", padx=(0, 18)
        )
        checkbutton(check_row, "锁定内存  --load-mode mmap+mlock", self.mlock_var).pack(
            side="left"
        )
        label(
            form,
            "新版以 --load-mode 取代 --no-mmap / --mlock；锁定内存与“省内存”目标冲突，默认关闭。",
            size=8, color="muted2",
        ).grid(row=(len(specs) // 2) + 2, column=0, columnspan=2, sticky="w")

    # ------------------------------------------------------------------
    # 右侧卡片
    # ------------------------------------------------------------------
    def _build_hardware_card(self, parent) -> None:
        card = Card(parent, "硬件概览", "自动检测")
        card.pack(fill="x", padx=(0, 12), pady=(10, 0))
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
        label(card.body, "", size=8, color="muted2", wraplength=390, justify="left").pack(
            anchor="w"
        )
        card.body.winfo_children()[-1].configure(textvariable=self.model_meta_var)
        self.hw_note_label = label(
            card.body, "", size=8, color="muted2", wraplength=390, justify="left"
        )
        self.hw_note_label.pack(anchor="w", pady=(4, 0))

    def _build_estimate_card(self, parent) -> None:
        card = Card(parent, "本工具配置估算", "权重 + KV × 并发 + overhead")
        card.pack(fill="x", padx=(0, 12), pady=(10, 0))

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
            card.body, text="", font=("TkDefaultFont", 8),
            bg=COLORS["accent_bg"], fg="#cfe0ff", anchor="w", justify="left",
            padx=8, pady=5, wraplength=390,
        )
        self.rec_line.pack(fill="x", pady=(4, 0))
        self.rec_line.configure(textvariable=self.rec_line_var)
        self._tip(
            self.rec_line,
            "在 92% 显存预算内建议的 -ngl；括号内为推荐区间。",
        )

    def _build_policy_card(self, parent) -> None:
        card = Card(parent, "省内存推荐", "MemoryPolicyEngine")
        card.pack(fill="x", padx=(0, 12), pady=(10, 0))
        self.policy_label = tk.Label(
            card.body, text="", font=("TkDefaultFont", 8), bg=COLORS["ok_bg"],
            fg="#a7f3d0", anchor="w", justify="left", padx=9, pady=7, wraplength=380,
        )
        self.policy_label.pack(fill="x")
        self.policy_label.configure(textvariable=self.policy_var)
        self._tip(
            self.policy_label,
            "根据目标模式生成的参数调整建议；不会自动修改参数，需点“一键应用推荐”。",
        )
        self.policy_steps = label(
            card.body, "", size=8, color="muted2", wraplength=390, justify="left"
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
        card.pack(fill="x", padx=(0, 12), pady=(10, 0))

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

        hint = label(card.body, "", size=8, color="muted2", wraplength=390, justify="left")
        hint.pack(fill="x", pady=(6, 0))
        hint.configure(textvariable=self.compare_hint_var)

        hint = label(card.body, "", size=8, color="muted2", wraplength=390, justify="left")
        hint.pack(fill="x", pady=(6, 0))
        hint.configure(textvariable=self.compare_hint_var)

    def _build_validation_card(self, parent) -> None:
        card = Card(parent, "配置校验", "启动前静态检查")
        card.pack(fill="x", padx=(0, 12), pady=(10, 0))
        hint = label(
            card.body,
            "danger = 阻断启动；warn = 仅提示；ok = 未发现已知冲突。",
            size=8, color="muted2", wraplength=390, justify="left",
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
        card.pack(fill="x", padx=(0, 12), pady=(10, 0))
        head = tk.Frame(card.body, bg=COLORS["panel"])
        head.pack(fill="x")
        label(head, "预览与实际 Popen 使用同一 argv", size=8, color="muted2").pack(side="left")
        self._btn(head, "复制", self._copy_command, small=True).pack(side="right")

        self.cmd_text = tk.Text(
            card.body, height=5, bg="#0a0d12", fg="#cfe0ff", relief="flat",
            bd=0, highlightthickness=1, highlightbackground=COLORS["border"],
            font=("Consolas", 8), wrap="word", padx=8, pady=6,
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
            card.body, "", size=8, color="ok", wraplength=390, justify="left"
        )
        self.release_label.configure(textvariable=self.release_var)
        self._tip(
            self.release_label,
            "停止后对比启动前基线：GPU 显存与主要 RSS 是否回到 ±5%。",
        )

    def _build_benchmark_card(self, parent) -> None:
        card = Card(parent, "基准对比")
        card.pack(fill="x", padx=(0, 12), pady=(10, 14))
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

        hint = label(card.body, "", size=8, color="muted2", wraplength=390, justify="left")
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
        section = tk.Frame(parent, bg=COLORS["panel"])
        section.pack(fill="x", padx=14, pady=(12, 10))
        head = tk.Frame(section, bg=COLORS["panel"])
        head.pack(fill="x", padx=14, pady=(12, 8))
        label(head, title, size=10, bold=True).pack(side="left")
        label(head, hint, size=8, color="muted").pack(side="right")
        return section

    def _field(self, parent, row, col, text, hint_var):
        box = tk.Frame(parent, bg=COLORS["panel"])
        box.grid(row=row, column=col, sticky="ew",
                 padx=(0 if col == 0 else 8, 0), pady=(0, 10))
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
            parent, textvariable=var, font=("Consolas", 8), fg="#cdd6e4",
            bg=COLORS["panel3"], padx=7, pady=2, highlightthickness=1,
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
        vars_to_watch = [
            self.ctx_var, self.kv_var, self.np_var, self.flash_var,
            self.temp_var, self.top_p_var, self.repeat_var, self.sampling_var,
            self.threads_var, self.batch_var, self.ubatch_var, self.top_k_var,
            self.min_p_var, self.typical_var, self.presence_var, self.frequency_var,
            self.mirostat_lr_var, self.mirostat_ent_var, self.tensor_split_var,
            self.no_mmap_var, self.mlock_var, self.ngl_var,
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
        cfg.flash_attn = bool(self.flash_var.get())
        try:
            cfg.parallel = max(1, int(self.np_var.get()))
        except ValueError:
            cfg.parallel = 1
        cfg.temp = round(self.temp_var.get(), 2)
        cfg.top_p = round(self.top_p_var.get(), 2)
        cfg.repeat_penalty = round(self.repeat_var.get(), 2)
        cfg.sampling = self.sampling_var.get() or "default"
        cfg.threads = max(0, self._to_int(self.threads_var, cfg.threads))
        cfg.batch_size = max(1, self._to_int(self.batch_var, cfg.batch_size))
        cfg.ubatch_size = max(1, self._to_int(self.ubatch_var, cfg.ubatch_size))
        cfg.top_k = self._to_int(self.top_k_var, cfg.top_k)
        cfg.min_p = self._to_float(self.min_p_var, cfg.min_p)
        cfg.typical = self._to_float(self.typical_var, cfg.typical)
        cfg.presence_penalty = self._to_float(self.presence_var, cfg.presence_penalty)
        cfg.frequency_penalty = self._to_float(self.frequency_var, cfg.frequency_penalty)
        cfg.mirostat_lr = self._to_float(self.mirostat_lr_var, cfg.mirostat_lr)
        cfg.mirostat_ent = self._to_float(self.mirostat_ent_var, cfg.mirostat_ent)
        cfg.tensor_split = self.tensor_split_var.get().strip()
        cfg.no_mmap = bool(self.no_mmap_var.get())
        cfg.mlock = bool(self.mlock_var.get())
        cfg.alias = self.alias_var.get().strip()
        cfg.port = self._to_int(self.port_var, cfg.port)
        cfg.model_path = self.model_var.get().strip()

    def _sync_vars_from_config(self) -> None:
        cfg = self.service.config
        self._suspend = True
        try:
            self.model_var.set(cfg.model_path)
            self.alias_var.set(cfg.alias)
            self.port_var.set(str(cfg.port))
            self.ctx_var.set(str(cfg.ctx_size))
            self.ngl_var.set(cfg.ngl)
            self.kv_var.set(cfg.cache_type_k)
            self.np_var.set(str(cfg.parallel))
            self.flash_var.set(cfg.flash_attn)
            self.temp_var.set(cfg.temp)
            self.top_p_var.set(cfg.top_p)
            self.repeat_var.set(cfg.repeat_penalty)
            self.sampling_var.set(cfg.sampling)
            self.threads_var.set(str(cfg.threads))
            self.batch_var.set(str(cfg.batch_size))
            self.ubatch_var.set(str(cfg.ubatch_size))
            self.top_k_var.set(str(cfg.top_k))
            self.min_p_var.set(str(cfg.min_p))
            self.typical_var.set(str(cfg.typical))
            self.presence_var.set(str(cfg.presence_penalty))
            self.frequency_var.set(str(cfg.frequency_penalty))
            self.mirostat_lr_var.set(str(cfg.mirostat_lr))
            self.mirostat_ent_var.set(str(cfg.mirostat_ent))
            self.tensor_split_var.set(cfg.tensor_split)
            self.no_mmap_var.set(cfg.no_mmap)
            self.mlock_var.set(cfg.mlock)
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
            self.ngl_hint_var.set(f"模型共 {state.model.layers} 层；右侧给出推荐区间。")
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
            f"{hw.cpu_cores} 核" + (f" · {hw.cpu_name[:32]}" if hw.cpu_name else "")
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
            self.policy_label.configure(bg=COLORS["danger_bg"], fg="#fca5a5")
        elif policy.quality_risk == "low":
            self.policy_label.configure(bg=COLORS["ok_bg"], fg="#a7f3d0")
        else:
            self.policy_label.configure(bg=COLORS["accent_bg"], fg="#cfe0ff")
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
                wraplength=360, padx=7, pady=5,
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
        self.status_var.set(f"● {process_state.label}")
        self.status_label.configure(fg=color)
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
        tail = self.service.process.tail_log(200) or "暂无日志（尚未启动过）。"
        top = tk.Toplevel(self.root)
        top.title("llama-server 日志")
        top.geometry("860x560")
        top.configure(bg=COLORS["bg"])
        text = tk.Text(top, bg="#0a0d12", fg="#cfe0ff", insertbackground=COLORS["text"],
                       relief="flat", font=("Consolas", 9), wrap="word", padx=10, pady=8)
        text.pack(fill="both", expand=True, padx=10, pady=10)
        text.insert("1.0", tail)
        text.configure(state="disabled")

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
