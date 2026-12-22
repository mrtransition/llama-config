# llama-config 方案 v0.2

> 历史设计文档（v0.2）：文中 Ollama 对比内容已于 v0.7 移除，本文仅作归档参考；当前功能与用法以 README 和实操指南为准。

**目标（一等约束，贯穿全文）** ：可视化配置 llama.cpp，在同条件基准下使 `llama-server` 相比 Ollama 默认运行方式具有更低或可控的峰值内存/显存占用、不劣化的延迟与吞吐；在内存受限场景中提供可运行更大模型或更长上下文的配置能力。


## 1. 重新界定问题：Ollama 默认方式的内存与效率从何而来

Ollama 本身调用 `llama-server`，因此“比 Ollama 更省”不能靠换引擎实现，只能靠 **Ollama 默认配置中未被优化的显式杠杆**。受控对比研究显示，在相同 GGUF 文件、相同温度与种子条件下，llama.cpp b10507 的解码速度比 Ollama 0.32.1 快 2–6%（dense 模型），但差距随 Ollama 版本更新而波动。这说明 **效率优势主要来自配置，而非引擎本身**。

Ollama 默认方式的内存与效率特征可归纳为：

| 维度 | Ollama 默认行为 | 对本工具的含义 |
|---|---|---|
| 模型加载 | 按需加载，`keep_alive` 默认 5 分钟后卸载；常驻时模型驻留内存 | 工具应提供**显式常驻/按需策略**，默认偏向“用完即释放”或“可配置的常驻窗口” |
| 上下文长度 | 按显存自动分档（4k / 32k / 256k 等），或默认 2048/4096 | 工具应**显式展示当前 ctx**，而不是让用户接受一个不可见的自动分档 |
| 并发槽位 | `-c = num_ctx × OLLAMA_NUM_PARALLEL`，每个 slot 复制 KV cache | 工具默认 **单并发**，将并行槽位作为进阶层显式开启 |
| KV cache | 默认 `f16`；可用 `OLLAMA_KV_CACHE_TYPE=q8_0` 等降精度 | 工具应将 **KV 量化作为一等省内存杠杆**，附质量说明 |
| Flash Attention | 可用 `OLLAMA_FLASH_ATTENTION=1` 开启 | 工具应默认开启并做兼容性校验 |
| 量化 | 默认多为 `Q4_K_M` | 工具不改变模型文件，但应在估算中准确反映权重体积 |
| 批处理 | 默认 `-b 2048 / -ub 512`（llama-server 默认） | 工具应暴露 `batch-size` / `ubatch-size`，并提示其对峰值内存的影响 |

**核心判断：** Ollama 的“不省”不在于引擎，而在于 **默认值面向开发者体验而非内存最优化**——自动分档的 ctx、`keep_alive` 常驻、KV 默认 f16、并发槽位隐含的 KV 倍增，都是本工具可以显式化并给出更省选项的地方。llama.cpp 侧的 `q8_0` KV cache 可将 KV 内存减半且质量影响可忽略，`q4_0` 可减少约 72% 但质量损失更明显；Flash Attention 是 V cache 量化的前提，并降低 compute buffer。


## 2. 目标的可度量定义与基准协议

### 2.1 同条件基准的必要约束

任何“更省/更高效”的声明都必须满足以下控制变量，否则差异可能来自量化或上下文差异而非配置：

- **同一 GGUF 文件**，SHA256 校验一致
- **同一硬件与驱动**，同一后端（CUDA / Metal / ROCm）
- **同一上下文长度**与**同一并发数**
- **同一采样参数**（温度、Top-P、重复惩罚、种子）
- **冷启动与热启动分开统计**；Ollama 基线记录版本、模型 digest、`keep_alive` 设置
- **质量护栏**：不更换权重；KV 量化默认关闭，启用时提示质量风险

### 2.2 指标定义

| 类别 | 指标 | 采集方式 |
|---|---|---|
| 内存 | GPU 显存峰值 | `nvidia-smi` / Metal / ROCm 对应查询 |
| 内存 | 进程 RSS 峰值 | 采样 `psutil` 或 `/proc/<pid>/status` |
| 内存 | KV cache 估算与实测 | 估算层输出 + 运行时日志核对 |
| 内存 | 停止后资源是否回到基线 | 停止后二次采样，与启动前对比 |
| 效率 | TTFT（首 token 延迟） | 固定 prompt 集，冷启动与热启动分别统计 |
| 效率 | 生成吞吐（tokens/s） | 固定生成长度，多次取中位数 |
| 效率 | 启动到可服务时间 | 从 `Popen` 到 `/health` 就绪 |

### 2.3 验收阈值（需基线实测校准后固化）

建议初版阈值：

| 指标 | 阈值 | 说明 |
|---|---|---|
| GPU 显存峰值或 RSS 峰值 | **降低 ≥ 20%**，或同等内存下可运行更大 ctx/模型 | 主要来自 KV 量化 + 单并发 + 显式 ctx |
| 生成吞吐 | **≥ Ollama 默认的 95%** | llama.cpp 在同条件下解码快 2–6%，配置得当不应劣化 |
| TTFT | **劣化 ≤ 10%** | 避免为省内存过度牺牲预填充速度 |
| 停止后资源释放 | GPU 显存与主要 RSS 回到基线 ± 5% | 进程清理是硬要求 |
| 内存受限场景 | 至少 1 个场景本工具可运行而 Ollama 默认 OOM 或降级 | 如 8GB 显存跑 32k ctx + q8_0 KV |

**质量护栏**：在固定 prompt 集上做输出一致性抽检；KV `q4_0` 标注“质量可能明显变化”，默认不启用。


## 3. 省内存与高效的核心杠杆（工具必须显式化的参数）

下表是工具**真正产生目标价值**的参数集合，优先级高于“完整 flag 列表”：

| 杠杆 | 默认策略 | 对内存/效率的作用 | 工具能力 |
|---|---|---|---|
| `--ctx-size` | **显式值，不自动分档**；默认按模型训练上限与显存估算取合理值 | 直接决定 KV 大小 | 估算 + 超上限校验 + 用户可见当前 ctx |
| KV cache `-ctk/-ctv` | **默认 `q8_0`**（可关闭恢复 f16） | q8_0 约减半 KV，质量影响可忽略；q4_0 约减 72% 但质量损失更明显 | 估算 + 质量提示 + 可关闭 |
| `--flash-attn` | **默认开启**，不兼容时降级并提示 | 降低 compute buffer，V cache 量化的前提 | 兼容性校验 |
| 并发槽位 `-np` | **默认 1** | 每增加一个 slot 复制一份 KV；Ollama 默认可能多 slot | 进阶层暴露，估算槽位倍增效应 |
| `--ngl` | 硬件感知推荐区间 | 控制权重与 KV 的 GPU/CPU 分布 | 显存估算 + FULL_GPU/HYBRID/OOM 分类 |
| `-b` / `-ub` | 默认 `2048 / 512`，标注“峰值内存敏感” | ubatch 线性影响 CPU compute buffer 和瞬时显存 | 进阶层暴露 + 估算影响提示 |
| 常驻策略 | **显式启动/停止**；退出清理 | 避免后台占显存；对标 Ollama `keep_alive` | 进程状态机 + 退出释放校验 |
| `--load-mode`（旧 `--no-mmap` / `--mlock`） | 默认 mmap；`mlock` 默认关闭 | `mlock` 将模型永久钉在物理 RAM，与“省内存”目标冲突；`none` 绕过 page cache 换稳定峰值 | 专家层暴露，附行为说明；按 `--help` 自动兼容新旧版本 |

**默认策略的设计原则：** 任何省内存选项如果**不引入质量风险**（q8_0 KV、flash-attn、单并发、显式 ctx），默认启用；如果**可能影响质量或兼容性**（q4_0 KV、激进 ctx 压缩），默认关闭但在 UI 中高亮推荐并说明代价。


## 4. 功能需求（重排优先级，以目标为导向）

| 编号 | 需求 | 优先级 | 验收要点 |
|---|---|---|---|
| FR-01 | 分层参数界面：常用 / 进阶 / 专家 | P0 | 常用层包含 ctx、ngl、KV 精度、flash-attn、并发槽位；专家层默认折叠 |
| FR-02 | 命令行实时预览与 argv 一致性 | P0 | 预览命令与实际 `Popen` 使用同一 argv 列表，`shlex.join` 展示 |
| FR-03 | 硬件检测 + 显存估算 + `-ngl` 推荐 | P0 | 输出 FULL_GPU / HYBRID / OOM；推荐区间有解释 |
| FR-04 | 参数冲突校验与启动前阻断 | P0 | `danger` 默认阻断启动，可显式覆盖；Mirostat 覆盖、ctx 超限、ngl 超层数、tensor-split 不匹配 |
| FR-05 | 进程启动/停止与资源释放 | P0 | 显式启动；停止后 GPU 显存与 RSS 回到基线；退出清理 |
| FR-06 | 预设保存/加载（完整 LaunchConfig） | P0 | 保存全部字段，含专家参数；TOML schema 版本化 |
| FR-07 | 基准对比模式 | P1 | 固定 prompt 集，采集显存/RSS/TTFT/tokens/s，输出与 Ollama 基线的对比表 |
| FR-08 | 省内存策略推荐 | P1 | 根据硬件与模型给出“推荐省内存配置”一键应用，并标注质量风险 |
| FR-09 | 预设导入/导出 | P2 | JSON/TOML 开放格式 |
| FR-10 | 硬件指纹匹配预设 | P2 | 当前硬件匹配最接近的预设并提示 |


## 5. 架构与新增模块

在 v0.1 的分层架构上，**新增三个直接服务于目标的模块**：

```
UI 层（Tkinter + ttk）
  配置面板 / 硬件卡片 / 估算卡片 / 校验列表 / 命令预览 / 进程控制 / 基准报告
        │
Core 层（无 GUI 依赖）
  ParameterRegistry / HardwareDetector / VramEstimator
  Validator / CommandBuilder / PresetStore / ProcessManager
  ┌─────────────────────────────────────────────┐
  │ BenchmarkHarness   ← 新增：基准采集与对比     │
  │ MemoryPolicyEngine ← 新增：省内存策略推荐     │
  │ ResourceGuard      ← 新增：启动前超限警告     │
  └─────────────────────────────────────────────┘
        │
Adapters
  HelpParser / VramFitAdapter / GpuProbe / OllamaBaselineRecorder（可选）
```

### 5.1 `BenchmarkHarness`

职责：在固定条件下采集本工具配置与 Ollama 基线的指标，输出可复现的对比报告。

```python
class BenchmarkHarness:
    def run(self, config: LaunchConfig, prompts: list[str],
            max_tokens: int, cold_start: bool) -> BenchmarkResult: ...
    def compare_with_baseline(self, result: BenchmarkResult,
                              baseline: BenchmarkResult) -> ComparisonReport: ...
```

采集项：GPU 显存峰值、RSS 峰值、TTFT、tokens/s、启动时间。报告以表格输出，附带模型 SHA256、Ollama 版本、配置摘要，确保可复现。

### 5.2 `MemoryPolicyEngine`

职责：根据硬件与模型，生成“省内存优先”的推荐配置，并解释每一项选择的代价。

```python
class MemoryPolicyEngine:
    def recommend(self, model: ModelInfo, hw: HardwareProfile,
                  goal: str = "memory") -> PolicyRecommendation: ...
```

推荐逻辑示例：

- 若 `gpu_total(f16 KV, 单并发) > VRAM` → 推荐 `q8_0 KV`，标注“质量影响可忽略”。
- 若仍超限 → 推荐降低 `ctx` 或 `ngl`，并给出“同等显存下可运行的 ctx 上限”。
- 若模型权重本身超过可用内存 → 提示“该模型在当前硬件上无法以可接受速度运行”。
- 若用户选择 `q4_0 KV` → 高亮“质量可能明显变化，仅在极端显存受限时使用”。

### 5.3 `ResourceGuard`

职责：启动前检查估算峰值是否超过 VRAM/RAM 安全阈值；运行中可选采样峰值；停止后校验释放。

```python
class ResourceGuard:
    def preflight(self, est: EstimateResult, hw: HardwareProfile) -> GuardResult: ...
    def verify_release(self, baseline: ResourceSnapshot) -> ReleaseReport: ...
```

### 5.4 GGUF 元数据读取（关闭 v0.1 审计 A2）

`ModelInfo` 的 `layers`、`quant`、`ctx_max`、`weight_gb`、`kv_per_1k_gb` 不能靠猜。实现策略：

- 优先使用 `gguf` Python 库（可选依赖）读取元数据。
- 不可用时用标准库 `struct` 解析 GGUF header 的关键字段（`general.architecture`、`*.block_count`、`*.context_length`）。
- 解析失败时进入“估算模式”：允许用户手工输入层数与 ctx 上限，UI 标注“元数据未解析，推荐仅基于粗略估算”。

### 5.5 进程管理（关闭 v0.1 审计 A4）

- `stdout` / `stderr` 重定向到日志文件或独立读线程，**不使用无人消费的 PIPE**。
- `stop`：`terminate` → 超时 `kill` → `wait`。
- 状态机：`IDLE → STARTING → RUNNING → STOPPING → IDLE`，UI 与 `ResourceGuard` 以此为准。
- `atexit` 注册清理；Windows 使用 `terminate()` / `kill()`，不依赖 POSIX 信号。
- 启动失败时从日志尾部提取错误摘要展示到 UI。


## 6. 预设 Schema（完整覆盖，关闭 v0.1 审计 A5）

预设必须保存**全部可配置字段**，而非常用字段子集：

```toml
schema_version = 1

[models."qwen2.5-coder-7b-q4_k_m".profiles."memory-tight-laptop"]
ctx-size = 4096
ngl = 20
temp = 0.70
top-p = 0.90
repeat-penalty = 1.10
sampling = "default"
cache-type-k = "q8_0"
cache-type-v = "q8_0"
flash-attn = true
parallel = 1
batch-size = 2048
ubatch-size = 512
threads = 6
no-mmap = false
mlock = false
# 专家参数同样持久化
top-k = 40
min-p = 0.05
typical = 1.0
presence-penalty = 0.0
frequency-penalty = 0.0
```

规则：保存前做 schema 校验；解析失败保留上一份可用配置；表名统一加引号；原子替换写入。


## 7. 界面调整（相对 v0.1 模拟）

右侧状态区新增/强化三块内容，直接服务于目标：

1. **“省内存配置”推荐卡片**：显示 `MemoryPolicyEngine` 的推荐（如“建议 q8_0 KV + 单并发，预计显存从 10.2 GB 降至 7.4 GB”），一键应用。
2. **“当前 vs Ollama 基线”对比条**：若已采集基线，展示显存峰值、TTFT、tokens/s 的对比；未采集时提示“运行基准对比以生成”。
3. **资源释放状态**：停止后显示“GPU 显存已回到基线（0.2 GB）”。

左侧常用层调整：**KV cache 精度**从“进阶”提升到“常用”，**并发槽位**从“进阶”提升到“常用”（默认 1），因为这两项是省内存的主要杠杆。


## 8. 测试与验收计划

### 8.1 单元测试（新增目标相关）

- `MemoryPolicyEngine`：不同显存/模型组合下推荐是否收敛到“可运行且不超限”。
- `BenchmarkHarness`：指标采集字段完整性、冷/热启动分离。
- `ResourceGuard`：preflight 阻断条件、release 校验逻辑。
- GGUF header 解析：真实 GGUF 文件的关键字段提取，以及损坏文件的 fallback。

### 8.2 集成/基准测试

- 在至少 **2 个模型、2 种 ctx、2 种 KV 精度**下完成本工具 vs Ollama 基线的对比，输出对比表。
- 至少 **1 个内存受限场景**（如 8GB 显存 + 32k ctx）证明本工具可运行而 Ollama 默认不可运行。
- 使用假进程脚本验证 `ProcessManager` 状态机与日志消费；使用真实 `llama-server` 跑一次冒烟。

### 8.3 手动验收

- 跨平台（Windows / macOS / Linux）各完成一次“选模型 → 应用省内存推荐 → 查看估算 → 启动 → 基准采集 → 停止 → 确认显存释放”。
- 手工编辑 TOML 制造语法错误，确认不崩溃且保留上一份配置。


## 9. 开发计划（按目标重新排序）

| 里程碑 | 内容 | 周期 |
|---|---|---|
| **M0 目标骨架** | GGUF 元数据读取、`VramEstimator`、`MemoryPolicyEngine` 原型、`CommandBuilder`、TOML schema 完整化 | 1.5 周 |
| **M1 省内存闭环** | 分层 UI（含 KV 精度/并发槽位提升到常用层）、估算卡片、推荐卡片、校验与阻断、进程启动/停止与释放校验 | 2 周 |
| **M2 可验证** | `BenchmarkHarness`、`ResourceGuard` 运行中采样、Ollama 基线记录、对比报告 UI | 1.5 周 |
| **M3 健壮性** | 跨平台进程清理、`--help` fallback、AMD/Intel 降级提示、预设导入/导出 | 1 周 |


## 10. 主要风险与应对

| 风险 | 应对 |
|---|---|
| Ollama 默认值随版本变化，基线漂移 | 基准记录 Ollama 版本 + digest；对比报告附带版本戳 |
| KV `q8_0` 在部分模型/后端上有兼容性问题 | `Validator` 检查 flash-attn 与 KV 量化的联合启用；不兼容时降级 f16 并提示 |
| 显存估算偏差导致推荐不可靠 | 估算标注“建议值”，以实测峰值为准；`BenchmarkHarness` 可回写实测数据校准 |
| `--mlock` 被误用导致 RAM 钉死 | 专家层默认关闭，启用时弹出说明“与省内存目标冲突” |
| 用户为省内存启用 `q4_0 KV` 后质量下降 | 默认关闭；启用时红色质量警示；基准报告不将 q4_0 的吞吐优势作为“效率达标”依据 |


**总结：** 这份方案把“省内存、高效”从附带效果变成了**配置杠杆的显式化 + 可度量基准 + 默认策略设计**三件事。工具不承诺引擎比 Ollama 更快，而是在相同模型和硬件下，通过 **显式 ctx、q8_0 KV、单并发、flash-attn、按需释放** 这些 Ollama 默认不替你做的选择，换取更低或可控的峰值内存，并用基准对比证明吞吐和延迟没有因此劣化。