# llama-config v0.2 实操指南

本文档面向第一次使用 `llama-config` 的用户，按“安装 → 选模型 → 调参数 → 启动 → 基准 → 停服”的顺序给出可照做的步骤，并解释每一步在验证什么。

> 核心目标：在**同一 GGUF、同一硬件、同一上下文**下，通过显式 ctx、q8_0 KV、单并发、Flash Attention、按需启停，让 `llama-server` 的峰值显存更低或可控，同时吞吐 / TTFT 不明显劣化。

---

## 1. 前置条件

| 项目 | 要求 |
|---|---|
| Python | 3.11 及以上（需要 `tomllib`） |
| 图形环境 | Tkinter（Windows 官方 Python 安装包默认自带） |
| llama.cpp | `llama-server` 在 `PATH` 中，或准备好完整路径 |
| 模型 | 本地 `.gguf` 文件 |
| GPU（可选） | NVIDIA（`nvidia-smi`）、AMD（`rocm-smi`）或 Apple Metal |
| Ollama（可选） | 需要生成 Ollama 基线时使用，默认地址 `127.0.0.1:11434` |

先确认 `llama-server` 可用：

```powershell
llama-server --version
llama-server --help | Select-String "flash-attn"
```

如果命令不存在，把 llama.cpp 的发行目录加入 `PATH`，或在预设里填写完整 `server-path`（见第 10 节）。

---

## 2. 安装与启动

在项目根目录执行：

```bash
python -m llama_config
```

或安装为命令：

```bash
pip install -e .
llama-config
```

无 GUI 的环境可以先做自检：

```bash
python -m llama_config --check
```

自检会输出 GPU、VRAM、RAM、CPU 核心数、`llama-server` 路径和预设文件位置。

如果想要更准确的进程 RSS 采样：

```bash
pip install -e ".[perf]"
```

---

## 3. 第一次使用：5 分钟跑通闭环

### 步骤 1：检测硬件

点击右上角 **检测硬件**。右侧“硬件概览”会显示：

- GPU 名称与后端（CUDA / ROCm / Metal / CPU）
- 显存总量
- 系统内存
- CPU 核心数

如果没有检测到计算后端，但系统有显示适配器，界面会显示适配器名称并提示“按 CPU 后端估算”。

### 步骤 2：选择模型

在“常用配置”顶部：

1. 下拉框最前面是**最近使用过的模型**，重新打开程序会自动恢复上次的选择。
2. 之后会扫描这些目录中的 `.gguf`：
   - 环境变量 `LLAMA_MODELS`
   - `~/models`
   - `~/.cache/llama.cpp`
   - 当前工作目录
3. 也可以点击 **浏览…** 选择任意位置。
4. 也可以直接把完整路径粘贴到输入框后按回车。

加载后会自动：

- 读取 GGUF 元数据（层数、训练 ctx 上限、KV 头数、量化类型）
- 把 ctx 设为 `min(训练上限, 32768)`
- 把 `-ngl` 设为“当前显存估算下能全量驻留的最大层数”
- 自动填入“API 模型名”（`--alias`）：普通 GGUF 用文件名；Ollama 的 `blobs/sha256-…` 会去本地 `manifests` 里还原成 `模型名:tag`
- 刷新显存估算、推荐、校验和命令预览

如果模型显示“元数据未解析”，说明 GGUF header 缺少关键字段，估算会变粗，但工具仍可运行；优先使用官方或 llama.cpp 正常转换出的 GGUF。

### 步骤 3：选择目标模式

右上角“目标模式”：

| 模式 | 行为 |
|---|---|
| 省内存优先 | KV 默认推荐 q8_0；并发降到 1；超限时优先降 ngl / ctx |
| 均衡 | 超限时才建议 q8_0；保留更多速度取向 |
| 质量优先 | 保持 f16 KV，优先通过降 ngl / ctx 解决超限 |

目标模式只影响右侧“省内存推荐”的生成，**不会自动改你的参数**。确认推荐后点击 **一键应用推荐** 才会生效。

### 步骤 4：看估算和校验

右侧三个关键卡片：

1. **本工具配置估算**：权重 GPU、KV GPU（含并发）、GPU 总估算、CPU 权重，以及 `FULL_GPU / HYBRID / OOM`。
2. **省内存推荐**：预计显存从多少降到多少，以及每一步的代价。
3. **配置校验**：`danger` 会阻断启动（可显式覆盖），`warn` 只提示。

估算公式：

```
weight_gpu = 模型体积 × ngl / 总层数
kv_total   = ctx/1024 × 每 1k token KV × KV 精度系数 × 并发数
kv_gpu     = kv_total × ngl / 总层数
overhead   = flash-attn 开启 ? 0.22 GB : 0.35 GB
gpu_total  = weight_gpu + kv_gpu + overhead
```

KV 精度系数：`f16 = 1.0`、`q8_0 = 0.5`、`q4_0 = 0.25`。

推荐 `-ngl` 的判定预算是显存的 **92%**，给驱动和临时 buffer 留余量。

### 步骤 5：启动

点击 **启动 llama-server**。

- 启动前会做资源预检；存在 `danger` 或预检不通过时，会弹窗要求确认“强制启动”。
- 实际 `Popen` 使用与“命令行预览”完全相同的 argv。
- 日志写入 `~/.llama-config/logs/`。
- 健康检查访问 `http://127.0.0.1:8080/health`，通过后状态变为“运行中”。

启动后按钮状态会变化，状态栏显示 PID 和地址。若启动失败，会弹出日志尾部的错误摘要，也可以点 **查看日志**。

### 步骤 6：停止并确认资源释放

点击 **停止**：

1. 先 `terminate`
2. 10 秒未退出则 `kill`
3. 对比启动前基线，显示 GPU 显存 / RSS 是否回到基线

正常会看到类似：

```
GPU 显存已回到基线（当前 0.20 GB，基线 0.20 GB）。RSS 已释放（回收 4.80 GB）。
```

如果显存仍高于基线，先检查是否有残留 `llama-server` 进程。

---

## 4. 参数怎么调

### 4.1 常用层

| 参数 | 默认 | 说明 |
|---|---|---|
| 上下文 `--ctx-size` | `min(训练上限, 32768)` | 直接决定 KV 大小；不要依赖“自动分档” |
| `-ngl` | 估算推荐值 | 越大越多层上 GPU；超出层数无效 |
| KV 精度 `-ctk / -ctv` | `q8_0` | 显存约减半，质量影响可忽略；必须开 Flash Attention |
| 并发 `-np` | `1` | 每个 slot 复制一份 KV；默认单请求 |
| Flash Attention | 开（生成 `--flash-attn on`） | 降低 compute buffer，是 V cache 量化的前提 |
| 温度 / Top-P / 重复惩罚 | 0.70 / 0.95 / 1.05 | 普通采样参数 |

### 4.2 进阶层

| 参数 | 默认 | 说明 |
|---|---|---|
| 采样策略 | default | `mirostat` 会覆盖 Top-K / Top-P / Typical；`dry` 使用 DRY 重复抑制 |
| CPU 线程 `-t` | 0（自动） | 建议设为物理核心数，不要超过逻辑核心数太多 |
| API 模型名 `--alias` | 自动填模型名 | 对外 `/v1/models` 的 `id`；留空会回退成完整模型路径 |
| 服务端口 `--port` | 8080 | 启动前会预检端口占用；运行中不可修改 |
| `-b` | 2048 | 峰值内存敏感；越大吞吐越高、瞬时内存越高 |
| `-ub` | 512 | 线性影响 CPU compute buffer 与瞬时显存 |

> **关于 `--flash-attn` 的取值**：新版 llama.cpp 把 `--flash-attn` 改成了带可选值的参数
> `--flash-attn [on|off|auto]`（默认 `auto`）。只写裸 `--flash-attn` 会把后面的
> `-np` 当成它的取值，报 `unknown value for --flash-attn: '-np'`。
> 本工具会先读取 `llama-server --help`：如果该选项需要取值，就输出
> `--flash-attn on`；老版本仍是布尔开关时，才输出裸 `--flash-attn`。
> 手动敲命令时，`on` = 强制开启，`off` = 关闭，`auto` = 由后端自行决定。

### 4.3 专家层

- Top-K / Min-P / Typical / Presence / Frequency：完整采样控制。
- Mirostat LR / Ent：启用 Mirostat 时生效。
- Tensor split：多 GPU 分配，例如 `0.6,0.4`。
- `--no-mmap`：绕过 page cache，峰值更稳定但加载更慢。
- `--mlock`：把模型钉在物理 RAM，**与省内存目标冲突**，默认关闭。

### 4.4 默认策略的设计原则

- 不引入质量风险的优化默认开启：q8_0 KV、flash-attn、单并发、显式 ctx。
- 可能影响质量或兼容性的选项默认关闭并高亮提示：q4_0 KV、强压 ctx。
- 任何情况下都不更换权重文件。

### 4.5 对外 API 的模型名（`--alias`）

`llama-server` 的 OpenAI 兼容接口用 `model` 字段路由请求：

- 不传 `--alias` 时，`/v1/models` 返回的 `id` 是**模型文件路径或文件名**。直接指向 Ollama blob 时就是一长串 `sha256-…`，客户端很难写。
- 传 `--alias qwen2.5-coder:7b` 后，`/v1/models` 的 `id` 就是该名称，客户端请求体写 `"model": "qwen2.5-coder:7b"` 即可。
- 单模型模式下有些客户端不校验 `model` 字段，但规范做法是与 `/v1/models` 返回的 `id` 保持一致。

本工具的行为：

1. 选中模型后自动填 `--alias`；
2. 如果模型来自 Ollama 缓存（`.../models/blobs/sha256-<64 位十六进制>`），会扫描同级的
   `.../models/manifests/`，把 digest 还原成 `名称:tag`，例如 `qwen2.5-coder:7b`；
3. 找不到 manifest 时退回文件名（去掉 `.gguf`，空格换成 `-`）；
4. 字段留空则不传 `--alias`，校验卡片会提示“model id 会回退为模型路径”。

> Ollama blob 文件名只是内容哈希，**不能从 sha256 直接看出原始模型名**；原始名字只记录在
> `manifests` 里。也可以在 Ollama 服务可用时用 `ollama list` 或 `ollama ps` 核对。

启动后可这样验证：

```bash
curl http://127.0.0.1:8080/v1/models
```

返回中的 `id` 应当就是你设置的 `--alias`。

---

## 5. 常见场景配方

以下只是起点，最终以右侧估算和实测为准。

### 场景 A：8 GB 显存，7B Q4_K_M，32k ctx

| 参数 | 建议 |
|---|---|
| ctx | 32768 |
| KV | q8_0 |
| np | 1 |
| flash-attn | 开 |
| ngl | 先看推荐值；估算约 4.5 + 1.92 + 0.22 ≈ 6.64 GB |
| batch / ubatch | 1024 / 256 |

这是“Ollama 默认（f16 KV + np=2 + 常驻）”容易 OOM 的典型场景。

### 场景 B：12 GB 显存，7B Q4_K_M，32k ctx

- KV q8_0、np=1 时通常可全量驻留 GPU。
- 若要质量优先，可改 f16 KV，估算约 8.6 GB，仍可容纳。
- 不建议把 np 调到 2 以上，除非确实需要并发，并且确认显存余量。

### 场景 C：纯 CPU

- `-ngl 0`
- ctx 先设 4096–8192
- KV q8_0
- 线程设为物理核心数
- batch / ubatch 可降到 512 / 128，降低峰值内存

此模式下“显存估算”卡片主要参考 KV 与系统内存，不代表速度。

### 场景 D：长上下文

- 先确认模型训练上限，超过上限会触发 `danger`。
- 优先 q8_0 KV，其次降低 ngl，最后才压缩 ctx。
- 不建议为了长上下文启用 q4_0 KV，除非明确接受质量风险。

### 场景 E：多并发

- 每增加一个 slot，KV 近似线性增长。
- 只有在显存充足且确实需要并发时才提高 `-np`。
- 工具会给出“与省内存目标冲突”的警告。

---

## 6. 启动、日志与异常

### 启动失败

按顺序检查：

1. 命令预览中的模型路径是否存在；
2. `llama-server` 是否在 `PATH`；
3. 配置的端口（默认 8080）是否被占用——工具会在启动前预检并提示，可在“进阶参数 → 服务端口”修改；
4. 日志尾部是否有 `error loading model`、`out of memory`、`unknown argument`。

日志位置：

| 系统 | 路径 |
|---|---|
| Windows | `C:\Users\<你>\.llama-config\logs\` |
| macOS / Linux | `~/.llama-config/logs/` |

点击界面 **查看日志** 可直接看最近 200 行。

### 健康检查超时

界面在 120 秒内没等到 `/health` 会提示“进程仍在后台运行”，并把状态标为运行中。此时：

- 看日志确认服务端口是否启动；
- 手动访问 `http://<host>:<port>/health`（端口以“进阶参数 → 服务端口”为准）；
- 如果只是健康检查路径不同，仍可尝试运行基准。

### 停止后资源没回基线

- 确认没有其它 `llama-server` 实例；
- Windows 可用任务管理器搜索 `llama-server`；
- 没有安装 `psutil` 时 RSS 显示为 0 属于正常现象，GPU 显存检查仍然有效。

---

## 7. 基准对比

### 7.1 采样本工具

前提：`llama-server` 已经“运行中”。

点击 **运行基准**：

- 固定 3 条 prompt；
- 生成长度 128；
- 流式请求 `/completion`；
- 采集 TTFT、tokens/s、GPU 显存峰值、RSS 峰值；
- 勾选“冷启动”只是给本次结果打标记，并记录启动耗时；真正冷/热对比建议在“刚启动”和“跑过一轮后”各采一次。

保存报告：**保存报告** 会输出 JSON，包含：

- 配置摘要（ctx / ngl / KV / np / batch / ubatch）
- 模型 SHA256（首次基准时计算并缓存）
- 冷启动标记
- prompt 集与最大生成长度
- 指标与每次采样

### 7.2 采集 Ollama 基线

前提：

1. Ollama 已启动；
2. 目标模型已拉取，`ollama list` 能看到准确名称；
3. `llama-config` 能访问 `127.0.0.1:11434`。

点击 **采集 Ollama 基线**，输入模型名（例如 `qwen2.5-coder:7b`）。

采集内容：

- Ollama 版本
- 模型 digest
- num_ctx（取当前界面 ctx）
- keep_alive（默认 5m）
- TTFT / tokens/s
- 全局 GPU 显存峰值（若可查询）

> Ollama 的“典型默认”对比条是估算：f16 KV、np=2、常驻。真实对比以采集到的基线为准。

### 7.3 看对比结果

对比条会显示“本工具”和“Ollama 默认”的显存占用，并给出节省百分比。

验收阈值（方案初版）：

| 指标 | 阈值 |
|---|---|
| GPU 显存峰值 / RSS 峰值 | 降低 ≥ 20%，或同等内存下可跑更大 ctx/模型 |
| 生成吞吐 | ≥ Ollama 默认的 95% |
| TTFT | 劣化 ≤ 10% |
| 停止后资源释放 | GPU 显存与主要 RSS 回到基线 ±5% |

基准卡片底部会给出“显存达标 / 吞吐达标 / TTFT 达标”的判定。注意：

- q4_0 KV 的吞吐结果需要结合质量风险理解，不应单独作为“效率达标”的默认结论；
- 显存峰值来自全局采样，可能包含其它进程；
- 估算值与实测值有偏差时，以实测为准。

### 7.4 导入历史基线

点击 **导入基线** 选择之前保存的 JSON，可在没有 Ollama 的机器上做离线对比。

---

## 8. 预设管理

### 保存预设

1. 先选中模型；
2. 调好参数；
3. 点击右上角 **保存预设**；
4. 输入名称。

预设保存**全部字段**，包括专家参数、模型路径、服务端口等。同一模型下同名预设会被覆盖。

### 应用预设

右上角“预设”下拉框选择即可。应用时会保留当前已选模型路径，避免预设把模型切走。

内置三个示例：

- 笔记本外出 · 低内存
- 台式机 · 全 GPU
- 显存受限 · 32k 上下文

内置示例只用于演示参数组合，仍需要你自己选模型。

### 导入 / 导出

“常用配置”底部的：

- **导出 JSON**：导出全部预设；
- **导入 JSON**：合并导入，同名覆盖。

### 预设文件位置

| 系统 | 路径 |
|---|---|
| Windows | `%APPDATA%\llama-config\presets.toml` |
| macOS | `~/Library/Application Support/llama-config/presets.toml` |
| Linux | `~/.config/llama-config/presets.toml` |

格式示例：

```toml
schema_version = 1

[models."qwen2.5-coder-7b-instruct-q4_k_m".profiles."memory-tight-laptop"]
model-path = "C:/models/qwen2.5-coder-7b-instruct-q4_k_m.gguf"
ctx-size = 4096
ngl = 20
cache-type-k = "q8_0"
cache-type-v = "q8_0"
flash-attn = true
parallel = 1
batch-size = 1024
ubatch-size = 256
threads = 6
alias = "qwen2.5-coder:7b"
```

写入采用“临时文件 + 原子替换”。手工编辑出错时，程序会保留上一份可用配置，并在状态栏提示解析失败。

如果 `llama-server` 不在 `PATH`，可以在预设里加：

```toml
server-path = "C:/llama.cpp/llama-server.exe"
port = 8080
host = "127.0.0.1"
```

然后应用该预设。

---

## 9. 如何判断“确实省了”

按下面顺序做，能避免把差异归因错：

1. **同一 GGUF**：两个工具用同一个文件，记录 SHA256。
2. **同一硬件 / 驱动 / 后端**。
3. **同一 ctx、同一并发数**。
4. **同一采样参数**（温度、Top-P、重复惩罚、种子）。
5. 记录 Ollama 版本与模型 digest。
6. 冷启动与热启动分开统计。
7. 不更换权重；KV q4_0 只作为显存极端受限时的备选。

推荐验收流程：

```
选模型 → 应用省内存推荐 → 看估算 → 启动 → 运行基准
→ 停止 → 确认显存释放
→ 启动 Ollama → 采集基线 → 再采本工具 → 看对比表
```

---

## 10. 故障排查速查表

| 现象 | 可能原因 | 处理 |
|---|---|---|
| “模型文件不存在” | 路径错 / 盘符未挂载 | 重新浏览选择 |
| “模型元数据未解析” | GGUF 缺关键字段或损坏 | 换官方转换的 GGUF；估算仅作参考 |
| 启动按钮无反应 | 已有进程在运行 | 先停止，或检查状态栏 PID |
| 启动失败 | 命令不存在 / 参数不支持 | 看日志；用 `llama-server --help` 对照 |
| `unknown argument` | llama.cpp 版本较老 | 工具会基于 `--help` 过滤不支持的 flag；仍失败时升级 llama.cpp |
| `unknown value for --flash-attn: '-np'` | 新版要求 `[on|off|auto]`，裸开关把下一个参数吞掉了 | 写 `--flash-attn on`（或 `auto` / `off`）；本工具已按 `--help` 自动适配 |
| KV 量化告警 | 未开 Flash Attention | 开启 `--flash-attn on` 或改回 f16 |
| 显存估算超限 | ctx / np / ngl 过大 | 应用推荐；优先 q8_0 + np=1，再降 ngl/ctx |
| 基准请求失败 | 服务未就绪 / 端口不对 | 等“运行中”再采；检查 `/health` |
| Ollama 基线失败 | Ollama 未启动 / 模型名不对 | `ollama list` 确认名称；`ollama serve` |
| 没有显存数据 | 无 NVIDIA / 未安装 `nvidia-smi` | 安装驱动或忽略显存字段 |
| RSS 一直是 0 | 未安装 `psutil` | `pip install psutil` |
| 预设解析失败 | 手工编辑 TOML 语法错误 | 修正文件；程序保留上一份内存配置 |
| 端口 8080 被占用 | 其它服务 | 工具已预检；在“进阶参数 → 服务端口”改成其它值（如 8081） |
| 客户端报 model 不存在 | 请求里的 `model` 与 `/v1/models` 的 `id` 不一致 | 在“进阶”里填 `--alias`，或先访问 `/v1/models` 抄回 id |

---

## 11. 文件与目录

| 内容 | 位置 |
|---|---|
| 预设 | Windows `%APPDATA%\llama-config\presets.toml`；macOS / Linux 见第 8 节 |
| 模型历史 | Windows `%APPDATA%\llama-config\history.json`；与预设同目录，记录最近 15 个模型路径，可手工删除 |
| 日志 | `~/.llama-config/logs/llama-server-<时间>.log` |
| 基准报告 | 由“保存报告”选择位置，默认 `llama-config-benchmark.json` |
| 代码 | `llama_config/core/`（无 GUI 依赖）、`llama_config/ui/`（Tkinter） |
| 测试 | `tests/test_core.py` |

运行测试：

```bash
python -m unittest discover -s tests -v
```

当前覆盖 37 个用例，包括 GGUF 解析与损坏回退、显存估算、策略收敛、校验阻断、argv 构建、TOML 往返、进程状态机、资源释放、SSE 基准采集和对比判定。

---

## 12. 已知限制

- 显存估算是**建议值**，不替代实测；不同后端、驱动、模型结构会有偏差。
- Windows 无 `psutil` 时 RSS 采样为 0；GPU 显存采样依赖 `nvidia-smi`。
- Ollama 基线对比条是“典型默认”估算（f16 KV、np=2、常驻），实际行为随 Ollama 版本变化。
- 目标模式只更新推荐，不会自动应用；需要点击“一键应用推荐”。
- “冷启动”勾选只标记结果并记录启动耗时；严格冷/热对比需要手动在启动前后分别采样。
- 硬件指纹匹配预设（FR-10）尚未实现；当前支持预设保存、应用和 JSON 导入/导出。
- 多 GPU 显存采样为所有 GPU 合计，估算按单卡计算；多卡场景请结合 `tensor-split` 和实测。
- 工具不修改模型权重，也不承诺引擎比 Ollama 更快；收益来自显式化的配置选择。
