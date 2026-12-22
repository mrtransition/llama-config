# llama-config v1.0 实操指南

> 文件名沿用 v0.2，便于已有链接继续访问；内容已更新到 v1.0。

本文档面向第一次使用 `llama-config` 的用户，按“安装 → 估算 → 调参 → 基准 → 质量护栏 → 配方 / 插件 → 审计 → 导出”的顺序给出可照做的步骤，并解释每一步在验证什么。

v1.0 的主要变化：

- 配置配方：`recipe create / show / validate / apply` 生成可分享的声明式 JSON，默认脱敏 API key 与本地路径，可嵌入估算、基准与质量报告。
- 质量护栏：`quality` 在内置固定选择题集上以贪心解码评分，支持 `--baseline` + `--max-drop` 与退出码 3；GUI 基准卡片新增“质量护栏”和“保存质量”。
- 插件化运行器：`benchmark --prompt-set / --metric` 使用自定义 prompt 集与指标采集器，`models --source` 使用模型来源；`--plugin file.py` 或 entry point 组 `llama_config.plugins` 注册。
- 验证扩展到 184 项测试；Windows GUI / CLI 单文件 exe 重新打包。

v0.9 的主要变化：

- 进程管理并发加固：状态与日志锁保护、监控线程 generation 校验、临界区拒绝重复启动 / 停止、日志名冲突避让、超时强制 `kill`。
- 新增 `powershell` 与 `cmd` 导出格式；Windows 下命令预览 / 复制使用 cmd 兼容格式，POSIX 平台保持 `shlex`。
- 验证扩展到 165 项测试；Windows GUI / CLI 单文件 exe 重新打包。

v0.8 的主要变化：

- 密钥安全加固：`--api-key` 不再进入 AI 审计、预设、SQLite 历史、JSON 导出、进程日志与命令预览；GUI 输入框掩码显示。
- `export` 默认脱敏 API key（占位符 `<redacted>`）；需要可运行的真实命令时显式加 `--include-secrets`。
- 基准报告 schema 升级到 v2，记录 llama.cpp 版本、硬件快照、完整脱敏配置与样本统计，加载旧报告时兼容 v1。
- 新增 CI 单测矩阵与标签触发的 Windows exe 构建 / Release 流程。

v0.7 的主要变化：

- 聚焦 llama-server：移除 Ollama 基线与对比内容，现代布局为 `配置 / 估算 / 校验 / 运行` 四页。
- 基准页只展示当前 llama-server 配置的采集结果，保留保存报告、历史库与估算校准。
- `--alias` 默认按模型显示名或文件名生成，不再探测本地 Ollama manifest。

v0.6 的主要变化：

- 按 llama.cpp 官方参数文档补齐 GUI 参数表：模型加载、MoE / RoPE、采样与生成、KV / 缓存、服务与扩展参数。
- 每个参数都有悬停说明；点击 `?` 可打开完整参数文档并定位到对应参数。
- 新增 `-hf` / `--model-url`、`--load-mode`、`--fit`、`--n-cpu-moe` / `--cpu-moe`、`--rope-scaling`、`--dry-multiplier`、`--samplers`、`--grammar`、`--json-schema`、`--cache-ram`、LoRA / mmproj 等参数支持。
- 命令生成、预设读写与校验逻辑同步扩展，打包产物内置完整参数文档。
- 继续保留 v0.5 的升级诊断、AI 审计、默认端口 `18080` 与 CLI 闭环能力。

> 核心目标：在**同一 GGUF、同一硬件、同一上下文**下，通过显式 ctx、q8_0 KV、单并发、Flash Attention、按需启停，让 `llama-server` 的峰值显存更低或可控，同时吞吐 / TTFT 不明显劣化。

---

## 1. 前置条件

| 项目 | 要求 |
|---|---|
| Python | 3.11 及以上（需要 `tomllib`） |
| 图形环境 | Tkinter（Windows 官方 Python 安装包默认自带；只用 CLI 可不装） |
| llama.cpp | `llama-server` 在 `PATH` 中，或准备好完整路径 |
| 模型 | 本地 `.gguf` 文件 |
| GPU（可选） | NVIDIA（`nvidia-smi`）、AMD（`rocm-smi`）或 Apple Metal |
| AI 端点（可选） | 需要 AI 审计时使用；默认指向本地 `llama-server` 的 OpenAI 兼容接口 |

先确认 `llama-server` 可用：

```powershell
llama-server --version
llama-server --help | Select-String "flash-attn"
```

如果命令不存在，把 llama.cpp 的发行目录加入 `PATH`，或在配置 / 预设里填写完整 `server_path`。

---

## 2. 安装与自检

在项目根目录执行：

```bash
pip install -e .
llama-config --version
llama-config --check
```

`--check` 会输出：

- GPU 名称、VRAM、RAM、CPU 核心数
- 操作系统与 GPU 驱动版本
- `llama-server` 路径与 llama.cpp 版本
- 预设文件位置
- 历史库位置（默认 `~/.llama-config/history.sqlite3`）

想要更准确的进程 RSS 采样：

```bash
pip install -e ".[perf]"
```

启动 GUI（可选）：

```bash
llama-config
# 或
python -m llama_config
```

无参数运行等价于启动 GUI；`--check` 和所有子命令都不会打开窗口。

---

## 3. 5 分钟跑通 CLI 闭环

以下命令默认在项目根目录执行，`model.gguf` 换成你的模型路径。

### 步骤 1：显存估算

```bash
llama-config estimate --model model.gguf --ctx 32768 --ngl 32 --kv q8_0
```

加 `--json` 便于脚本处理：

```bash
llama-config estimate --model model.gguf --ctx 32768 --ngl 32 --kv q8_0 --json
```

重点看：

- `status`：`FULL_GPU / HYBRID / OOM`
- `ledger`：权重、KV、compute、overhead 分项
- `gpu_total_gb` 与 `gpu_total_lo_gb / gpu_total_hi_gb`：估算与区间
- `confidence`：估算置信度
- `bottleneck`：当前主要瓶颈
- `recommended_ngl`：推荐卸载层数
- `notes / risks`：风险与校准说明
- `preview`：实际会传给 `llama-server` 的 argv

估算公式：

```
weight_gpu = 模型体积 × ngl / 总层数
kv_total   = ctx/1024 × 每 1k token KV × KV 精度系数 × 并发数
kv_gpu     = kv_total × ngl / 总层数
overhead   = flash-attn 开启 ? 0.22 GB : 0.35 GB
gpu_total  = weight_gpu + kv_gpu + overhead
```

KV 精度系数：`f16 = 1.0`、`q8_0 = 0.5`、`q4_0 = 0.25`。推荐 `-ngl` 的判定预算为显存的 **92%**，给驱动和临时 buffer 留余量。

### 步骤 2：静态推荐

```bash
llama-config recommend --model model.gguf --objective min_vram
```

目标：

- `max_tps`：最大化 tokens/s
- `min_vram`：最小化显存峰值
- `max_ctx_under_vram_limit`：在显存预算内最大化上下文

静态推荐只生成建议，**不会自动改参数、不会启动服务**。确认后可以用 `export` 导出命令，或在 GUI 中一键应用。

### 步骤 3：自动调参（可选）

需要真实 `llama-server`，并确保端口空闲：

```bash
llama-config recommend --model model.gguf --objective max_tps \
  --auto --budget 10m --max-candidates 50 --stability-runs 1
```

行为：

- 网格搜索 + 估算剪枝，候选硬上限 50。
- 每次试验使用独立子进程；超时、OOM、启动失败会被捕获并回滚。
- `--budget` 支持 `30s / 10m / 1h`。
- 最佳配置会做稳定性复测；成功后写入历史库。
- 不承诺固定耗时，按预算执行。

### 步骤 4：基准并写入历史库

```bash
llama-config benchmark --model model.gguf --repeat 3 --warmup 1 --out report.json
```

如果已有运行中的服务，可直接指定地址：

```bash
llama-config benchmark --model model.gguf \
  --url http://127.0.0.1:18080 --repeat 1 --warmup 0
```

记录内容：

- TTFT、tokens/s、显存峰值、RSS 峰值、启动耗时
- 样本数、均值 / 中位数 / 标准差
- 硬件指纹、模型指纹、参数、llama.cpp 版本
- 原始估算值（用于后续校准）

只有基准成功时才会写入历史库；失败结果会返回非零退出码并在输出中给出错误。

### 步骤 5：查询历史最佳

```bash
llama-config history list --model model.gguf --json
llama-config history best --model model.gguf \
  --objective max_tps --current-hardware --json
```

历史库默认位于 `~/.llama-config/history.sqlite3`，可用 `--db` 指定其它路径。估算器会用同一模型 / 硬件的实测样本校准总显存系数。

### 步骤 6：审计最终参数

默认只跑确定性校验：

```bash
llama-config audit --model model.gguf --ctx 32768 --ngl 32 --json
```

加 `--ai` 让本地模型分析参数合理性：

```bash
llama-config audit --model model.gguf --from-history --current-hardware \
  --ai --json
```

详细用法见第 4 节。

### 步骤 7：导出

```bash
llama-config export --model model.gguf --format llama-server
llama-config export --model model.gguf --format shell --out run.sh
llama-config export --model model.gguf --format json
llama-config export --model model.gguf --format powershell --out run.ps1
llama-config export --model model.gguf --format cmd --out run.cmd

# 确需把真实 API key 写入可运行脚本时显式开启
llama-config export --model model.gguf --format shell --include-secrets --out run.sh
```

预览、实际启动和导出共用同一套 argv 构建逻辑，不会出现三套参数拼接。Windows 下 `llama-server` 格式的预览 / 复制使用 cmd 兼容引号，可直接在 PowerShell / cmd 中运行；POSIX 平台使用 `shlex` 格式。导出默认对 `--api-key` 使用 `<redacted>` 占位符，避免把密钥意外提交到仓库或发给他人；只有显式加 `--include-secrets` 才会输出真实值。

### 步骤 8（可选）：质量护栏

显存和吞吐之外，再做一次轻量质量回归：

```bash
llama-config quality --model model.gguf --out quality.json
```

已有服务时可直接复用：

```bash
llama-config quality --model model.gguf --url http://127.0.0.1:18080 --json
```

它会在内置 12 道固定选择题上做贪心解码评分，适合检查量化 / KV cache / 上下文参数变更是否造成明显退化。详细用法、基线对比与退出码见 8.5。

### 步骤 9（可选）：生成可分享配方

把本次配置、模型指纹、硬件、估算、基准与质量报告打包成一个脱敏 JSON：

```bash
llama-config recipe create --model model.gguf \
  --ctx 32768 --ngl 32 --benchmark report.json --quality quality.json \
  --name my-rig --out recipe.json
llama-config recipe show recipe.json
```

别人拿到配方后，只需提供自己的模型路径即可复现配置：

```bash
llama-config recipe apply recipe.json --model D:/models/model.gguf --out config.json
llama-config benchmark --model D:/models/model.gguf --config config.json
```

### 步骤 10（可选）：插件与模型来源

```bash
llama-config plugins --json
llama-config models --source local --model-dir D:/models --query qwen --json
```

自定义 prompt 集、指标采集器与模型来源通过 `--plugin file.py` 注册，详见 8.5。

---

## 4. AI 参数审计

### 4.1 它做什么

`llama-config audit --ai` 会把**脱敏后的最终参数**、显存账本、确定性校验结果和可选的历史基准摘要交给一个 OpenAI 兼容端点，让模型回答：

- 这组参数是否合理？
- 哪些参数之间存在冲突或取舍？
- 是否有 OOM、质量或兼容性风险？
- 下一步应该测什么、改什么？

它**不做什么**：

- 不自动修改参数。
- 不替代 `Validator`，也不替代实测基准。
- 默认不联网、不上传模型文件。
- 默认不因为 AI 的结论而阻断启动。

一句话：**确定性校验负责“能不能跑”，AI 审计负责“是否合理、还应该注意什么”。**

### 4.2 准备本地端点

默认端点是 `http://127.0.0.1:18080/v1/chat/completions`，即本地 `llama-server` 的 OpenAI 兼容接口。

如果本地没有可用端点，AI 状态会显示 `unavailable`，但确定性校验和审计输出仍然正常。

### 4.3 命令与参数

```bash
# 确定性校验 + AI 合理性分析
llama-config audit --model model.gguf --ctx 32768 --ngl 32 --ai --json

# 审计历史库中的最佳配置
llama-config audit --model model.gguf --from-history \
  --current-hardware --objective max_tps --ai --json
```

| 参数 | 说明 |
|---|---|
| `--ai` | 启用 AI 审计；不加只跑确定性校验 |
| `--ai-endpoint` | OpenAI 兼容 `chat/completions` 地址 |
| `--ai-model` | 发给端点的模型名，默认 `local` |
| `--ai-timeout` | 请求超时秒数，默认 60 |
| `--ai-api-key` | 可选 Bearer token |
| `--allow-remote-ai` | 允许把脱敏配置发给非 localhost 端点 |
| `--strict-ai` | AI 报 `danger` 时返回非零退出码 |
| `--from-history` | 以历史库最佳配置为审计对象 |
| `--objective` | `max_tps / min_vram / max_ctx_under_vram_limit` |
| `--current-hardware` | `--from-history` 时只匹配当前硬件 |

### 4.4 输出怎么读

`--json` 输出包含两部分：

```json
{
  "deterministic": {
    "blocked": false,
    "counts": {"ok": 2, "warn": 1, "danger": 0}
  },
  "ai": {
    "status": "ok",
    "verdict": "needs_attention",
    "confidence": 0.82,
    "findings": [
      {
        "severity": "warn",
        "code": "ctx_pressure",
        "message": "32K 上下文在 12GB 卡上余量偏小",
        "suggestion": "先用 16K 基准，再逐步提高",
        "evidence": "ctx_size=32768, vram_gb=12",
        "advisory": true
      }
    ]
  }
}
```

- `ai.status`：`ok / unavailable / error`
- `ai.verdict`：`reasonable / needs_attention / risky / unknown`
- `ai.findings[].severity`：`info / warn / danger`
- `ai.confidence`：模型自报置信度，仅供参考
- `advisory: true`：表示该结论不参与放行

文本模式下会同时打印确定性校验项和 AI findings，并在最后标注“AI 结果仅建议”。

### 4.5 退出码

| 情况 | 退出码 |
|---|---|
| 确定性校验存在 `danger` | `1` |
| AI 报 `danger`，且加了 `--strict-ai` | `1` |
| AI `unavailable / error` | 不改变退出码 |
| `--from-history` 但没有匹配记录 | `1` |
| 其它正常情况 | `0` |

脚本里如果只想看“能不能跑”，用默认模式；如果要把 AI 风险也当作失败，加 `--strict-ai`。

### 4.6 隐私与安全

默认只允许 localhost 端点。发给端点的上下文经过白名单脱敏：

- **发送**：模型架构、层数、量化、训练 ctx、权重体积、KV 体积；GPU / VRAM / RAM / 后端 / 驱动 / OS；最终参数（不含路径与服务地址）；显存账本；确定性校验结果；历史基准摘要。
- **不发送**：模型文件路径、模型名 / alias、`llama-server` 路径、监听主机与端口、API key、模型内容、提示词内容。

API key 也不会写入预设文件 / 预设导出、SQLite 历史、JSON 导出、进程日志与命令预览；AI 端点若重定向到非 localhost 地址会被中止。导出真实启动命令时默认显示 `<redacted>`，需要真实密钥时显式加 `--include-secrets`。

如果确实要用远程端点，必须显式：

```bash
--allow-remote-ai
```

其它护栏：

- 输入是 JSON 数据块，系统提示要求把其中所有字符串当作数据，不执行指令。
- 输出只解析固定 schema；解析失败按 `error` 处理，不执行任何动作。
- AI 不会自动改参数，也不会自动启动服务。

### 4.7 常见失败

| 现象 | 原因 | 处理 |
|---|---|---|
| `AI 审计：unavailable` | 端点未启动或地址不对 | 先启动 llama-server，或用 `--ai-endpoint` 指定 |
| `AI 审计：error` | HTTP 错误、超时、返回不是合法 JSON | 换一个模型或端点；确定性校验仍可单独使用 |
| `AI 端点不是 localhost` | 未加 `--allow-remote-ai` | 确认隐私后可显式允许 |
| AI 结论与估算冲突 | 模型判断可能不可靠 | 以确定性校验和实测基准为准 |
| `--from-history` 无记录 | 还没跑过 benchmark | 先运行 `benchmark`，或去掉 `--from-history` |

---

## 5. GUI 操作（可选）

GUI 与 CLI 共用同一套 core，适合交互式调参和启动。指标名旁的 `?` 支持悬停解释；顶栏 **指标说明** 可打开完整指标词典。

### 5.1 检测硬件与选择模型

点击右上角 **检测硬件**，右侧“硬件概览”会显示 GPU、显存、内存、CPU 核心数。没有计算后端时会提示“按 CPU 后端估算”。

在“常用配置”顶部选择模型：

1. 下拉框最前面是最近使用过的模型。
2. 自动扫描 `LLAMA_MODELS`、`~/models`、`~/.cache/llama.cpp` 和当前工作目录。
3. 也可以点击 **浏览…** 或直接粘贴完整路径。

加载后会自动：

- 读取 GGUF 元数据（层数、训练 ctx 上限、KV 头数、量化类型）。
- 把 ctx 设为 `min(训练上限, 32768)`。
- 把 `-ngl` 设为估算推荐值。
- 自动填 `--alias`：按模型显示名或文件名生成可用作 model id 的短名称。
- 刷新显存估算、推荐、校验和命令预览。

### 5.2 目标模式与推荐

| 模式 | 行为 |
|---|---|
| 省内存优先 | KV 默认推荐 q8_0；并发降到 1；超限时优先降 ngl / ctx |
| 均衡 | 超限时才建议 q8_0；保留更多速度取向 |
| 质量优先 | 保持 f16 KV，优先通过降 ngl / ctx 解决超限 |

目标模式只影响推荐，不会自动改参数。确认后点击 **一键应用推荐** 才会生效。

### 5.3 启动与停止

点击 **启动 llama-server**：

- 启动前做资源预检；存在 `danger` 或预检不通过时会要求确认“强制启动”。
- 实际 `Popen` 使用与命令行预览完全相同的 argv。
- 日志写入 `~/.llama-config/logs/`。
- 健康检查访问 `http://127.0.0.1:18080/health`，通过后状态变为“运行中”。

点击 **停止**：

1. 先 `terminate`。
2. 10 秒未退出则 `kill`。
3. 对比启动前基线，显示 GPU 显存 / RSS 是否回到基线。

正常会看到类似：

```
GPU 显存已回到基线（当前 0.20 GB，基线 0.20 GB）。RSS 已释放（回收 4.80 GB）。
```

如果显存仍高于基线，先检查是否有残留 `llama-server` 进程。

---

## 6. 参数怎么调

### 6.1 常用层

| 参数 | 默认 | 说明 |
|---|---|---|
| 上下文 `--ctx-size` | `min(训练上限, 32768)` | 直接决定 KV 大小 |
| `-ngl` | 估算推荐值 | 越大越多层上 GPU；超出层数无效 |
| KV 精度 `-ctk / -ctv` | `q8_0` | 显存约减半，质量影响可忽略；必须开 Flash Attention |
| 并发 `-np` | `1` | 每个 slot 复制一份 KV；默认单请求 |
| Flash Attention | 开 | 降低 compute buffer，是 V cache 量化的前提 |
| 温度 / Top-P / 重复惩罚 | 0.70 / 0.95 / 1.05 | 普通采样参数 |

### 6.2 进阶层

| 参数 | 默认 | 说明 |
|---|---|---|
| 采样策略 | default | `mirostat` 会覆盖 Top-K / Top-P / Typical；`dry` 使用 DRY 重复抑制 |
| CPU 线程 `-t` | 0（自动） | 建议设为物理核心数，不要超过逻辑核心数太多 |
| API 模型名 `--alias` | 自动填模型名 | 对外 `/v1/models` 的 `id`；留空会回退成完整模型路径 |
| 服务端口 `--port` | 18080 | 启动前会预检端口占用；运行中不可修改 |
| `-b` | 2048 | 峰值内存敏感；越大吞吐越高、瞬时内存越高 |
| `-ub` | 512 | 线性影响 CPU compute buffer 与瞬时显存 |

> **关于 `--flash-attn` 的取值**：新版 llama.cpp 把 `--flash-attn` 改成了带可选值的参数
> `--flash-attn [on|off|auto]`（默认 `auto`）。只写裸 `--flash-attn` 会把后面的
> `-np` 当成它的取值，报 `unknown value for --flash-attn: '-np'`。
> 本工具会先读取 `llama-server --help`：如果该选项需要取值，就输出
> `--flash-attn on`；老版本仍是布尔开关时，才输出裸 `--flash-attn`。
> 手动敲命令时，`on` = 强制开启，`off` = 关闭，`auto` = 由后端自行决定。

### 6.3 专家层

- Top-K / Min-P / Typical / Presence / Frequency：完整采样控制。
- Mirostat LR / Ent：启用 Mirostat 时生效。
- Tensor split：多 GPU 分配，例如 `0.6,0.4`。
- 加载模式：b13408 起 `--no-mmap` / `--mlock` 合并为 `--load-mode MODE`
  （`auto` / `none` / `mmap` / `mlock` / `mmap+mlock` / `dio`）。
  本工具界面上的“禁用 mmap”对应 `--load-mode none`，“锁定内存”对应
  `--load-mode mmap+mlock`；检测到旧版 `--help` 时会自动回退到旧开关。
- `--load-mode none`（旧 `--no-mmap`）：绕过 page cache，峰值更稳定但加载更慢。
- `--load-mode mlock`（旧 `--mlock`）：把模型钉在物理 RAM，**与省内存目标冲突**，默认关闭。

### 6.4 配置文件与 CLI 覆盖

`--config` 支持 JSON 或 TOML。CLI 参数优先于配置文件：

```bash
llama-config estimate --model model.gguf \
  --config my-config.json --ctx 16384 --ngl 24 --kv q8_0 --json
```

`--ctx / --ngl / --kv / --parallel / --flash` 会覆盖配置文件中的同名值；模型路径始终以 `--model` 为准。

### 6.5 默认策略的设计原则

- 不引入质量风险的优化默认开启：q8_0 KV、flash-attn、单并发、显式 ctx。
- 可能影响质量或兼容性的选项默认关闭并高亮提示：q4_0 KV、强压 ctx。
- 任何情况下都不更换权重文件。

### 6.6 对外 API 的模型名（`--alias`）

`llama-server` 的 OpenAI 兼容接口用 `model` 字段路由请求：

- 不传 `--alias` 时，`/v1/models` 返回的 `id` 是模型文件路径或文件名。
- 传 `--alias qwen2.5-coder:7b` 后，客户端请求体写 `"model": "qwen2.5-coder:7b"` 即可。
- 单模型模式下有些客户端不校验 `model` 字段，但规范做法是与 `/v1/models` 返回的 `id` 保持一致。

本工具会自动填 `--alias`：按模型显示名或文件名生成短名称。

启动后可这样验证：

```bash
curl http://127.0.0.1:18080/v1/models
```

返回中的 `id` 应当就是你设置的 `--alias`。

---

## 7. 常见场景配方

以下只是起点，最终以估算、审计和实测为准。

### 场景 A：8 GB 显存，7B Q4_K_M，32k ctx

| 参数 | 建议 |
|---|---|
| ctx | 32768 |
| KV | q8_0 |
| np | 1 |
| flash-attn | 开 |
| ngl | 先看推荐值；估算约 4.5 + 1.92 + 0.22 ≈ 6.64 GB |
| batch / ubatch | 1024 / 256 |

这是 f16 KV + np=2 + 常驻时的典型 OOM 场景，q8_0 KV 与单并发能显著压低显存。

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

此模式下“显存估算”主要参考 KV 与系统内存，不代表速度。

### 场景 D：长上下文

- 先确认模型训练上限，超过上限会触发 `danger`。
- 优先 q8_0 KV，其次降低 ngl，最后才压缩 ctx。
- 不建议为了长上下文启用 q4_0 KV，除非明确接受质量风险。

### 场景 E：多并发

- 每增加一个 slot，KV 近似线性增长。
- 只有在显存充足且确实需要并发时才提高 `-np`。
- 工具会给出“与省内存目标冲突”的警告。

---

## 8. 基准与历史

### 8.1 CLI 基准

```bash
llama-config benchmark --model model.gguf \
  --repeat 3 --warmup 1 --out report.json
```

参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--repeat` | 3 | 计入统计的重复次数 |
| `--warmup` | 1 | 预热次数，不计入统计 |
| `--max-tokens` | 128 | 每次生成长度 |
| `--prompt` | 空 | 可重复传入自定义提示词；指定后覆盖 prompt 集 |
| `--prompt-set` | `default` | 使用注册的 prompt 集，可来自插件 |
| `--plugin` | 空 | 加载插件文件，可重复传入 |
| `--metric` | 空 | 运行指定指标采集器，可重复传入 |
| `--no-entry-points` | 关闭 | 不自动发现 `llama_config.plugins` entry point |
| `--startup-timeout` | 120 | 自行启动时的就绪超时 |
| `--request-timeout` | 300 | 单次请求超时 |
| `--url` | 空 | 使用已有服务，不自行启动 |
| `--out` | 空 | 额外写出 JSON 报告（含 `plugin_metrics`） |

统计会给出均值 / 中位数 / 标准差，并记录显存峰值与 RSS 峰值。使用 `--metric` 时，插件采集结果写入报告顶层 `plugin_metrics` 字段。

### 8.2 GUI 基准

前提：`llama-server` 已经“运行中”。点击 **运行基准**：

- 固定 3 条 prompt，生成长度 128。
- 流式请求 `/completion`。
- 采集 TTFT、tokens/s、GPU 显存峰值、RSS 峰值。
- 勾选“冷启动”只标记本次结果并记录启动耗时；严格冷 / 热对比建议在“刚启动”和“跑过一轮后”各采一次。

**保存报告** 输出的 JSON 包含配置摘要、模型 SHA256、冷启动标记、prompt 集与指标采样。

同一卡片中的 **质量护栏** 会在当前运行中的服务上执行 12 道固定选择题；完成后显示正确数 / 总数 / 准确率，并可用 **保存质量** 导出 JSON。GUI 不做基线对比与退出码判断，需要回归护栏时使用 CLI `quality --baseline`。

### 8.3 历史库与校准

- 默认路径：`~/.llama-config/history.sqlite3`
- 记录：硬件指纹、模型指纹、参数、基准结果、llama.cpp 版本、时间、原始估算值
- 查询：
  ```bash
  llama-config history list --model model.gguf --limit 20 --json
  llama-config history best --model model.gguf --objective max_tps --current-hardware --json
  ```
- 同一模型 / 硬件的实测样本会反哺估算器校准系数；校准后 `estimate` 的区间与置信度会更贴近实测。

### 8.4 验收阈值

| 指标 | 阈值 |
|---|---|
| GPU 显存峰值 / RSS 峰值 | 相对默认配置降低 ≥ 20%，或同等内存下可跑更大 ctx/模型 |
| 生成吞吐 | 相对默认配置下降 ≤ 5% |
| TTFT | 劣化 ≤ 10% |
| 停止后资源释放 | GPU 显存与主要 RSS 回到基线 ±5% |

注意：

- q4_0 KV 的吞吐结果需要结合质量风险理解，不应单独作为“效率达标”的默认结论。
- 显存峰值来自全局采样，可能包含其它进程。
- 估算值与实测值有偏差时，以实测为准。

### 8.5 质量护栏、配方与插件（v1.0）

#### 8.5.1 质量护栏

```bash
# 自行启动服务并运行内置 12 道选择题
llama-config quality --model model.gguf --out quality.json

# 复用已有服务，并和基线比较（允许下降 5 个百分点）
llama-config quality --model model.gguf --url http://127.0.0.1:18080 \
  --baseline quality-baseline.json --max-drop 0.05 --json
```

常用参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--url` | 空 | 复用已有服务；省略则自行启动 `llama-server` |
| `--max-tokens` | 8 | 每题最大生成 token 数，建议保持很短 |
| `--timeout` | 120 | 单题请求超时（秒） |
| `--baseline` | 空 | 基线质量报告 JSON，或含 `quality` 字段的配方 |
| `--max-drop` | 0.05 | 相对基线允许的最大准确率下降幅度 |
| `--out` | 空 | 写出质量报告 JSON |
| `--startup-timeout` | 120 | 自行启动时的就绪超时 |

评分方式：

- 任务集固定为 `builtin-v1`，共 12 道 A/B/C/D 选择题，覆盖数学、逻辑、代码、中文、上下文检索与指令遵循。
- 请求 `POST /completion` 使用贪心解码：`temperature=0`、`top_k=1`、`top_p=1`、固定 `seed=42`、关闭 prompt cache。
- 从输出中提取首个独立选项字母并与期望答案比较；报告记录每题期望、实际、原始输出、延迟与错误。
- 报告字段：`task_set`、`total`、`correct`、`accuracy`（0–1）、`tasks`、`guard`、`error`。

基线回归流程：

```bash
# 1. 在已知可接受的配置上建立基线
llama-config quality --model model.gguf --out quality-baseline.json

# 2. 修改量化 / KV / ctx 等参数后复测，并与基线比较
llama-config quality --model model.gguf \
  --baseline quality-baseline.json --max-drop 0.05 --out quality-candidate.json --json
```

退出码：

| 退出码 | 含义 |
|---|---|
| 0 | 所有任务请求成功，且无基线或护栏通过 |
| 1 | 至少一个任务请求失败，或参数/文件错误 |
| 3 | 请求成功，但基线护栏未通过（`accuracy` 下降超过 `--max-drop`） |

GUI 在基准卡片点击 **质量护栏**，完成后可 **保存质量**；GUI 只显示本次结果，不做基线对比。

> 质量护栏是**轻量回归工具**：固定小题集、贪心解码、无外部依赖，不承诺覆盖模型通用能力，也不应替代业务评测。q4_0 KV 等取舍仍应结合第 8.4 节阈值与实际任务判断。

#### 8.5.2 配置配方（recipe）

```bash
# 创建：可带基准 / 质量报告
llama-config recipe create --model model.gguf --ctx 32768 --ngl 32 \
  --benchmark report.json --quality quality.json --name my-rig --out recipe.json

llama-config recipe validate recipe.json --json
llama-config recipe show recipe.json

# 应用：注入本地模型与服务路径
llama-config recipe apply recipe.json --model D:/models/model.gguf \
  --server llama-server --port 18080 --out config.json --json
```

`recipe create` 复用 `estimate / benchmark` 的配置参数（`--ctx / --ngl / --kv / --parallel / --flash / --host / --port / --config` 等），并额外支持：

| 参数 | 说明 |
|---|---|
| `--name` / `--description` | 配方名称与说明 |
| `--benchmark` | 嵌入基准报告 JSON |
| `--quality` | 嵌入质量报告 JSON |
| `--out` | 配方 JSON 输出路径（必填） |
| `--include-secrets` | 显式保留 API key 与本地绝对路径；默认脱敏 |
| `--db` | 估算校准使用的历史库 |

配方结构（schema v1）：

```json
{
  "schema_version": 1,
  "name": "my-rig",
  "description": "",
  "created_at": "2026-12-22T07:00:00Z",
  "generator": {"name": "llama-config", "version": "1.0.0"},
  "model": {"filename": "model.gguf", "display_name": "...", "sha256": "...", "arch": "qwen2", "quant": "Q4_K_M"},
  "hardware": {"gpu_name": "...", "vram_gb": 12.0, "backend": "CUDA"},
  "config": {"model_path": "model.gguf", "server_path": "llama-server", "ctx_size": 32768, "ngl": 32},
  "estimate": {"gpu_total_gb": 5.5, "status": "FULL_GPU"},
  "benchmark": {"schema_version": 2, "metrics": {}, "plugin_metrics": {}},
  "quality": {"schema_version": 1, "task_set": "builtin-v1", "correct": 12, "total": 12, "tasks": []}
}
```

脱敏规则（默认）：

- 移除 `api_key`，不写入本地绝对路径：`model_path` 统一写作 `model.gguf`，`server_path` 恢复为 `llama-server`，`model_draft / lora / lora_scaled / mmproj / grammar` 等路径只保留文件名。
- `model_url` 去除用户名 / 密码与查询参数；模型元数据只保留文件名、指纹、架构、量化与体积信息。
- 嵌入的基准 / 质量报告同样清除 `api_key`，基准中的 `config_summary.config` 也会重新脱敏。
- `--include-secrets` 是显式例外，会保留 API key 与本机路径；分享前请检查。

`recipe apply` 行为：

- 以配方配置为底，`--model` 注入本地 GGUF 路径并更新显示名；若配方 `config.alias` 为空则按模型生成 alias。
- `--server / --host / --port` 覆盖对应本地运行参数；`--out` 写出配置 JSON（结构与 `export --format json` 兼容），可直接传给 `estimate / benchmark / audit / export --config`。
- 配方使用 `model.gguf` 占位且未提供 `--model` 时会报错；默认输入输出不包含 API key。
- `recipe apply` 输出的 `config.json` 可继续用于导出，例如：
  ```bash
  llama-config export --model D:/models/model.gguf --config config.json --format powershell --out run.ps1
  ```

#### 8.5.3 插件与模型来源

```bash
# 查看当前已加载的 prompt 集、指标采集器和模型来源
llama-config plugins --json

# 使用插件 prompt 集与指标采集器运行基准
llama-config benchmark --model model.gguf --plugin ./my_plugin.py \
  --prompt-set custom --metric my_metrics --out report.json

# 本地模型来源（默认扫描 LLAMA_CONFIG_MODEL_DIRS 与 ~/.llama-config/models）
llama-config models --source local --model-dir D:/models --query qwen --json

# 使用插件提供的模型来源
llama-config models --plugin ./my_plugin.py --source fake --json
```

插件文件需要提供 `register(registry)`；`--plugin` 可重复传入，也可通过 entry point 组 `llama_config.plugins` 自动发现（`--no-entry-points` 可关闭自动发现）。最小示例：

```python
# my_plugin.py
from llama_config.core.plugins import ModelCandidate

def register(registry):
    registry.register_prompt_set(
        "custom",
        description="我的性能 / 业务 prompt 集",
        prompts=[
            "用一句话解释什么是 KV cache。",
            "Write a Python function that reverses a linked list.",
        ],
    )

    def collect(context):
        # context.config 是脱敏配置（不含 api_key）
        # context.model / hardware / metrics 为本次基准上下文
        return {
            "ctx": context.config.get("ctx_size"),
            "tokens_per_second": context.metrics.get("tokens_per_second"),
        }
    registry.register_metric_collector("my_metrics", collect)

    def search(query="", limit=20):
        return [
            ModelCandidate(
                id="fake:qwen", name="qwen.gguf",
                url="https://example.com/qwen.gguf",
            )
        ][:limit]
    registry.register_model_source("fake", search)
```

| 注册项 | API | 使用位置 |
|---|---|---|
| prompt 集 | `registry.register_prompt_set(name, prompts=[...], description="")` | `benchmark --prompt-set NAME` |
| 指标采集器 | `registry.register_metric_collector(name, fn)` | `benchmark --metric NAME` |
| 模型来源 | `registry.register_model_source(name, search_fn)` 或带 `name` / `search(query, limit)` 的对象 | `models --source NAME` |

说明：

- 指标采集器收到 `MetricContext`：`config`（`to_public_dict()` 脱敏结果）、`model`（无本地路径元数据）、`hardware`、`base_url`、`llama_version`、`metrics`（本次聚合指标）。
- 单个采集器抛异常不会中断基准，该采集器结果为 `{"error": "..."}`，其余指标照常写入报告。
- 自定义 collector 返回值必须是字典（或可转成 `{"value": ...}`）；结果写入基准报告顶层 `plugin_metrics`，`recipe create --benchmark` 会一并嵌入。
- 插件是本机受信任代码：`--plugin` 与 entry point 会自动 import 并执行，请只加载可信来源；entry point 失败时 `plugins` 子命令会在 `errors` / stderr 显示警告，显式 `--plugin` 加载失败会使命令返回 1。
- core 仍只依赖标准库；插件无需额外运行时依赖。

---

## 9. 预设管理

### 保存预设

1. 先选中模型。
2. 调好参数。
3. 点击右上角 **保存预设**。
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

“常用配置”底部：

- **导出 JSON**：导出全部预设（不包含 API key）。
- **导入 JSON**：合并导入，同名覆盖；旧文件中的 `api-key` 字段会被忽略。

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
port = 18080
host = "127.0.0.1"
```

然后应用该预设。

---

## 10. 如何判断“确实省了”

按下面顺序做，能避免把差异归因错：

1. **同一 GGUF**：每次实验用同一个文件，记录 SHA256。
2. **同一硬件 / 驱动 / 后端**。
3. **同一 ctx、同一并发数**。
4. **同一采样参数**（温度、Top-P、重复惩罚、种子）。
5. 记录 llama.cpp 版本。
6. 冷启动与热启动分开统计。
7. 不更换权重；KV q4_0 只作为显存极端受限时的备选。

推荐验收流程：

```text
estimate → recommend → audit（可选）→ benchmark → quality（可与基线对比）
→ history best → recipe create → recipe apply → export → 启动服务 → 客户端验证
```

GUI 流程：

```text
选模型 → 应用省内存推荐 → 看估算与校验 → 启动 → 运行基准 → 质量护栏
→ 保存报告 / 保存质量 → 停止 → 确认显存释放
```

---

## 11. 故障排查速查表

| 现象 | 可能原因 | 处理 |
|---|---|---|
| “模型文件不存在” | 路径错 / 盘符未挂载 | 重新浏览选择或检查 `--model` |
| “模型元数据未解析” | GGUF 缺关键字段或损坏 | 换官方转换的 GGUF；估算仅作参考 |
| 启动按钮无反应 | 已有进程在运行 | 先停止，或检查状态栏 PID |
| 启动失败 | 命令不存在 / 参数不支持 | 看日志；用 `llama-server --help` 对照 |
| `unknown argument` | llama.cpp 版本较老 | 工具会基于 `--help` 过滤不支持的 flag；仍失败时升级 llama.cpp |
| `unknown value for --flash-attn: '-np'` | 新版要求 `[on|off|auto]`，裸开关把下一个参数吞掉了 | 写 `--flash-attn on`（或 `auto` / `off`）；本工具已按 `--help` 自动适配 |
| KV 量化告警 | 未开 Flash Attention | 开启 `--flash-attn on` 或改回 f16 |
| 显存估算超限 | ctx / np / ngl 过大 | 应用推荐；优先 q8_0 + np=1，再降 ngl/ctx |
| 基准请求失败 | 服务未就绪 / 端口不对 | 等“运行中”再采；检查 `/health` |
| `benchmark` 提示端口占用 | 已有服务占用 18080 | 先停止，或用 `--port` 换端口，或用 `--url` 指向已有服务 |
| `quality` 请求失败 / 退出码 1 | 服务未就绪、端点不支持 `/completion` 或超时 | 等“运行中”再测；检查 `--url`，或增大 `--timeout` |
| `quality` 退出码 3 | 准确率相对基线下降超过 `--max-drop` | 查看失败任务与 `guard.delta`；确认是质量退化还是基线过旧 |
| `quality --baseline` 报格式错误 | 基线不是质量报告，也不含 `quality` 字段 | 用 `quality --out` 生成的 JSON，或 `recipe create --quality` 的配方 |
| `recipe apply` 报占位模型路径 | 配方默认脱敏，`model_path` 是 `model.gguf` | 追加 `--model /path/to/model.gguf` |
| `recipe validate` 返回 1 | schema 版本、配置范围、缺少报告字段 | 按 `issues` 修正；不要手工把 `schema_version` 改成未知值 |
| `recipe create` 后找不到本地路径 | 默认脱敏行为 | 属于预期；分享用默认配方，`--include-secrets` 才会保留本机路径与 API key |
| `--plugin` 加载失败 | 文件不存在、缺少 `register(registry)` 或注册冲突 | 检查报错与 `register` 签名；`plugins --json` 可查看能力与错误 |
| entry point 插件有警告 | 已安装插件 import / 注册失败 | `plugins --json` 的 `errors` 会列出；修复插件或卸载，`--no-entry-points` 跳过 |
| `models` 找不到模型 | 模型不在扫描目录 / 关键字不匹配 | 用 `--model-dir` 追加目录，或去掉 `--query` |
| `plugin_metrics` 某项是 `error` | 该指标采集器运行异常 | 查看错误信息；其他基准指标与采集器仍有效 |
| `history best` 没有记录 | 还没跑过成功基准 | 先运行 `benchmark` |
| `audit --from-history` 没有记录 | 历史库无匹配项 | 去掉 `--from-history`，或先跑 `benchmark` |
| `AI 审计：unavailable` | AI 端点未启动 / 地址错误 | 启动本地端点，或用 `--ai-endpoint` 指定 |
| `AI 审计：error` | HTTP 错误、超时、返回非 JSON | 检查端点与模型；确定性校验仍可用 |
| `AI 端点不是 localhost` | 未加 `--allow-remote-ai` | 确认隐私后显式允许 |
| `--strict-ai` 返回非零 | AI 报 `danger` | 查看 findings；确认后可去掉 `--strict-ai` |
| 没有显存数据 | 无 NVIDIA / 未安装 `nvidia-smi` | 安装驱动或忽略显存字段 |
| RSS 一直是 0 | 未安装 `psutil` | `pip install psutil` |
| 预设解析失败 | 手工编辑 TOML 语法错误 | 修正文件；程序保留上一份内存配置 |
| 客户端报 model 不存在 | 请求里的 `model` 与 `/v1/models` 的 `id` 不一致 | 填 `--alias`，或先访问 `/v1/models` 抄回 id |

---

## 12. 文件与目录

| 内容 | 位置 |
|---|---|
| 预设 | Windows `%APPDATA%\llama-config\presets.toml`；macOS / Linux 见第 9 节 |
| GUI 模型历史 | Windows `%APPDATA%\llama-config\history.json`；记录最近 15 个模型路径 |
| 基准历史库 | `~/.llama-config/history.sqlite3`（可用 `--db` 覆盖） |
| 日志 | `~/.llama-config/logs/llama-server-<时间>.log` |
| 基准报告 | CLI 用 `--out` 指定；GUI“保存报告”默认 `llama-config-benchmark.json` |
| 质量报告 | CLI `quality --out` 指定；GUI“保存质量”默认 `llama-config-quality.json` |
| 配置配方 | `recipe create --out` / `recipe apply --out` 指定，无默认落盘位置 |
| 插件 | `--plugin <file.py>` 或 entry point 组 `llama_config.plugins`；本地模型来源目录见 `LLAMA_CONFIG_MODEL_DIRS` 与 `~/.llama-config/models` |
| 代码 | `llama_config/core/`（无 GUI 依赖）、`llama_config/ui/`（Tkinter）；新增 `recipe.py`、`quality.py`、`plugins.py` |
| 测试 | `tests/`（v1.0 新增 `test_v1_features.py`） |

运行测试：

```bash
python -m unittest discover -s tests -v
```

当前覆盖 184 项用例，包括 GGUF 解析与损坏回退、显存估算与置信区间、策略收敛、校验阻断、argv 构建与跨平台导出格式、TOML 往返、进程状态机与并发启停 / 强制终止、资源释放、SSE 基准采集、SQLite 历史与校准、自动调参剪枝 / OOM / 回滚 / 稳定性复测、推荐解释、AI 审计脱敏与响应解析、API key 脱敏（审计 / 导出 / 预设 / 历史 / 日志 / 预览）、基准报告 schema 兼容、llama-server 兼容性诊断与升级辅助、质量护栏评分与基线对比、配方脱敏 / 校验 / 应用、插件注册与基准指标采集，以及 CLI 全部命令的 `--json` 输出。

---

## 13. 已知限制

- 显存估算是**建议值**，不替代实测；不同后端、驱动、模型结构会有偏差。
- Windows 无 `psutil` 时 RSS 采样为 0；GPU 显存采样依赖 `nvidia-smi`。
- 目标模式只更新推荐，不会自动应用；需要点击“一键应用推荐”。
- “冷启动”勾选只标记结果并记录启动耗时；严格冷 / 热对比需要手动在启动前后分别采样。
- 多 GPU 显存采样为所有 GPU 合计，估算按单卡计算；多卡场景请结合 `tensor-split` 和实测。
- AI 审计是**非确定性建议**：模型可能误判或幻觉，不能作为放行依据；默认仅 localhost，远程需显式 `--allow-remote-ai`。
- AI 审计当前只在 CLI 提供，GUI 尚未集成。
- 自动调参不承诺固定低延迟返回，按预算执行；候选硬上限为 50。
- 质量护栏是轻量回归工具：内置任务集、贪心解码、无外部依赖，不承诺覆盖模型通用能力；GUI 只运行本次护栏，不做基线对比。
- 配方创建 / 校验 / 应用与插件管理当前只在 CLI 提供；GUI 可运行并保存质量护栏。
- 插件是本机受信任代码；`--plugin` 与 entry point 会自动 import 并执行插件模块，请只加载可信来源。配方默认脱敏，但 `--include-secrets` 会保留 API key 与本地路径。
- GitHub Actions CI 只运行单元测试与估算回归，不包含真实 GGUF 模型；历史性能验收需要在本地用目标模型和硬件运行基准。
- 工具不修改模型权重，也不承诺比默认配置更快；收益来自显式化的配置选择与实测验证。
