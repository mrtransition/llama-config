# llama-config v0.9

`llama-config` 是专注 llama.cpp / llama-server 的显存与性能优化闭环工具：
**估算 → 调参 → 基准 → 历史 → 导出**。

不做大而全，只回答一个问题：**在给定 llama.cpp 模型和硬件上，哪组启动参数更省显存或更快，并且被基准验证过？**

## v0.9 更新

- **进程管理并发加固**：`ProcessManager` 的状态、进程引用与日志句柄由锁保护；监控线程带 generation 校验，快速启停时旧监控线程不会覆盖新进程状态；启动 / 停止临界区拒绝重复操作，日志文件名自动避让冲突，`terminate` 超时强制 `kill` 有回归覆盖。
- **跨平台命令导出**：新增 `powershell` 与 `cmd` 导出格式；Windows 下命令预览 / 复制使用 cmd 兼容引号，POSIX 平台继续使用 `shlex`；shell 脚本固定为 POSIX，`.cmd` 脚本处理 `%` 转义。
- **验证**：165 项测试通过；Windows GUI / CLI 单文件 exe 已重新打包。

## v0.8 更新

- **密钥安全加固**：`--api-key` 不再进入 AI 审计请求、预设文件 / 预设导出、SQLite 历史、JSON 导出、进程日志与命令预览；GUI 输入框掩码显示。`export` 默认输出脱敏占位符，确需可运行命令时显式加 `--include-secrets`。
- **基准报告可复现**：报告 schema 升级到 v2，包含 llama.cpp 版本、硬件快照、完整脱敏配置与样本统计；加载旧报告时兼容 v1 并忽略未知指标字段。
- **CI 与发布自动化**：新增 GitHub Actions 单元测试矩阵（Linux / Windows / macOS，Python 3.11 / 3.12）与标签触发的 Windows exe 构建、Release 资产上传。
- **文档同步**：更新 README、实操指南，并为历史设计文档补充归档说明。
- **验证**：153 项测试通过；Windows GUI / CLI 单文件 exe 已重新打包。

## 功能

- **CLI 闭环**：`estimate / recommend / benchmark / history / audit / export / upgrade / gui`，除 `gui` 外的命令均支持 `--json`。
- **显存账本**：权重 + KV + compute + overhead 分项估算，输出置信区间、置信度与瓶颈判断。
- **自动调参 MVP**：网格搜索 + 估算剪枝，候选数 ≤50；子进程隔离、超时、OOM / 启动失败捕获、停止回滚、最终配置稳定性复测。
- **基准测试**：TTFT、tokens/s、显存峰值、RSS 峰值；支持 warmup、重复 ≥3 次、均值 / 中位数 / 标准差；报告带 schema 版本、llama.cpp 版本、硬件快照与完整脱敏配置。
- **SQLite 历史库**：记录硬件指纹、模型指纹、脱敏参数、基准结果、llama.cpp 版本与时间；支持按模型 / 硬件查询最佳配置，并反哺估算器校准。
- **AI 参数审计（可选）**：把脱敏后的最终参数、显存账本与校验结果交给本地 OpenAI 兼容端点，分析合理性；仅建议，不参与放行。
- **模型兼容性诊断与升级**：启动失败时识别 `unknown model architecture`、`unsupported GGUF version` 等日志，提示当前版本与升级命令；GUI 可确认后调用 WinGet 升级，CLI 提供 `upgrade --check / --yes`。
- **完整参数配置表**：按 llama.cpp 官方参数文档补齐模型加载、MoE / RoPE、采样与生成、KV / 缓存、服务与扩展参数；每个参数带悬停说明，点击 `?` 可打开完整参数文档并定位到对应参数。
- **推荐解释**：显存账本、瓶颈、参数取舍、置信度、质量与 OOM 风险。
- **配置导出**：llama-server 启动参数、shell / PowerShell / cmd 脚本、JSON；默认对 API key 脱敏，`--include-secrets` 可显式包含。
- **Tkinter 薄展示层**：与 core 解耦的暗色图形界面；指标名支持悬停解释，顶栏提供完整指标词典、参数文档与硬件检测入口。
- **两套界面布局**：顶栏「主题」下拉可在 **现代**（侧栏 + `配置 / 估算 / 校验 / 运行` 分页）与 **经典**（单页双栏）之间切换；切换保留当前配置与页面，选择记录在 `~/.llama-config/ui.json`。
- **实时日志与文档窗口**：运行日志窗口打开后每 600ms 自动拉取最新输出，位于底部时自动跟随、上翻时保持位置；参数文档、指标说明与日志均带纵向滚动条并支持鼠标滚轮。

## 安装与运行

需要 Python 3.11+（Tkinter 随官方安装包提供）。

```bash
pip install -e .

llama-config            # 启动 Tkinter 界面
llama-config --check    # 环境自检（无 GUI）
llama-config --version
```

`llama-server` 需要在 `PATH` 中，或在参数里用 `--server` 指定完整路径。

### 界面速览

- **现代布局**（默认）：左侧栏切换 `配置 / 估算 / 校验 / 运行`；`配置` 页集中参数卡片，`估算` 页展示显存账本与建议，`校验` 页展示启动前静态检查结果，`运行` 页管理进程、日志与基准。
- **经典布局**：沿用早期单页双栏，左侧配置、右侧指标同屏显示。
- 顶栏可切换目标模式与预设、查看指标说明 / 参数文档、检测硬件、保存预设，以及切换界面主题。
- 「查看日志」窗口会持续刷新 llama-server 输出，无需关闭重开。

### 可选依赖

```bash
pip install -e ".[perf]"   # psutil：更准确的进程 RSS 采样
```

### 打包为 exe

```powershell
powershell -ExecutionPolicy Bypass -File .\build.ps1
```

产物在 `dist/`：

- `llama-config.exe`：双击直接启动图形界面（无控制台窗口）。
- `llama-config-cli.exe`：命令行版本，用法与 `llama-config` 相同。

脚本会自动安装 PyInstaller（如缺失），单文件打包，内置 Tkinter、psutil 与完整参数文档，无需目标机器安装 Python。

## CLI 闭环

```bash
# 1. 显存账本
llama-config estimate --model model.gguf --ctx 32768 --ngl 32 --kv q8_0 --json

# 2. 静态推荐 + 解释
llama-config recommend --model model.gguf --objective min_vram --json

# 3. 自动调参（需要真实 llama-server）
llama-config recommend --model model.gguf --objective max_tps \
  --auto --budget 10m --max-candidates 50 --stability-runs 1 --json

# 4. 基准并写入历史库
llama-config benchmark --model model.gguf --repeat 3 --warmup 1 --out report.json
llama-config benchmark --model model.gguf --url http://127.0.0.1:18080 --repeat 1 --warmup 0

# 5. 历史库
llama-config history list --model model.gguf --json
llama-config history best --model model.gguf --objective max_tps --current-hardware --json

# 6. 审计最终参数（确定性校验 + 可选 AI 合理性分析）
llama-config audit --model model.gguf --ctx 32768 --ngl 32 --json
llama-config audit --model model.gguf --from-history --ai \
  --ai-endpoint http://127.0.0.1:18080/v1/chat/completions --json

# 7. 导出（默认对 API key 脱敏）
llama-config export --model model.gguf --format llama-server
llama-config export --model model.gguf --format shell --out run.sh
llama-config export --model model.gguf --format json
llama-config export --model model.gguf --format powershell --out run.ps1
llama-config export --model model.gguf --format cmd --out run.cmd
llama-config export --model model.gguf --format shell --include-secrets --out run.sh

# 8. 检查/升级 llama-server（Windows / WinGet）
llama-config upgrade --check
llama-config upgrade --check --json
llama-config upgrade --yes
```

`audit` 默认只跑确定性校验；加 `--ai` 才会调用本地 OpenAI 兼容端点。AI 结果标记为 advisory，默认不改变退出码；需要把 AI `danger` 视为失败时加 `--strict-ai`。默认只允许 localhost 端点，远程端点必须显式加 `--allow-remote-ai`。

`upgrade --check` 只读检查当前版本、安装来源和可用更新；`upgrade --yes` 仅支持 WinGet 安装（包 ID `ggml.llamacpp`），执行前会确认没有运行中的 `llama-server`。GUI 在模型因版本过旧启动失败时会给出诊断，并可在用户确认后通过 WinGet 升级。

目标：

- `max_tps`：最大化 tokens/s。
- `min_vram`：最小化显存峰值。
- `max_ctx_under_vram_limit`：在显存预算内最大化上下文。

`--budget` 支持 `30s` / `10m` / `1h`。自动调参不承诺固定低延迟返回，按预算执行；候选硬上限为 50。

## 数据与隐私

- 默认本地运行，不上传模型、路径、基准或历史数据。
- AI 审计默认关闭；启用后只发送脱敏参数（不含模型路径、服务地址、alias 与 API key），且默认仅允许 localhost 端点、拒绝重定向到非 localhost。
- API key 不写入预设、预设导出、SQLite 历史、基准报告、JSON 导出、进程日志与命令预览；导出命令默认显示 `<redacted>`，需要真实密钥时显式加 `--include-secrets`。
- 历史库默认位于 `~/.llama-config/history.sqlite3`。
- 预设位于系统配置目录下的 `llama-config/presets.toml`；界面主题偏好位于 `~/.llama-config/ui.json`。
- `upgrade` 仅在用户显式执行 `--yes` 或 GUI 确认后调用本机 `winget`，不会后台上传数据。
- 路径参数通过 argv 列表传递给子进程，不经过 shell 拼接，避免命令注入。

## 支持矩阵

| 项目 | 支持情况 |
|---|---|
| OS | Windows、Linux、macOS（Python 3.11+） |
| GPU | NVIDIA CUDA（`nvidia-smi`）、AMD ROCm（`rocm-smi`）、Apple Metal；无 GPU 时按 CPU 估算 |
| llama.cpp | 通过 `llama-server --version` 记录版本与 build 号；通过 `--help` 探测参数能力，未知时不做兼容性阻断。已适配 b13408：`--load-mode`（替代 `--no-mmap` / `--mlock`）、`--flash-attn on/off`、新增 KV 精度（`f8_e4m3`、`iq4_nl` 等）；启动失败可诊断模型架构/GGUF 版本不兼容并引导升级 |
| 基准复现 | 报告 schema v2 与历史库记录 llama.cpp 版本、硬件 / OS / GPU 驱动快照、模型指纹、完整脱敏配置与样本统计 |
| 基准 | 需要可运行的 `llama-server`；CI 只跑单测与估算回归，不依赖真实模型 |

未在当前环境验证的组合会在估算 / 推荐中标注为低置信度，并以实测基准为准。

## 目录结构

```
llama_config/
  cli.py             CLI 闭环入口
  core/
    config.py        数据模型（LaunchConfig / EstimateResult / ...）
    ai_audit.py      AI 参数审计（脱敏上下文 / OpenAI 兼容适配器）
    gguf.py          GGUF header 解析
    naming.py        --alias 名称生成
    hardware.py      GPU / RAM / CPU 检测
    estimator.py     显存估算、置信区间与校准
    policy.py        省内存策略推荐
    recommendation.py 推荐解释（账本 / 瓶颈 / 取舍 / 风险）
    validator.py     参数冲突校验
    command.py       argv 构建 / 预览
    export.py        llama-server / shell / JSON 导出
    optimizer.py     自动调参（搜索 / 剪枝 / 子进程 / 回滚 / 复测）
    benchmark.py     基准采集、聚合与报告
    db.py            SQLite 历史库与校准
    version.py       llama.cpp 版本探测
    presets.py       TOML 预设存储
    process.py       进程状态机与日志
    guard.py         启动前预检 / 停止后释放校验
    service.py       组合成 UI 状态
  ui/
    theme.py         暗色调色板、现代 / 经典布局主题与通用控件
    main_window.py   主窗口（现代侧栏 / 经典单页、日志与文档窗口）
docs/                方案、计划与原型
tests/               core / CLI 单元测试
```

## 文档

- [开发计划](docs/开发计划.md)：v0.1 范围、阶段与验收指标。
- [实操指南 v0.9](docs/llama-config%20实操指南%20v0.2.md)：安装、CLI 闭环、AI 参数审计、模型兼容性诊断与升级、完整参数配置、调参、基准与故障排查（文件名沿用 v0.2）。
- [llama-server 参数](docs/llama-server%20参数.md)：GUI 参数表与完整参数文档的参考来源。
- [方案 v0.2](docs/llama-config%20方案%20v0.2.md)：目标、指标与模块设计。
- [交互原型](docs/原型.html)：界面参考。

## 测试

```bash
pip install -e ".[dev]"
python -m pytest -q
```

覆盖 GGUF 解析、显存估算与置信区间、策略收敛、校验阻断、命令行构建与跨平台引号 / PowerShell / cmd 导出、TOML 预设、进程状态机与并发启停 / 强制终止、基准与 SSE 解析、SQLite 历史与校准、自动调参剪枝 / OOM / 回滚 / 稳定性复测、推荐解释、AI 审计与导出 / 预设 / 历史 / 日志的密钥脱敏、基准报告 schema 兼容、llama-server 兼容性诊断与升级辅助、CLI 八个命令与 `--json`；当前 165 项通过。

## 设计约束

- 质量护栏：q8_0 KV 默认启用；`q4_0` 默认不启用，启用时红色警示。
- 估算值标注为“建议值”，真实峰值以 `BenchmarkHarness` 实测为准；历史样本会反哺校准系数。
- 预览命令、实际 `Popen` 与导出共用 `CommandBuilder.build_argv`，不存在多套拼接逻辑；展示格式按平台或导出目标选择，Windows 可直接复制运行。
- 进程状态与 generation 由锁保护，过期监控线程不会修改新进程状态；停止超时会升级为强制 `kill`。
- 自动调参每次试验使用独立子进程，失败或结束后停止进程回滚。
- AI 审计只做建议：确定性 `Validator` 仍是唯一阻断器；AI 输入脱敏，默认仅 localhost，远程需显式开关。
- API key 按敏感字段处理：默认不落盘、不外发、不进日志与预览；只有 `export --include-secrets` 显式要求时才出现在导出结果中。
- 停止后对比启动前基线，GPU 显存 / 主要 RSS 应回到 ±5%。
