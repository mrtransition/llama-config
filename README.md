# llama-config v0.2

可视化配置 `llama-server`，把 Ollama 默认配置里“替你做了但没显式说出来”的省内存杠杆交到用户手里：
**显式 ctx、q8_0 KV、单并发、Flash Attention、按需释放**，并用同一套 argv 预览 / 启动，附带显存估算与基准对比。

## 功能

- **分层参数界面**：常用 / 进阶 / 专家；KV 精度与并发槽位放在常用层。
- **GGUF 元数据读取**：纯标准库解析 `block_count`、`context_length`、`embedding_length`、KV heads，解析失败自动进入估算模式。
- **显存估算**：权重 + KV × 并发 + overhead，输出 `FULL_GPU / HYBRID / OOM` 与推荐 `-ngl` 区间。
- **省内存策略**：`MemoryPolicyEngine` 根据硬件与模型推荐 q8_0 KV、np=1、flash-attn，必要时压缩 ctx / ngl，并标注质量风险。
- **启动前校验**：ctx 超上限、KV 量化缺少 flash-attn、Mirostat 覆盖、并发倍增、`--mlock` 冲突等；`danger` 默认阻断，可显式覆盖。
- **进程管理**：显式启动 / 停止，日志落盘，`terminate → kill`，停止后校验显存 / RSS 是否回到基线。
- **基准对比**：流式调用 `/completion` 采集 TTFT、tokens/s、显存峰值，可与 Ollama 基线（版本 + digest）对比并保存 JSON 报告。
- **模型历史**：最近使用的模型自动记录并置顶，重启后恢复上次选择。
- **服务端口**：进阶参数可改 `--port`，启动前预检占用，运行中锁定，状态栏与基准自动使用该端口。
- **API 模型名**：自动填 `--alias`（Ollama blob 会从本地 manifests 还原为 `模型名:tag`），三方工具用 `/v1/models` 的 `id` 即可调用。
- **预设**：TOML schema v1，保存全部字段；原子写入，解析失败保留上一份配置；支持 JSON 导入 / 导出。

## 运行

需要 Python 3.11+（Tkinter 随官方安装包提供）。

```bash
# 直接运行
python -m llama_config

# 或安装为命令
pip install -e .
llama-config
```

环境自检（无 GUI）：

```bash
python -m llama_config --check
```

`llama-server` 需要在 `PATH` 中，或在预设里填写完整 `server-path`。

### 可选依赖

```bash
pip install -e ".[perf]"   # psutil：更准确的进程 RSS 采样
```

没有 `psutil` 时，Linux 会回退读取 `/proc/<pid>/status`；Windows 上 RSS 显示为 0，其余功能不受影响。

## 目录结构

```
llama_config/
  core/
    config.py       数据模型（LaunchConfig / EstimateResult / ...）
    gguf.py         GGUF header 解析
    hardware.py     GPU / RAM / CPU 检测
    estimator.py    显存估算与 -ngl 推荐
    policy.py       省内存策略推荐
    validator.py    参数冲突校验
    command.py      argv 构建 / 预览
    presets.py      TOML 预设存储
    process.py      进程状态机与日志
    guard.py        启动前预检 / 停止后释放校验
    benchmark.py    基准采集与 Ollama 基线
    service.py      组合成 UI 状态
  ui/
    theme.py        暗色主题与控件
    main_window.py  主窗口
docs/               方案与原型
tests/              core 单元测试
```

## 文档

- [实操指南 v0.2](docs/llama-config%20实操指南%20v0.2.md)：安装、选模型、调参、启动、基准与故障排查。
- [方案 v0.2](docs/llama-config%20方案%20v0.2.md)：目标、指标与模块设计。
- [交互原型](docs/原型.html)：界面参考。

## 测试

```bash
python -m unittest discover -s tests -v
```

覆盖 GGUF 解析（含损坏文件回退）、显存估算、策略收敛、校验阻断、命令行构建、TOML 预设往返 / 损坏保留、进程状态机、基准对比。

## 设计约束

- 质量护栏：q8_0 KV 默认启用；`q4_0` 默认不启用，启用时红色警示。
- 估算值标注为“建议值”，真实峰值以 `BenchmarkHarness` 实测为准。
- 预览命令与实际 `Popen` 共用 `CommandBuilder.build_argv`，不存在两套拼接逻辑。
- 停止后对比启动前基线，GPU 显存/主要 RSS 应回到 ±5%。
