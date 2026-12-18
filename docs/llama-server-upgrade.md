# llama-server 升级指南（Windows / WinGet）

记录本机 `llama-server` 的安装方式与标准升级流程，供后续升级直接照做。

## 环境信息

| 项 | 值 |
|---|---|
| 安装方式 | WinGet（winget） |
| 包 ID | `ggml.llamacpp` |
| 包全名 | `llama.cpp` |
| 构建变体 | Vulkan x64（`llama-bxxxxx-bin-win-vulkan-x64.zip`） |
| 安装路径 | `C:\Users\mrtra\AppData\Local\Microsoft\WinGet\Packages\ggml.llamacpp_Microsoft.Winget.Source_8wekyb3d8bbwe\` |
| 依赖 | `Microsoft.VCRedist.2015+.x64`（WinGet 自动处理） |

> 该包同时提供 `llama-cli`、`llama-bench`、`llama-quantize`、`llama-server` 等命令行别名，升级时一并更新。

## 快速升级（直接复制执行）

在 Git Bash 中依次执行：

```bash
# 1. 查看当前版本
llama-server --version

# 2. 查看是否有新版本（对比“版本”与“可用”两列）
winget list --id ggml.llamacpp

# 3. 确认 llama-server 未在运行（占用旧二进制会导致升级失败）
tasklist | grep -i llama      # 无输出表示未运行
# 如正在运行：先停止对应进程（taskkill //PID <pid> //F 或 PowerShell: Stop-Process -Name llama-server -Force）

# 4. 执行升级
winget upgrade --id ggml.llamacpp --accept-source-agreements --accept-package-agreements

# 5. 验证
llama-server --version
winget list --id ggml.llamacpp
```

## 使用工具检查与升级

`llama-config` 可以只读检查当前 `llama-server` 版本、安装来源与可用更新：

```bash
llama-config upgrade --check
llama-config upgrade --check --json
```

确认后执行 WinGet 升级（`--yes` 跳过交互确认）：

```bash
llama-config upgrade --yes
```

- 仅支持识别到的 WinGet 安装（包 ID `ggml.llamacpp`）；手动安装会提示按本文档升级。
- 执行升级前会检查是否有运行中的 `llama-server.exe`，存在时拒绝升级。
- GUI 启动模型失败并命中 `unknown model architecture`、`unsupported GGUF version` 等日志时，会提示当前版本、模型架构，并可在确认后直接调用 WinGet 升级。
- 升级完成后需重新启动 `llama-server`；模型与配置文件不会被修改。

## 详细步骤说明

1. **查当前版本**：`llama-server --version`，输出形如 `version: 1.2.0-dev (build 13408, commit 7dcd1aff8)`，括号内 `build` 数字即内部版本号（b13408）。
2. **查可用更新**：`winget list --id ggml.llamacpp`，关注 `版本`（已装）与 `可用`（最新）两列；也可用 `winget search --id ggml.llamacpp` 查看源里的最新版。
3. **停服务**：升级前确保没有 `llama-server.exe` 进程。Windows 还可用 `Get-Process llama-server`（PowerShell）确认。
4. **升级**：`winget upgrade --id ggml.llamacpp --accept-source-agreements --accept-package-agreements` 会自动下载最新版、校验、替换二进制并刷新命令行别名。
5. **验证**：再次执行第 1、2 步，确认版本号已变为最新且无残留旧进程。

## 注意事项

- **PATH 归属警告**：升级后可能出现 `WinGet ... 路径已存在但未由 WinGet 管理` 之类的提示，属正常现象，无需处理。
- **运行中的服务**：若 `llama-server` 作为后台服务常驻，务必先停服务再升级，否则可能因文件被占用而失败。
- **模型文件不受影响**：升级只替换程序本体，已下载的 GGUF 模型、配置文件保持不变。
- **回滚**：WinGet 不提供便捷回滚；如需旧版本，需从 [llama.cpp Releases](https://github.com/ggml-org/llama.cpp/releases) 手动下载对应构建替换。

## 升级记录

| 日期 | 从 | 到 | 备注 |
|---|---|---|---|
| 2026-12-18 | b10448（0.1.0-dev, Clang 20.1.8） | b13408（1.2.0-dev, Clang 22.1.8） | WinGet 升级，Vulkan x64 构建，验证通过 |
