"""llama-server 安装来源识别、模型不兼容诊断与升级辅助。"""

from __future__ import annotations

import csv
import io
import os
import re
import shlex
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Any, Callable

from .version import detect_llama_version

WINGET_PACKAGE_ID = "ggml.llamacpp"
UPGRADE_DOC = "docs/llama-server-upgrade.md"
_CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0

Runner = Callable[..., subprocess.CompletedProcess[str]]

_UNSUPPORTED_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"unsupported\s+gguf\s+version(?:\s*[:=]?\s*([\w.\-]+))?",
            re.IGNORECASE,
        ),
        "GGUF 格式版本不受当前 llama-server 支持",
    ),
    (
        re.compile(
            r"unknown\s+(?:model\s+)?architecture(?:\s*[:=]\s*['\"]?|\s+['\"]?)"
            r"([\w.\-]+)",
            re.IGNORECASE,
        ),
        "当前 llama-server 不识别该模型架构",
    ),
    (
        re.compile(
            r"unsupported\s+(?:model\s+)?architecture(?:\s*[:=]\s*['\"]?|\s+['\"]?)"
            r"([\w.\-]+)",
            re.IGNORECASE,
        ),
        "当前 llama-server 不支持该模型架构",
    ),
    (
        re.compile(
            r"(?:unknown|unsupported|unrecognized)\s+model\s+type"
            r"(?:\s*[:=]\s*['\"]?|\s+['\"]?)([\w.\-]+)",
            re.IGNORECASE,
        ),
        "当前 llama-server 不支持该模型类型",
    ),
    (
        re.compile(
            r"architecture\s+['\"]?([\w.\-]+)['\"]?\s+(?:is\s+)?"
            r"(?:not\s+supported|unsupported)",
            re.IGNORECASE,
        ),
        "当前 llama-server 不支持该模型架构",
    ),
    (
        re.compile(
            r"model\s+architecture\s+['\"]?([\w.\-]+)['\"]?\s+not\s+supported",
            re.IGNORECASE,
        ),
        "当前 llama-server 不支持该模型架构",
    ),
)


def _is_windows() -> bool:
    return os.name == "nt"


def _run(
    argv: list[str],
    *,
    runner: Runner | None = None,
    timeout: float = 60.0,
) -> subprocess.CompletedProcess[str]:
    run = runner or subprocess.run
    kwargs: dict[str, Any] = {
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": timeout,
    }
    if _is_windows():
        kwargs["creationflags"] = _CREATE_NO_WINDOW
    return run(argv, **kwargs)


def format_command(argv: list[str]) -> str:
    if not argv:
        return ""
    if _is_windows():
        return subprocess.list2cmdline(argv)
    return shlex.join(argv)


def resolve_server_binary(server_path: str) -> str:
    if not server_path:
        return ""
    found = shutil.which(server_path)
    if found:
        return found
    return server_path if os.path.isfile(server_path) else ""


def detect_install_source(binary: str) -> tuple[str, str]:
    if not binary:
        return "missing", ""
    normalized = os.path.normpath(binary).replace("\\", "/").lower()
    if f"/winget/packages/{WINGET_PACKAGE_ID}_" in normalized:
        return "winget", WINGET_PACKAGE_ID
    return "manual", ""


def winget_upgrade_command() -> list[str]:
    return [
        "winget",
        "upgrade",
        "--id",
        WINGET_PACKAGE_ID,
        "--exact",
        "--accept-source-agreements",
        "--accept-package-agreements",
        "--disable-interactivity",
    ]


def check_winget_update(runner: Runner | None = None) -> tuple[bool | None, str, str]:
    if not _is_windows():
        return None, "", "仅 Windows / WinGet 支持自动检查更新"
    if not shutil.which("winget"):
        return None, "", "未检测到 winget"
    argv = [
        "winget",
        "list",
        "--id",
        WINGET_PACKAGE_ID,
        "--exact",
        "--source",
        "winget",
        "--upgrade-available",
        "--include-unknown",
        "--disable-interactivity",
    ]
    try:
        proc = _run(argv, runner=runner, timeout=20.0)
    except (OSError, subprocess.SubprocessError) as exc:
        return None, "", f"查询 WinGet 更新失败：{exc}"
    output = (proc.stdout or "") + "\n" + (proc.stderr or "")
    package = WINGET_PACKAGE_ID.lower()
    for line in output.splitlines():
        if package not in line.lower():
            continue
        tokens = line.split()
        indices = [i for i, token in enumerate(tokens) if token.lower() == package]
        if not indices:
            continue
        index = indices[0]
        latest = tokens[index + 2] if len(tokens) > index + 2 else ""
        return True, latest, ""
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip().splitlines()
        return None, "", detail[-1][:200] if detail else f"WinGet 退出码 {proc.returncode}"
    return False, "", ""


def running_server_pids(runner: Runner | None = None) -> list[int]:
    if not _is_windows():
        return []
    argv = [
        "tasklist",
        "/FI",
        "IMAGENAME eq llama-server.exe",
        "/FO",
        "CSV",
        "/NH",
    ]
    try:
        proc = _run(argv, runner=runner, timeout=10.0)
    except (OSError, subprocess.SubprocessError):
        return []
    pids: list[int] = []
    reader = csv.reader(io.StringIO(proc.stdout or ""))
    for row in reader:
        if len(row) < 2 or row[0].strip().lower() != "llama-server.exe":
            continue
        try:
            pids.append(int(row[1]))
        except ValueError:
            continue
    return pids


@dataclass
class ServerUpgradeStatus:
    server_path: str = "llama-server"
    binary: str = ""
    version: str = ""
    install_source: str = "missing"
    package_id: str = ""
    update_available: bool | None = None
    latest_version: str = ""
    update_command: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def update_command_text(self) -> str:
        return format_command(self.update_command)

    def to_dict(self) -> dict[str, Any]:
        return {
            "server_path": self.server_path,
            "binary": self.binary,
            "version": self.version,
            "install_source": self.install_source,
            "package_id": self.package_id,
            "update_available": self.update_available,
            "latest_version": self.latest_version,
            "update_command": self.update_command,
            "update_command_text": self.update_command_text,
            "notes": list(self.notes),
        }


def server_upgrade_status(
    server_path: str = "llama-server",
    *,
    check_updates: bool = False,
    runner: Runner | None = None,
) -> ServerUpgradeStatus:
    binary = resolve_server_binary(server_path)
    status = ServerUpgradeStatus(server_path=server_path, binary=binary)
    if not binary:
        status.notes.append(f"未找到 llama-server：{server_path}")
        return status
    status.version = detect_llama_version(binary)
    status.install_source, status.package_id = detect_install_source(binary)
    if status.install_source == "winget":
        status.update_command = winget_upgrade_command()
    else:
        status.notes.append("非 WinGet 安装，需要按升级文档手动更新")
    if not check_updates or status.install_source != "winget":
        return status
    available, latest, note = check_winget_update(runner)
    status.update_available = available
    status.latest_version = latest
    if note:
        status.notes.append(note)
    return status


@dataclass
class UpgradeResult:
    ok: bool = False
    message: str = ""
    before: ServerUpgradeStatus | None = None
    after: ServerUpgradeStatus | None = None
    command: list[str] = field(default_factory=list)
    output_tail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "message": self.message,
            "before": self.before.to_dict() if self.before else None,
            "after": self.after.to_dict() if self.after else None,
            "command": self.command,
            "command_text": format_command(self.command),
            "output_tail": self.output_tail,
        }


def upgrade_server(
    server_path: str = "llama-server",
    *,
    runner: Runner | None = None,
    timeout: float = 600.0,
) -> UpgradeResult:
    before = server_upgrade_status(server_path, runner=runner)
    if before.install_source != "winget":
        reason = before.install_source
        message = (
            f"当前 llama-server 安装来源为 {reason}，无法自动升级；"
            f"请按 {UPGRADE_DOC} 手动更新。"
        )
        return UpgradeResult(
            ok=False,
            message=message,
            before=before,
            command=before.update_command,
        )
    pids = running_server_pids(runner)
    if pids:
        message = (
            "llama-server 正在运行（PID "
            + ", ".join(str(pid) for pid in pids)
            + "），请先停止后再升级。"
        )
        return UpgradeResult(
            ok=False,
            message=message,
            before=before,
            command=before.update_command,
        )
    command = winget_upgrade_command()
    try:
        proc = _run(command, runner=runner, timeout=timeout)
    except subprocess.TimeoutExpired:
        return UpgradeResult(
            ok=False,
            message="WinGet 升级超时，请确认是否弹出权限或交互提示。",
            before=before,
            command=command,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return UpgradeResult(
            ok=False,
            message=f"无法执行 WinGet 升级：{exc}",
            before=before,
            command=command,
        )
    output = (proc.stdout or "") + (proc.stderr or "")
    tail = "\n".join(output.strip().splitlines()[-20:])
    after = server_upgrade_status(server_path, runner=runner)
    if proc.returncode != 0:
        return UpgradeResult(
            ok=False,
            message=f"WinGet 升级失败（退出码 {proc.returncode}）。",
            before=before,
            after=after,
            command=command,
            output_tail=tail,
        )
    if before.version and after.version and before.version == after.version:
        message = f"升级命令已完成，但版本号仍为 {after.version}；请检查 WinGet 输出。"
    else:
        message = (
            f"llama-server 已升级：{before.version or '未知'} -> "
            f"{after.version or '未知'}"
        )
    return UpgradeResult(
        ok=True,
        message=message,
        before=before,
        after=after,
        command=command,
        output_tail=tail,
    )


def detect_unsupported_model(text: str) -> tuple[str, str] | None:
    content = text or ""
    for pattern, reason in _UNSUPPORTED_PATTERNS:
        match = pattern.search(content)
        if match:
            arch = match.group(1) if match.lastindex else ""
            return reason, arch or ""
    return None


@dataclass
class UpgradeAdvice:
    reason: str
    model_arch: str = ""
    current_version: str = ""
    install_source: str = "missing"
    command: list[str] = field(default_factory=list)
    doc: str = UPGRADE_DOC

    @property
    def command_text(self) -> str:
        return format_command(self.command)

    def message(self) -> str:
        lines = ["当前 llama-server 版本不支持该模型。"]
        details: list[str] = []
        if self.reason:
            details.append(f"诊断：{self.reason}")
        if self.model_arch:
            details.append(f"模型架构：{self.model_arch}")
        if self.current_version:
            details.append(f"当前版本：{self.current_version}")
        if details:
            lines.append("；".join(details) + "。")
        if self.install_source == "winget":
            lines.append("请升级 llama-server：")
            lines.append(f"  {self.command_text}")
            lines.append("或运行：llama-config upgrade --yes")
        else:
            lines.append(
                f"未检测到 WinGet 安装；请按 {self.doc} 手动升级 llama-server，"
                "或运行 llama-config upgrade --check 查看状态。"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "reason": self.reason,
            "model_arch": self.model_arch,
            "current_version": self.current_version,
            "install_source": self.install_source,
            "command": self.command,
            "command_text": self.command_text,
            "doc": self.doc,
            "message": self.message(),
        }


def diagnose_unsupported_model(
    log_text: str,
    *,
    model_arch: str = "",
    server_path: str = "llama-server",
    runner: Runner | None = None,
) -> UpgradeAdvice | None:
    match = detect_unsupported_model(log_text)
    if match is None:
        return None
    reason, arch = match
    status = server_upgrade_status(server_path, runner=runner)
    return UpgradeAdvice(
        reason=reason,
        model_arch=arch or model_arch,
        current_version=status.version,
        install_source=status.install_source,
        command=status.update_command,
    )
