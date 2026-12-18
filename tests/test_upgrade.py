from __future__ import annotations

import contextlib
import io
import json
import subprocess
import unittest
from unittest.mock import patch

from llama_config import cli
from llama_config.core import upgrade
from llama_config.core.upgrade import (
    ServerUpgradeStatus,
    UpgradeAdvice,
    UpgradeResult,
    check_winget_update,
    detect_install_source,
    detect_unsupported_model,
    diagnose_unsupported_model,
    server_upgrade_status,
    upgrade_server,
    winget_upgrade_command,
)


def run_cli(args: list[str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(args)
    return code, out.getvalue(), err.getvalue()


def fake_runner(stdout: str = "", stderr: str = "", returncode: int = 0, calls=None):
    def run(argv, **kwargs):
        if calls is not None:
            calls.append(argv)
        return subprocess.CompletedProcess(argv, returncode, stdout, stderr)

    return run


class UnsupportedModelDetectionTests(unittest.TestCase):
    def test_detects_unknown_architecture(self):
        text = (
            "llama_model_load: error loading model: "
            "unknown model architecture: 'qwen3'"
        )
        reason, arch = detect_unsupported_model(text)
        self.assertIn("不识别", reason)
        self.assertEqual(arch, "qwen3")

    def test_detects_unsupported_gguf_version(self):
        reason, arch = detect_unsupported_model(
            "failed to load model: unsupported GGUF version 4"
        )
        self.assertIn("GGUF", reason)
        self.assertEqual(arch, "4")

    def test_detects_architecture_not_supported_phrase(self):
        reason, arch = detect_unsupported_model(
            "model architecture 'gemma4' not supported by this binary"
        )
        self.assertIn("不支持", reason)
        self.assertEqual(arch, "gemma4")

    def test_ignores_unrelated_errors(self):
        self.assertIsNone(
            detect_unsupported_model("llama-server: out of memory while loading")
        )


class InstallSourceTests(unittest.TestCase):
    def test_detects_winget_package_path(self):
        binary = (
            "C:\\Users\\me\\AppData\\Local\\Microsoft\\WinGet\\Packages\\"
            "ggml.llamacpp_Microsoft.Winget.Source_8wekyb3d8bbwe\\llama-server.exe"
        )
        self.assertEqual(
            detect_install_source(binary),
            ("winget", "ggml.llamacpp"),
        )

    def test_manual_path(self):
        self.assertEqual(detect_install_source("/usr/bin/llama-server"), ("manual", ""))

    def test_missing_binary(self):
        self.assertEqual(detect_install_source(""), ("missing", ""))


class WingetUpdateTests(unittest.TestCase):
    def test_reports_available_update_and_version(self):
        runner = fake_runner(
            stdout=(
                "Name      ID             Version Available Source\n"
                "llama.cpp ggml.llamacpp  b10448  b13408   winget\n"
            )
        )
        with (
            patch.object(upgrade, "_is_windows", return_value=True),
            patch.object(upgrade.shutil, "which", return_value="winget.exe"),
        ):
            available, latest, note = check_winget_update(runner)
        self.assertTrue(available)
        self.assertEqual(latest, "b13408")
        self.assertEqual(note, "")

    def test_reports_no_update(self):
        runner = fake_runner(stdout="找不到与输入条件匹配的已安装程序包。\r\n")
        with (
            patch.object(upgrade, "_is_windows", return_value=True),
            patch.object(upgrade.shutil, "which", return_value="winget.exe"),
        ):
            available, latest, note = check_winget_update(runner)
        self.assertFalse(available)
        self.assertEqual(latest, "")
        self.assertEqual(note, "")

    def test_reports_unknown_on_runner_error(self):
        def runner(argv, **kwargs):
            raise OSError("winget failed")

        with (
            patch.object(upgrade, "_is_windows", return_value=True),
            patch.object(upgrade.shutil, "which", return_value="winget.exe"),
        ):
            available, latest, note = check_winget_update(runner)
        self.assertIsNone(available)
        self.assertEqual(latest, "")
        self.assertIn("winget failed", note)


class ServerStatusTests(unittest.TestCase):
    def test_missing_binary(self):
        with patch.object(upgrade, "resolve_server_binary", return_value=""):
            status = server_upgrade_status("llama-server")
        self.assertEqual(status.install_source, "missing")
        self.assertTrue(status.notes)

    def test_winget_status_with_update_check(self):
        binary = (
            "C:\\Users\\me\\AppData\\Local\\Microsoft\\WinGet\\Packages\\"
            "ggml.llamacpp_Microsoft.Winget.Source_8wekyb3d8bbwe\\llama-server.exe"
        )
        with (
            patch.object(upgrade, "resolve_server_binary", return_value=binary),
            patch.object(
                upgrade, "detect_llama_version", return_value="1.2.0-dev (build 13408)"
            ),
            patch.object(
                upgrade, "check_winget_update", return_value=(True, "b14000", "")
            ) as check,
        ):
            status = server_upgrade_status("llama-server", check_updates=True)
        check.assert_called_once()
        self.assertEqual(status.install_source, "winget")
        self.assertTrue(status.update_available)
        self.assertEqual(status.latest_version, "b14000")
        self.assertEqual(status.update_command, winget_upgrade_command())
        self.assertIn("winget upgrade", status.update_command_text)

    def test_manual_source_skips_update_check(self):
        with (
            patch.object(upgrade, "resolve_server_binary", return_value="/usr/bin/llama-server"),
            patch.object(upgrade, "detect_llama_version", return_value="build 100"),
            patch.object(upgrade, "check_winget_update") as check,
        ):
            status = server_upgrade_status("/usr/bin/llama-server", check_updates=True)
        check.assert_not_called()
        self.assertEqual(status.install_source, "manual")
        self.assertIsNone(status.update_available)
        self.assertEqual(status.update_command, [])


class AdviceTests(unittest.TestCase):
    def test_diagnose_builds_winget_advice(self):
        status = ServerUpgradeStatus(
            version="1.0.0 (build 1000)",
            install_source="winget",
            package_id="ggml.llamacpp",
            update_command=winget_upgrade_command(),
        )
        with patch.object(upgrade, "server_upgrade_status", return_value=status):
            advice = diagnose_unsupported_model(
                "unknown model architecture: 'qwen3'",
                model_arch="qwen3",
                server_path="llama-server",
            )
        self.assertIsNotNone(advice)
        self.assertEqual(advice.model_arch, "qwen3")
        self.assertEqual(advice.current_version, "1.0.0 (build 1000)")
        self.assertIn("llama-config upgrade --yes", advice.message())
        self.assertIn("winget upgrade", advice.command_text)

    def test_diagnose_manual_advice_points_to_doc(self):
        status = ServerUpgradeStatus(install_source="manual")
        with patch.object(upgrade, "server_upgrade_status", return_value=status):
            advice = diagnose_unsupported_model(
                "unsupported GGUF version 4",
                model_arch="llama",
            )
        self.assertIsNotNone(advice)
        self.assertIn("docs/llama-server-upgrade.md", advice.message())

    def test_no_advice_for_other_errors(self):
        self.assertIsNone(diagnose_unsupported_model("address already in use"))


class UpgradeExecutionTests(unittest.TestCase):
    def test_non_winget_install_is_refused(self):
        before = ServerUpgradeStatus(install_source="manual")
        with patch.object(upgrade, "server_upgrade_status", return_value=before):
            result = upgrade_server("llama-server")
        self.assertFalse(result.ok)
        self.assertIn("手动", result.message)

    def test_running_server_blocks_upgrade(self):
        before = ServerUpgradeStatus(install_source="winget")
        with (
            patch.object(upgrade, "server_upgrade_status", return_value=before),
            patch.object(upgrade, "running_server_pids", return_value=[4321]),
        ):
            result = upgrade_server("llama-server")
        self.assertFalse(result.ok)
        self.assertIn("4321", result.message)

    def test_upgrade_success_reports_old_and_new_version(self):
        before = ServerUpgradeStatus(
            version="1.0.0 (build 1000)", install_source="winget"
        )
        after = ServerUpgradeStatus(
            version="1.2.0-dev (build 13408)", install_source="winget"
        )
        calls: list[list[str]] = []
        runner = fake_runner(stdout="Successfully installed", calls=calls)
        with (
            patch.object(upgrade, "server_upgrade_status", side_effect=[before, after]),
            patch.object(upgrade, "running_server_pids", return_value=[]),
        ):
            result = upgrade_server("llama-server", runner=runner)
        self.assertTrue(result.ok)
        self.assertIn("1000", result.message)
        self.assertIn("13408", result.message)
        self.assertEqual(calls, [winget_upgrade_command()])

    def test_upgrade_failure_returns_output_tail(self):
        before = ServerUpgradeStatus(version="build 1000", install_source="winget")
        after = ServerUpgradeStatus(version="build 1000", install_source="winget")
        runner = fake_runner(stderr="ERROR access denied", returncode=1)
        with (
            patch.object(upgrade, "server_upgrade_status", side_effect=[before, after]),
            patch.object(upgrade, "running_server_pids", return_value=[]),
        ):
            result = upgrade_server("llama-server", runner=runner)
        self.assertFalse(result.ok)
        self.assertIn("升级失败", result.message)
        self.assertIn("access denied", result.output_tail)


class CliUpgradeTests(unittest.TestCase):
    def _status(self) -> ServerUpgradeStatus:
        return ServerUpgradeStatus(
            server_path="llama-server",
            binary="/winget/llama-server",
            version="1.2.0-dev (build 13408)",
            install_source="winget",
            package_id="ggml.llamacpp",
            update_available=True,
            latest_version="b14000",
            update_command=winget_upgrade_command(),
        )

    def test_check_json(self):
        with patch.object(cli, "server_upgrade_status", return_value=self._status()):
            code, out, _ = run_cli(["upgrade", "--check", "--json"])
        payload = json.loads(out)
        self.assertEqual(code, 0)
        self.assertEqual(payload["install_source"], "winget")
        self.assertTrue(payload["update_available"])
        self.assertEqual(payload["latest_version"], "b14000")

    def test_manual_install_returns_nonzero(self):
        status = ServerUpgradeStatus(install_source="manual")
        with patch.object(cli, "server_upgrade_status", return_value=status):
            code, out, _ = run_cli(["upgrade", "--json"])
        payload = json.loads(out)
        self.assertEqual(code, 1)
        self.assertFalse(payload["ok"])
        self.assertIn("docs/llama-server-upgrade.md", payload["message"])

    def test_requires_yes_when_not_tty(self):
        with (
            patch.object(cli, "server_upgrade_status", return_value=self._status()),
            patch.object(cli.sys.stdin, "isatty", return_value=False),
        ):
            code, out, _ = run_cli(["upgrade"])
        self.assertEqual(code, 1)
        self.assertIn("--yes", out)

    def test_yes_executes_upgrade(self):
        status = self._status()
        result = UpgradeResult(ok=True, message="llama-server 已升级")
        with (
            patch.object(cli, "server_upgrade_status", return_value=status),
            patch.object(cli, "upgrade_server", return_value=result) as upgrade_call,
        ):
            code, out, _ = run_cli(["upgrade", "--yes", "--json"])
        payload = json.loads(out)
        upgrade_call.assert_called_once_with("llama-server")
        self.assertEqual(code, 0)
        self.assertTrue(payload["ok"])


class AdviceFormattingTests(unittest.TestCase):
    def test_advice_to_dict_contains_message(self):
        advice = UpgradeAdvice(
            reason="当前 llama-server 不支持该模型架构",
            model_arch="qwen3",
            current_version="build 1000",
            install_source="winget",
            command=["winget", "upgrade"],
        )
        payload = advice.to_dict()
        self.assertEqual(payload["model_arch"], "qwen3")
        self.assertIn("qwen3", payload["message"])
        self.assertEqual(payload["command_text"], "winget upgrade")


if __name__ == "__main__":
    unittest.main()
