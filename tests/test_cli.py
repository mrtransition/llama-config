from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from _fixtures import base_config, sample_hw, sample_model, write_gguf

from llama_config import cli
from llama_config.core.config import BenchmarkMetrics, BenchmarkResult
from llama_config.core.db import HistoryDB


class FakeDetector:
    def detect(self, selected_index: int = 0):
        return sample_hw()


@contextlib.contextmanager
def cli_environment():
    with patch("llama_config.cli.HardwareDetector", FakeDetector), patch(
        "llama_config.cli._server_flags", return_value=(None, None)
    ):
        yield


def run_cli(args: list[str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(args)
    return code, out.getvalue(), err.getvalue()


class CliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.model_path = self.root / "test-q4_k_m.gguf"
        write_gguf(self.model_path)
        self.db_path = str(self.root / "history.sqlite3")

    def tearDown(self):
        self.tmp.cleanup()

    def test_estimate_json(self):
        with cli_environment():
            code, out, _ = run_cli([
                "estimate", "--model", str(self.model_path),
                "--db", self.db_path, "--json",
            ])
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["estimate"]["status"], "FULL_GPU")
        self.assertIn("confidence", payload["estimate"])
        self.assertIn("gpu_total_lo_gb", payload["estimate"])
        self.assertEqual(payload["model"]["layers"], 32)
        self.assertIn("preview", payload)

    def test_estimate_respects_ctx_override(self):
        with cli_environment():
            _, small, _ = run_cli([
                "estimate", "--model", str(self.model_path), "--ctx", "4096",
                "--db", self.db_path, "--json",
            ])
            _, large, _ = run_cli([
                "estimate", "--model", str(self.model_path), "--ctx", "32768",
                "--db", self.db_path, "--json",
            ])
        small_total = json.loads(small)["estimate"]["gpu_total_gb"]
        large_total = json.loads(large)["estimate"]["gpu_total_gb"]
        self.assertLess(small_total, large_total)

    def test_estimate_with_config_file(self):
        config_path = self.root / "config.json"
        config_path.write_text(
            json.dumps({
                "config": {
                    "ctx_size": 8192,
                    "ngl": 16,
                    "cache_type_k": "q8_0",
                    "cache_type_v": "q8_0",
                    "parallel": 1,
                    "flash_attn": True,
                }
            }),
            encoding="utf-8",
        )
        with cli_environment():
            code, out, _ = run_cli([
                "estimate", "--model", str(self.model_path),
                "--config", str(config_path), "--db", self.db_path, "--json",
            ])
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["config"]["ctx_size"], 8192)
        self.assertEqual(payload["config"]["ngl"], 16)

    def test_recommend_auto_uses_optimizer(self):
        from llama_config.core.optimizer import TrialResult

        class FakeRunner:
            def __init__(self, *args, **kwargs):
                pass

            def run(self, config):
                return TrialResult(
                    status="ok",
                    ttft_ms=100.0,
                    tokens_per_second=42.0,
                    gpu_peak_gb=5.0,
                )

        with cli_environment(), patch(
            "llama_config.cli.SubprocessTrialRunner", FakeRunner
        ), patch("llama_config.cli.port_in_use", return_value=False), patch(
            "llama_config.cli.detect_llama_version", return_value="test-version"
        ):
            code, out, err = run_cli([
                "recommend", "--model", str(self.model_path),
                "--objective", "max_tps", "--auto",
                "--budget", "10s", "--max-candidates", "4",
                "--stability-runs", "1", "--db", self.db_path, "--json",
            ])
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertTrue(payload["stable"])
        self.assertIsNotNone(payload["best_config"])
        self.assertIn("preview", payload)
        self.assertIn("explanation", payload)

    def test_recommend_json_applies_memory_policy(self):
        with cli_environment():
            code, out, _ = run_cli([
                "recommend", "--model", str(self.model_path),
                "--objective", "min_vram", "--kv", "f16", "--parallel", "2",
                "--db", self.db_path, "--json",
            ])
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["config"]["cache_type_k"], "q8_0")
        self.assertEqual(payload["config"]["parallel"], 1)
        self.assertTrue(payload["ledger"])
        self.assertIn("bottleneck", payload)
        self.assertIn("validation", payload)
        self.assertIn("preview", payload)

    def test_recommend_invalid_objective_returns_error(self):
        with cli_environment():
            code, _, err = run_cli([
                "recommend", "--model", str(self.model_path),
                "--objective", "nope", "--db", self.db_path, "--json",
            ])
        self.assertEqual(code, 1)
        self.assertIn("错误", err)

    def test_export_llama_server(self):
        with cli_environment():
            code, out, _ = run_cli([
                "export", "--model", str(self.model_path),
                "--format", "llama-server", "--json",
            ])
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["format"], "llama-server")
        self.assertIn("llama-server", payload["output"])
        self.assertIn("--ctx-size", payload["output"])

    def test_export_shell_and_json_formats(self):
        with cli_environment():
            _, shell_out, _ = run_cli([
                "export", "--model", str(self.model_path),
                "--format", "shell", "--json",
            ])
            _, json_out, _ = run_cli([
                "export", "--model", str(self.model_path),
                "--format", "json", "--json",
            ])
        shell = json.loads(shell_out)["output"]
        self.assertTrue(shell.startswith("#!/usr/bin/env sh"))
        inner = json.loads(json.loads(json_out)["output"])
        self.assertEqual(inner["format"], "llama-server")

    def test_export_powershell_and_cmd_formats(self):
        with cli_environment():
            _, ps_out, _ = run_cli([
                "export", "--model", str(self.model_path),
                "--format", "powershell", "--json",
            ])
            _, cmd_out, _ = run_cli([
                "export", "--model", str(self.model_path),
                "--format", "cmd", "--json",
            ])
        powershell = json.loads(ps_out)["output"]
        cmd_script = json.loads(cmd_out)["output"]
        self.assertIn("llama-server", powershell)
        self.assertTrue(powershell.startswith("# llama-server launcher (PowerShell)"))
        self.assertTrue(cmd_script.startswith("@echo off"))
        self.assertIn("llama-server", cmd_script)

    def test_history_list_empty(self):
        with cli_environment():
            code, out, _ = run_cli([
                "history", "list", "--db", self.db_path, "--json",
            ])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), {"records": []})

    def test_history_best_returns_recorded_config(self):
        db = HistoryDB(self.db_path)
        db.record(
            model=sample_model(path=str(self.model_path)),
            hardware=sample_hw(),
            config=base_config(ctx_size=8192),
            result=BenchmarkResult(
                metrics=BenchmarkMetrics(
                    ttft_ms=120.0, tokens_per_second=33.0, gpu_peak_gb=7.5
                )
            ),
            estimated_gpu_gb=7.0,
        )
        db.close()

        with cli_environment():
            code, out, _ = run_cli([
                "history", "best", "--model", str(self.model_path),
                "--current-hardware", "--objective", "max_tps",
                "--db", self.db_path, "--json",
            ])
            list_code, list_out, _ = run_cli([
                "history", "list", "--model", str(self.model_path),
                "--db", self.db_path, "--json",
            ])
        self.assertEqual(code, 0)
        record = json.loads(out)
        self.assertEqual(record["ctx"], 8192)
        self.assertAlmostEqual(record["tokens_per_second"], 33.0)
        self.assertEqual(list_code, 0)
        self.assertEqual(len(json.loads(list_out)["records"]), 1)

    def test_history_best_without_records(self):
        with cli_environment():
            code, out, _ = run_cli([
                "history", "best", "--model", str(self.model_path),
                "--db", self.db_path, "--json",
            ])
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(out), {"record": None})


if __name__ == "__main__":
    unittest.main()
