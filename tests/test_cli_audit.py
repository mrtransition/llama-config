from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from _fixtures import base_config, sample_hw, sample_model, write_gguf
from test_ai_audit import VALID_CONTENT, fake_ai_server

from llama_config import cli
from llama_config.core.config import BenchmarkMetrics, BenchmarkResult
from llama_config.core.db import HistoryDB

DANGER_CONTENT = json.dumps(
    {
        "verdict": "risky",
        "summary": "存在 OOM 风险",
        "confidence": 0.9,
        "findings": [
            {
                "severity": "danger",
                "code": "oom_risk",
                "message": "显存余量不足",
                "suggestion": "降低 ctx 或 -ngl",
                "evidence": "gpu_total_gb close to vram_gb",
            }
        ],
    },
    ensure_ascii=False,
)


class FakeDetector:
    def detect(self, selected_index: int = 0):
        return sample_hw()


@contextlib.contextmanager
def cli_environment():
    with patch("llama_config.cli.HardwareDetector", FakeDetector):
        yield


def run_cli(args: list[str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(args)
    return code, out.getvalue(), err.getvalue()


class CliAuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.model_path = self.root / "test-q4_k_m.gguf"
        write_gguf(self.model_path)
        self.db_path = str(self.root / "history.sqlite3")

    def tearDown(self):
        self.tmp.cleanup()

    def test_audit_without_ai(self):
        with cli_environment():
            code, out, _ = run_cli([
                "audit", "--model", str(self.model_path),
                "--db", self.db_path, "--json",
            ])
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertIsNone(payload["ai"])
        self.assertFalse(payload["deterministic"]["blocked"])
        self.assertIn("validation", payload)
        self.assertTrue(payload["advisory"])

    def test_audit_with_local_ai(self):
        with fake_ai_server(VALID_CONTENT) as (endpoint, captured):
            with cli_environment():
                code, out, err = run_cli([
                    "audit", "--model", str(self.model_path),
                    "--ai", "--ai-endpoint", endpoint,
                    "--ai-model", "test-model",
                    "--db", self.db_path, "--json",
                ])
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertEqual(payload["ai"]["status"], "ok")
        self.assertEqual(payload["ai"]["verdict"], "needs_attention")
        self.assertEqual(len(payload["ai"]["findings"]), 1)
        self.assertTrue(captured)
        self.assertNotIn("model_path", captured[0]["messages"][1]["content"])

    def test_audit_remote_ai_blocked(self):
        with cli_environment():
            code, out, _ = run_cli([
                "audit", "--model", str(self.model_path),
                "--ai", "--ai-endpoint", "http://example.com/v1/chat/completions",
                "--db", self.db_path, "--json",
            ])
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["ai"]["status"], "error")
        self.assertIn("localhost", payload["ai"]["error"])

    def test_audit_deterministic_danger_returns_nonzero(self):
        with cli_environment():
            code, out, _ = run_cli([
                "audit", "--model", str(self.model_path),
                "--ctx", "999999",
                "--db", self.db_path, "--json",
            ])
        self.assertEqual(code, 1)
        payload = json.loads(out)
        self.assertTrue(payload["deterministic"]["blocked"])
        codes = {item["code"] for item in payload["validation"]}
        self.assertIn("ctx-over-max", codes)

    def test_audit_strict_ai(self):
        with fake_ai_server(DANGER_CONTENT) as (endpoint, _):
            with cli_environment():
                code, out, _ = run_cli([
                    "audit", "--model", str(self.model_path),
                    "--ai", "--ai-endpoint", endpoint,
                    "--db", self.db_path, "--json",
                ])
                strict_code, _, _ = run_cli([
                    "audit", "--model", str(self.model_path),
                    "--ai", "--ai-endpoint", endpoint, "--strict-ai",
                    "--db", self.db_path, "--json",
                ])
        self.assertEqual(code, 0)
        self.assertEqual(strict_code, 1)
        payload = json.loads(out)
        self.assertEqual(payload["ai"]["verdict"], "risky")

    def test_audit_from_history(self):
        db = HistoryDB(self.db_path)
        db.record(
            model=sample_model(path=str(self.model_path)),
            hardware=sample_hw(),
            config=base_config(ctx_size=8192, ngl=16),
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
                "audit", "--model", str(self.model_path),
                "--from-history", "--current-hardware",
                "--db", self.db_path, "--json",
            ])
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["config"]["ctx_size"], 8192)
        self.assertEqual(payload["config"]["ngl"], 16)
        self.assertEqual(payload["benchmark"]["source"], "history")
        self.assertAlmostEqual(payload["benchmark"]["tokens_per_second"], 33.0)

    def test_audit_from_history_without_records(self):
        with cli_environment():
            code, _, err = run_cli([
                "audit", "--model", str(self.model_path),
                "--from-history", "--current-hardware",
                "--db", self.db_path, "--json",
            ])
        self.assertEqual(code, 1)
        self.assertIn("历史库", err)


if __name__ == "__main__":
    unittest.main()
