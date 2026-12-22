from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

from _fixtures import base_config, sample_hw, sample_model

from llama_config.core.ai_audit import build_audit_context
from llama_config.core.benchmark import (
    REPORT_SCHEMA_VERSION,
    load_result,
    result_to_dict,
    save_result,
)
from llama_config.core.command import CommandBuilder, mask_command
from llama_config.core.config import BenchmarkMetrics, BenchmarkResult, CheckItem, CheckLevel, ValidationResult
from llama_config.core.db import HistoryDB
from llama_config.core.estimator import VramEstimator
from llama_config.core.export import export_json, export_llama_server, export_shell_script
from llama_config.core.presets import PresetStore
from llama_config.core.process import ProcessManager

SECRET = "sk-super-secret-value"


class SecretSafetyTests(unittest.TestCase):
    def test_public_dict_removes_api_key(self):
        config = base_config(api_key=SECRET)
        self.assertNotIn("api_key", config.to_public_dict())
        self.assertEqual(config.to_dict()["api_key"], SECRET)

    def test_ai_audit_context_excludes_api_key(self):
        model = sample_model()
        config = base_config(model_path=model.path, api_key=SECRET)
        hw = sample_hw()
        estimate = VramEstimator().estimate(model, config, hw)
        validation = ValidationResult(
            [CheckItem(CheckLevel.WARN, "ctx-note", "check")]
        )
        context = build_audit_context(
            model, hw, config, estimate, validation, objective="max_tps"
        )
        raw = json.dumps(context, ensure_ascii=False)
        self.assertNotIn("api_key", context["config"])
        self.assertNotIn(SECRET, raw)

    def test_export_json_and_commands_redact_by_default(self):
        config = base_config(api_key=SECRET)
        payload = json.loads(export_json(config))
        self.assertNotIn("api_key", payload["config"])
        self.assertNotIn(SECRET, export_json(config))
        for text in (
            export_llama_server(config),
            export_shell_script(config),
            CommandBuilder().preview(config),
            mask_command(["llama-server", "--api-key", SECRET]),
        ):
            self.assertIn("redacted", text)
            self.assertNotIn(SECRET, text)
        self.assertIn(SECRET, export_json(config, include_secrets=True))
        self.assertIn(SECRET, export_llama_server(config, include_secrets=True))
        self.assertIn(SECRET, export_shell_script(config, include_secrets=True))

    def test_presets_do_not_persist_or_load_api_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "presets.toml"
            store = PresetStore(path)
            store.upsert("m", "p", base_config(api_key=SECRET))
            text = path.read_text(encoding="utf-8")
            self.assertNotIn(SECRET, text)
            self.assertNotIn("api-key", text)
            legacy = path.read_text(encoding="utf-8").replace(
                "ctx-size = 32768", f"ctx-size = 32768\napi-key = \"{SECRET}\""
            )
            path.write_text(legacy, encoding="utf-8")
            loaded = PresetStore(path).load()[0].config
            self.assertEqual(loaded.api_key, "")
            self.assertEqual(loaded.ctx_size, 32768)
            export = Path(tmp) / "presets.json"
            store.export_json(export)
            self.assertNotIn(SECRET, export.read_text(encoding="utf-8"))

    def test_history_and_report_do_not_store_api_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = HistoryDB(str(Path(tmp) / "history.sqlite3"))
            config = base_config(api_key=SECRET)
            model = sample_model()
            db.record(model=model, hardware=sample_hw(), config=config)
            record = db.list_records()[0]
            db.close()
            self.assertNotIn(SECRET, json.dumps(record.config))
            self.assertNotIn("api_key", record.config)

            report_path = Path(tmp) / "report.json"
            result = BenchmarkResult(
                config_summary={"config": config.to_public_dict()},
                llama_version="b13408",
                hardware={"gpu_name": "Test GPU"},
                metrics=BenchmarkMetrics(tokens_per_second=42.0),
            )
            save_result(result, str(report_path))
            text = report_path.read_text(encoding="utf-8")
            self.assertNotIn(SECRET, text)
            payload = json.loads(text)
            self.assertEqual(payload["schema_version"], REPORT_SCHEMA_VERSION)
            loaded = load_result(str(report_path))
            self.assertEqual(loaded.llama_version, "b13408")
            self.assertEqual(loaded.hardware["gpu_name"], "Test GPU")
            self.assertEqual(result_to_dict(loaded)["schema_version"], REPORT_SCHEMA_VERSION)

    def test_load_result_ignores_unknown_metric_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.json"
            path.write_text(json.dumps({
                "metrics": {"tokens_per_second": 12.5, "future_metric": 1},
                "samples": [{"ttft_ms": 100.0, "future_sample": "x"}],
            }), encoding="utf-8")
            loaded = load_result(str(path))
        self.assertAlmostEqual(loaded.metrics.tokens_per_second, 12.5)
        self.assertAlmostEqual(loaded.samples[0].ttft_ms, 100.0)

    def test_process_log_masks_api_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "sleep.py"
            script.write_text("import time\ntime.sleep(0.2)\n", encoding="utf-8")
            manager = ProcessManager(log_dir=Path(tmp) / "logs")
            argv = [sys.executable, str(script), "--api-key", SECRET]
            try:
                self.assertTrue(manager.start(argv, port=65530, ready_timeout=0.5))
                deadline = time.time() + 2
                text = ""
                while time.time() < deadline:
                    if manager.log_path and manager.log_path.exists():
                        text = manager.log_path.read_text(encoding="utf-8", errors="replace")
                        if "$ " in text:
                            break
                    time.sleep(0.05)
                self.assertIn("redacted", text)
                self.assertNotIn(SECRET, text)
            finally:
                manager.shutdown()


if __name__ == "__main__":
    unittest.main()
