from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError

from _fixtures import base_config, sample_hw, sample_model, write_gguf

from llama_config import cli
from llama_config.core.benchmark import (
    BenchmarkHarness,
    BenchmarkResult,
    load_result,
    result_to_dict,
    save_result,
)
from llama_config.core.config import BenchmarkMetrics, LaunchConfig
from llama_config.core.plugins import (
    MetricContext,
    PluginError,
    PluginRegistry,
    PromptSet,
    collect_metric_values,
    load_registry,
)
from llama_config.core.quality import (
    BUILTIN_TASKS,
    QualityReport,
    QualityTask,
    QualityTaskResult,
    extract_choice,
    load_quality_report,
    quality_guard,
    quality_to_dict,
    run_quality,
    save_quality,
)
from llama_config.core.recipe import (
    MODEL_PLACEHOLDER,
    RecipeError,
    apply_recipe,
    build_recipe,
    load_recipe,
    recipe_from_dict,
    save_recipe,
    validate_recipe,
)


class FakeResponse:
    def __init__(self, body: dict):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self) -> bytes:
        return json.dumps(self.body, ensure_ascii=False).encode("utf-8")


class RecipeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.config = base_config(
            api_key="sk-secret-value",
            model_path=r"C:\models\m.gguf",
            server_path=r"C:\tools\llama-server.exe",
            model_draft=r"C:\models\draft.gguf",
            model_url="https://user:pass@example.com/m.gguf?token=abc",
            lora=r"C:\adapters\demo.lora",
        )
        self.model = sample_model(
            path=r"C:\models\m.gguf",
            name="demo-model",
            sha256="abc123",
        )
        self.hardware = sample_hw()
        self.benchmark = BenchmarkResult(
            config_summary={
                "api_key": "leak",
                "config": {
                    "api_key": "leak",
                    "ctx": 4096,
                    "model_path": r"C:\models\m.gguf",
                    "server_path": r"C:\tools\llama-server.exe",
                },
            },
            metrics=BenchmarkMetrics(tokens_per_second=42.5, ttft_ms=123.0),
            plugin_metrics={"custom": {"value": 1}},
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_build_recipe_redacts_paths_and_secrets(self):
        recipe = build_recipe(
            self.config,
            model=self.model,
            hardware=self.hardware,
            estimate={"gpu_total_gb": 5.5},
            benchmark=self.benchmark,
            quality={"correct": 10, "total": 12, "accuracy": 0.8333, "tasks": []},
            name="demo",
            generator_version="1.0.0",
        )
        serialized = json.dumps(recipe.to_dict(), ensure_ascii=False)
        self.assertNotIn("sk-secret-value", serialized)
        self.assertNotIn("user:pass", serialized)
        self.assertNotIn("token=abc", serialized)
        self.assertNotIn(r"C:\models", serialized)
        self.assertNotIn("leak", serialized)
        self.assertEqual(recipe.config["model_path"], MODEL_PLACEHOLDER)
        self.assertEqual(recipe.config["server_path"], "llama-server")
        self.assertEqual(recipe.config["model_draft"], "draft.gguf")
        self.assertEqual(recipe.config["lora"], "demo.lora")
        self.assertEqual(recipe.config["model_url"], "https://example.com/m.gguf")
        self.assertNotIn("api_key", recipe.config)
        self.assertEqual(recipe.model["display_name"], "demo-model")
        self.assertEqual(recipe.model["sha256"], "abc123")
        self.assertEqual(recipe.model["filename"], "m.gguf")
        self.assertNotIn("path", recipe.model)
        self.assertEqual(recipe.benchmark["plugin_metrics"]["custom"]["value"], 1)
        summary_config = recipe.benchmark["config_summary"]["config"]
        self.assertEqual(summary_config["model_path"], MODEL_PLACEHOLDER)
        self.assertEqual(summary_config["server_path"], "llama-server")
        self.assertNotIn("api_key", summary_config)
        self.assertEqual(validate_recipe(recipe), [])
        self.assertEqual(recipe.generator["version"], "1.0.0")

    def test_recipe_roundtrip_and_apply(self):
        recipe = build_recipe(
            self.config,
            model=self.model,
            hardware=self.hardware,
            name="demo",
        )
        path = self.root / "recipe.json"
        save_recipe(recipe, path)
        loaded = load_recipe(path)
        self.assertEqual(loaded.to_dict(), recipe.to_dict())

        with self.assertRaises(RecipeError):
            apply_recipe(loaded)

        applied = apply_recipe(
            loaded,
            model_path="D:/models/local.gguf",
            model_name="local-model",
            server_path="D:/bin/llama-server.exe",
            host="0.0.0.0",
            port=19000,
            alias="local",
        )
        self.assertEqual(applied.model_path, "D:/models/local.gguf")
        self.assertEqual(applied.model_name, "local-model")
        self.assertEqual(applied.server_path, "D:/bin/llama-server.exe")
        self.assertEqual(applied.host, "0.0.0.0")
        self.assertEqual(applied.port, 19000)
        self.assertEqual(applied.alias, "local")
        self.assertEqual(applied.ctx_size, self.config.ctx_size)
        self.assertEqual(applied.api_key, "")

        with_secret = build_recipe(
            self.config, model=self.model, hardware=self.hardware, include_secrets=True
        )
        self.assertEqual(with_secret.config["api_key"], "sk-secret-value")
        self.assertEqual(with_secret.config["model_path"], r"C:\models\m.gguf")
        restored = apply_recipe(with_secret, model_path="D:/models/local.gguf")
        self.assertEqual(restored.api_key, "sk-secret-value")

    def test_validation_reports_issues(self):
        recipe = build_recipe(
            self.config, model=self.model, hardware=self.hardware
        )
        data = recipe.to_dict()
        data["schema_version"] = 99
        data["config"]["ctx_size"] = 0
        data["config"]["port"] = 70000
        data["benchmark"] = {"prompts": []}
        data["quality"] = {"accuracy": 1.0}
        issues = validate_recipe(recipe_from_dict(data))
        joined = " ".join(issues)
        self.assertIn("schema_version", joined)
        self.assertIn("ctx_size", joined)
        self.assertIn("port", joined)
        self.assertIn("metrics", joined)
        self.assertIn("tasks", joined)
        self.assertIn("缺少 config", " ".join(validate_recipe({"config": {}})))

        bad = self.root / "bad.json"
        bad.write_text("{not-json", encoding="utf-8")
        with self.assertRaises(RecipeError):
            load_recipe(bad)


class QualityTests(unittest.TestCase):
    def test_extract_choice(self):
        self.assertEqual(extract_choice("B"), "B")
        self.assertEqual(extract_choice("答案是 c。"), "C")
        self.assertEqual(extract_choice("Answer: D"), "D")
        self.assertEqual(extract_choice("The answer is A."), "A")
        self.assertEqual(extract_choice("没有选项"), "")
        self.assertEqual(extract_choice(""), "")

    def test_run_quality_with_mock_server(self):
        payloads: list[dict] = []

        def fake_post(url, payload, timeout):
            payloads.append(payload)
            if len(payloads) == 2:
                raise URLError("boom")
            index = len(payloads) - 1
            return FakeResponse({"content": BUILTIN_TASKS[index].expected})

        with patch("llama_config.core.quality._post_json", side_effect=fake_post):
            report = run_quality("http://127.0.0.1:18080", max_tokens=4)
        self.assertEqual(report.total, len(BUILTIN_TASKS))
        self.assertEqual(report.correct, len(BUILTIN_TASKS) - 1)
        self.assertAlmostEqual(report.accuracy, round((len(BUILTIN_TASKS) - 1) / len(BUILTIN_TASKS), 4))
        self.assertIn("boom", report.error)
        self.assertTrue(report.tasks[1].error)
        self.assertEqual(payloads[0]["temperature"], 0.0)
        self.assertEqual(payloads[0]["top_k"], 1)
        self.assertEqual(payloads[0]["seed"], 42)
        self.assertEqual(payloads[0]["n_predict"], 4)

        roundtrip = quality_to_dict(report)
        self.assertEqual(roundtrip["correct"], report.correct)
        self.assertEqual(len(roundtrip["tasks"]), len(BUILTIN_TASKS))

    def test_quality_guard_and_io(self):
        baseline = QualityReport(
            total=12, correct=10, accuracy=0.8333,
            tasks=[QualityTaskResult(task_id="a", correct=True)],
        )
        current = QualityReport(
            total=12, correct=9, accuracy=0.75,
            tasks=[QualityTaskResult(task_id="a", correct=True)],
        )
        passed = quality_guard(current, baseline, max_drop=0.1)
        self.assertTrue(passed["passed"])
        self.assertAlmostEqual(passed["delta"], -0.0833, places=4)
        failed = quality_guard(current, baseline, max_drop=0.05)
        self.assertFalse(failed["passed"])
        self.assertIn("低于基线", failed["message"])

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "quality.json"
            current.guard = passed
            save_quality(current, path)
            loaded = load_quality_report(path)
            self.assertEqual(loaded.correct, 9)
            self.assertEqual(loaded.guard["passed"], True)

            recipe_path = Path(tmp) / "recipe.json"
            recipe_path.write_text(
                json.dumps({"schema_version": 1, "quality": quality_to_dict(current)}),
                encoding="utf-8",
            )
            from_recipe = load_quality_report(recipe_path)
            self.assertEqual(from_recipe.total, 12)

            empty_path = Path(tmp) / "empty.json"
            empty_path.write_text(json.dumps({"transcript": []}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_quality_report(empty_path)

    def test_quality_tasks_are_valid_mcqs(self):
        self.assertGreaterEqual(len(BUILTIN_TASKS), 10)
        ids = set()
        for task in BUILTIN_TASKS:
            self.assertIn(task.expected, "ABCD")
            self.assertIn("答案：", task.prompt)
            self.assertNotIn(task.id, ids)
            ids.add(task.id)


class PluginTests(unittest.TestCase):
    def test_default_registry_and_local_source(self):
        registry = load_registry([], entry_points=False)
        self.assertIn("default", registry.prompt_sets)
        self.assertEqual(registry.prompt_set("default").source, "builtin")
        self.assertIn("local", registry.model_sources)
        with self.assertRaises(PluginError):
            registry.prompt_set("missing")
        with self.assertRaises(PluginError):
            registry.register_prompt_set(PromptSet("default", "dup", ["x"]))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_gguf(root / "alpha-q4.gguf")
            (root / "beta.gguf").write_bytes(b"GGUF")
            source = registry.model_source("local")
            source.directories = [tmp]
            found = source.search(query="beta", limit=5)
            self.assertEqual([item.name for item in found], ["beta.gguf"])
            self.assertTrue(found[0].path.endswith("beta.gguf"))
            self.assertEqual(len(source.search(limit=1)), 1)
            self.assertEqual(source.search(query="none"), [])

    def test_plugin_file_registers_capabilities_and_metrics(self):
        plugin = tempfile.NamedTemporaryFile(
            "w", suffix=".py", delete=False, encoding="utf-8"
        )
        plugin.write(
            "from llama_config.core.plugins import ModelCandidate\n"
            "def register(registry):\n"
            "    registry.register_prompt_set('custom', prompts=['hello', 'world'])\n"
            "    def collect(ctx):\n"
            "        return {'ctx': ctx.config['ctx_size'], 'has_key': 'api_key' in ctx.config,\n"
            "                'tps': ctx.metrics.get('tokens_per_second', 0)}\n"
            "    registry.register_metric_collector('my_metrics', collect)\n"
            "    def search(query='', limit=20):\n"
            "        return [ModelCandidate(id='fake:1', name='fake.gguf', source='fake')]\n"
            "    registry.register_model_source('fake', search)\n"
        )
        plugin.close()
        try:
            registry = load_registry([plugin.name], entry_points=False)
            self.assertIn("custom", registry.prompt_sets)
            self.assertEqual(registry.prompt_set("custom").prompts, ["hello", "world"])
            self.assertIn("my_metrics", registry.metric_collectors)
            self.assertIn("fake", registry.model_sources)
            self.assertEqual(
                registry.model_source("fake").search()[0].name, "fake.gguf"
            )
            self.assertTrue(registry.loaded_plugins)
            described = registry.describe()
            self.assertEqual(described["errors"], [])
            self.assertTrue(any(p["name"] == "my_metrics" for p in described["metric_collectors"]))

            context = MetricContext(
                config={"ctx_size": 4096},
                model={"display_name": "m"},
                hardware={},
                base_url="http://x",
                metrics={"tokens_per_second": 12.5},
            )
            values = collect_metric_values(registry, ["my_metrics"], context)
            self.assertEqual(values["my_metrics"]["ctx"], 4096)
            self.assertFalse(values["my_metrics"]["has_key"])
            self.assertEqual(values["my_metrics"]["tps"], 12.5)
        finally:
            Path(plugin.name).unlink(missing_ok=True)

    def test_collector_exception_is_isolated(self):
        registry = PluginRegistry()

        def bad(ctx):
            raise RuntimeError("collector failed")

        registry.register_metric_collector("bad", bad)
        context = MetricContext({}, {}, {}, "http://x")
        values = collect_metric_values(registry, ["bad"], context)
        self.assertIn("collector failed", values["bad"]["error"])

    def test_plugin_missing_file_and_duplicate_errors(self):
        with self.assertRaises(PluginError):
            load_registry(["definitely-missing-plugin.py"], entry_points=False)
        registry = PluginRegistry()

        def collect(ctx):
            return {}

        registry.register_metric_collector("dup", collect)
        with self.assertRaises(PluginError):
            registry.register_metric_collector("dup", collect)


class BenchmarkPluginIntegrationTests(unittest.TestCase):
    def test_harness_collects_plugin_metrics_without_secrets(self):
        from llama_config.core.benchmark import CompletionSample

        registry = PluginRegistry()

        def collect(ctx):
            return {
                "ctx": ctx.config["ctx_size"],
                "has_key": "api_key" in ctx.config,
                "gpu": ctx.hardware.get("gpu_name", ""),
            }

        registry.register_metric_collector("probe", collect)
        config = base_config(api_key="top-secret", ctx_size=8192)
        model = sample_model(sha256="sha")
        hw = sample_hw()
        with patch(
            "llama_config.core.benchmark.stream_completion",
            return_value=CompletionSample(
                ttft_ms=10.0, tokens=4, total_seconds=0.4,
                tokens_per_second=10.0, prompt_tokens=3,
            ),
        ) as stream:
            result = BenchmarkHarness().run(
                config,
                base_url="http://127.0.0.1:18080",
                model=model,
                hardware=hw.__dict__,
                plugin_registry=registry,
                metric_collectors=["probe"],
            )
        self.assertEqual(stream.call_count, len(result.prompts))
        self.assertEqual(result.plugin_metrics["probe"]["ctx"], 8192)
        self.assertFalse(result.plugin_metrics["probe"]["has_key"])
        self.assertEqual(result.plugin_metrics["probe"]["gpu"], "Test GPU")
        self.assertEqual(result.hardware["gpu_name"], "Test GPU")

        payload = result_to_dict(result)
        self.assertIn("plugin_metrics", payload)
        self.assertNotIn("top-secret", json.dumps(payload))
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "report.json")
            save_result(result, path)
            loaded = load_result(path)
            self.assertEqual(loaded.plugin_metrics, result.plugin_metrics)

    def test_aggregate_preserves_plugin_metrics(self):
        from llama_config.core.benchmark import aggregate_results

        first = BenchmarkResult(
            metrics=BenchmarkMetrics(tokens_per_second=10.0),
            samples=[BenchmarkMetrics(tokens_per_second=10.0, ttft_ms=20.0)],
            plugin_metrics={"probe": {"value": 1}},
        )
        second = BenchmarkResult(
            metrics=BenchmarkMetrics(tokens_per_second=20.0),
            samples=[BenchmarkMetrics(tokens_per_second=20.0, ttft_ms=40.0)],
            plugin_metrics={"probe": {"value": 2}},
        )
        merged = aggregate_results([first, second])
        self.assertEqual(merged.metrics.tokens_per_second, 15.0)
        self.assertEqual(merged.plugin_metrics, {"probe": {"value": 1}})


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


class V1CliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.model_path = self.root / "test-q4_k_m.gguf"
        write_gguf(self.model_path)
        self.db_path = str(self.root / "history.sqlite3")
        self.recipe_path = self.root / "recipe.json"

    def tearDown(self):
        self.tmp.cleanup()

    def test_recipe_create_show_validate_apply_json(self):
        with cli_environment():
            code, out, _ = run_cli([
                "recipe", "create", "--model", str(self.model_path),
                "--ctx", "8192", "--ngl", "16", "--parallel", "2",
                "--db", self.db_path, "--name", "my-recipe",
                "--description", "demo", "--out", str(self.recipe_path), "--json",
            ])
            self.assertEqual(code, 0)
            created = json.loads(out)
            self.assertEqual(created["schema_version"], 1)
            self.assertEqual(created["name"], "my-recipe")
            self.assertEqual(created["config"]["model_path"], MODEL_PLACEHOLDER)
            self.assertEqual(created["config"]["ctx_size"], 8192)
            self.assertTrue(self.recipe_path.exists())

            code, out, _ = run_cli([
                "recipe", "show", str(self.recipe_path), "--json",
            ])
            self.assertEqual(code, 0)
            shown = json.loads(out)
            self.assertEqual(shown["model"]["filename"], "test-q4_k_m.gguf")
            self.assertEqual(shown["issues"], [])

            code, out, _ = run_cli([
                "recipe", "validate", str(self.recipe_path), "--json",
            ])
            self.assertEqual(code, 0)
            self.assertTrue(json.loads(out)["valid"])

            code, out, _ = run_cli([
                "recipe", "apply", str(self.recipe_path),
                "--model", str(self.model_path), "--port", "19001", "--json",
            ])
            self.assertEqual(code, 0)
            applied = json.loads(out)["config"]
            self.assertEqual(applied["model_path"], str(self.model_path))
            self.assertEqual(applied["port"], 19001)
            self.assertEqual(applied["ctx_size"], 8192)
            self.assertNotIn("api_key", applied)

            code, _, err = run_cli([
                "recipe", "apply", str(self.recipe_path), "--json",
            ])
            self.assertEqual(code, 1)
            self.assertIn("占位模型路径", err)

    def test_recipe_create_embeds_benchmark_and_quality(self):
        from llama_config.core.quality import save_quality as save_q

        benchmark = BenchmarkResult(
            metrics=BenchmarkMetrics(tokens_per_second=55.0, ttft_ms=80.0),
            config_summary={"config": {"ctx": 4096}},
        )
        bench_path = self.root / "bench.json"
        save_result(benchmark, str(bench_path))
        quality = QualityReport(
            total=12, correct=10, accuracy=0.8333,
            tasks=[QualityTaskResult(task_id="a", correct=True)],
        )
        quality_path = self.root / "quality.json"
        save_q(quality, quality_path)

        with cli_environment():
            code, out, _ = run_cli([
                "recipe", "create", "--model", str(self.model_path),
                "--db", self.db_path, "--benchmark", str(bench_path),
                "--quality", str(quality_path), "--out", str(self.recipe_path),
                "--json",
            ])
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["benchmark"]["metrics"]["tokens_per_second"], 55.0)
        self.assertEqual(payload["quality"]["correct"], 10)
        self.assertIn("estimate", payload)

    def test_quality_cli_and_guard_exit_code(self):
        ok_report = QualityReport(
            total=12, correct=12, accuracy=1.0,
            tasks=[QualityTaskResult(task_id="a", correct=True)],
        )
        low_report = QualityReport(
            total=12, correct=6, accuracy=0.5,
            tasks=[QualityTaskResult(task_id="a", expected="B", answer="A")],
        )
        baseline_path = self.root / "baseline.json"
        save_quality(ok_report, baseline_path)
        with cli_environment(), patch(
            "llama_config.cli.run_quality", return_value=ok_report
        ):
            code, out, _ = run_cli([
                "quality", "--model", str(self.model_path),
                "--url", "http://127.0.0.1:18080", "--db", self.db_path, "--json",
            ])
            self.assertEqual(code, 0)
            payload = json.loads(out)
            self.assertEqual(payload["correct"], 12)
            self.assertEqual(payload["task_set"], "builtin-v1")

            code, out, _ = run_cli([
                "quality", "--model", str(self.model_path),
                "--url", "http://127.0.0.1:18080", "--db", self.db_path,
                "--baseline", str(baseline_path), "--json",
            ])
            self.assertEqual(code, 0)
            self.assertTrue(json.loads(out)["guard"]["passed"])

        with cli_environment(), patch(
            "llama_config.cli.run_quality", return_value=low_report
        ):
            code, out, _ = run_cli([
                "quality", "--model", str(self.model_path),
                "--url", "http://127.0.0.1:18080", "--db", self.db_path,
                "--baseline", str(baseline_path), "--json",
            ])
            self.assertEqual(code, 3)
            payload = json.loads(out)
            self.assertFalse(payload["guard"]["passed"])
            self.assertEqual(payload["guard"]["baseline_accuracy"], 1.0)

    def test_quality_cli_error_returns_one(self):
        bad_report = QualityReport(total=1, correct=0, accuracy=0.0, error="boom")
        with cli_environment(), patch(
            "llama_config.cli.run_quality", return_value=bad_report
        ):
            code, _, err = run_cli([
                "quality", "--model", str(self.model_path),
                "--url", "http://127.0.0.1:18080", "--db", self.db_path,
            ])
        self.assertEqual(code, 1)

    def test_plugins_and_models_cli(self):
        with cli_environment():
            code, out, _ = run_cli(["plugins", "--no-entry-points", "--json"])
            self.assertEqual(code, 0)
            payload = json.loads(out)
            self.assertTrue(any(p["name"] == "default" for p in payload["prompt_sets"]))
            self.assertTrue(any(p["name"] == "local" for p in payload["model_sources"]))

            code, out, _ = run_cli([
                "models", "--source", "local", "--model-dir", str(self.root),
                "--query", "test-q4", "--no-entry-points", "--json",
            ])
            self.assertEqual(code, 0)
            models = json.loads(out)["models"]
            self.assertEqual([m["name"] for m in models], [self.model_path.name])

    def test_recipe_validate_reports_failure_exit(self):
        bad = self.root / "bad-recipe.json"
        bad.write_text(json.dumps({"schema_version": 1, "config": {}}), encoding="utf-8")
        code, out, _ = run_cli(["recipe", "validate", str(bad), "--json"])
        self.assertEqual(code, 1)
        self.assertFalse(json.loads(out)["valid"])


if __name__ == "__main__":
    unittest.main()
