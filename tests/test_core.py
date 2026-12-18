from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from llama_config.core.benchmark import (
    BenchmarkHarness,
    load_result,
    save_result,
    stream_completion,
)
from llama_config.core.command import CommandBuilder
from llama_config.core.config import (
    BenchmarkMetrics,
    BenchmarkResult,
    CheckLevel,
    EstimateResult,
    FitStatus,
    HardwareProfile,
    LaunchConfig,
    ModelInfo,
)
from llama_config.core.estimator import VramEstimator
from llama_config.core.gguf import read_gguf
from llama_config.core.guard import ResourceGuard, port_in_use
from llama_config.core.help_parser import HelpParser
from llama_config.core.history import ModelHistory
from llama_config.core.ollama_local import name_for_blob, sanitize_alias, suggest_alias
from llama_config.core.policy import MemoryPolicyEngine
from llama_config.core.presets import PresetStore
from llama_config.core.process import ProcessManager
from llama_config.core.service import AppService
from llama_config.core.validator import Validator
from llama_config.core.version import parse_version_text


# ---------------------------------------------------------------------------
# 合成 GGUF
# ---------------------------------------------------------------------------

def _write_string(fh, text: str) -> None:
    raw = text.encode("utf-8")
    fh.write(struct.pack("<Q", len(raw)))
    fh.write(raw)


def _write_gguf(path: Path, *, arch="llama", layers=32, ctx=131072,
                embedding=4096, heads=32, kv_heads=8, extra_big_array=False) -> None:
    entries = [
        ("general.architecture", 8, arch),
        (f"{arch}.block_count", 4, layers),
        (f"{arch}.context_length", 10, ctx),
        (f"{arch}.embedding_length", 4, embedding),
        (f"{arch}.attention.head_count", 4, heads),
        (f"{arch}.attention.head_count_kv", 4, kv_heads),
    ]
    kv_count = len(entries) + (1 if extra_big_array else 0)
    with open(path, "wb") as fh:
        fh.write(b"GGUF")
        fh.write(struct.pack("<I", 3))
        fh.write(struct.pack("<Q", 0))  # tensor count
        fh.write(struct.pack("<Q", kv_count))
        for key, vtype, value in entries:
            _write_string(fh, key)
            fh.write(struct.pack("<I", vtype))
            if vtype == 8:
                _write_string(fh, value)
            elif vtype == 4:
                fh.write(struct.pack("<I", value))
            elif vtype == 10:
                fh.write(struct.pack("<Q", value))
        if extra_big_array:
            _write_string(fh, "tokenizer.ggml.tokens")
            fh.write(struct.pack("<I", 9))  # array
            fh.write(struct.pack("<I", 8))  # string elements
            fh.write(struct.pack("<Q", 3))
            for token in ("a", "b", "c"):
                _write_string(fh, token)


class GgufTests(unittest.TestCase):
    def test_parses_key_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test-q4_k_m.gguf"
            _write_gguf(path, extra_big_array=True)
            model = read_gguf(str(path))
        self.assertTrue(model.parsed)
        self.assertEqual(model.arch, "llama")
        self.assertEqual(model.layers, 32)
        self.assertEqual(model.ctx_max, 131072)
        self.assertEqual(model.quant, "Q4_K_M")
        # 2 (K/V) * 32 层 * 8 KV heads * 128 head_dim * 2 bytes * 1024
        expected = 2 * 32 * 8 * 128 * 2 * 1024 / 1e9
        self.assertAlmostEqual(model.kv_per_1k_gb, expected, places=6)

    def test_corrupted_file_falls_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "broken.gguf"
            path.write_bytes(b"definitely not gguf")
            model = read_gguf(str(path))
        self.assertFalse(model.parsed)
        self.assertEqual(model.layers, 0)
        self.assertTrue(model.notes)
        self.assertGreater(model.kv_per_1k_gb, 0)


# ---------------------------------------------------------------------------
# 估算 / 策略 / 校验
# ---------------------------------------------------------------------------

def sample_model(**kwargs) -> ModelInfo:
    defaults = dict(
        path="model.gguf", name="test", arch="llama", layers=32, quant="Q4_K_M",
        ctx_max=32768, weight_gb=4.5, kv_per_1k_gb=0.12, parsed=True,
    )
    defaults.update(kwargs)
    return ModelInfo(**defaults)


def sample_hw(vram=12.0, ram=32.0) -> HardwareProfile:
    return HardwareProfile(
        gpu_name="Test GPU", vram_gb=vram, ram_gb=ram, cpu_cores=8,
        backend="CUDA", gpu_count=1, detected=True,
    )


def base_config(**kwargs) -> LaunchConfig:
    cfg = LaunchConfig(
        model_path="model.gguf", model_name="test", ctx_size=32768, ngl=32,
        cache_type_k="q8_0", cache_type_v="q8_0", flash_attn=True,
        parallel=1, threads=8,
    )
    for key, value in kwargs.items():
        setattr(cfg, key, value)
    return cfg


class EstimatorTests(unittest.TestCase):
    def setUp(self):
        self.est = VramEstimator()

    def test_full_gpu_breakdown(self):
        result = self.est.estimate(sample_model(), base_config(), sample_hw())
        self.assertEqual(result.status, FitStatus.FULL_GPU)
        self.assertAlmostEqual(result.kv_gpu_gb, 1.92, places=3)
        self.assertAlmostEqual(result.gpu_total_gb, 4.5 + 1.92 + 0.22, places=3)
        self.assertEqual(result.cpu_weight_gb, 0.0)

    def test_parallel_multiplies_kv(self):
        one = self.est.estimate(sample_model(), base_config(parallel=1), sample_hw())
        four = self.est.estimate(sample_model(), base_config(parallel=4), sample_hw())
        self.assertAlmostEqual(four.kv_gpu_gb, one.kv_gpu_gb * 4, places=3)
        self.assertEqual(four.status, FitStatus.HYBRID)

    def test_partial_offload_keeps_cpu_weight(self):
        result = self.est.estimate(sample_model(), base_config(ngl=16), sample_hw())
        self.assertAlmostEqual(result.weight_gpu_gb, 2.25, places=3)
        self.assertAlmostEqual(result.cpu_weight_gb, 2.25, places=3)

    def test_no_gpu_is_hybrid(self):
        result = self.est.estimate(sample_model(), base_config(), sample_hw(vram=0))
        self.assertEqual(result.status, FitStatus.HYBRID)
        self.assertTrue(result.notes)

    def test_recommended_ngl_fits_budget(self):
        result = self.est.estimate(sample_model(), base_config(), sample_hw())
        self.assertGreater(result.recommended_ngl, 0)
        for ngl in (result.recommended_ngl, result.recommended_lo):
            candidate = self.est.estimate(
                sample_model(), base_config(ngl=ngl), sample_hw()
            )
            self.assertLessEqual(candidate.gpu_total_gb, 12 * 0.92 + 1e-6)

    def test_ollama_baseline_uses_double_slot(self):
        baseline = self.est.ollama_baseline(sample_model(), 32768, sample_hw())
        self.assertEqual(baseline.parallel, 2)
        self.assertAlmostEqual(baseline.kv_total_gb, 32 * 0.12 * 2, places=3)


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.engine = MemoryPolicyEngine()
        self.model = sample_model()
        self.hw = sample_hw()

    def test_memory_goal_converges_within_budget(self):
        cfg = base_config(cache_type_k="f16", cache_type_v="f16", parallel=2)
        rec = self.engine.recommend(self.model, self.hw, cfg, goal="memory")
        self.assertTrue(rec.feasible)
        self.assertLessEqual(rec.projected_gpu_total_gb, 12.0)
        self.assertEqual(rec.changes.get("cache_type_k"), "q8_0")
        self.assertEqual(rec.changes.get("parallel"), 1)
        self.assertEqual(rec.quality_risk, "low")

    def test_already_optimal_has_no_changes(self):
        cfg = base_config()
        rec = self.engine.recommend(self.model, self.hw, cfg, goal="memory")
        self.assertEqual(rec.changes, {})
        self.assertIn("省内存推荐配置", rec.message)

    def test_huge_model_infeasible(self):
        model = sample_model(weight_gb=40.0)
        rec = self.engine.recommend(model, self.hw, base_config(ngl=0), goal="memory")
        self.assertFalse(rec.feasible)

    def test_ctx_shrinks_when_needed(self):
        model = sample_model(weight_gb=11.0)
        cfg = base_config(ctx_size=32768, ngl=32, cache_type_k="q8_0",
                          cache_type_v="q8_0")
        rec = self.engine.recommend(model, self.hw, cfg, goal="memory")
        self.assertLessEqual(rec.projected_gpu_total_gb, 12.0 * 1.02)

    def test_no_gpu_returns_cpu_message(self):
        rec = self.engine.recommend(
            self.model, sample_hw(vram=0), base_config(), goal="memory"
        )
        self.assertTrue(rec.feasible)
        self.assertIn("CPU", rec.message)
        self.assertEqual(rec.changes, {})


class ValidatorTests(unittest.TestCase):
    def setUp(self):
        self.validator = Validator()
        self.model = sample_model()
        self.hw = sample_hw()
        self.est = VramEstimator().estimate(self.model, base_config(), self.hw)

    def codes(self, cfg, est=None):
        result = self.validator.validate(self.model, cfg, self.hw, est or self.est)
        return {item.code: item for item in result.items}

    def test_valid_config_no_danger(self):
        codes = self.codes(base_config(model_path=str(Path(__file__))))
        self.assertNotIn("ctx-over-max", codes)
        self.assertFalse(any(i.level is CheckLevel.DANGER for i in codes.values()))

    def test_invalid_port_blocks(self):
        codes = self.codes(base_config(port=70000))
        self.assertEqual(codes["port-invalid"].level, CheckLevel.DANGER)

    def test_privileged_port_warns(self):
        codes = self.codes(base_config(port=80))
        self.assertEqual(codes["port-privileged"].level, CheckLevel.WARN)

    def test_missing_host_blocks(self):
        codes = self.codes(base_config(host="  "))
        self.assertEqual(codes["host-empty"].level, CheckLevel.DANGER)

    def test_ctx_over_max_blocks(self):
        codes = self.codes(base_config(ctx_size=65536))
        self.assertEqual(codes["ctx-over-max"].level, CheckLevel.DANGER)

    def test_kv_quant_requires_flash(self):
        codes = self.codes(base_config(flash_attn=False))
        self.assertEqual(codes["kv-needs-flash"].level, CheckLevel.DANGER)

    def test_q4_is_warning(self):
        codes = self.codes(base_config(cache_type_k="q4_0", cache_type_v="q4_0"))
        self.assertEqual(codes["kv-q4-quality"].level, CheckLevel.WARN)

    def test_mirostat_warning(self):
        codes = self.codes(base_config(sampling="mirostat"))
        self.assertEqual(codes["mirostat-overrides"].level, CheckLevel.WARN)

    def test_parallel_multiplier_warning(self):
        codes = self.codes(base_config(parallel=2))
        self.assertIn("np-multiplies-kv", codes)

    def test_missing_model_blocks(self):
        cfg = base_config(model_path="")
        codes = self.codes(cfg)
        self.assertEqual(codes["model-missing"].level, CheckLevel.DANGER)

    def test_alias_hint_reports_api_name(self):
        codes = self.codes(base_config(alias="qwen2.5-coder:7b"))
        self.assertEqual(codes["alias-set"].level, CheckLevel.OK)
        self.assertIn("qwen2.5-coder:7b", codes["alias-set"].message)

    def test_missing_alias_suggests_setting_one(self):
        codes = self.codes(base_config(alias=""))
        self.assertIn("alias-default", codes)

    def test_unsupported_flag_warning(self):
        result = self.validator.validate(
            self.model, base_config(), self.hw, self.est,
            supported_flags={"--ctx-size", "-m"},
        )
        self.assertIn("flags-unsupported", {i.code for i in result.items})

    def test_new_kv_types_accepted(self):
        for kv in ("f8_e4m3", "iq4_nl", "bf16"):
            codes = self.codes(base_config(cache_type_k=kv, cache_type_v=kv))
            self.assertNotIn("kv-unknown", codes, kv)

    def test_load_mode_flag_used_with_new_help(self):
        cfg = base_config(no_mmap=True, mlock=True)
        used = Validator._used_flags(cfg, {"--load-mode"})
        self.assertIn("--load-mode", used)
        self.assertNotIn("--no-mmap", used)
        self.assertNotIn("--mlock", used)

    def test_legacy_flags_used_with_old_help(self):
        cfg = base_config(no_mmap=True, mlock=True)
        used = Validator._used_flags(cfg, {"--no-mmap", "--mlock"})
        self.assertIn("--no-mmap", used)
        self.assertIn("--mlock", used)
        self.assertNotIn("--load-mode", used)


class CommandTests(unittest.TestCase):
    def test_argv_contains_core_levers(self):
        cfg = base_config()
        argv = CommandBuilder().build_argv(cfg)
        text = " ".join(argv)
        for token in ("-ngl", "--ctx-size", "--cache-type-k", "q8_0",
                      "--flash-attn", "-np", "-b", "-ub"):
            self.assertIn(token, text)
        self.assertEqual(argv[0], "llama-server")

    def test_preview_quotes_paths(self):
        cfg = base_config(model_path="C:/my models/a.gguf")
        preview = CommandBuilder().preview(cfg)
        self.assertIn("my models", preview)
        self.assertTrue("'C:/my models/a.gguf'" in preview or '"C:/my models/a.gguf"' in preview)

    def test_supported_flags_filter(self):
        cfg = base_config()
        argv = CommandBuilder().build_argv(cfg, supported_flags={"-m", "--ctx-size"})
        self.assertIn("--ctx-size", argv)
        self.assertNotIn("--flash-attn", argv)

    def test_flash_attn_value_for_new_help(self):
        argv = CommandBuilder().build_argv(base_config(), value_flags={"--flash-attn"})
        idx = argv.index("--flash-attn")
        self.assertEqual(argv[idx + 1], "on")

    def test_flash_attn_bare_for_old_help(self):
        argv = CommandBuilder().build_argv(base_config(), value_flags=set())
        idx = argv.index("--flash-attn")
        self.assertEqual(argv[idx + 1], "-np")

    def test_flash_attn_off_explicit_for_new_help(self):
        argv = CommandBuilder().build_argv(
            base_config(flash_attn=False), value_flags={"--flash-attn"}
        )
        idx = argv.index("--flash-attn")
        self.assertEqual(argv[idx + 1], "off")

    def test_flash_attn_off_omitted_for_old_help(self):
        argv = CommandBuilder().build_argv(
            base_config(flash_attn=False), value_flags=set()
        )
        self.assertNotIn("--flash-attn", argv)

    def test_load_mode_emitted_for_new_help(self):
        argv = CommandBuilder().build_argv(
            base_config(no_mmap=True), supported_flags={"--load-mode"}
        )
        idx = argv.index("--load-mode")
        self.assertEqual(argv[idx + 1], "none")
        self.assertNotIn("--no-mmap", argv)

    def test_load_mode_mmap_mlock_mapping(self):
        argv = CommandBuilder().build_argv(
            base_config(mlock=True), supported_flags={"--load-mode"}
        )
        idx = argv.index("--load-mode")
        self.assertEqual(argv[idx + 1], "mmap+mlock")

    def test_load_mode_both_maps_to_mlock(self):
        argv = CommandBuilder().build_argv(
            base_config(no_mmap=True, mlock=True), supported_flags={"--load-mode"}
        )
        idx = argv.index("--load-mode")
        self.assertEqual(argv[idx + 1], "mlock")

    def test_legacy_mmap_flags_for_old_help(self):
        argv = CommandBuilder().build_argv(
            base_config(no_mmap=True, mlock=True),
            supported_flags={"--no-mmap", "--mlock"},
        )
        self.assertIn("--no-mmap", argv)
        self.assertIn("--mlock", argv)
        self.assertNotIn("--load-mode", argv)

    def test_alias_flag_is_emitted(self):
        argv = CommandBuilder().build_argv(base_config(alias="qwen2.5-coder:7b"))
        idx = argv.index("--alias")
        self.assertEqual(argv[idx + 1], "qwen2.5-coder:7b")

    def test_alias_omitted_when_empty(self):
        argv = CommandBuilder().build_argv(base_config(alias="  "))
        self.assertNotIn("--alias", argv)

    def test_documented_missing_flags_are_emitted(self):
        cfg = base_config(
            hf_repo="org/model", model_url="https://example.com/m.gguf",
            api_key="k1,k2", threads_http=2, threads_batch=4,
            cpu_mask="ff", cpu_range="0-7", fit="on",
            rope_scaling="yarn", rope_scale=2.0, n_cpu_moe=4, cpu_moe=True,
            split_mode="row", main_gpu=1, load_mode="dio", tensor_split="0.5,0.5",
            flash_attn_mode="auto", sampling="dry", dry_multiplier=0.9,
            dry_base=1.8, repeat_last_n=32, samplers="top_k;top_p",
            n_predict=128, grammar="root ::= \"a\"", json_schema='{"type":"object"}',
            seed=42, kv_offload=False, cache_ram=4096, kv_unified="on",
            cache_prompt=False, context_shift=True, cont_batching=False,
            spec_type="draft-simple", model_draft="draft.gguf", ngl_draft=12,
            lora="a.gguf,b.gguf", lora_scaled="c.gguf:0.5", mmproj="mm.gguf",
        )
        argv = CommandBuilder().build_argv(cfg)
        text = " ".join(argv)
        for token in (
            "-hf org/model", "--model-url https://example.com/m.gguf",
            "--api-key k1,k2", "--threads-http 2", "--threads-batch 4",
            "--cpu-mask ff", "--cpu-range 0-7", "--fit on",
            "--rope-scaling yarn", "--rope-scale 2", "--n-cpu-moe 4",
            "--cpu-moe", "--split-mode row", "--main-gpu 1", "--load-mode dio",
            "--flash-attn auto", "--dry-multiplier 0.9", "--dry-base 1.8",
            "--repeat-last-n 32", "--samplers top_k;top_p", "-n 128",
            "--grammar root ::= \"a\"", "--json-schema {\"type\":\"object\"}",
            "--seed 42", "--no-kv-offload", "--cache-ram 4096",
            "--kv-unified", "--no-cache-prompt", "--context-shift",
            "--no-cont-batching", "--spec-type draft-simple",
            "--model-draft draft.gguf", "--gpu-layers-draft 12",
            "--lora a.gguf,b.gguf", "--lora-scaled c.gguf:0.5",
            "--mmproj mm.gguf",
        ):
            self.assertIn(token, text)

    def test_mirostat_version_is_configurable(self):
        argv = CommandBuilder().build_argv(
            base_config(sampling="mirostat", mirostat_version=1)
        )
        idx = argv.index("--mirostat")
        self.assertEqual(argv[idx + 1], "1")

    def test_new_optional_defaults_are_omitted(self):
        argv = CommandBuilder().build_argv(base_config())
        for flag in (
            "-hf", "--model-url", "--fit", "--rope-scaling", "--rope-scale",
            "--n-cpu-moe", "--cpu-moe", "--split-mode", "--main-gpu",
            "--load-mode", "--repeat-last-n", "--samplers", "-n", "--grammar",
            "--json-schema", "--seed", "--no-kv-offload", "--cache-ram",
            "--kv-unified", "--no-kv-unified", "--context-shift",
            "--no-cache-prompt", "--no-cont-batching", "--threads-batch",
            "--cpu-mask", "--cpu-range", "--spec-type", "--model-draft",
            "--gpu-layers-draft", "--lora", "--lora-scaled", "--mmproj",
        ):
            self.assertNotIn(flag, argv, flag)


class ModelHistoryTests(unittest.TestCase):
    def test_mru_order_limit_and_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "history.json"
            history = ModelHistory(path, limit=2)
            history.load()
            for name in ("a.gguf", "b.gguf", "c.gguf"):
                history.add(name)
            self.assertEqual(history.models, ["c.gguf", "b.gguf"])
            history.add("a.gguf")
            self.assertEqual(history.models, ["a.gguf", "c.gguf"])
            reloaded = ModelHistory(path, limit=2)
            self.assertEqual(reloaded.load(), ["a.gguf", "c.gguf"])

    def test_duplicate_add_keeps_single_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            history = ModelHistory(Path(tmp) / "h.json")
            history.load()
            history.add("C:/models/a.gguf")
            history.add("C:/models/a.gguf")
            self.assertEqual(history.models, ["C:/models/a.gguf"])

    def test_corrupt_file_is_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "history.json"
            path.write_text("not json", encoding="utf-8")
            history = ModelHistory(path)
            self.assertEqual(history.load(), [])
            self.assertIn("解析失败", history.last_error)

    def test_existing_filters_missing_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            real = Path(tmp) / "real.gguf"
            real.write_bytes(b"")
            history = ModelHistory(Path(tmp) / "h.json")
            history.load()
            history.add(str(real))
            history.add(str(Path(tmp) / "gone.gguf"))
            self.assertEqual(history.existing(), [str(real)])


class OllamaLocalTests(unittest.TestCase):
    def test_name_for_blob_reads_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            digest = "a" * 64
            blob = root / "models" / "blobs" / f"sha256-{digest}"
            blob.parent.mkdir(parents=True)
            blob.write_bytes(b"")
            manifest = (
                root / "models" / "manifests" / "registry.ollama.ai"
                / "library" / "qwen2.5-coder" / "7b"
            )
            manifest.parent.mkdir(parents=True)
            manifest.write_text(
                json.dumps({"layers": [{
                    "digest": "sha256:" + digest,
                    "mediaType": "application/vnd.ollama.image.model",
                }]}),
                encoding="utf-8",
            )
            self.assertEqual(name_for_blob(str(blob)), "qwen2.5-coder:7b")
            self.assertEqual(suggest_alias(str(blob), "ignored"), "qwen2.5-coder:7b")

    def test_non_blob_path_falls_back_to_filename(self):
        self.assertIsNone(name_for_blob("C:/models/a.gguf"))
        self.assertEqual(
            sanitize_alias("Qwen 2.5 Coder.Q4_K_M.gguf", "x"),
            "Qwen-2.5-Coder.Q4_K_M",
        )


class VersionTests(unittest.TestCase):
    def test_new_format_keeps_build_number(self):
        text = "version: 1.2.0-dev (build 13408, commit 7dcd1aff8)"
        self.assertEqual(parse_version_text(text), "1.2.0-dev (build 13408)")

    def test_old_format_build(self):
        self.assertEqual(parse_version_text("build: b10448 (abc)"), "b10448")

    def test_missing_version_returns_empty(self):
        self.assertEqual(parse_version_text("no version here"), "")


class HelpParserTests(unittest.TestCase):
    def test_value_flags_are_distinguished_from_switches(self):
        text = """
-fa,   --flash-attn [on|off|auto]       set Flash Attention use
--mlock                               Lock model in RAM
-ngl, --gpu-layers N, --n-gpu-layers N  number of layers to offload
--verbose, -v                          Print verbose output
"""
        values = HelpParser._parse_value_flags(text)
        self.assertIn("--flash-attn", values)
        self.assertIn("-fa", values)
        self.assertNotIn("--mlock", values)
        self.assertIn("-ngl", values)
        self.assertIn("--gpu-layers", values)
        self.assertNotIn("--verbose", values)

    def test_load_mode_is_value_flag(self):
        text = "-lm,   --load-mode MODE                 model loading mode\n"
        values = HelpParser._parse_value_flags(text)
        self.assertIn("--load-mode", values)
        self.assertIn("-lm", values)


# ---------------------------------------------------------------------------
# 预设 / 进程 / 资源 / 基准
# ---------------------------------------------------------------------------

class PresetTests(unittest.TestCase):
    def test_roundtrip_all_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = PresetStore(Path(tmp) / "presets.toml")
            cfg = base_config(
                cache_type_k="q4_0", cache_type_v="q4_0", mlock=True,
                tensor_split="0.6,0.4", mirostat_lr=0.2, presence_penalty=0.1,
                alias="my-model:q4",
                port=9090,
            )
            store.upsert("model-x", "tight", cfg)
            reloaded = PresetStore(Path(tmp) / "presets.toml")
            presets = reloaded.load()
        self.assertEqual(len(presets), 1)
        loaded = presets[0].config
        self.assertEqual(loaded.cache_type_k, "q4_0")
        self.assertTrue(loaded.mlock)
        self.assertEqual(loaded.tensor_split, "0.6,0.4")
        self.assertAlmostEqual(loaded.mirostat_lr, 0.2)
        self.assertEqual(loaded.alias, "my-model:q4")
        self.assertEqual(loaded.port, 9090)

    def test_roundtrip_expanded_parameters(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = PresetStore(Path(tmp) / "presets.toml")
            cfg = base_config(
                flash_attn_mode="auto", threads_batch=4, cpu_mask="ff",
                cpu_range="0-7", hf_repo="org/model", model_url="https://x/m.gguf",
                load_mode="dio", fit="on", split_mode="row", main_gpu=1,
                n_cpu_moe=4, cpu_moe=True, rope_scaling="yarn", rope_scale=2.0,
                repeat_last_n=32, mirostat_version=1, dry_multiplier=0.9,
                dry_base=1.8, samplers="top_k;top_p", n_predict=128,
                grammar="root ::= \"a\"", json_schema='{"type":"object"}',
                seed=42, kv_offload=False, cache_ram=4096, kv_unified="on",
                cache_prompt=False, context_shift=True, api_key="k1,k2",
                threads_http=2, cont_batching=False, spec_type="draft-simple",
                model_draft="draft.gguf", ngl_draft=12, lora="a.gguf",
                lora_scaled="c.gguf:0.5", mmproj="mm.gguf",
            )
            store.upsert("model-x", "expanded", cfg)
            reloaded = PresetStore(Path(tmp) / "presets.toml")
            loaded = reloaded.load()[0].config
        self.assertEqual(loaded.flash_attn_mode, "auto")
        self.assertEqual(loaded.threads_batch, 4)
        self.assertEqual(loaded.cpu_mask, "ff")
        self.assertEqual(loaded.hf_repo, "org/model")
        self.assertEqual(loaded.load_mode, "dio")
        self.assertEqual(loaded.fit, "on")
        self.assertEqual(loaded.split_mode, "row")
        self.assertTrue(loaded.cpu_moe)
        self.assertEqual(loaded.mirostat_version, 1)
        self.assertAlmostEqual(loaded.dry_multiplier, 0.9)
        self.assertEqual(loaded.samplers, "top_k;top_p")
        self.assertEqual(loaded.n_predict, 128)
        self.assertEqual(loaded.seed, 42)
        self.assertFalse(loaded.kv_offload)
        self.assertEqual(loaded.cache_ram, 4096)
        self.assertEqual(loaded.kv_unified, "on")
        self.assertEqual(loaded.api_key, "k1,k2")
        self.assertEqual(loaded.threads_http, 2)
        self.assertFalse(loaded.cont_batching)
        self.assertEqual(loaded.spec_type, "draft-simple")
        self.assertEqual(loaded.ngl_draft, 12)
        self.assertEqual(loaded.mmproj, "mm.gguf")

    def test_corrupt_file_keeps_previous(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "presets.toml"
            store = PresetStore(path)
            store.upsert("m", "p", base_config())
            before = len(store.load())
            path.write_text("this is not = = toml", encoding="utf-8")
            after = store.load()
        self.assertEqual(len(after), before)
        self.assertIn("解析失败", store.last_error)

    def test_json_export_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = PresetStore(Path(tmp) / "a.toml")
            store.upsert("m", "p", base_config(parallel=4))
            export = Path(tmp) / "out.json"
            store.export_json(export)
            other = PresetStore(Path(tmp) / "b.toml")
            count = other.import_json(export)
            presets = other.load()
        self.assertEqual(count, 1)
        self.assertEqual(presets[0].config.parallel, 4)


class ProcessTests(unittest.TestCase):
    def test_start_stop_state_machine(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "fake_server.py"
            script.write_text(
                "import time\nprint('starting', flush=True)\ntime.sleep(30)\n",
                encoding="utf-8",
            )
            manager = ProcessManager(log_dir=tmp)
            ok = manager.start(
                [sys.executable, str(script)], host="127.0.0.1", port=59999,
                ready_timeout=1.0,
            )
            self.assertTrue(ok)
            self.assertTrue(manager.is_running)
            import time

            time.sleep(0.8)
            self.assertTrue(manager.stop(timeout=5))
            self.assertFalse(manager.is_running)
            self.assertIsNotNone(manager.log_path)
            self.assertIn("starting", manager.tail_log())

    def test_missing_binary_reports_failure(self):
        manager = ProcessManager(log_dir=tempfile.mkdtemp())
        ok = manager.start(["definitely-not-a-real-binary-xyz"])
        self.assertFalse(ok)
        events = manager.drain_events()
        self.assertTrue(any(e.kind == "state" and e.message for e in events))


class GuardPortTests(unittest.TestCase):
    def test_port_in_use_detects_listener(self):
        import socket

        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        port = server.getsockname()[1]
        try:
            self.assertTrue(port_in_use("127.0.0.1", port, timeout=0.5))
        finally:
            server.close()
        self.assertFalse(port_in_use("127.0.0.1", port, timeout=0.2))

    def test_invalid_port_is_not_in_use(self):
        self.assertFalse(port_in_use("127.0.0.1", 70000))


class GuardTests(unittest.TestCase):
    def test_preflight_blocks_oom(self):
        est = EstimateResult(gpu_total_gb=100, status=FitStatus.OOM)
        guard = ResourceGuard(gpu_probe=lambda: 0)
        result = guard.preflight(est, sample_hw())
        self.assertFalse(result.allowed)
        self.assertEqual(result.level, CheckLevel.DANGER)

    def test_release_ok_when_gpu_returns(self):
        readings = iter([2048.0, 200.0])
        guard = ResourceGuard(gpu_probe=lambda: next(readings, 200.0))
        baseline = guard.snapshot()
        report = guard.verify_release(baseline)
        self.assertTrue(report.released)
        self.assertGreater(report.gpu_released_gb, 0)


class BenchmarkTests(unittest.TestCase):
    def _result(self, label, ttft, tps, vram):
        return BenchmarkResult(
            metrics=BenchmarkMetrics(label=label, ttft_ms=ttft, tokens_per_second=tps,
                                     gpu_peak_gb=vram),
            ollama_version="0.32.1",
            model_sha256="a" * 64,
        )

    def test_compare_marks_targets(self):
        mine = self._result("mine", ttft=380, tps=39, vram=7.4)
        base = self._result("ollama", ttft=420, tps=37, vram=10.2)
        report = BenchmarkHarness().compare_with_baseline(mine, base)
        self.assertEqual(len(report.rows), 5)
        self.assertIn("显存达标", report.verdict)
        self.assertIn("吞吐达标", report.verdict)
        self.assertIn("TTFT 达标", report.verdict)
        self.assertTrue(any("Ollama 版本" in note for note in report.notes))

    def test_compare_flags_throughput_loss(self):
        mine = self._result("mine", ttft=380, tps=20, vram=7.4)
        base = self._result("ollama", ttft=420, tps=37, vram=10.2)
        report = BenchmarkHarness().compare_with_baseline(mine, base)
        self.assertIn("吞吐未达标", report.verdict)

    def test_save_and_load_report(self):
        original = self._result("mine", ttft=380, tps=39, vram=7.4)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            save_result(original, str(path))
            loaded = load_result(str(path))
        self.assertEqual(loaded.metrics.ttft_ms, 380)
        self.assertEqual(loaded.ollama_version, "0.32.1")
        self.assertEqual(loaded.model_sha256, "a" * 64)


class BenchmarkHttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                self.rfile.read(length)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for text in ("Hello", " world"):
                    chunk = {"content": text}
                    self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                    self.wfile.flush()
                    time.sleep(0.02)
                final = {
                    "content": "",
                    "stop": True,
                    "timings": {
                        "predicted_per_second": 50.0,
                        "predicted_n": 2,
                        "prompt_n": 3,
                    },
                }
                self.wfile.write(b"data: " + json.dumps(final).encode() + b"\n\n")
                self.wfile.flush()

        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def test_stream_completion_parses_sse(self):
        sample = stream_completion(f"http://127.0.0.1:{self.port}", "hi", 8)
        self.assertEqual(sample.error, "")
        self.assertEqual(sample.tokens, 2)
        self.assertGreater(sample.ttft_ms, 0)
        self.assertAlmostEqual(sample.tokens_per_second, 50.0)
        self.assertEqual(sample.prompt_tokens, 3)

    def test_harness_collects_metrics(self):
        cfg = base_config()
        cfg.host = "127.0.0.1"
        cfg.port = self.port
        result = BenchmarkHarness().run(
            cfg, prompts=["hello"], max_tokens=8, base_url=f"http://127.0.0.1:{self.port}",
            model=sample_model(),
        )
        self.assertEqual(result.metrics.error, "")
        self.assertAlmostEqual(result.metrics.tokens_per_second, 50.0)
        self.assertGreater(result.metrics.ttft_ms, 0)
        self.assertEqual(len(result.samples), 1)
        self.assertEqual(result.model_sha256, "")


class ServiceTests(unittest.TestCase):
    def test_default_port_is_not_common(self):
        self.assertEqual(LaunchConfig().port, 18080)
        self.assertIn("--port 18080", CommandBuilder().preview(LaunchConfig()))

    def test_evaluate_without_model(self):
        service = AppService(preset_path=os.path.join(tempfile.mkdtemp(), "p.toml"))
        service.hardware = sample_hw()
        state = service.evaluate()
        self.assertIsNotNone(state.preview)
        self.assertIn("llama-server", state.preview)
        self.assertEqual(state.model.weight_gb, 0.0)

    def test_load_model_sets_alias_from_filename(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "qwen2.5-coder-7b-instruct-q4_k_m.gguf"
            _write_gguf(path)
            service = AppService(preset_path=os.path.join(tmp, "p.toml"))
            service.hardware = sample_hw()
            service.load_model(str(path))
            self.assertEqual(service.config.alias, "qwen2.5-coder-7b-instruct-q4_k_m")
            self.assertEqual(service.history.models[0], str(path))
            self.assertIn("--alias", service.command.build_argv(service.config))


if __name__ == "__main__":
    unittest.main()
