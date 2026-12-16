from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from _fixtures import base_config, sample_hw, sample_model

from llama_config.core.config import BenchmarkMetrics, BenchmarkResult
from llama_config.core.db import HistoryDB, hardware_key, model_key


def result(ttft=100.0, tps=20.0, gpu=8.0) -> BenchmarkResult:
    return BenchmarkResult(
        metrics=BenchmarkMetrics(
            label="mine", ttft_ms=ttft, tokens_per_second=tps, gpu_peak_gb=gpu
        )
    )


class FingerprintTests(unittest.TestCase):
    def test_hardware_key_is_stable_and_sensitive(self):
        hw = sample_hw()
        self.assertEqual(hardware_key(hw), hardware_key(sample_hw()))
        self.assertNotEqual(hardware_key(hw), hardware_key(sample_hw(vram=24.0)))

    def test_model_key_prefers_sha256(self):
        self.assertEqual(
            model_key(sample_model(path="a.gguf", sha256="f" * 64)),
            model_key(sample_model(path="b.gguf", sha256="f" * 64)),
        )
        self.assertNotEqual(
            model_key(sample_model(path="a.gguf")),
            model_key(sample_model(path="b.gguf")),
        )


class HistoryDBTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = HistoryDB(Path(self.tmp.name) / "history.sqlite3")
        self.model = sample_model()
        self.hw = sample_hw()

    def tearDown(self):
        self.db.close()
        self.tmp.cleanup()

    def _record(self, *, ctx=4096, tps=20.0, gpu=8.0, ttft=100.0, status="", estimated=0.0):
        cfg = base_config(ctx_size=ctx)
        return self.db.record(
            model=self.model,
            hardware=self.hw,
            config=cfg,
            result=result(ttft=ttft, tps=tps, gpu=gpu),
            objective="max_tps",
            estimated_gpu_gb=estimated,
            status=status,
        )

    def test_record_and_list_descending(self):
        first = self._record(ctx=4096, tps=20)
        second = self._record(ctx=8192, tps=30)
        records = self.db.list_records()
        self.assertEqual([r.id for r in records], [second, first])
        self.assertEqual(records[0].ctx, 8192)
        self.assertEqual(records[0].tokens_per_second, 30)

    def test_filter_by_model_and_hardware(self):
        self._record()
        other = sample_hw(vram=24.0)
        self.db.record(
            model=self.model,
            hardware=other,
            config=base_config(),
            result=result(),
        )
        self.assertEqual(len(self.db.list_records(hardware_key_value=hardware_key(self.hw))), 1)
        self.assertEqual(
            len(self.db.list_records(model_key_value=model_key(self.model))), 2
        )

    def test_best_objectives(self):
        self._record(ctx=4096, tps=10, gpu=6.0)
        self._record(ctx=32768, tps=40, gpu=11.0)
        self._record(ctx=8192, tps=25, gpu=4.0)
        self.assertEqual(self.db.best(objective="max_tps").tokens_per_second, 40)
        self.assertEqual(self.db.best(objective="min_vram").gpu_peak_gb, 4.0)
        self.assertEqual(self.db.best(objective="max_ctx").ctx, 32768)
        self.assertEqual(self.db.best(objective="min_ttft").ttft_ms, 100.0)

    def test_best_ignores_failed(self):
        self._record(tps=99, status="failed")
        self._record(tps=10)
        best = self.db.best(objective="max_tps")
        self.assertEqual(best.tokens_per_second, 10)

    def test_calibration_average(self):
        self._record(gpu=10.0, estimated=8.0)
        self._record(gpu=12.0, estimated=8.0)
        factor, samples = self.db.calibration(
            model_key_value=model_key(self.model),
            hardware_key_value=hardware_key(self.hw),
        )
        self.assertEqual(samples, 2)
        self.assertAlmostEqual(factor, 1.375, places=3)

    def test_calibration_without_samples(self):
        factor, samples = self.db.calibration(
            model_key_value="missing", hardware_key_value="missing"
        )
        self.assertEqual((factor, samples), (1.0, 0))


if __name__ == "__main__":
    unittest.main()
