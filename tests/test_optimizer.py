from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from _fixtures import base_config, sample_hw, sample_model

from llama_config.core.db import HistoryDB
from llama_config.core.optimizer import (
    AutoOptimizer,
    SearchSpace,
    TrialResult,
    generate_candidates,
    normalize_objective,
)


class FakeRunner:
    def __init__(self, func):
        self.func = func
        self.calls = []

    def run(self, config):
        self.calls.append(config.copy())
        return self.func(config, len(self.calls))


def small_space(ctxs=(4096, 8192), ngls=(16, 32)) -> SearchSpace:
    return SearchSpace(
        ctx_sizes=list(ctxs),
        ngl_values=list(ngls),
        kv_types=["q8_0"],
        flash_options=[True],
        parallel_values=[1],
    )


class CandidateTests(unittest.TestCase):
    def test_candidate_cap_is_50(self):
        space = SearchSpace(
            ctx_sizes=list(range(4096, 4096 + 10 * 1024, 1024)),
            ngl_values=[0, 8, 16, 24, 32],
            kv_types=["q8_0", "f16", "q4_0"],
            flash_options=[True, False],
            parallel_values=[1, 2],
        )
        candidates = generate_candidates(base_config(), space, max_candidates=500)
        self.assertLessEqual(len(candidates), 50)
        keys = {
            (c.ctx_size, c.ngl, c.cache_type_k, c.flash_attn, c.parallel)
            for c in candidates
        }
        self.assertEqual(len(keys), len(candidates))

    def test_objective_aliases(self):
        self.assertEqual(normalize_objective("throughput"), "max_tps")
        self.assertEqual(normalize_objective("memory"), "min_vram")
        self.assertEqual(normalize_objective("max_ctx"), "max_ctx_under_vram_limit")
        with self.assertRaises(ValueError):
            normalize_objective("unknown")


class OptimizerTests(unittest.TestCase):
    def setUp(self):
        self.model = sample_model()
        self.hw = sample_hw()

    def test_max_tps_picks_highest_throughput_and_confirms(self):
        def metric(config, _):
            return TrialResult(
                status="ok",
                ttft_ms=100.0,
                tokens_per_second=config.ngl + config.ctx_size / 1000.0,
                gpu_peak_gb=6.0,
            )

        runner = FakeRunner(metric)
        optimizer = AutoOptimizer(runner)
        result = optimizer.optimize(
            self.model,
            self.hw,
            base_config(),
            objective="max_tps",
            space=small_space(),
            stability_runs=1,
        )
        self.assertTrue(result.stable)
        self.assertIsNotNone(result.best_config)
        self.assertEqual(result.best_config.ngl, 32)
        self.assertEqual(result.best_config.ctx_size, 8192)
        self.assertEqual(len(runner.calls), 5)  # 4 候选 + 1 次复测

    def test_min_vram_picks_lowest_measured(self):
        def metric(config, _):
            return TrialResult(
                status="ok",
                tokens_per_second=10.0,
                gpu_peak_gb=config.ctx_size / 10000.0 + (32 - config.ngl) * 0.5,
            )

        result = AutoOptimizer(FakeRunner(metric)).optimize(
            self.model,
            self.hw,
            base_config(),
            objective="min_vram",
            space=small_space(),
            stability_runs=1,
        )
        self.assertTrue(result.stable)
        self.assertEqual(result.best_config.ctx_size, 4096)
        self.assertEqual(result.best_config.ngl, 32)

    def test_oom_candidate_is_recorded_but_not_chosen(self):
        def metric(config, _):
            if config.ctx_size > 4096:
                return TrialResult(status="oom", error="CUDA out of memory")
            return TrialResult(status="ok", tokens_per_second=12.0, gpu_peak_gb=5.0)

        result = AutoOptimizer(FakeRunner(metric)).optimize(
            self.model,
            self.hw,
            base_config(),
            objective="max_tps",
            space=small_space(),
            stability_runs=1,
        )
        self.assertTrue(result.stable)
        self.assertEqual(result.best_config.ctx_size, 4096)
        self.assertTrue(any(t.status == "oom" for t in result.trials))

    def test_all_failures_return_no_best(self):
        result = AutoOptimizer(
            FakeRunner(lambda cfg, i: TrialResult(status="failed", error="boom"))
        ).optimize(
            self.model,
            self.hw,
            base_config(),
            objective="max_tps",
            space=small_space(ctxs=(4096,), ngls=(32,)),
            stability_runs=1,
        )
        self.assertFalse(result.stable)
        self.assertIsNone(result.best_config)
        self.assertTrue(result.notes)

    def test_stability_failure_rejects_candidate(self):
        def metric(config, call):
            if call == 1:
                return TrialResult(status="ok", tokens_per_second=20.0, gpu_peak_gb=5.0)
            return TrialResult(status="failed", error="crashed during retest")

        result = AutoOptimizer(FakeRunner(metric)).optimize(
            self.model,
            self.hw,
            base_config(),
            objective="max_tps",
            space=small_space(ctxs=(4096,), ngls=(32,)),
            stability_runs=1,
        )
        self.assertFalse(result.stable)
        self.assertIsNone(result.best_config)
        self.assertTrue(any("稳定性复测失败" in note for note in result.notes))

    def test_zero_budget_skips_trials(self):
        runner = FakeRunner(lambda cfg, i: TrialResult(status="ok", tokens_per_second=1.0))
        result = AutoOptimizer(runner).optimize(
            self.model,
            self.hw,
            base_config(),
            objective="max_tps",
            budget_s=0.0,
            space=small_space(),
        )
        self.assertEqual(runner.calls, [])
        self.assertIsNone(result.best_config)
        self.assertTrue(any("预算" in note for note in result.notes))

    def test_trials_are_persisted_to_db(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = HistoryDB(Path(tmp) / "h.sqlite3")
            runner = FakeRunner(
                lambda cfg, i: TrialResult(
                    status="ok", tokens_per_second=15.0, gpu_peak_gb=5.0
                )
            )
            result = AutoOptimizer(runner, db=db).optimize(
                self.model,
                self.hw,
                base_config(),
                objective="max_tps",
                space=small_space(),
                stability_runs=1,
            )
            self.assertTrue(result.stable)
            records = db.list_records()
            self.assertEqual(len(records), len(result.trials) - 1)  # 复测不重复入库
            db.close()


if __name__ == "__main__":
    unittest.main()
