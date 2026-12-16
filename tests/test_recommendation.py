from __future__ import annotations

import unittest

from _fixtures import base_config, sample_hw, sample_model

from llama_config.core.estimator import VramEstimator
from llama_config.core.policy import MemoryPolicyEngine
from llama_config.core.recommendation import RecommendationExplainer


class RecommendationTests(unittest.TestCase):
    def setUp(self):
        self.model = sample_model()
        self.hw = sample_hw()
        self.explainer = RecommendationExplainer()

    def test_explanation_has_ledger_bottleneck_and_confidence(self):
        config = base_config(cache_type_k="f16", cache_type_v="f16", parallel=2)
        policy = MemoryPolicyEngine().recommend(self.model, self.hw, config, goal="memory")
        explanation = self.explainer.explain(
            self.model, self.hw, config, objective="min_vram", policy=policy
        )
        self.assertTrue(explanation.ledger)
        self.assertIn("显存", explanation.bottleneck)
        self.assertEqual(explanation.config.cache_type_k, "q8_0")
        self.assertEqual(explanation.config.parallel, 1)
        self.assertGreaterEqual(explanation.confidence, 0.0)
        self.assertLessEqual(explanation.confidence, 1.0)
        self.assertTrue(any("校准" in risk for risk in explanation.risks))
        self.assertTrue(explanation.tradeoffs)

    def test_unparsed_model_is_low_confidence(self):
        model = sample_model(parsed=False, layers=0, ctx_max=0)
        explanation = self.explainer.explain(model, self.hw, base_config())
        self.assertLess(explanation.confidence, 0.6)
        self.assertTrue(any("元数据" in risk for risk in explanation.risks))

    def test_oom_model_is_infeasible(self):
        model = sample_model(weight_gb=64.0)
        explanation = self.explainer.explain(model, self.hw, base_config(ngl=0))
        self.assertFalse(explanation.feasible)
        self.assertIn("模型体积", explanation.bottleneck)

    def test_no_gpu_reports_cpu_bottleneck(self):
        explanation = self.explainer.explain(
            self.model, sample_hw(vram=0.0), base_config(ngl=0)
        )
        self.assertEqual(explanation.bottleneck, "CPU / 系统内存")
        self.assertTrue(any("GPU" in risk for risk in explanation.risks))

    def test_calibration_improves_confidence(self):
        baseline = self.explainer.explain(self.model, self.hw, base_config())
        calibrated = RecommendationExplainer(
            VramEstimator(calibration_factor=1.1, calibration_samples=5)
        ).explain(self.model, self.hw, base_config())
        self.assertGreater(calibrated.confidence, baseline.confidence)
        self.assertTrue(any("校准" in line for line in calibrated.ledger))

    def test_to_dict_is_serializable_shape(self):
        payload = self.explainer.explain(self.model, self.hw, base_config()).to_dict()
        self.assertIn("config", payload)
        self.assertIn("estimate", payload)
        self.assertIn("ledger", payload)
        self.assertIn("confidence_label", payload)
        self.assertEqual(payload["estimate"]["status"], "FULL_GPU")


if __name__ == "__main__":
    unittest.main()
