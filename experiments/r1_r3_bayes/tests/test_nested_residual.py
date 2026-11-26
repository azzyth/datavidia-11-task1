from __future__ import annotations

import unittest

import numpy as np

from experiments.r1_r3_bayes.nested_residual import evaluate_candidate


class NestedEvaluationTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2026)
        self.inner = rng.dirichlet(np.ones(7), size=500)
        self.outer = rng.dirichlet(np.ones(7), size=120)
        self.y_inner = self.inner.argmax(axis=1)
        self.y_outer = self.outer.argmax(axis=1)
        self.inner_evidence = {
            "customer_id": rng.normal(scale=0.01, size=self.inner.shape),
            "courier_id": rng.normal(scale=0.01, size=self.inner.shape),
            "hub_id": rng.normal(scale=0.01, size=self.inner.shape),
        }
        self.outer_evidence = {
            "customer_id": rng.normal(scale=0.01, size=self.outer.shape),
            "courier_id": rng.normal(scale=0.01, size=self.outer.shape),
            "hub_id": rng.normal(scale=0.01, size=self.outer.shape),
        }

    def test_outer_labels_only_change_metrics_not_fitted_outputs(self):
        first, outputs_first = evaluate_candidate(
            "r3", self.inner, self.outer, self.inner_evidence,
            self.outer_evidence, self.y_inner, self.y_outer,
        )
        changed_outer_y = (self.y_outer + 2) % 7
        second, outputs_second = evaluate_candidate(
            "r3", self.inner, self.outer, self.inner_evidence,
            self.outer_evidence, self.y_inner, changed_outer_y,
        )
        for method in outputs_first:
            np.testing.assert_allclose(outputs_first[method], outputs_second[method])
            np.testing.assert_allclose(outputs_first[method].sum(axis=1), 1.0)
        self.assertEqual(
            first["bayesian_residual"]["alphas"],
            second["bayesian_residual"]["alphas"],
        )
        np.testing.assert_allclose(
            first["bayesian_residual"]["scales"],
            second["bayesian_residual"]["scales"],
        )


if __name__ == "__main__":
    unittest.main()
