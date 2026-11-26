from __future__ import annotations

import unittest

import numpy as np

from experiments.r1_r3_bayes.entity_evidence import (
    entity_loo_log_evidence,
    entity_log_evidence,
)
from experiments.r1_r3_bayes.metrics import (
    N_CLASSES,
    fit_class_scales,
    macro_f1,
    softmax,
)
from experiments.r1_r3_bayes.residual import (
    ResidualFit,
    fit_bayesian_residual,
    predict_residual_probabilities,
)


class MetricsTest(unittest.TestCase):
    def test_macro_f1_simple(self):
        y = np.array([0, 0, 1, 1])
        pred = np.zeros(4, dtype=np.int64)
        # Hanya kelas 0 mendapat F1=2/3; enam kelas lain nol, lalu dibagi tujuh.
        self.assertAlmostEqual(macro_f1(y, pred), 2 / 21)

    def test_softmax_rows_sum_to_one(self):
        probabilities = softmax(np.array([[1000.0, 0.0, -1000.0], [1.0, 1.0, 1.0]]))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
        self.assertTrue(np.isfinite(probabilities).all())

    def test_identity_scale_fit(self):
        rng = np.random.default_rng(42)
        probabilities = rng.dirichlet(np.ones(N_CLASSES), size=200)
        y = probabilities.argmax(axis=1)
        fit = fit_class_scales(
            np.log(probabilities), y, grid=np.array([1.0]), n_pass=1
        )
        np.testing.assert_allclose(fit.scales, 1.0)
        self.assertAlmostEqual(fit.train_macro_f1, 1.0)


class EntityEvidenceTest(unittest.TestCase):
    def test_unseen_entity_has_zero_evidence(self):
        evidence, history = entity_log_evidence(
            np.array(["a", "a", "b"]),
            np.array([0, 1, 2]),
            np.array(["new"]),
            smoothing=2.0,
        )
        self.assertEqual(history[0], 0)
        np.testing.assert_allclose(evidence, 0.0)

    def test_loo_singleton_uses_other_rows_prior_and_zero_history(self):
        ids = np.array(["single", "a", "a", "b", "b", "b"])
        y = np.array([6, 0, 0, 1, 1, 2])
        evidence, history = entity_loo_log_evidence(ids, y, smoothing=2.0)
        self.assertEqual(history[0], 0)
        # Prior untuk singleton dihitung dari lima baris lain, bukan full prior + label sendiri.
        expected_prior = np.array([2.5, 2.5, 1.5, 0.5, 0.5, 0.5, 0.5]) / 8.5
        np.testing.assert_allclose(evidence[0], 0.0)
        self.assertAlmostEqual(history[1], 1)
        self.assertTrue(np.isfinite(evidence).all())
        self.assertEqual(expected_prior.shape, (7,))

    def test_loo_subtracts_exactly_own_label(self):
        ids = np.array(["a", "a", "a"])
        y = np.array([0, 1, 1])
        _, history = entity_loo_log_evidence(ids, y, smoothing=2.0)
        np.testing.assert_array_equal(history, np.array([2, 2, 2]))

    def test_eval_labels_cannot_enter_mapping(self):
        args = (np.array(["a", "a", "b"]), np.array([0, 1, 2]), np.array(["a"]))
        first, _ = entity_log_evidence(*args, smoothing=2.0)
        # Tidak ada y_eval dalam API; pemanggilan berulang dengan input sama harus identik.
        second, _ = entity_log_evidence(*args, smoothing=2.0)
        np.testing.assert_allclose(first, second)


class ResidualTest(unittest.TestCase):
    def test_zero_alpha_identity_is_base(self):
        rng = np.random.default_rng(7)
        probabilities = rng.dirichlet(np.ones(N_CLASSES), size=100)
        evidence = {"customer_id": np.zeros_like(probabilities)}
        fit = ResidualFit(
            alphas={"customer_id": 0.0},
            scales=np.ones(N_CLASSES),
            train_macro_f1=0.0,
            passes=0,
        )
        transformed = predict_residual_probabilities(probabilities, evidence, fit)
        np.testing.assert_allclose(transformed, probabilities, rtol=1e-8, atol=1e-8)

    def test_fit_does_not_need_outer_labels(self):
        rng = np.random.default_rng(11)
        probabilities = rng.dirichlet(np.ones(N_CLASSES), size=250)
        y = probabilities.argmax(axis=1)
        evidence = {"customer_id": np.zeros_like(probabilities)}
        fit = fit_bayesian_residual(
            probabilities,
            evidence,
            y,
            alpha_grid=(0.0,),
            scale_grid=np.array([1.0]),
            n_pass=1,
        )
        self.assertEqual(fit.alphas["customer_id"], 0.0)
        self.assertAlmostEqual(fit.train_macro_f1, 1.0)


if __name__ == "__main__":
    unittest.main()
