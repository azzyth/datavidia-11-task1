from __future__ import annotations

import unittest

import numpy as np

from experiments.r1_r3_bayes.evaluation import (
    crossfit_scaled_predictions,
    evaluate_oof,
)


class EvaluationTest(unittest.TestCase):
    def test_oof_fold_mean_and_pooled_are_reported_separately(self):
        y = np.repeat(np.arange(7), 10)
        folds = np.tile(np.repeat(np.arange(5), 2), 7)
        probabilities = np.eye(7)[y]
        result = evaluate_oof(y, folds, probabilities)
        self.assertAlmostEqual(result["argmax_fold_mean"], 1.0)
        self.assertAlmostEqual(result["argmax_pooled"], 1.0)
        self.assertEqual(set(result["per_class"]), {
            "normal", "konfirmasi_alamat", "tertunda_operasional",
            "gagal_antar_awal", "retur_pengirim", "rusak_perjalanan", "klaim_hilang",
        })

    def test_scale_for_fold_does_not_use_its_labels(self):
        rng = np.random.default_rng(42)
        y = rng.integers(0, 7, size=700)
        folds = np.repeat(np.arange(5), 140)
        probabilities = rng.dirichlet(np.ones(7), size=700)
        grid = np.array([0.5, 1.0, 2.0])
        _, _, original = crossfit_scaled_predictions(probabilities, y, folds, grid=grid)
        changed_y = y.copy()
        changed_y[folds == 0] = (changed_y[folds == 0] + 1) % 7
        _, _, changed = crossfit_scaled_predictions(probabilities, changed_y, folds, grid=grid)
        np.testing.assert_allclose(original[0], changed[0])


if __name__ == "__main__":
    unittest.main()
