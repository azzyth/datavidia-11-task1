from __future__ import annotations

import copy
import unittest
from pathlib import Path

import numpy as np

from experiments.r1_r3_bayes.fase11_pipeline import (
    SCAN_DROP18,
    TE_NAMES,
    Fase11Context,
    class_weight_vector,
)


class Fase11PipelineTest(unittest.TestCase):
    def make_context(self) -> Fase11Context:
        rng = np.random.default_rng(42)
        n_train, n_test = 80, 16
        y = np.arange(n_train) % 7
        codes = {
            "customer_id": (np.arange(n_train + n_test) % 10, 10),
            "courier_id": (np.arange(n_train + n_test) % 5, 5),
            "hub_id": (np.arange(n_train + n_test) % 3, 3),
        }
        return Fase11Context(
            root=Path("."),
            X=rng.normal(size=(n_train + n_test, 128)).astype(np.float32),
            y=y,
            folds=np.repeat(np.arange(5), 16),
            ids=np.array([str(i) for i in range(n_train + n_test)]),
            codes=codes,
            inner=np.random.default_rng(20261123).integers(0, 8, n_train + n_test),
            n_train=n_train,
            n_test=n_test,
            base_feature_names=[f"x{i}" for i in range(128)],
        )

    def test_constants(self):
        self.assertEqual(len(SCAN_DROP18), 18)
        self.assertEqual(len(TE_NAMES), 24)
        weights = class_weight_vector(np.array([0] * 100 + [6]))
        self.assertAlmostEqual(weights[0], 101 / 700)
        self.assertEqual(weights[6], 3.0)
        self.assertTrue((class_weight_vector(np.array([0, 0, 0]))[1:] == 3.0).all())

    def test_matrix_shape_and_self_check(self):
        context = self.make_context()
        train = np.arange(60)
        valid = np.arange(60, 80)
        A, B, C, checks = context.build_matrices(train, valid, include_test=True, self_check=True)
        self.assertEqual(A.shape, (60, 152))
        self.assertEqual(B.shape, (20, 152))
        self.assertEqual(C.shape, (16, 152))
        self.assertEqual(A.dtype, np.float32)
        self.assertTrue(checks["train"])
        self.assertTrue(checks["valid"])

    def test_validation_labels_do_not_change_matrices(self):
        context = self.make_context()
        train = np.arange(60)
        valid = np.arange(60, 80)
        A, B, C, _ = context.build_matrices(train, valid, include_test=True)
        changed = copy.deepcopy(context)
        changed.y[valid] = (changed.y[valid] + 3) % 7
        A2, B2, C2, _ = changed.build_matrices(train, valid, include_test=True)
        np.testing.assert_array_equal(A, A2)
        np.testing.assert_array_equal(B, B2)
        np.testing.assert_array_equal(C, C2)

    def test_train_labels_can_change_matrices(self):
        context = self.make_context()
        train = np.arange(60)
        valid = np.arange(60, 80)
        _, B, _, _ = context.build_matrices(train, valid, include_test=False)
        changed = copy.deepcopy(context)
        changed.y[train] = (changed.y[train] + 1) % 7
        _, B2, _, _ = changed.build_matrices(train, valid, include_test=False)
        self.assertFalse(np.array_equal(B, B2))


if __name__ == "__main__":
    unittest.main()
