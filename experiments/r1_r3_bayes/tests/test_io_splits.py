from __future__ import annotations

import unittest

import numpy as np

from experiments.r1_r3_bayes.artifact_io import validate_prediction_arrays
from experiments.r1_r3_bayes.splits import inner_splits, make_outer_folds


class SplitTest(unittest.TestCase):
    def setUp(self):
        self.y = np.repeat(np.arange(7), 100)

    def test_outer_folds_cover_each_row_once(self):
        folds = make_outer_folds(self.y, seed=20261125)
        self.assertEqual(set(folds), {0, 1, 2, 3, 4})
        for fold in range(5):
            self.assertEqual(int((folds == fold).sum()), 140)
            np.testing.assert_array_equal(np.bincount(self.y[folds == fold]), np.full(7, 20))

    def test_new_seed_changes_assignment(self):
        first = make_outer_folds(self.y, seed=1)
        second = make_outer_folds(self.y, seed=2)
        self.assertFalse(np.array_equal(first, second))

    def test_inner_train_valid_are_disjoint_inside_outer_train(self):
        folds = make_outer_folds(self.y, seed=20261125)
        outer = np.flatnonzero(folds != 0)
        for train, valid in inner_splits(outer, self.y, seed=20261126):
            self.assertEqual(len(set(train) & set(valid)), 0)
            self.assertTrue(set(train) | set(valid) <= set(outer))
            self.assertEqual(len(train) + len(valid), len(outer))


class PredictionContractTest(unittest.TestCase):
    def test_valid_probabilities(self):
        ids = np.array(["a", "b"])
        probabilities = np.full((2, 7), 1 / 7)
        validate_prediction_arrays(ids, probabilities, expected_ids=ids)

    def test_nan_rejected(self):
        probabilities = np.full((1, 7), 1 / 7)
        probabilities[0, 0] = np.nan
        with self.assertRaises(ValueError):
            validate_prediction_arrays(np.array(["a"]), probabilities)

    def test_wrong_id_order_rejected(self):
        probabilities = np.full((2, 7), 1 / 7)
        with self.assertRaises(ValueError):
            validate_prediction_arrays(
                np.array(["a", "b"]), probabilities, expected_ids=np.array(["b", "a"])
            )


if __name__ == "__main__":
    unittest.main()
