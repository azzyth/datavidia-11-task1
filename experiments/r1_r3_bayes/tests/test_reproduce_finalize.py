from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments.r1_r3_bayes.artifact_io import save_npz
from experiments.r1_r3_bayes.fase11_pipeline import Fase11Context
from experiments.r1_r3_bayes.reproduce import finalize


class ReproduceFinalizeTest(unittest.TestCase):
    def test_finalize_from_five_synthetic_checkpoints(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            output = Path(directory)
            (output / "checkpoints").mkdir()
            n_train, n_test = 35, 7
            y = np.arange(n_train) % 7
            folds = np.repeat(np.arange(5), 7)
            ids = np.array([f"id{i}" for i in range(n_train + n_test)])
            context = Fase11Context(
                root=output,
                X=np.zeros((n_train + n_test, 128), dtype=np.float32),
                y=y,
                folds=folds,
                ids=ids,
                codes={},
                inner=np.zeros(n_train + n_test, dtype=np.int64),
                n_train=n_train,
                n_test=n_test,
                base_feature_names=[f"x{i}" for i in range(128)],
            )
            for model in ["lgbm", "xgb"]:
                for fold in range(5):
                    valid = np.flatnonzero(folds == fold)
                    save_npz(
                        output / "checkpoints" / f"{model}_fold{fold}.npz",
                        valid_indices=valid,
                        valid_probabilities=np.eye(7)[y[valid]].astype(np.float32),
                        test_probabilities=np.eye(7).astype(np.float32),
                        best_iteration=np.array(400),
                        fit_seconds=np.array(0.1),
                    )
            sample = pd.DataFrame({"shipment_id": ids[n_train:]})
            parity = {"rows": n_test, "changed_labels": 0, "changed_fraction": 0.0, "exact_match": True}
            with patch("experiments.r1_r3_bayes.reproduce.submission_differences", return_value=parity):
                with contextlib.redirect_stdout(io.StringIO()):
                    finalize(context, output, ["lgbm", "xgb"], sample)
            for name in ["lgbm_oof.npz", "lgbm_test.npz", "xgb_oof.npz", "xgb_test.npz",
                         "r1_metrics.json", "r3_metrics.json",
                         "submission_r1_reimplemented.csv", "submission_r3_reimplemented.csv"]:
                self.assertTrue((output / name).exists(), name)
            r1 = json.loads((output / "r1_metrics.json").read_text(encoding="utf-8"))
            r3 = json.loads((output / "r3_metrics.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(r1["scaled"]["honest_fold_mean"], 1.0)
            self.assertAlmostEqual(r3["scaled"]["honest_fold_mean"], 1.0)
            self.assertEqual(r1["status"], "EXACT_SUBMISSION_PARITY")


if __name__ == "__main__":
    unittest.main()
