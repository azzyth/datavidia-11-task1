from __future__ import annotations

import argparse
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.r1_r3_bayes.nested_summary import METHODS, run


class NestedSummaryTest(unittest.TestCase):
    def test_five_fold_summary_and_pooled_predictions(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            output = Path(directory)
            for fold in range(5):
                indices = np.arange(fold * 7, (fold + 1) * 7)
                y = np.arange(7)
                arrays = {"valid_indices": indices, "valid_ids": indices.astype(str), "y_valid": y}
                methods_json = {}
                for method in METHODS:
                    arrays[f"r1_{method}"] = np.eye(7)
                    methods_json[method] = {"outer_macro_f1": 1.0}
                np.savez(output / f"outer{fold}_predictions.npz", **arrays)
                result = {"candidates": {"r1": methods_json}}
                (output / f"outer{fold}_results.json").write_text(json.dumps(result), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                run(argparse.Namespace(output=str(output)))
            summary = json.loads((output / "nested_summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["complete_five_folds"])
            self.assertAlmostEqual(summary["candidates"]["r1"]["pooled_five_fold"]["raw"], 1.0)
            self.assertEqual(summary["candidates"]["r1"]["delta_summary"]["positive_folds"], 0)


if __name__ == "__main__":
    unittest.main()
