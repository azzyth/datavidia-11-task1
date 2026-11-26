"""Agregasi hasil nested outer folds tanpa melatih model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .artifact_io import write_json
from .metrics import macro_f1, per_class_metrics

METHODS = ("raw", "original_scaling", "extended_scaling_control", "bayesian_residual")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, help="Folder nested_seed...")
    return parser.parse_args()


def run(args: argparse.Namespace) -> None:
    output = Path(args.output)
    result_files = sorted(output.glob("outer[0-4]_results.json"))
    if not result_files:
        raise FileNotFoundError(f"Tidak ada outer results di {output}")
    results = {int(path.name[5]): json.loads(path.read_text(encoding="utf-8")) for path in result_files}
    candidate_names = sorted({name for result in results.values() for name in result["candidates"]})
    summary = {
        "available_outer_folds": sorted(results),
        "complete_five_folds": len(results) == 5,
        "candidates": {},
    }
    for candidate in candidate_names:
        methods = {}
        for method in METHODS:
            per_fold = {
                str(fold): results[fold]["candidates"][candidate][method]["outer_macro_f1"]
                for fold in results
                if candidate in results[fold]["candidates"]
            }
            values = list(per_fold.values())
            methods[method] = {
                "per_fold": per_fold,
                "fold_mean_available": float(np.mean(values)),
                "fold_std_available": float(np.std(values)),
            }
        methods["delta_residual_vs_original"] = {
            str(fold): methods["bayesian_residual"]["per_fold"][str(fold)]
            - methods["original_scaling"]["per_fold"][str(fold)]
            for fold in results
        }
        deltas = list(methods["delta_residual_vs_original"].values())
        methods["delta_summary"] = {
            "mean_available": float(np.mean(deltas)),
            "positive_folds": int(sum(value > 0 for value in deltas)),
            "minimum": float(np.min(deltas)),
        }
        summary["candidates"][candidate] = methods

    if len(results) == 5:
        for candidate in candidate_names:
            if not all(candidate in results[fold]["candidates"] for fold in range(5)):
                summary["candidates"][candidate]["pooled_five_fold"] = "INCOMPLETE_CANDIDATE_FOLDS"
                continue
            pooled = {}
            per_class_by_method = {}
            for method in METHODS:
                indices_all, y_all, probabilities_all = [], [], []
                for fold in range(5):
                    path = output / f"outer{fold}_predictions.npz"
                    with np.load(path, allow_pickle=False) as data:
                        indices_all.append(data["valid_indices"].astype(np.int64))
                        y_all.append(data["y_valid"].astype(np.int64))
                        probabilities_all.append(data[f"{candidate}_{method}"].astype(np.float64))
                indices = np.concatenate(indices_all)
                y = np.concatenate(y_all)
                probabilities = np.concatenate(probabilities_all)
                order = np.argsort(indices)
                pred = probabilities[order].argmax(axis=1)
                pooled[method] = macro_f1(y[order], pred)
                per_class_by_method[method] = per_class_metrics(y[order], pred)
            summary["candidates"][candidate]["pooled_five_fold"] = pooled
            summary["candidates"][candidate]["per_class_five_fold"] = per_class_by_method
            summary["candidates"][candidate]["gate"] = {
                "delta_gte_0.005": summary["candidates"][candidate]["delta_summary"]["mean_available"] >= 0.005,
                "positive_gte_4_of_5": summary["candidates"][candidate]["delta_summary"]["positive_folds"] >= 4,
                "note": "Class gate dan seed consistency harus diperiksa sebelum submission.",
            }
    write_json(output / "nested_summary.json", summary)
    print(json.dumps(summary["candidates"], indent=2), flush=True)


if __name__ == "__main__":
    run(parse_args())
