"""Driver faithful reimplementation R1/R3 dengan checkpoint per fold.

Contoh:
    python -m experiments.r1_r3_bayes.reproduce --full-scan --folds 0 --models lgbm
    python -m experiments.r1_r3_bayes.reproduce --folds 0,1,2,3,4 --models lgbm,xgb
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .artifact_io import save_npz, validate_prediction_arrays, write_json
from .evaluation import evaluate_oof, evaluate_scaled_oof, submission_differences
from .fase11_pipeline import Fase11Context, fit_predict_model
from .metrics import CLASSES, ORIGINAL_SCALE_GRID, macro_f1, per_class_metrics

TARGETS = {
    "r1": {
        "argmax_fold_mean": 0.5693545020780666,
        "honest_fold_mean": 0.5790943144540639,
        "scale_mean": [1.0, 0.9782000184059143, 0.6453999876976013, 0.7936999797821045, 0.5, 0.5, 0.5],
    },
    "r3": {
        "argmax_fold_mean": 0.5715883830420154,
        "honest_fold_mean": 0.5832616091417429,
        "scale_mean": [1.0, 1.0245000123977661, 0.724399983882904, 0.8325999975204468, 0.574999988079071, 0.5245000123977661, 0.5],
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", default="0", help="Contoh 0 atau 0,1,2,3,4")
    parser.add_argument("--models", default="lgbm,xgb")
    parser.add_argument("--full-scan", action="store_true", help="Gunakan 133 fitur, bukan no-scan 115")
    parser.add_argument("--output", default=None)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--finalize-only", action="store_true")
    return parser.parse_args()


def checkpoint_config(model: str, fold: int, drop_scan: bool, n_jobs: int) -> dict:
    return {
        "model": model,
        "fold": fold,
        "drop_scan": drop_scan,
        "early_stopping": True,
        "n_jobs": n_jobs,
        "te_inner_folds": 8,
        "te_inner_seed": 20261123,
        "model_seed": 42,
    }


def run(args: argparse.Namespace) -> None:
    root = Path(__file__).resolve().parents[2]
    drop_scan = not args.full_scan
    folds_to_run = [int(x) for x in args.folds.split(",") if x.strip()]
    models = [x.strip() for x in args.models.split(",") if x.strip()]
    if any(fold not in range(5) for fold in folds_to_run):
        raise ValueError("Fold harus 0..4")
    if any(model not in {"lgbm", "xgb"} for model in models):
        raise ValueError("Model harus lgbm/xgb")
    output = Path(args.output) if args.output else (
        root / "experiments" / "r1_r3_bayes" / "outputs" / ("fullscan" if args.full_scan else "noscan")
    )
    if not output.is_absolute():
        output = root / output
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    context = Fase11Context.load(root, drop_scan=drop_scan)
    sample = pd.read_csv(root / "Task-1-Datavidia-11.0" / "sample_submission.csv")
    started = time.time()

    for model_name in models:
        for fold in folds_to_run:
            config = checkpoint_config(model_name, fold, drop_scan, args.n_jobs)
            checkpoint = checkpoints / f"{model_name}_fold{fold}.npz"
            config_path = checkpoints / f"{model_name}_fold{fold}.json"
            if checkpoint.exists() and not args.force:
                with checkpoint_path_safe(config_path, config):
                    pass
                print(f"[resume] {checkpoint}", flush=True)
                continue
            if args.finalize_only:
                continue
            train = np.flatnonzero(context.folds != fold)
            valid = np.flatnonzero(context.folds == fold)
            A, B, C, checks = context.build_matrices(
                train, valid, include_test=True, self_check=(fold == 0)
            )
            if not all(checks.values()):
                raise RuntimeError(f"Self-check TE gagal: {checks}")
            valid_probs, test_probs, best_iteration, fit_seconds = fit_predict_model(
                model_name,
                A,
                context.y[train],
                B,
                C,
                context.y[valid],
                early_stopping=True,
                n_jobs=args.n_jobs,
            )
            save_npz(
                checkpoint,
                valid_indices=valid.astype(np.int64),
                valid_probabilities=valid_probs,
                test_probabilities=test_probs,
                best_iteration=np.array(best_iteration),
                fit_seconds=np.array(fit_seconds),
            )
            result = {
                **config,
                "best_iteration": best_iteration,
                "fit_seconds": fit_seconds,
                "macro_f1_argmax": macro_f1(context.y[valid], valid_probs.argmax(axis=1)),
                "per_class": per_class_metrics(context.y[valid], valid_probs.argmax(axis=1)),
                "self_check": checks,
                "feature_count": int(A.shape[1]),
                "feature_names": context.model_feature_names,
            }
            write_json(config_path, result)
            print(
                f"[fold:{model_name}:{fold}] macro={result['macro_f1_argmax']:.9f}; "
                f"best_iter={best_iteration}; checkpoint tersimpan",
                flush=True,
            )
            del A, B, C, valid_probs, test_probs
            gc.collect()

    finalize(context, output, models, sample)
    print(f"[done] total={time.time() - started:.1f}s output={output}", flush=True)


class checkpoint_path_safe:
    def __init__(self, path: Path, expected: dict):
        self.path = path
        self.expected = expected

    def __enter__(self):
        if not self.path.exists():
            raise ValueError(f"Checkpoint tanpa config: {self.path}")
        actual = json.loads(self.path.read_text(encoding="utf-8"))
        for key, value in self.expected.items():
            if actual.get(key) != value:
                raise ValueError(f"Config checkpoint {self.path} berbeda pada {key}: {actual.get(key)} vs {value}")
        return actual

    def __exit__(self, exc_type, exc, traceback):
        return False


def load_fold(context: Fase11Context, output: Path, model: str, fold: int):
    path = output / "checkpoints" / f"{model}_fold{fold}.npz"
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as data:
        valid = data["valid_indices"].astype(np.int64)
        expected = np.flatnonzero(context.folds == fold)
        if not np.array_equal(valid, expected):
            raise ValueError(f"Indeks validasi {path} tidak cocok")
        valid_probs = data["valid_probabilities"].astype(np.float32)
        test_probs = data["test_probabilities"].astype(np.float32)
        validate_prediction_arrays(context.ids[valid], valid_probs, expected_ids=context.ids[valid])
        validate_prediction_arrays(context.ids[context.test_indices], test_probs, expected_ids=context.ids[context.test_indices])
        return {
            "valid": valid,
            "valid_probs": valid_probs,
            "test_probs": test_probs,
            "best_iteration": int(data["best_iteration"]),
            "fit_seconds": float(data["fit_seconds"]),
        }


def finalize(context: Fase11Context, output: Path, models: list[str], sample: pd.DataFrame) -> None:
    available: dict[str, dict[int, dict]] = {}
    for model in models:
        available[model] = {}
        for fold in range(5):
            result = load_fold(context, output, model, fold)
            if result is not None:
                available[model][fold] = result

    partial = {}
    model_probabilities: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for model, by_fold in available.items():
        if not by_fold:
            continue
        fold_summaries = {}
        for fold, result in by_fold.items():
            pred = result["valid_probs"].argmax(axis=1)
            fold_summaries[str(fold)] = {
                "macro_f1_argmax": macro_f1(context.y[result["valid"]], pred),
                "per_class": per_class_metrics(context.y[result["valid"]], pred),
                "best_iteration": result["best_iteration"],
                "fit_seconds": result["fit_seconds"],
            }
        partial[model] = fold_summaries
        if len(by_fold) == 5:
            oof = np.empty((context.n_train, 7), dtype=np.float32)
            test_probabilities = np.zeros((context.n_test, 7), dtype=np.float32)
            for result in by_fold.values():
                oof[result["valid"]] = result["valid_probs"]
                test_probabilities += result["test_probs"] / 5.0
            validate_prediction_arrays(context.ids[: context.n_train], oof)
            validate_prediction_arrays(context.ids[context.test_indices], test_probabilities)
            save_npz(output / f"{model}_oof.npz", ids=context.ids[: context.n_train], probs=oof, fold=context.folds)
            save_npz(output / f"{model}_test.npz", ids=context.ids[context.test_indices], probs=test_probabilities)
            model_probabilities[model] = (oof, test_probabilities)
    write_json(output / "partial_metrics.json", partial)

    common_folds = set.intersection(*[set(by_fold) for by_fold in available.values()]) if available else set()
    if "lgbm" in available and "xgb" in available:
        blend_partial = {}
        for fold in sorted(common_folds):
            left = available["lgbm"][fold]
            right = available["xgb"][fold]
            if not np.array_equal(left["valid"], right["valid"]):
                raise ValueError("Fold LGBM/XGB tidak sejajar")
            probs = 0.5 * (left["valid_probs"] + right["valid_probs"])
            blend_partial[str(fold)] = {
                "macro_f1_argmax": macro_f1(context.y[left["valid"]], probs.argmax(axis=1)),
                "per_class": per_class_metrics(context.y[left["valid"]], probs.argmax(axis=1)),
            }
        write_json(output / "partial_r3_metrics.json", blend_partial)

    candidates: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if "lgbm" in model_probabilities:
        candidates["r1"] = model_probabilities["lgbm"]
    if "lgbm" in model_probabilities and "xgb" in model_probabilities:
        candidates["r3"] = (
            0.5 * (model_probabilities["lgbm"][0] + model_probabilities["xgb"][0]),
            0.5 * (model_probabilities["lgbm"][1] + model_probabilities["xgb"][1]),
        )
    for name, (oof, test_probabilities) in candidates.items():
        raw = evaluate_oof(context.y, context.folds, oof)
        scaled, honest_pred, scales = evaluate_scaled_oof(
            oof, context.y, context.folds, grid=ORIGINAL_SCALE_GRID
        )
        scale_mean = np.mean(list(scales.values()), axis=0)
        test_scaled = test_probabilities * scale_mean
        test_pred = test_scaled.argmax(axis=1)
        labels = np.asarray(CLASSES)[test_pred]
        submission_path = output / f"submission_{name}_reimplemented.csv"
        submission = pd.DataFrame({"shipment_id": sample.shipment_id, "status_penanganan": labels})
        temporary = submission_path.with_suffix(".tmp")
        submission.to_csv(temporary, index=False)
        os.replace(temporary, submission_path)
        result = {
            "status": "FAITHFUL_REIMPLEMENTATION_PENDING_EXACT_PARITY",
            "raw": raw,
            "scaled": scaled,
            "scales_by_fold": {str(k): v.tolist() for k, v in scales.items()},
            "scale_mean": scale_mean.tolist(),
            "target": TARGETS[name],
            "delta_vs_target": {
                "argmax_fold_mean": raw["argmax_fold_mean"] - TARGETS[name]["argmax_fold_mean"],
                "honest_fold_mean": scaled["honest_fold_mean"] - TARGETS[name]["honest_fold_mean"],
                "scale_mean_max_abs": float(np.max(np.abs(scale_mean - np.array(TARGETS[name]["scale_mean"])))),
            },
            "prediction_rates": {
                class_name: float((labels == class_name).mean()) for class_name in CLASSES
            },
        }
        if name == "r1":
            result["submission_parity"] = submission_differences(
                str(submission_path), str(context.root / "nested-te-audit" / "submission_fase11_lgbm.csv")
            )
            if result["submission_parity"]["exact_match"]:
                result["status"] = "EXACT_SUBMISSION_PARITY"
        write_json(output / f"{name}_metrics.json", result)
        print(
            f"[final:{name}] argmax={raw['argmax_fold_mean']:.9f}; "
            f"honest={scaled['honest_fold_mean']:.9f}; scale_mean={np.round(scale_mean, 4).tolist()}",
            flush=True,
        )


if __name__ == "__main__":
    run(parse_args())
