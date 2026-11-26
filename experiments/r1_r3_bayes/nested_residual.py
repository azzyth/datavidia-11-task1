"""Nested Bayesian residual: inner-OOF base models, untouched outer validation.

Contoh satu outer fold:
    python -m experiments.r1_r3_bayes.nested_residual --outer-fold 0 --models lgbm,xgb
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np

from .artifact_io import save_npz, validate_prediction_arrays, write_json
from .entity_evidence import entity_log_evidence_from_codes
from .fase11_pipeline import Fase11Context, TE_ENTITIES, fit_predict_model
from .metrics import (
    DEFAULT_SCALE_GRID,
    ORIGINAL_SCALE_GRID,
    fit_class_scales,
    macro_f1,
    per_class_metrics,
)
from .residual import fit_bayesian_residual, predict_residual_probabilities
from .splits import inner_splits, make_outer_folds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outer-fold", type=int, default=0)
    parser.add_argument("--outer-seed", type=int, default=20261125)
    parser.add_argument("--inner-seed", type=int, default=20261126)
    parser.add_argument("--inner-folds", type=int, default=4)
    parser.add_argument("--models", default="lgbm,xgb")
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--output", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--finalize-only", action="store_true")
    return parser.parse_args()


def base_config(args: argparse.Namespace, model: str) -> dict:
    return {
        "model": model,
        "outer_fold": args.outer_fold,
        "outer_seed": args.outer_seed,
        "inner_seed": args.inner_seed,
        "inner_folds": args.inner_folds,
        "drop_scan": True,
        "early_stopping": False,
        "fixed_iterations": 400,
        "n_jobs": args.n_jobs,
        "te_inner_folds": 8,
        "te_inner_seed": 20261123,
        "model_seed": 42,
    }


def assert_config(path: Path, expected: dict) -> None:
    if not path.exists():
        raise ValueError(f"Checkpoint tanpa config: {path}")
    actual = json.loads(path.read_text(encoding="utf-8"))
    for key, value in expected.items():
        if actual.get(key) != value:
            raise ValueError(f"Config {path} berbeda pada {key}: {actual.get(key)} vs {value}")


def evidence_for_split(
    context: Fase11Context,
    train: np.ndarray,
    valid: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    evidence: dict[str, np.ndarray] = {}
    history: dict[str, np.ndarray] = {}
    for entity, smoothing in TE_ENTITIES.items():
        codes, n_code = context.codes[entity]
        values, counts = entity_log_evidence_from_codes(
            codes[train],
            context.y[train],
            codes[valid],
            n_code=n_code,
            smoothing=smoothing,
        )
        evidence[entity] = values.astype(np.float32)
        history[entity] = counts.astype(np.int32)
    return evidence, history


def train_inner(
    context: Fase11Context,
    args: argparse.Namespace,
    model: str,
    inner_fold: int,
    train: np.ndarray,
    valid: np.ndarray,
    output: Path,
) -> dict:
    config = {**base_config(args, model), "inner_fold": inner_fold}
    checkpoint = output / "checkpoints" / f"outer{args.outer_fold}_inner{inner_fold}_{model}.npz"
    config_path = output / "checkpoints" / f"outer{args.outer_fold}_inner{inner_fold}_{model}.json"
    if checkpoint.exists() and not args.force:
        assert_config(config_path, config)
    else:
        A, B, _, checks = context.build_matrices(
            train, valid, include_test=False, self_check=(inner_fold == 0)
        )
        if not all(checks.values()):
            raise RuntimeError(f"Self-check inner TE gagal: {checks}")
        valid_probs, _, best_iteration, fit_seconds = fit_predict_model(
            model,
            A,
            context.y[train],
            B,
            None,
            context.y[valid],
            early_stopping=False,
            n_jobs=args.n_jobs,
        )
        evidence, history = evidence_for_split(context, train, valid)
        arrays = {
            "valid_indices": valid.astype(np.int64),
            "valid_probabilities": valid_probs,
            "best_iteration": np.array(best_iteration),
            "fit_seconds": np.array(fit_seconds),
        }
        for entity in TE_ENTITIES:
            arrays[f"evidence_{entity}"] = evidence[entity]
            arrays[f"history_{entity}"] = history[entity]
        save_npz(checkpoint, **arrays)
        write_json(
            config_path,
            {
                **config,
                "best_iteration": best_iteration,
                "fit_seconds": fit_seconds,
                "macro_f1_argmax": macro_f1(context.y[valid], valid_probs.argmax(axis=1)),
                "self_check": checks,
                "feature_count": int(A.shape[1]),
            },
        )
        del A, B, valid_probs, evidence, history, arrays
        gc.collect()
    with np.load(checkpoint, allow_pickle=False) as data:
        result = {
            "valid": data["valid_indices"].astype(np.int64),
            "probabilities": data["valid_probabilities"].astype(np.float32),
            "best_iteration": int(data["best_iteration"]),
        }
        if not np.array_equal(result["valid"], valid):
            raise ValueError(f"Indeks checkpoint {checkpoint} tidak cocok")
        for entity in TE_ENTITIES:
            result[f"evidence_{entity}"] = data[f"evidence_{entity}"].astype(np.float32)
            result[f"history_{entity}"] = data[f"history_{entity}"].astype(np.int32)
    return result


def train_outer(
    context: Fase11Context,
    args: argparse.Namespace,
    model: str,
    train: np.ndarray,
    valid: np.ndarray,
    output: Path,
) -> np.ndarray:
    config = base_config(args, model)
    checkpoint = output / "checkpoints" / f"outer{args.outer_fold}_{model}.npz"
    config_path = output / "checkpoints" / f"outer{args.outer_fold}_{model}.json"
    if checkpoint.exists() and not args.force:
        assert_config(config_path, config)
    else:
        A, B, _, checks = context.build_matrices(train, valid, include_test=False, self_check=True)
        if not all(checks.values()):
            raise RuntimeError(f"Self-check outer TE gagal: {checks}")
        valid_probs, _, best_iteration, fit_seconds = fit_predict_model(
            model,
            A,
            context.y[train],
            B,
            None,
            context.y[valid],
            early_stopping=False,
            n_jobs=args.n_jobs,
        )
        save_npz(
            checkpoint,
            valid_indices=valid.astype(np.int64),
            valid_probabilities=valid_probs,
            best_iteration=np.array(best_iteration),
            fit_seconds=np.array(fit_seconds),
        )
        write_json(
            config_path,
            {
                **config,
                "best_iteration": best_iteration,
                "fit_seconds": fit_seconds,
                "macro_f1_argmax": macro_f1(context.y[valid], valid_probs.argmax(axis=1)),
                "self_check": checks,
                "feature_count": int(A.shape[1]),
            },
        )
        del A, B, valid_probs
        gc.collect()
    with np.load(checkpoint, allow_pickle=False) as data:
        saved_valid = data["valid_indices"].astype(np.int64)
        probabilities = data["valid_probabilities"].astype(np.float32)
    if not np.array_equal(saved_valid, valid):
        raise ValueError(f"Indeks outer checkpoint {checkpoint} tidak cocok")
    return probabilities


def evaluate_candidate(
    name: str,
    inner_probabilities: np.ndarray,
    outer_probabilities: np.ndarray,
    inner_evidence: dict[str, np.ndarray],
    outer_evidence: dict[str, np.ndarray],
    y_inner: np.ndarray,
    y_outer: np.ndarray,
) -> tuple[dict, dict[str, np.ndarray]]:
    result: dict = {"candidate": name}
    outputs: dict[str, np.ndarray] = {}
    inner_raw = inner_probabilities.argmax(axis=1)
    outer_raw = outer_probabilities.argmax(axis=1)
    result["raw"] = {
        "inner_macro_f1": macro_f1(y_inner, inner_raw),
        "outer_macro_f1": macro_f1(y_outer, outer_raw),
        "outer_per_class": per_class_metrics(y_outer, outer_raw),
    }
    outputs["raw"] = outer_probabilities

    log_inner = np.log(np.clip(inner_probabilities, 1e-12, 1.0))
    original_fit = fit_class_scales(log_inner, y_inner, grid=ORIGINAL_SCALE_GRID)
    original_scaled = outer_probabilities * original_fit.scales
    original_scaled /= original_scaled.sum(axis=1, keepdims=True)
    original_pred = original_scaled.argmax(axis=1)
    result["original_scaling"] = {
        "inner_macro_f1": original_fit.train_macro_f1,
        "outer_macro_f1": macro_f1(y_outer, original_pred),
        "outer_per_class": per_class_metrics(y_outer, original_pred),
        "scales": original_fit.scales.tolist(),
    }
    outputs["original_scaling"] = original_scaled

    extended_fit = fit_class_scales(log_inner, y_inner, grid=DEFAULT_SCALE_GRID)
    extended_scaled = outer_probabilities * extended_fit.scales
    extended_scaled /= extended_scaled.sum(axis=1, keepdims=True)
    extended_pred = extended_scaled.argmax(axis=1)
    result["extended_scaling_control"] = {
        "inner_macro_f1": extended_fit.train_macro_f1,
        "outer_macro_f1": macro_f1(y_outer, extended_pred),
        "outer_per_class": per_class_metrics(y_outer, extended_pred),
        "scales": extended_fit.scales.tolist(),
    }
    outputs["extended_scaling_control"] = extended_scaled

    residual_fit = fit_bayesian_residual(
        inner_probabilities,
        inner_evidence,
        y_inner,
        scale_grid=DEFAULT_SCALE_GRID,
    )
    residual_probabilities = predict_residual_probabilities(
        outer_probabilities, outer_evidence, residual_fit
    )
    residual_pred = residual_probabilities.argmax(axis=1)
    result["bayesian_residual"] = {
        "inner_macro_f1": residual_fit.train_macro_f1,
        "outer_macro_f1": macro_f1(y_outer, residual_pred),
        "outer_per_class": per_class_metrics(y_outer, residual_pred),
        "alphas": residual_fit.alphas,
        "scales": residual_fit.scales.tolist(),
        "passes": residual_fit.passes,
    }
    outputs["bayesian_residual"] = residual_probabilities
    result["delta_residual_vs_original"] = (
        result["bayesian_residual"]["outer_macro_f1"]
        - result["original_scaling"]["outer_macro_f1"]
    )
    result["delta_residual_vs_extended_control"] = (
        result["bayesian_residual"]["outer_macro_f1"]
        - result["extended_scaling_control"]["outer_macro_f1"]
    )
    return result, outputs


def run(args: argparse.Namespace) -> None:
    if args.outer_fold not in range(5):
        raise ValueError("outer-fold harus 0..4")
    if args.inner_folds < 2:
        raise ValueError("inner-folds minimal 2")
    models = [name.strip() for name in args.models.split(",") if name.strip()]
    if any(model not in {"lgbm", "xgb"} for model in models):
        raise ValueError("Model harus lgbm/xgb")
    root = Path(__file__).resolve().parents[2]
    output = Path(args.output) if args.output else (
        root / "experiments" / "r1_r3_bayes" / "outputs" / f"nested_seed{args.outer_seed}"
    )
    if not output.is_absolute():
        output = root / output
    (output / "checkpoints").mkdir(parents=True, exist_ok=True)
    context = Fase11Context.load(root, drop_scan=True)
    outer_folds = make_outer_folds(context.y, seed=args.outer_seed)
    outer_train = np.flatnonzero(outer_folds != args.outer_fold)
    outer_valid = np.flatnonzero(outer_folds == args.outer_fold)
    y_inner = context.y[outer_train]
    y_outer = context.y[outer_valid]
    started = time.time()

    inner_probabilities = {
        model: np.full((len(outer_train), 7), np.nan, dtype=np.float32) for model in models
    }
    inner_evidence = {
        entity: np.full((len(outer_train), 7), np.nan, dtype=np.float32)
        for entity in TE_ENTITIES
    }
    inner_history = {
        entity: np.full(len(outer_train), -1, dtype=np.int32) for entity in TE_ENTITIES
    }
    for inner_fold, (train, valid) in enumerate(
        inner_splits(outer_train, context.y, seed=args.inner_seed, n_splits=args.inner_folds)
    ):
        positions = np.searchsorted(outer_train, valid)
        if not np.array_equal(outer_train[positions], valid):
            raise ValueError("Pemetaan inner-valid ke outer-train gagal")
        evidence_seen = False
        for model in models:
            if args.finalize_only:
                checkpoint = output / "checkpoints" / f"outer{args.outer_fold}_inner{inner_fold}_{model}.npz"
                if not checkpoint.exists():
                    raise FileNotFoundError(checkpoint)
            result = train_inner(context, args, model, inner_fold, train, valid, output)
            inner_probabilities[model][positions] = result["probabilities"]
            if not evidence_seen:
                for entity in TE_ENTITIES:
                    inner_evidence[entity][positions] = result[f"evidence_{entity}"]
                    inner_history[entity][positions] = result[f"history_{entity}"]
                evidence_seen = True
            else:
                for entity in TE_ENTITIES:
                    if not np.allclose(
                        inner_evidence[entity][positions], result[f"evidence_{entity}"], atol=0, rtol=0
                    ):
                        raise ValueError("Evidence antar model pada inner split tidak identik")
        print(
            f"[inner:{inner_fold}] selesai; train={len(train):,} valid={len(valid):,}",
            flush=True,
        )

    for model in models:
        if np.isnan(inner_probabilities[model]).any():
            raise ValueError(f"Inner OOF {model} belum lengkap")
    for entity in TE_ENTITIES:
        if np.isnan(inner_evidence[entity]).any() or (inner_history[entity] < 0).any():
            raise ValueError(f"Inner evidence {entity} belum lengkap")

    outer_probabilities = {}
    for model in models:
        if args.finalize_only:
            checkpoint = output / "checkpoints" / f"outer{args.outer_fold}_{model}.npz"
            if not checkpoint.exists():
                raise FileNotFoundError(checkpoint)
        outer_probabilities[model] = train_outer(context, args, model, outer_train, outer_valid, output)
        validate_prediction_arrays(
            context.ids[outer_valid],
            outer_probabilities[model],
            expected_ids=context.ids[outer_valid],
        )
    outer_evidence, outer_history = evidence_for_split(context, outer_train, outer_valid)

    candidates: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if "lgbm" in models:
        candidates["r1"] = (inner_probabilities["lgbm"], outer_probabilities["lgbm"])
    if "lgbm" in models and "xgb" in models:
        candidates["r3"] = (
            0.5 * (inner_probabilities["lgbm"] + inner_probabilities["xgb"]),
            0.5 * (outer_probabilities["lgbm"] + outer_probabilities["xgb"]),
        )
    all_results = {
        "status": "NESTED_SINGLE_OUTER_DEVELOPMENT_NOT_SUBMISSION_GATE",
        "config": {
            "outer_fold": args.outer_fold,
            "outer_seed": args.outer_seed,
            "inner_seed": args.inner_seed,
            "inner_folds": args.inner_folds,
            "models": models,
            "fixed_iterations": 400,
            "outer_train_rows": len(outer_train),
            "outer_valid_rows": len(outer_valid),
        },
        "candidates": {},
    }
    prediction_arrays = {
        "valid_indices": outer_valid,
        "valid_ids": context.ids[outer_valid],
        "y_valid": y_outer,
    }
    for name, (inner_probs, outer_probs) in candidates.items():
        result, outputs = evaluate_candidate(
            name,
            inner_probs,
            outer_probs,
            inner_evidence,
            outer_evidence,
            y_inner,
            y_outer,
        )
        all_results["candidates"][name] = result
        for method, probabilities in outputs.items():
            validate_prediction_arrays(context.ids[outer_valid], probabilities)
            prediction_arrays[f"{name}_{method}"] = probabilities.astype(np.float32)
        print(
            f"[outer-result:{name}] raw={result['raw']['outer_macro_f1']:.9f}; "
            f"original={result['original_scaling']['outer_macro_f1']:.9f}; "
            f"residual={result['bayesian_residual']['outer_macro_f1']:.9f}; "
            f"delta={result['delta_residual_vs_original']:+.9f}",
            flush=True,
        )
    save_npz(output / f"outer{args.outer_fold}_predictions.npz", **prediction_arrays)
    write_json(output / f"outer{args.outer_fold}_results.json", all_results)
    write_json(
        output / f"outer{args.outer_fold}_history.json",
        {
            "inner_mean": {entity: float(values.mean()) for entity, values in inner_history.items()},
            "outer_mean": {entity: float(values.mean()) for entity, values in outer_history.items()},
            "inner_coverage": {entity: float((values > 0).mean()) for entity, values in inner_history.items()},
            "outer_coverage": {entity: float((values > 0).mean()) for entity, values in outer_history.items()},
        },
    )
    print(f"[nested-done] total={time.time() - started:.1f}s output={output}", flush=True)


if __name__ == "__main__":
    run(parse_args())
