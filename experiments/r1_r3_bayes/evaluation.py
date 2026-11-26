"""Evaluasi OOF, cross-fit scaling, dan parity submission."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import CLASSES, DEFAULT_SCALE_GRID, fit_class_scales, macro_f1, per_class_metrics


def evaluate_oof(
    y: np.ndarray,
    folds: np.ndarray,
    probabilities: np.ndarray,
) -> dict:
    labels = np.asarray(y, dtype=np.int64)
    fold_array = np.asarray(folds, dtype=np.int64)
    probs = np.asarray(probabilities)
    pred = probs.argmax(axis=1)
    fold_scores = {
        str(int(fold)): macro_f1(labels[fold_array == fold], pred[fold_array == fold])
        for fold in sorted(np.unique(fold_array))
    }
    values = list(fold_scores.values())
    return {
        "argmax_fold_mean": float(np.mean(values)),
        "argmax_fold_std": float(np.std(values)),
        "argmax_pooled": macro_f1(labels, pred),
        "per_fold": fold_scores,
        "per_class": per_class_metrics(labels, pred),
    }


def crossfit_scaled_predictions(
    probabilities: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    *,
    grid: np.ndarray = DEFAULT_SCALE_GRID,
) -> tuple[np.ndarray, np.ndarray, dict[int, np.ndarray]]:
    probs = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(y, dtype=np.int64)
    fold_array = np.asarray(folds, dtype=np.int64)
    log_probs = np.log(np.clip(probs, 1e-12, 1.0))
    pred = np.empty(len(labels), dtype=np.int8)
    probabilities_scaled = np.empty_like(probs)
    scales_by_fold: dict[int, np.ndarray] = {}
    for fold in sorted(np.unique(fold_array)):
        train = fold_array != fold
        valid = ~train
        fit = fit_class_scales(log_probs[train], labels[train], grid=grid)
        scales_by_fold[int(fold)] = fit.scales
        scaled = probs[valid] * fit.scales
        probabilities_scaled[valid] = scaled / scaled.sum(axis=1, keepdims=True)
        pred[valid] = scaled.argmax(axis=1)
    return pred, probabilities_scaled, scales_by_fold


def evaluate_scaled_oof(
    probabilities: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    *,
    grid: np.ndarray = DEFAULT_SCALE_GRID,
) -> tuple[dict, np.ndarray, dict[int, np.ndarray]]:
    pred, _, scales = crossfit_scaled_predictions(probabilities, y, folds, grid=grid)
    fold_scores = {
        str(int(fold)): macro_f1(y[folds == fold], pred[folds == fold])
        for fold in sorted(np.unique(folds))
    }
    values = list(fold_scores.values())
    result = {
        "honest_fold_mean": float(np.mean(values)),
        "honest_fold_std": float(np.std(values)),
        "honest_pooled": macro_f1(y, pred),
        "per_fold": fold_scores,
        "per_class": per_class_metrics(y, pred),
        "scale_mean": np.mean(list(scales.values()), axis=0).tolist(),
    }
    return result, pred, scales


def submission_differences(
    candidate_path: str,
    reference_path: str,
) -> dict:
    candidate = pd.read_csv(candidate_path)
    reference = pd.read_csv(reference_path)
    if not candidate["shipment_id"].astype(str).equals(reference["shipment_id"].astype(str)):
        raise ValueError("ID/urutan kandidat dan referensi berbeda")
    changed = candidate["status_penanganan"] != reference["status_penanganan"]
    return {
        "rows": int(len(candidate)),
        "changed_labels": int(changed.sum()),
        "changed_fraction": float(changed.mean()),
        "exact_match": bool(not changed.any()),
    }
