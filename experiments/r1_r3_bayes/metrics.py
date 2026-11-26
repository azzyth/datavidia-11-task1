"""Metrik dan optimasi operating point untuk Task 1 DataVidia."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_CLASSES = 7
CLASSES = (
    "normal",
    "konfirmasi_alamat",
    "tertunda_operasional",
    "gagal_antar_awal",
    "retur_pengirim",
    "rusak_perjalanan",
    "klaim_hilang",
)
ORIGINAL_SCALE_GRID = np.round(np.geomspace(0.5, 2.0, 13), 4).astype(np.float32)
DEFAULT_SCALE_GRID = np.array(
    sorted(
        set(np.round(np.geomspace(0.5, 2.0, 13), 4).tolist())
        | {0.25, 0.2973, 0.3536, 0.4204}
    ),
    dtype=np.float32,
)


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    y = np.asarray(y_true, dtype=np.int64)
    pred = np.asarray(y_pred, dtype=np.int64)
    if y.shape != pred.shape:
        raise ValueError(f"Shape mismatch: {y.shape} vs {pred.shape}")
    return np.bincount(y * N_CLASSES + pred, minlength=N_CLASSES**2).reshape(
        N_CLASSES, N_CLASSES
    )


def per_class_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, dict[str, float | int]]:
    cm = confusion_matrix(y_true, y_pred)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    precision = np.divide(tp, tp + fp, out=np.zeros(N_CLASSES), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros(N_CLASSES), where=(tp + fn) > 0)
    denominator = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denominator, out=np.zeros(N_CLASSES), where=denominator > 0)
    return {
        name: {
            "support": int(cm.sum(axis=1)[i]),
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
        }
        for i, name in enumerate(CLASSES)
    }


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    report = per_class_metrics(y_true, y_pred)
    return float(np.mean([report[name]["f1"] for name in CLASSES]))


def softmax(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max(axis=1, keepdims=True)
    exp = np.exp(z)
    return exp / exp.sum(axis=1, keepdims=True)


@dataclass(frozen=True)
class ScaleFit:
    scales: np.ndarray
    train_macro_f1: float
    passes: int


def fit_class_scales(
    logits: np.ndarray,
    y_true: np.ndarray,
    *,
    grid: np.ndarray = DEFAULT_SCALE_GRID,
    anchor: int = 0,
    n_pass: int = 3,
) -> ScaleFit:
    """Coordinate ascent pada log-score; outer validation tidak masuk fungsi ini."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    scales = np.ones(N_CLASSES, dtype=np.float64)
    best = macro_f1(y, (z + np.log(scales)).argmax(axis=1))
    completed_passes = 0
    for pass_index in range(n_pass):
        completed_passes = pass_index + 1
        changed = False
        for k in range(N_CLASSES):
            if k == anchor:
                continue
            old = scales[k]
            scores = []
            for candidate in grid:
                scales[k] = candidate
                scores.append(macro_f1(y, (z + np.log(scales)).argmax(axis=1)))
            best_index = int(np.argmax(scores))
            if scores[best_index] > best + 1e-9:
                best = float(scores[best_index])
                scales[k] = float(grid[best_index])
                changed = True
            else:
                scales[k] = old
        if not changed:
            break
    return ScaleFit(scales=scales, train_macro_f1=best, passes=completed_passes)
