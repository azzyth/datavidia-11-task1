"""Optimasi Bayesian residual yang hanya memakai inner-OOF."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .metrics import (
    DEFAULT_SCALE_GRID,
    N_CLASSES,
    fit_class_scales,
    macro_f1,
    softmax,
)

DEFAULT_ALPHA_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)


@dataclass(frozen=True)
class ResidualFit:
    alphas: dict[str, float]
    scales: np.ndarray
    train_macro_f1: float
    passes: int


def residual_logits(
    log_base: np.ndarray,
    evidence: dict[str, np.ndarray],
    alphas: dict[str, float],
    scales: np.ndarray,
) -> np.ndarray:
    z = np.asarray(log_base, dtype=np.float64).copy()
    for name, values in evidence.items():
        z += float(alphas.get(name, 0.0)) * np.asarray(values, dtype=np.float64)
    z += np.log(np.asarray(scales, dtype=np.float64))
    return z


def fit_bayesian_residual(
    base_probabilities: np.ndarray,
    evidence: dict[str, np.ndarray],
    y_inner_oof: np.ndarray,
    *,
    alpha_grid: tuple[float, ...] = DEFAULT_ALPHA_GRID,
    scale_grid: np.ndarray = DEFAULT_SCALE_GRID,
    n_pass: int = 2,
) -> ResidualFit:
    """Fit alpha dan scales pada inner-OOF, tanpa menerima label outer-validation."""
    probabilities = np.asarray(base_probabilities, dtype=np.float64)
    log_base = np.log(np.clip(probabilities, 1e-12, 1.0))
    y = np.asarray(y_inner_oof, dtype=np.int64)
    for name, values in evidence.items():
        if values.shape != log_base.shape:
            raise ValueError(f"Evidence {name} shape {values.shape} != {log_base.shape}")

    alphas = {name: 0.0 for name in evidence}
    initial = fit_class_scales(log_base, y, grid=scale_grid)
    scales = initial.scales.copy()
    best = initial.train_macro_f1
    completed_passes = 0

    for pass_index in range(n_pass):
        completed_passes = pass_index + 1
        changed = False
        for name in evidence:
            old = alphas[name]
            scores = []
            for candidate in alpha_grid:
                alphas[name] = candidate
                pred = residual_logits(log_base, evidence, alphas, scales).argmax(axis=1)
                scores.append(macro_f1(y, pred))
            best_index = int(np.argmax(scores))
            if scores[best_index] > best + 1e-9:
                best = float(scores[best_index])
                alphas[name] = float(alpha_grid[best_index])
                changed = True
            else:
                alphas[name] = old

        scale_fit = fit_class_scales(
            residual_logits(log_base, evidence, alphas, np.ones(N_CLASSES)),
            y,
            grid=scale_grid,
        )
        if scale_fit.train_macro_f1 > best + 1e-9:
            best = scale_fit.train_macro_f1
            scales = scale_fit.scales
            changed = True
        if not changed:
            break

    return ResidualFit(
        alphas=alphas,
        scales=scales,
        train_macro_f1=float(best),
        passes=completed_passes,
    )


def predict_residual_probabilities(
    base_probabilities: np.ndarray,
    evidence: dict[str, np.ndarray],
    fit: ResidualFit,
) -> np.ndarray:
    log_base = np.log(np.clip(np.asarray(base_probabilities, dtype=np.float64), 1e-12, 1.0))
    return softmax(residual_logits(log_base, evidence, fit.alphas, fit.scales))
