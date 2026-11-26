"""Split beku untuk reproduksi dan split baru untuk nested confirmation."""
from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


def load_frozen_folds(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    folds = pd.read_csv(path)
    required = {"shipment_id", "target", "fold"}
    if not required.issubset(folds.columns):
        raise ValueError(f"Kolom wajib {required} tidak lengkap")
    return (
        folds["shipment_id"].astype(str).to_numpy(),
        folds["target"].to_numpy(np.int64),
        folds["fold"].to_numpy(np.int64),
    )


def make_outer_folds(y: np.ndarray, *, seed: int, n_splits: int = 5) -> np.ndarray:
    labels = np.asarray(y, dtype=np.int64)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = np.empty(len(labels), dtype=np.int8)
    for fold, (_, valid) in enumerate(splitter.split(np.zeros(len(labels)), labels)):
        folds[valid] = fold
    return folds


def inner_splits(
    outer_train_indices: np.ndarray,
    y: np.ndarray,
    *,
    seed: int,
    n_splits: int = 4,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    outer = np.asarray(outer_train_indices, dtype=np.int64)
    labels = np.asarray(y, dtype=np.int64)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for inner_train, inner_valid in splitter.split(np.zeros(len(outer)), labels[outer]):
        yield outer[inner_train], outer[inner_valid]
