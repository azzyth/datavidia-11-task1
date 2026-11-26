"""Bayesian entity evidence tanpa label evaluasi."""
from __future__ import annotations

import numpy as np
import pandas as pd

N_CLASSES = 7


def _codes(train_ids: np.ndarray, eval_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    train = np.asarray(train_ids).astype(str)
    evaluation = np.asarray(eval_ids).astype(str)
    combined = np.concatenate([train, evaluation])
    codes, uniques = pd.factorize(combined, use_na_sentinel=False)
    return codes[: len(train)], codes[len(train) :], len(uniques)


def _prior(counts: np.ndarray) -> np.ndarray:
    prior = np.asarray(counts, dtype=np.float64) + 0.5
    return prior / prior.sum()


def entity_log_evidence_from_codes(
    train_codes: np.ndarray,
    y_train: np.ndarray,
    eval_codes: np.ndarray,
    *,
    n_code: int,
    smoothing: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Implementasi memori-efisien untuk kode entitas yang sudah diselaraskan."""
    y = np.asarray(y_train, dtype=np.int64)
    train = np.asarray(train_codes, dtype=np.int64)
    evaluation = np.asarray(eval_codes, dtype=np.int64)
    if len(train) != len(y):
        raise ValueError("train_codes dan y_train berbeda panjang")
    counts = np.bincount(
        train * N_CLASSES + y,
        minlength=n_code * N_CLASSES,
    ).reshape(n_code, N_CLASSES)
    prior = _prior(counts.sum(axis=0))
    eval_counts = counts[evaluation].astype(np.float64)
    history = eval_counts.sum(axis=1)
    q = (eval_counts + smoothing * prior) / (history[:, None] + smoothing)
    evidence = np.log(np.clip(q, 1e-12, 1.0)) - np.log(prior)
    return evidence, history.astype(np.int64)


def entity_loo_log_evidence_from_codes(
    codes: np.ndarray,
    y: np.ndarray,
    *,
    n_code: int,
    smoothing: float,
) -> tuple[np.ndarray, np.ndarray]:
    """LOO untuk kode entitas; count dan prior baris sendiri dikeluarkan."""
    labels = np.asarray(y, dtype=np.int64)
    entity_codes = np.asarray(codes, dtype=np.int64)
    counts = np.bincount(
        entity_codes * N_CLASSES + labels,
        minlength=n_code * N_CLASSES,
    ).reshape(n_code, N_CLASSES)
    own_counts = counts[entity_codes].astype(np.float64)
    own_counts[np.arange(len(labels)), labels] -= 1
    history = own_counts.sum(axis=1)

    prior_counts = counts.sum(axis=0)
    priors = np.broadcast_to(prior_counts, (len(labels), N_CLASSES)).copy().astype(np.float64)
    priors[np.arange(len(labels)), labels] -= 1
    priors += 0.5
    priors /= priors.sum(axis=1, keepdims=True)

    q = (own_counts + smoothing * priors) / (history[:, None] + smoothing)
    evidence = np.log(np.clip(q, 1e-12, 1.0)) - np.log(priors)
    return evidence, history.astype(np.int64)


def entity_log_evidence(
    train_ids: np.ndarray,
    y_train: np.ndarray,
    eval_ids: np.ndarray,
    *,
    smoothing: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return log(q_entity/prior) dan jumlah history untuk baris evaluasi.

    y_train adalah satu-satunya label yang diterima. Label evaluasi tidak diperlukan.
    Entitas baru memperoleh evidence nol dan history nol.
    """
    train_codes, eval_codes, n_code = _codes(train_ids, eval_ids)
    return entity_log_evidence_from_codes(
        train_codes,
        y_train,
        eval_codes,
        n_code=n_code,
        smoothing=smoothing,
    )


def entity_loo_log_evidence(
    ids: np.ndarray,
    y: np.ndarray,
    *,
    smoothing: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Evidence LOO; count dan prior baris sendiri dikeluarkan secara eksplisit."""
    values = np.asarray(ids).astype(str)
    codes, uniques = pd.factorize(values, use_na_sentinel=False)
    return entity_loo_log_evidence_from_codes(
        codes,
        y,
        n_code=len(uniques),
        smoothing=smoothing,
    )
