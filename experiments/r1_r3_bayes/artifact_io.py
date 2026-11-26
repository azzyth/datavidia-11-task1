"""I/O artefak eksperimen dengan penulisan atomik dan validasi kontrak."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return value.as_posix()
    raise TypeError(f"Tipe tidak dapat diserialisasi: {type(value)!r}")


def write_json(path: str | Path, payload: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default),
        encoding="utf-8",
    )
    os.replace(temporary, destination)


def save_npz(path: str | Path, **arrays: np.ndarray) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez(handle, **arrays)
    os.replace(temporary, destination)


def validate_prediction_arrays(
    ids: np.ndarray,
    probabilities: np.ndarray,
    *,
    expected_ids: np.ndarray | None = None,
) -> None:
    labels = np.asarray(ids).astype(str)
    probs = np.asarray(probabilities)
    if probs.ndim != 2 or probs.shape != (len(labels), 7):
        raise ValueError(f"Bentuk probabilitas tidak valid: {probs.shape}, IDs={labels.shape}")
    if len(set(labels.tolist())) != len(labels):
        raise ValueError("ID prediksi tidak unik")
    if expected_ids is not None and not np.array_equal(labels, np.asarray(expected_ids).astype(str)):
        raise ValueError("Urutan ID prediksi tidak cocok")
    if not np.isfinite(probs).all():
        raise ValueError("Probabilitas mengandung NaN/Inf")
    if (probs < 0).any():
        raise ValueError("Probabilitas negatif")
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-5, rtol=0):
        raise ValueError("Jumlah probabilitas per baris bukan satu")


def validate_submission(
    submission_path: str | Path,
    sample_submission_path: str | Path,
    classes: tuple[str, ...],
) -> None:
    submission = pd.read_csv(submission_path)
    sample = pd.read_csv(sample_submission_path)
    if list(submission.columns) != ["shipment_id", "status_penanganan"]:
        raise ValueError("Kolom submission tidak sesuai")
    if not submission["shipment_id"].astype(str).equals(sample["shipment_id"].astype(str)):
        raise ValueError("ID/urutan submission tidak sesuai sample")
    if submission["shipment_id"].duplicated().any():
        raise ValueError("ID submission duplikat")
    if submission["status_penanganan"].isna().any():
        raise ValueError("Label submission kosong")
    unknown = set(submission["status_penanganan"]) - set(classes)
    if unknown:
        raise ValueError(f"Label tidak dikenal: {sorted(unknown)}")
