"""Development probe: Bayesian entity evidence over frozen GBDT OOF probabilities.

Read-only terhadap data/artefak proyek. Output hanya JSON di direktori script ini.
Penting: ini development cross-fit, bukan pengganti nested/repeated confirmation,
karena base OOF tetap berasal dari model yang early stopping pada fold masing-masing.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parent
ROOT = OUT_DIR.parents[1]
ART = ROOT / "artifacts"
DATA = ROOT / "Task-1-Datavidia-11.0"
C = 7
CLASSES = [
    "normal", "konfirmasi_alamat", "tertunda_operasional",
    "gagal_antar_awal", "retur_pengirim", "rusak_perjalanan", "klaim_hilang",
]
BASE_FOLDS = np.array([
    0.516281142244479,
    0.5163590805280809,
    0.5180241868070677,
    0.5158648884495192,
    0.5162938707502216,
])
GRID = np.array(sorted(
    set(np.round(np.geomspace(0.5, 2.0, 13), 4).tolist())
    | {0.25, 0.2973, 0.3536, 0.4204}
), dtype=np.float32)


def macro_f1_from_confusion(cm):
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    denom = 2 * tp + fp + fn
    return np.divide(2 * tp, denom, out=np.zeros(C), where=denom > 0)


def confusion(y, pred):
    return np.bincount(y * C + pred, minlength=C * C).reshape(C, C)


def macro_f1(y, pred):
    return float(macro_f1_from_confusion(confusion(y, pred)).mean())


def main():
    folds = pd.read_csv(ART / "folds.csv")
    y = folds["target"].to_numpy(np.int64)
    fold = folds["fold"].to_numpy(np.int64)
    ids = folds["shipment_id"].astype(str).to_numpy()
    shipments = pd.read_csv(
        DATA / "train" / "shipments.csv",
        usecols=["shipment_id", "customer_id", "courier_id"],
    )
    assert np.array_equal(shipments["shipment_id"].astype(str).to_numpy(), ids)
    entities = {
        name: pd.factorize(shipments[name], use_na_sentinel=True)[0]
        for name in ["customer_id", "courier_id"]
    }
    smoothing = {"customer_id": 2.0, "courier_id": 10.0}

    probs = []
    for name in ["lgbm", "xgb"]:
        with np.load(ART / "oof" / f"{name}_oof.npz", allow_pickle=False) as z:
            assert np.array_equal(z["ids"], ids)
            assert np.array_equal(z["fold"].astype(np.int64), fold)
            probs.append(z["probs"].astype(np.float64))
    log_base = np.log(np.clip(0.5 * (probs[0] + probs[1]), 1e-9, 1.0))

    pred = np.empty(len(y), dtype=np.int8)
    details = []
    for f in range(5):
        train_mask = fold != f
        valid_mask = ~train_mask
        y_train = y[train_mask]
        prior_counts = np.bincount(y_train, minlength=C).astype(float)
        prior_valid = prior_counts + 0.5
        prior_valid /= prior_valid.sum()
        # Prior untuk setiap baris meta-train juga leave-one-out secara formal.
        prior_train = np.broadcast_to(prior_counts, (len(y_train), C)).copy()
        prior_train[np.arange(len(y_train)), y_train] -= 1
        prior_train += 0.5
        prior_train /= prior_train.sum(axis=1, keepdims=True)
        z_train = log_base[train_mask].copy()
        z_valid = log_base[valid_mask].copy()

        for name, codes in entities.items():
            train_codes = codes[train_mask]
            counts = np.bincount(
                train_codes * C + y_train,
                minlength=(codes.max() + 1) * C,
            ).reshape(codes.max() + 1, C)
            count_train = counts[train_codes].copy()
            count_valid = counts[codes[valid_mask]].copy()
            # Untuk fitur meta-train: keluarkan label baris itu sendiri.
            count_train[np.arange(len(y_train)), y_train] -= 1
            m = smoothing[name]
            q_train = (count_train + m * prior_train) / (count_train.sum(axis=1, keepdims=True) + m)
            q_valid = (count_valid + m * prior_valid) / (count_valid.sum(axis=1, keepdims=True) + m)
            # Alpha dibekukan 0,5 setelah probe awal; confirmation baru tetap wajib.
            z_train += 0.5 * (np.log(np.clip(q_train, 1e-9, 1.0)) - np.log(prior_train))
            z_valid += 0.5 * (np.log(np.clip(q_valid, 1e-9, 1.0)) - np.log(prior_valid))

        scales = np.ones(C, dtype=np.float32)
        best = macro_f1(y_train, (z_train + np.log(scales)).argmax(axis=1))
        for _ in range(3):
            changed = False
            for k in range(1, C):
                old = scales[k]
                scores = []
                for g in GRID:
                    scales[k] = g
                    scores.append(macro_f1(y_train, (z_train + np.log(scales)).argmax(axis=1)))
                j = int(np.argmax(scores))
                if scores[j] > best + 1e-9:
                    best = scores[j]
                    scales[k] = GRID[j]
                    changed = True
                else:
                    scales[k] = old
            if not changed:
                break

        pred[valid_mask] = (z_valid + np.log(scales)).argmax(axis=1)
        score = macro_f1(y[valid_mask], pred[valid_mask])
        details.append({
            "fold": f,
            "score": score,
            "delta_vs_old_final": score - float(BASE_FOLDS[f]),
            "train_score": best,
            "scales": scales.tolist(),
        })
        print(details[-1], flush=True)

    per_class = macro_f1_from_confusion(confusion(y, pred))
    result = {
        "status": "DEVELOPMENT_ONLY_REQUIRES_REPEATED_OR_NESTED_CONFIRMATION",
        "base_fold_mean": float(BASE_FOLDS.mean()),
        "bayes_fold_mean": float(np.mean([d["score"] for d in details])),
        "delta": float(np.mean([d["score"] for d in details]) - BASE_FOLDS.mean()),
        "positive_folds": int(sum(d["score"] > BASE_FOLDS[d["fold"]] for d in details)),
        "per_class": dict(zip(CLASSES, map(float, per_class))),
        "details": details,
    }
    (OUT_DIR / "entity_bayes_reproduction.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in result.items() if k != "details"}, indent=2))


if __name__ == "__main__":
    main()
