"""Audit: apakah honest11() + fit_scales() milik notebook opus mereproduksi 0,5165646338?

Memakai npz OOF milik repo ini (lgbm_oof.npz, xgb_oof.npz) sebagai input, dengan
resep terkirim: P = 0,5*LGBM + 0,5*XGB, lalu class-scaling dipilih di 4 fold dan diuji di fold sisa.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
C, N_FOLDS = 7, 5
CLASSES = ["normal", "konfirmasi_alamat", "tertunda_operasional", "gagal_antar_awal",
           "retur_pengirim", "rusak_perjalanan", "klaim_hilang"]
GRID7 = np.round(np.geomspace(0.5, 2.0, 13), 4)
ANCHOR7 = 0

folds = pd.read_csv(ART / "folds.csv")
Y = folds["target"].to_numpy(np.int64)
F = folds["fold"].to_numpy(np.int64)
N = len(folds)


def load(name):
    with np.load(ART / "oof" / f"{name}_oof.npz") as z:
        ids, probs, fold = z["ids"], z["probs"], z["fold"]
    assert (ids == folds["shipment_id"].astype(str).to_numpy()).all()
    assert (fold.astype(np.int64) == F).all()
    return probs.astype(np.float32)


def macro_f1_pred(y_true, pred):
    cm = np.bincount(y_true * C + pred, minlength=C * C).reshape(C, C)
    tp = np.diag(cm).astype(float)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    prec = np.divide(tp, tp + fp, out=np.zeros(C), where=(tp + fp) > 0)
    rec = np.divide(tp, tp + fn, out=np.zeros(C), where=(tp + fn) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(C), where=(prec + rec) > 0)
    return float(f1.mean())


def scaled_pred(P, w):
    return (P * np.asarray(w, dtype=np.float32)).argmax(axis=1)


def fit_scales(P, y, grid=GRID7, n_pass=3):
    w = np.ones(C, np.float32)
    best = macro_f1_pred(y, scaled_pred(P, w))
    for _ in range(n_pass):
        changed = False
        for k in range(C):
            if k == ANCHOR7:
                continue
            old, scores = np.float32(w[k]), []
            for g in grid:
                w[k] = np.float32(g)
                scores.append(macro_f1_pred(y, scaled_pred(P, w)))
            j = int(np.argmax(scores))
            if scores[j] > best + 1e-9:
                best, w[k], changed = scores[j], np.float32(grid[j]), True
            else:
                w[k] = old
        if not changed:
            break
    return w, float(best)


P = 0.5 * load("lgbm") + 0.5 * load("xgb")
pf_base, pf_hon, scales = [], [], []
for f in range(N_FOLDS):
    tr, va = F != f, F == f
    w_f, _ = fit_scales(P[tr], Y[tr])
    preds = scaled_pred(P[va], w_f)
    scales.append(w_f)
    pf_base.append(macro_f1_pred(Y[va], P[va].argmax(1)))
    pf_hon.append(macro_f1_pred(Y[va], preds))
    print(f"  fold {f}: argmax {pf_base[-1]:.6f} | honest {pf_hon[-1]:.6f} | skala {np.round(w_f,3).tolist()}", flush=True)

res = {"argmax_fold_mean": float(np.mean(pf_base)), "honest_fold_mean": float(np.mean(pf_hon)),
       "honest_per_fold": [round(float(x), 6) for x in pf_hon],
       "acuan_tercatat": 0.5165646338, "selisih": float(np.mean(pf_hon) - 0.5165646338),
       "skala_rata2": [round(float(x), 4) for x in np.mean(scales, axis=0)]}
print("[RESULT] " + json.dumps(res), flush=True)
(ROOT / "nested-te-audit" / "_audit_scale_repro_result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
