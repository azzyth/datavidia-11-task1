"""Audit independen fold 0 Fase 11 (notebook opus): TE bersarang + agregat LOO + LGBM cap 3,0.

Menyalin logika sel 71 + sel 72 (run_cv11 'lgbm') apa adanya, hanya fold 0.
Tidak menulis artefak apa pun. Dijalankan atas data lokal + features/folds milik repo ini.
"""
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "artifacts"
DATA_DIR = ROOT / "Task-1-Datavidia-11.0"
ID_COL, TARGET = "shipment_id", "status_penanganan"
CLASSES = ["normal", "konfirmasi_alamat", "tertunda_operasional", "gagal_antar_awal",
           "retur_pengirim", "rusak_perjalanan", "klaim_hilang"]
C = len(CLASSES)
SEED, N_FOLDS = 42, 5
CLASS_TO_INT = {c: i for i, c in enumerate(CLASSES)}


def macro_f1_manual(y_true, y_pred, n_classes=C):
    f1s = []
    for k in range(n_classes):
        tp = np.sum((y_pred == k) & (y_true == k))
        fp = np.sum((y_pred == k) & (y_true != k))
        fn = np.sum((y_pred != k) & (y_true == k))
        denom = 2 * tp + fp + fn
        f1s.append(0.0 if denom == 0 else 2 * tp / denom)
    return float(np.mean(f1s))


def per_class_f1(y_true, y_pred, n_classes=C):
    out = []
    for k in range(n_classes):
        tp = np.sum((y_pred == k) & (y_true == k))
        fp = np.sum((y_pred == k) & (y_true != k))
        fn = np.sum((y_pred != k) & (y_true == k))
        denom = 2 * tp + fp + fn
        out.append(0.0 if denom == 0 else 2 * tp / denom)
    return np.array(out)


def class_weight_vec(y_train, cap=None):
    cnt = np.bincount(y_train, minlength=C).astype(float)
    w = len(y_train) / (C * cnt)
    return np.minimum(w, cap) if cap is not None else w


def lgb_metric(y_true, y_pred):
    return "macro_f1", macro_f1_manual(y_true, np.argmax(y_pred, axis=1)), True


t_all = time.time()
folds = pd.read_csv(OUT_DIR / "folds.csv")
ss = pd.read_csv(DATA_DIR / "sample_submission.csv")
FEAT_TR11 = pd.read_parquet(OUT_DIR / "features_train.parquet")
FEAT_TE11 = pd.read_parquet(OUT_DIR / "features_test.parquet")
FEATURES11 = [c for c in FEAT_TR11.columns if c not in (ID_COL, "target", "fold")]
assert len(FEATURES11) == 133, len(FEATURES11)
assert (FEAT_TR11[ID_COL].to_numpy() == folds[ID_COL].to_numpy()).all()
assert (FEAT_TE11[ID_COL].to_numpy() == ss[ID_COL].to_numpy()).all()
N_TR11, N_TE11 = len(FEAT_TR11), len(FEAT_TE11)
print(f"[audit] train {N_TR11:,} baris x {len(FEATURES11)} fitur | test {N_TE11:,}", flush=True)

_ship_keys = pd.concat([pd.read_csv(DATA_DIR / "train" / "shipments.csv", usecols=[ID_COL, "customer_id", "courier_id", "hub_id"]),
                        pd.read_csv(DATA_DIR / "test" / "shipments.csv", usecols=[ID_COL, "customer_id", "courier_id", "hub_id"])],
                       ignore_index=True)
assert (_ship_keys[ID_COL].to_numpy() == np.concatenate([FEAT_TR11[ID_COL].to_numpy(), FEAT_TE11[ID_COL].to_numpy()])).all()

AGG_SPEC11 = [("customer_id", ["jumlah_catatan", "flag_alamat_baru", "is_cod", "has_klaim", "n_inv",
                               "inv_penalty_sum", "days_pay_mean", "order_to_ship_hours", "insurance_opt"]),
              ("courier_id", ["has_klaim", "jumlah_catatan", "is_cod", "declared_value"])]
_both = pd.concat([FEAT_TR11[FEATURES11], FEAT_TE11[FEATURES11]], ignore_index=True)
_agg = {}
for _ent, _cols in AGG_SPEC11:
    _g = _both.groupby(_ship_keys[_ent].to_numpy())
    _cnt = _g[_cols[0]].transform("size")
    for _c in _cols:
        _sm = _g[_c].transform("sum")
        _agg[f"agg_{_ent[:4]}_{_c}_loo"] = ((_sm - _both[_c]) / (_cnt - 1)).where(_cnt > 1, np.nan).astype("float32").fillna(-1)
AGG11 = pd.DataFrame(_agg)
print(f"[audit] agregat LOO {AGG11.shape[1]} kolom dalam {time.time() - t_all:.0f}s", flush=True)
X11_TR = np.hstack([_both.iloc[:N_TR11].to_numpy(np.float32), AGG11.iloc[:N_TR11].to_numpy(np.float32)])
X11_TE = np.hstack([_both.iloc[N_TR11:].to_numpy(np.float32), AGG11.iloc[N_TR11:].to_numpy(np.float32)])
del _both, _agg, AGG11
Y11 = folds["target"].to_numpy(np.int64)
F11 = folds["fold"].to_numpy(np.int64)

TE_ENTS11 = {"customer_id": 2.0, "courier_id": 10.0, "hub_id": 50.0}
CODES11 = {}
for _e in TE_ENTS11:
    _cc = _ship_keys[_e].astype("category").cat.codes.to_numpy().astype(np.int64)
    CODES11[_e] = (_cc, int(_cc.max()) + 1)
Y11_EXT = np.concatenate([Y11, np.zeros(N_TE11, np.int64)])
INNER11 = np.concatenate([np.random.default_rng(20261123).integers(0, 8, N_TR11), np.zeros(N_TE11, np.int64)])
TE_IDX11 = np.arange(N_TR11, N_TR11 + N_TE11)


def _te_from(codes, src, tgt, m, prior, n_code):
    tab = np.bincount(codes[src] * C + Y11_EXT[src], minlength=n_code * C).reshape(n_code, C).astype(np.float64)
    n = tab.sum(1)
    rate = (tab + m * prior[None, :]) / (n[:, None] + m)
    c = codes[tgt]
    return np.hstack([rate[c], n[c][:, None]]).astype(np.float32)


def te_nested(v):
    tr = np.flatnonzero(F11 != v); va = np.flatnonzero(F11 == v)
    prior = np.bincount(Y11[tr], minlength=C) / len(tr)
    out_tr, out_va, out_te = [], [], []
    for e, m in TE_ENTS11.items():
        codes, n_code = CODES11[e]
        out_va.append(_te_from(codes, tr, va, m, prior, n_code))
        out_te.append(_te_from(codes, tr, TE_IDX11, m, prior, n_code))
        full = np.bincount(codes[tr] * C + Y11[tr], minlength=n_code * C).reshape(n_code, C).astype(np.float64)
        blk = np.empty((len(tr), C + 1), np.float32); inn = INNER11[tr]
        for j in range(8):
            pos = np.flatnonzero(inn == j); sel = tr[pos]
            tab = full - np.bincount(codes[sel] * C + Y11[sel], minlength=n_code * C).reshape(n_code, C)
            n = tab.sum(1); rate = (tab + m * prior[None, :]) / (n[:, None] + m)
            blk[pos, :C] = rate[codes[sel]]; blk[pos, C] = n[codes[sel]]
        out_tr.append(blk)
    return tr, va, np.hstack(out_tr), np.hstack(out_va), np.hstack(out_te)


t0 = time.time()
tr, va, ttr, tva, tte = te_nested(0)

# --- self-check anti-bocor (sama seperti notebook, dihitung ulang di sini) ---
_e, _k = "courier_id", CLASS_TO_INT["tertunda_operasional"]
_codes, _ = CODES11[_e]
_i = va[0]; _src = tr[_codes[tr] == _codes[_i]]
_prior = np.bincount(Y11[tr], minlength=C) / len(tr)
_manual = ((Y11[_src] == _k).sum() + 10.0 * _prior[_k]) / (len(_src) + 10.0)
_col = list(TE_ENTS11).index(_e) * (C + 1) + _k
chk_va = abs(_manual - tva[0, _col]) < 1e-5
_j = tr[0]; _src2 = tr[(_codes[tr] == _codes[_j]) & (INNER11[tr] != INNER11[_j])]
_manual2 = ((Y11[_src2] == _k).sum() + 10.0 * _prior[_k]) / (len(_src2) + 10.0)
chk_tr = abs(_manual2 - ttr[0, _col]) < 1e-5
print(f"[audit] self-check TE: validasi {chk_va} ({_manual:.6f}) | latih {chk_tr} ({_manual2:.6f})", flush=True)

A = np.hstack([X11_TR[tr], ttr]); B = np.hstack([X11_TR[va], tva])
print(f"[audit] matriks fold0: A {A.shape} ({A.nbytes/1e6:.0f} MB) | B {B.shape} | siap {time.time()-t0:.0f}s", flush=True)

w = class_weight_vec(Y11[tr], cap=3.0)
m = lgb.LGBMClassifier(n_estimators=400, class_weight={k: float(w[k]) for k in range(C)},
                       learning_rate=0.12, num_leaves=127, max_bin=127, min_child_samples=100,
                       feature_fraction=0.6, bagging_fraction=0.9, bagging_freq=1, reg_lambda=1.0,
                       random_state=SEED, n_jobs=-1, verbose=-1)
t1 = time.time()
m.fit(A, Y11[tr], eval_set=[(B, Y11[va])], eval_metric=lgb_metric,
      callbacks=[lgb.early_stopping(40, verbose=False), lgb.log_evaluation(0)])
bi = int(m.best_iteration_ or 400)
pv = m.predict_proba(B).astype(np.float32)
s = macro_f1_manual(Y11[va], pv.argmax(1))
pc = per_class_f1(Y11[va], pv.argmax(1))
res = {"fold": 0, "macro_f1_argmax": s, "best_iter": bi, "detik_fit": round(time.time() - t1, 1),
       "detik_total": round(time.time() - t_all, 1),
       "per_class_f1": dict(zip(CLASSES, np.round(pc, 6).tolist())),
       "pred_rate": dict(zip(CLASSES, np.round(np.bincount(pv.argmax(1), minlength=C) / len(va), 5).tolist())),
       "selfcheck_te": {"validasi": bool(chk_va), "latih": bool(chk_tr)}}
print(f"[audit] FOLD 0 macro-F1 (argmax) = {s:.6f} | best_iter {bi} | fit {time.time()-t1:.0f}s", flush=True)
print(f"[audit] klaim opus: fold 0 0,5665 argmax, iterasi 229", flush=True)
print("[audit] per-kelas: " + " | ".join(f"{k} {v:.4f}" for k, v in zip(CLASSES, pc)), flush=True)
print("[RESULT] " + json.dumps(res), flush=True)
(ROOT / "nested-te-audit" / "_audit_fold0_result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print(f"[audit] selesai total {time.time()-t_all:.0f}s", flush=True)
