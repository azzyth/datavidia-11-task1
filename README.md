# DataVidia 11.0 — Task 1: Shipment Handling Status

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.7-0B6B3A)](https://lightgbm.readthedocs.io/)
[![XGBoost](https://img.shields.io/badge/XGBoost-3.4-189AB4)](https://xgboost.readthedocs.io/)
[![CatBoost](https://img.shields.io/badge/CatBoost-1.2-yellow)](https://catboost.ai/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)

Predict one of seven `status_penanganan` labels for **362,245 test shipments** built from nine
relational tables (shipments, scan events, route segments, invoices, customers, couriers, hubs,
service packages, promotions). Scored with **macro F1**, so every class counts the same even though
`normal` covers 38% of rows and `klaim_hilang` only 3%.

Team **#admin123** · Kaggle *task-1-datavidia-11-0* · **final rank 101 / 213** · Python 3.14, LightGBM 4.7, XGBoost 3.4, CatBoost 1.2.

---

## Result

| Configuration | OOF macro-F1 |
|---|---|
| Constant `normal` (reference point) | 0.0788 |
| 133-feature GBDT + per-class scaling (first submission) | 0.5166 |
| + nested target encoding on customer / courier / hub (24 cols) | 0.5665 |
| + 13 leave-one-out entity aggregates (label-free) | 0.5770 |
| **R1 — final LightGBM, 115 no-scan features** | **0.5791** |
| **R3 — 0.5·LightGBM + 0.5·XGBoost** | **0.5833** |

All numbers are **honest OOF**: the per-class scale vector for fold *k* is fitted on the other four
folds and scored on fold *k*, so the operating point is never chosen on the data it is measured on.
The plain-argmax fold mean is lower (0.5695 for R1) and is reported alongside in
[`experiments/r1_r3_bayes/STATUS.md`](experiments/r1_r3_bayes/STATUS.md).

Public LB of the 0.5166 configuration was **0.49983**, i.e. an OOF→LB gap of **−0.0167**. OOF is
therefore used to rank candidates, never to predict a leaderboard score.

Per-class F1 for R1 (honest, pooled):

| normal | konfirmasi_alamat | tertunda_operasional | gagal_antar_awal | retur_pengirim | rusak_perjalanan | klaim_hilang |
|---|---|---|---|---|---|---|
| 0.7887 | 0.6908 | 0.7357 | 0.4298 | 0.4998 | 0.4214 | 0.4870 |

---

## The finding that mattered

Entity identity is close to a deterministic label. A shipment from a customer whose previous
shipment was returned is far more likely to be returned itself (43.9% same-label vs 23.4% under
independence), and couriers carry a 3.1× lift for `tertunda_operasional` and 3.2× for `klaim_hilang`.
Tree models cannot see that without a summary of each entity's history, so:

- **nested target encoding** (train rows encoded from out-of-fold labels, 8 sub-folds, seed 20261123)
  added **+0.0753**;
- **13 leave-one-out aggregates** over customer and courier history added **+0.0106**;
- every capacity/blend sweep before that moved the score by **±0.01 at most** (see
  [`nested-te-audit/experiments_table.csv`](nested-te-audit/experiments_table.csv)).

That comparison — information about entities vs. model capacity — was worth more than any
hyperparameter search in this competition.

## What did not work

| Attempt | Effect |
|---|---|
| Bayesian entity residual on top of the TE features | **0.0000** — the optimizer drives all three alphas to zero; TE already carries the entity signal |
| 18 scan-event columns (full 477 MB scan table) | −0.0052 on fold 0 |
| More capacity (`num_leaves` 255, 1000 trees), other TE smoothing, hub×month TE | rejected by the pre-registered gate (Δ < 0.005 or a class losing > 0.01) |
| Neural nets on tabular features | 0.4889 OOF — cannot use high-cardinality IDs, i.e. exactly the information that is worth +0.06 |

The residual null result is documented in
[`experiments/r1_r3_bayes/STATUS.md`](experiments/r1_r3_bayes/STATUS.md); the full audit of the
third-party solution these numbers come from, including what reproduces and what does not, is in
[`nested-te-audit/AUDIT_TEMUAN.md`](nested-te-audit/AUDIT_TEMUAN.md).

## Reproduction status

The winning pipeline was re-implemented from scratch in [`experiments/r1_r3_bayes/`](experiments/r1_r3_bayes)
and reproduces the original scores:

| Candidate | Reproduced (honest) | Original | Δ |
|---|---|---|---|
| R1 (LightGBM) | 0.5790241 | 0.5790943 | −7.0e-05 |
| R3 (blend) | 0.5837839 | 0.5832616 | +5.2e-04 |

The full-scan variant reaches **exact** numerical parity on fold 0 (0.572545169638098). The labels
are not byte-identical: 4.38% of rows flip because the scale vector lands on a different grid point
for `konfirmasi_alamat` — the same score, a different operating point.

---

## Repository layout

```
.
├── #admin123_Task1_Notebook.ipynb    # main notebook, phases 0–10, asserted gate per phase
├── #admin123_Task1_NN.ipynb          # neural-net experiments
├── experiments/r1_r3_bayes/          # standalone, unit-tested reimplementation
│   ├── fase11_pipeline.py            # 152 features = 115 base + 24 nested TE + 13 LOO aggregates
│   ├── reproduce.py                  # 5-fold parity reproduction of R1/R3, per-fold checkpoints
│   ├── nested_residual.py            # nested Bayesian entity-residual experiment
│   ├── metrics.py · entity_evidence.py · residual.py · evaluation.py · splits.py · artifact_io.py
│   ├── tests/                        # 24 unit / integration tests
│   └── outputs/                      # metrics JSON + per-fold checkpoint metadata
├── nested-te-audit/                         # audited third-party solution
│   ├── AUDIT_TEMUAN.md               # audit: claims vs. measurements, follow-up ranking
│   ├── experiments_table.csv         # 21 experiments with gates and runtimes
│   ├── final_candidates.csv          # R1 / R2 / R3 scores, per-fold and per-class
│   └── submission_fase11_lgbm.csv    # best candidate submission (362,245 rows)
├── .planning/                        # research plans, progress logs, findings
├── writeup_task1.md                  # competition write-up
├── decision_log.md                   # decision log D-01…, one entry per claim with its evidence
├── requirements.txt
└── README.md
```

## Reproduce

Competition data is **not** redistributed here. Download it from Kaggle and place it at
`Task-1-Datavidia-11.0/` (`train/`, `test/`, `sample_submission.csv`) — the paths the pipeline expects.

```bash
pip install -r requirements.txt

# 24 unit / integration tests, no data needed
python -m unittest discover -s experiments/r1_r3_bayes/tests -v
```

The pipeline consumes the frozen feature artifacts produced by the notebook
(`artifacts/features_train.parquet`, `features_test.parquet`, `folds.csv`). Run
`#admin123_Task1_Notebook.ipynb` phases 0–5 once to build them (≈15 min on 4 threads); the fold
definition is `StratifiedKFold(5, shuffle=True, seed=42)` and its sha256 is checked on every run.

```bash
# parity reproduction, one fold (~4–8 min each; drop --folds 0 for all five)
python -m experiments.r1_r3_bayes.reproduce --folds 0 --models lgbm,xgb \
  --output experiments/r1_r3_bayes/outputs/noscan

# nested Bayesian residual on one outer fold (~21 min)
python -m experiments.r1_r3_bayes.nested_residual --outer-fold 0 --models lgbm \
  --output experiments/r1_r3_bayes/outputs/nested_seed20261125
```

Every run writes per-fold checkpoints and a metrics JSON, so an interrupted 5-fold sweep resumes
instead of restarting.

## Notes

- Code and analysis are shared for reference. The dataset belongs to the competition organizers;
  the submission CSV is included only as a reproducibility artefact.
- `nested-te-audit/` keeps the audited third-party solution under its original folder name; the audit
  document explains which of its claims were verified, reproduced, or could not be checked.
- Everything here was run locally on a single 4-thread worker; runtimes in the experiment table are
  wall-clock on that machine.
