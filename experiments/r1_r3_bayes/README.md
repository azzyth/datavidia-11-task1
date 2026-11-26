# Reproduksi R1/R3 + Bayesian Residual Nested

Eksperimen ini tidak menimpa notebook, submission, atau artefak lama.

## Kontrak

- Parity reproduction R1/R3 memakai fold beku lama, 115 fitur no-scan, dan early stopping asli Fase 11; skornya development.
- Nested residual memakai outer split baru, inner 4-fold base OOF, dan iterasi tetap 400 tanpa outer early stopping.
- Alpha/scales residual hanya di-fit pada inner OOF.
- Outer fold tunggal adalah bukti awal, bukan izin submission.

## Struktur

- `metrics.py`: macro-F1, per-class metrics, class scaling.
- `entity_evidence.py`: entity evidence evaluasi dan LOO yang benar secara formal.
- `residual.py`: optimasi alpha/scales dan prediksi residual.
- `tests/`: unit tests untuk metrik, leakage API, LOO, dan residual.
- `fase11_pipeline.py`: 133/115 fitur, 13 LOO, 24 TE, LGBM/XGB, dan self-check.
- `reproduce.py`: parity reproduction R1/R3 dengan checkpoint per fold.
- `nested_residual.py`: inner-OOF, outer evaluation, original/extended scaling controls, dan Bayesian residual.
- `nested_summary.py`: agregasi fold-mean, pooled per-class, dan gate setelah outer folds selesai.
- `outputs/`: checkpoint dan metrik; tidak menjadi submission otomatis.

## Test

Dari root project:

```powershell
python -m unittest discover -s experiments/r1_r3_bayes/tests -v
```

## Menjalankan

```powershell
# Audit integrasi full-scan fold 0 (170 kolom)
python -m experiments.r1_r3_bayes.reproduce --full-scan --folds 0 --models lgbm --output experiments/r1_r3_bayes/outputs/audit_fullscan_fold0

# Reproduksi no-scan R1/R3 (152 kolom), checkpoint per fold
python -m experiments.r1_r3_bayes.reproduce --folds 0,1,2,3,4 --models lgbm,xgb --output experiments/r1_r3_bayes/outputs/noscan

# Nested residual pada satu outer fold baru, fixed 400
python -m experiments.r1_r3_bayes.nested_residual --outer-fold 0 --models lgbm,xgb --output experiments/r1_r3_bayes/outputs/nested_seed20261125
```
