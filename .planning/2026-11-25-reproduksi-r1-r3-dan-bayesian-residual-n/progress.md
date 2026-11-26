# Progress Log

## Session: 2026-11-25

### Current Status
- **Phase:** 1 - Recovery Konfigurasi dan Kontrak Eksperimen
- **Started:** 2026-11-25

### Actions Taken
- Membuat plan baru dan membekukan kontrak eksperimen sebelum training.
- Memisahkan output baru dari aset proyek lama.
- Membuat modul `metrics.py`, `entity_evidence.py`, `residual.py`, `splits.py`, dan `artifact_io.py`.
- Menambahkan unit tests untuk metrik, LOO/prior, entitas baru, residual, dan softmax; 9/9 lulus setelah dua perbaikan test/code.
- Menambahkan tests split/IO; seluruh 15/15 tests sekarang lulus.
- Membuat `run_manifest.json` dengan versi library, resource policy, target skor, dan hash lima aset acuan.
- Memisahkan parity reproduction (early stopping asli) dari nested residual (fixed 400).
- Menambahkan `evaluation.py` untuk fold-mean vs pooled, cross-fit scaling, dan parity submission; 17/17 tests lulus.
- Memulihkan resep Fase 11: 18 scan drop, 13 LOO, 24 TE, parameter model, scaling dan batas provenance.
- Membuat `fase11_pipeline.py`; self-check TE dan synthetic leakage tests lulus, total 21/21.
- Integration test modul residual pada fold 0 sama persis dengan probe sebelumnya.
- Membuat `reproduce.py` dengan checkpoint/resume, finalisasi R1/R3, cross-fit scaling, submission parity, dan metrik lengkap.
- Membuat `nested_residual.py` dengan inner 4-fold, fixed 400, entity evidence per inner split, outer evaluation, original/extended controls, dan checkpoint.
- Menambahkan nested evaluation test: outer labels tidak memengaruhi fitted outputs. Total 22/22 tests lulus.
- Menambahkan `nested_summary.py` untuk fold-mean, pooled per-class, delta, dan gate; test synthetic 5-fold ikut lulus, total 23/23.
- Menambahkan synthetic finalization test untuk lima checkpoint R1/R3; total 24/24 tests lulus.
- Memulai audit full-scan fold 0 LGBM di background; tidak ada training paralel.
- Run pertama timeout 120 detik setelah matrix/self-check berhasil; diulang dengan timeout 900 detik.
- Audit full-scan fold 0 LGBM selesai: **EXACT parity 0,572545169638098** (target sama persis), best_iter 400, fit 481,5 s @ n_jobs=4, 170 kolom.
- Melanjutkan ke no-scan fold 0 LGBM+XGB (152 kolom) di `outputs/noscan`.
- No-scan lima fold selesai: **R1 honest 0,5790240921** (target 0,5790943145; delta −7,0e-05) dan **R3 honest 0,5837839111** (target 0,5832616091; delta +5,2e-04). Argmax R1 0,5694545 vs 0,5693545; R3 0,5717804 vs 0,5715884.
- Hash 5 aset acuan diverifikasi ulang: identik semua.
- Submission replika R1 berbeda 15.866 label (4,38%) dari `submission_fase11_lgbm.csv` walau skornya sama sampai 1e-04; penyebab paling mungkin perbedaan titik operasi `scale_mean` (konfirmasi 0,9345 vs 0,9782; retur/klaim 0,5122 vs 0,5).
- Memulai nested residual outer fold 0 dengan model LGBM.
- Nested residual outer fold 0 selesai: raw 0,568683 → original scaling 0,578357 → **residual 0,578357** (delta 0,000000); alphas semua 0,0, passes 1. Gate +0,005 gagal, jalur residual ditutup.
- Cakupan riwayat outer fold: customer 82,4%, courier 100%, hub 100% — jadi hasil nol bukan karena data riwayat kosong.
- Verifikasi akhir: hash 5 aset acuan identik; submission replika R1 berbeda 4,38% label karena titik operasi, skor sama sampai 1e-04.

### Test Results
| Test | Expected | Actual | Status |
|------|----------|--------|--------|
| Seluruh unit/integration tests | Semua lulus | 24/24 | PASS |
| Residual integration fold 0 | Sama dengan probe sebelumnya | 0,5475974636683218 | PASS |
| Audit full-scan fold 0 LGBM | 0,572545169638098 | 0,572545169638098 | PASS (exact) |
| R1 no-scan 5-fold honest | 0,5790943145 | 0,5790240921 | PASS (delta 7e-05) |
| R3 no-scan 5-fold honest | 0,5832616091 | 0,5837839111 | PASS (delta 5e-04) |
| Nested residual outer fold 0 (LGBM) | delta ≥ +0,005 | delta 0,000000 (alpha=0) | FAIL gate / nol |

### Errors
| Error | Resolution |
|-------|------------|
