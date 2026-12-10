# Status Eksperimen

## Selesai

- Pemulihan konfigurasi Fase 11: 115 no-scan + 13 LOO + 24 TE = 152 kolom.
- Modul faithful reimplementation, reproduksi R1/R3, nested residual, dan summary.
- 24/24 unit dan integration tests.
- Checkpoint/resume dan manifest hash aset acuan; **hash 5 aset acuan diverifikasi ulang: identik**.
- **Audit full-scan fold 0 LGBM: EXACT parity.** `macro_f1_argmax = 0,572545169638098`, best_iter 400, fit 481,5 s @ n_jobs=4, 170 kolom.
- **Parity R1/R3 no-scan lima fold tercapai (early stopping asli, skor development):**

| Kandidat | argmax fold-mean | target | delta | honest fold-mean | target | delta |
|---|---|---|---|---|---|---|
| R1 (LGBM) | 0,5694545 | 0,5693545 | +1,0e-04 | **0,5790241** | 0,5790943 | **−7,0e-05** |
| R3 (blend) | 0,5717804 | 0,5715884 | +1,9e-04 | **0,5837839** | 0,5832616 | **+5,2e-04** |

- Per-fold argmax R1: 0,567329 / 0,569032 / 0,571278 / 0,570312 / 0,569322.
- Per-fold honest R1: 0,579145 / 0,578006 / 0,580663 / 0,577807 / 0,579499.
- F1 per kelas R1 (honest, pooled): normal 0,7887 · konfirmasi 0,6908 · tertunda 0,7357 · gagal 0,4298 · retur 0,4998 · rusak 0,4214 · klaim 0,4870.
- Full-scan fold 0 = 0,57255 vs no-scan fold 0 = 0,56733 → 18 kolom scan bernilai **−0,0052** di fold 0 (arah sama dengan diagnostik opus, −0,0015 di fold-mean).
- **Submission replika R1 tidak identik label**: 15.866 dari 362.245 baris (4,38%) berbeda dari `nested-te-audit/submission_fase11_lgbm.csv`, walaupun skornya sama sampai 1e-04. Penyebab paling mungkin perbedaan titik operasi `scale_mean` (konfirmasi 0,9345 vs 0,9782; retur & klaim 0,5122 vs 0,5) — kelas yang skalanya di batas grid, sehingga coordinate ascent memilih nilai berbeda dan membalik label di daerah perbatasan.
- **Hash aset acuan diverifikasi ulang: 5/5 identik** dengan `run_manifest.json`.

- **Nested Bayesian residual outer fold 0 (LGBM, inner 4-fold, fixed 400): NOL.**

| Metode | inner macro-F1 | outer macro-F1 | scales |
|---|---|---|---|
| raw | 0,563207 | 0,568683 | — |
| original scaling | 0,570179 | **0,578357** | 1,0 / 0,8909 / 0,63 / 0,7937 / 0,5612 / 0,5612 / 0,5612 |
| extended scaling control | 0,570179 | 0,578357 | identik |
| Bayesian residual | 0,570179 | **0,578357** | identik |

- `alphas = {customer_id: 0,0, courier_id: 0,0, hub_id: 0,0}`, `passes = 1` → optimizer memilih **nol** untuk ketiga entitas; delta vs original dan vs extended control = **+0,000000**.
- Artinya entity evidence **sepenuhnya redundan** setelah TE ada di fitur. Residual lama (+0,0318) diukur di atas basis 0,5166 yang belum ber-TE; TE adalah pembawa informasi entitas yang lebih kuat (+0,0625) sehingga residual tidak punya sisa informasi.
- Cakupan entitas pada outer fold: customer 82,4% baris punya riwayat, courier 100%, hub 100%; rata-rata riwayat customer 1,73, courier 41,8, hub 1.568. Jadi hasil nol bukan karena riwayat kosong.
- Gate kontrak (+0,005, ≥4/5 fold) **gagal di fold pertama** → tidak dilanjutkan ke outer fold lain maupun XGB/R3.

## Berikutnya

1. Tidak ada training residual lanjutan: jalur ini ditutup dengan hasil nol yang terukur.
2. Kenaikan berikutnya harus datang dari **informasi baru**, bukan dari reweighting probabilitas: TE berbobot recency arah mundur, fitur scan prefix, atau TE bersyarat.
3. Kandidat submission tetap `nested-te-audit/submission_fase11_lgbm.csv` (sudah direproduksi sampai ≤5e-04 pada skor).

## Status klaim

- Jalur full-scan 133 fitur: **parity numerik exact** pada fold 0.
- Jalur no-scan 115 fitur: **parity skor tercapai** (≤5e-04 pada honest fold-mean), tetapi **bukan parity label** (4,38% label berbeda karena titik operasi).
- Residual di atas basis ber-TE: **belum terbukti**; hasil lama (+0,0318) diukur di atas basis 0,5166 yang belum ber-TE.
- Tidak ada file asli yang ditimpa dan tidak ada submission yang diupload.
