# Decision log — jalur Neural Network (Task 1 DataVidia)

Run: `run_nn_20261124T150621Z_s42` | device: `cuda` | torch 2.14.0+cu130 | seed 42 | fold sha `4d6dd7c9bb7bb57b...`
Rencana: `plan_nn_task1.md`. Notebook: `#admin123_Task1_NN.ipynb`.

## Angka yang terukur (OOF, fold beku yang sama dengan jalur GBDT)

| Ukuran | Nilai |
|---|---|
| Arsitektur di-screening | mlp_m 0.4643, mlp_s 0.4642, mlp_l 0.4631, mlp_ls 0.4621 |
| CV fold-mean per model | mlp_m 0.4698 +/- 0.0021, mlp_s 0.4722 +/- 0.0015 |
| Konfigurasi final Fase 7 | `scale[mean2 (equal)]` fold_mean 0.4889 |
| Class scaling (honest) | single_mlp_s 0.4875 (+0.0152), mean2 (equal) 0.4889 (+0.0157) |
| Kandidat submission terbaik | `final` CV 0.4889 |
| Acuan GBDT (OOF) | 0.516565 |
| Selisih NN vs GBDT | -0.0277 |

## F1 per kelas OOF (NN terbaik vs LightGBM)

| kelas | F1 NN | F1 LightGBM | delta |
|---|---|---|---|
| normal | 0.6858 | 0.7272 | -0.0414 |
| konfirmasi_alamat | 0.6068 | 0.6190 | -0.0122 |
| tertunda_operasional | 0.5802 | 0.6436 | -0.0634 |
| gagal_antar_awal | 0.3409 | 0.3546 | -0.0137 |
| retur_pengirim | 0.3588 | 0.3668 | -0.0080 |
| rusak_perjalanan | 0.3768 | 0.3904 | -0.0136 |
| klaim_hilang | 0.3562 | 0.4302 | -0.0740 |

## Keputusan

| ID | Keputusan | Alasan | Status |
|---|---|---|---|
| D-NN-1..7 | lihat `plan_nn_task1.md` | dikunci sebelum eksekusi | selesai |
| D-NN-8 | Konfigurasi NN final = `scale[mean2 (equal)]` | CV honest Fase 7 | selesai |
| D-NN-9 | Probabilitas test = fold-mean 5 model | D-42 jalur GBDT; paritas npz terbukti | selesai |
| D-NN-10 | TIDAK diusulkan upload | CV 0.4889 vs GBDT 0.5166; kuota 3/hari | selesai |

## Belum dikerjakan / batas kejujuran

- Satu seed (42); tidak ada studi varians seed, jadi selisih < 0,002 tidak ditafsirkan sebagai perbaikan.
- Determinisme GPU parsial: `cudnn.deterministic=True`, tetapi angka bisa bergeser di digit ke-4/5 antar run.
- Tidak ada blend lintas famili (NN+GBDT) — di luar lingkup D-NN-6.
- Tidak ada embedding ID, tidak ada pencarian hyperparameter lebar, tidak ada arsitektur tabular khusus.
- Semua angka adalah OOF, bukan LB. Tidak ada submission NN yang diunggah pada run ini.
