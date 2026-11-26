# Rencana — Jalur Neural Network untuk Task 1 DataVidia

Dokumen ini ditulis **sebelum** notebook NN dibuat. Isinya angka, gerbang, dan batas kejujuran
yang mengikat pekerjaan setelahnya.

## 1. Tujuan dan kriteria sukses

Membuat **kandidat model kedua** untuk `status_penanganan` dengan kerangka fase yang sama seperti
jalur GBDT (`#admin123_Task1_Notebook.ipynb`), tetapi model yang dipakai **hanya neural network**.

Pembanding yang sudah ada (bukan target yang dikarang):

| Acuan | Nilai | Sumber |
|---|---|---|
| OOF fold-mean konfigurasi final GBDT | **0,516565** | `artifacts/fase7_scaling_summary.csv` |
| LB publik submission terkirim (ref 58765862) | **0,49983** | `artifacts/submission_log.csv` |
| Best single GBDT (LightGBM) OOF | 0,504544 | `artifacts/oof/lgbm_cv.csv` |
| Titik nol macro-F1 (mayoritas) | 0,078790 | `artifacts/eda_metrics.json` |

Kriteria sukses, berurutan:

1. **Wajib:** notebook terpisah jalan ujung ke ujung, semua GATE lolos, tidak ada kebocoran
   (semua statistik dari train-fold), artefak tersimpan berprefix `nn_`.
2. **Layak sebagai kandidat:** OOF fold-mean NN ≥ 0,5045 (best single GBDT).
3. **Layak diupload:** OOF fold-mean NN ≥ 0,5166 **dan** keputusan eksplisit dari user.
4. Kalau (2) tidak tercapai, hasilnya tetap dilaporkan sebagai **negatif yang jujur** (NN bukan
   jalan menuju plafon 0,49983), bukan ditutupi dengan tuning di OOF.

## 2. Ruang lingkup

**Termasuk**

- Normalisasi per train-fold, empat kandidat arsitektur MLP, screening di fold 0, CV penuh 5 fold
  untuk dua arsitektur terbaik.
- Error analysis OOF (confusion, per kelas, pasangan paling tertukar, error berkeyakinan tinggi,
  oracle headroom) dan pembandingan per kelas terhadap OOF LightGBM.
- Blend **antar-NN** + class-probability scaling dengan protokol honest yang identik Fase 7 GBDT.
- Keputusan fold-mean vs refit-full, paritas test, sensitivitas operating point.
- Kandidat berkas submission + guard + sanity distribusi (disimpan lokal, **tidak** diupload).

**Tidak termasuk (diputuskan di luar lingkup, dicatat sebagai celah)**

- Blend lintas famili (NN + LightGBM + XGB). Ini yang paling mungkin menembus 0,49983, tetapi
  melanggar batasan "model yang digunakan adalah neural network".
- Embedding untuk ID berkardinalitas tinggi (`customer_id` 508.086, `courier_id` 23.806).
- Pencarian hyperparameter lebar, banyak seed, atau arsitektur Transformer/tabular-NN khusus.
- Upload ke Kaggle. Notebook hanya menghasilkan berkas dan verdict.

## 3. Kenapa NN wajar kalah di data ini (dan apa yang bisa menyelamatkannya)

Fitur yang tersedia 133 kolom, banyak di antaranya hasil agregasi tabel anak (scan, segmen, invoice)
dan count encoding. GBDT menang mudah pada fitur seperti ini: split per fitur, invarian monoton,
tahan outlier. NN butuh bantuan:

| Masalah | Mitigasi di rencana ini |
|---|---|
| Skala fitur sangat berbeda (km, rupiah, jam) | standardisasi mean/std **dari train-fold** + clip ±10σ |
| Ekor panjang (nilai tagihan, jumlah scan) | clip; tanpa log-transform agar tetap apple-to-apple dengan GBDT |
| Imbalance 12,58:1 | CrossEntropy berbobot kelas, cap 3,0 dari train-fold (sama D-30) |
| Overfit pada 1,24 juta baris × 133 fitur | dropout 0,10–0,20, BatchNorm, weight decay 1e-4, early stop |
| Metrik lomba macro-F1, bukan akurasi | early stopping dan pemilihan model memakai macro-F1 validasi |
| Ketidakstabilan antar seed | satu seed tetap (42) untuk semua fold, dicatat sebagai batas |

## 4. Desain teknis (angka konkret, dikunci di sel setup)

| Komponen | Nilai |
|---|---|
| Input | 133 fitur (128 fold-invariant D-25 + 5 count encoding), float32 |
| Kandidat arsitektur | `mlp_s` 256-128, `mlp_m` 512-256, `mlp_l` 512-256-128, `mlp_ls` = `mlp_l` + label smoothing 0,05 |
| Blok | Linear → BatchNorm1d → GELU → Dropout |
| Loss | `CrossEntropyLoss(weight=w_cap3, label_smoothing=cfg)` |
| Optimizer | AdamW, lr 2e-3, weight decay 1e-4, OneCycle (pct_start 0,15) |
| Batch / epoch | 4.096 / maksimum 12 epoch, patience 2 pada macro-F1 validasi |
| Screening | train 300.000 baris subset fold 1–4, validasi fold 0 penuh (248.724), 4 epoch |
| Probabilitas test | rata-rata 5 model fold (fold-mean), tiap model memakai scaler fold-nya |
| Device | CUDA bila tersedia (RTX 5060 Laptop, 8 GB), jika tidak CPU |
| Seed | 42 global, offset per fold (`42 + 100·(fold+1)`) |

Estimasi biaya: screening ±1–2 menit; CV penuh 2 arsitektur × 5 fold ≈ 5–10 menit di GPU.
Bila GPU tidak terdeteksi, notebook tetap jalan di CPU dengan waktu 10–20× lebih lama; itu
dinyatakan di output, bukan disembunyikan.

## 5. Peta fase, keluaran, dan gerbang

| Fase | Isi | Keluaran | Gerbang |
|---|---|---|---|
| 0 | Setup, device, determinisme, metrik | cetak versi, device, seed | macro-F1 manual = sklearn (3 kasus uji) |
| 1 | Label & struktur (baca `shipments.csv`) | `nn_fase1_class_distribution.csv` | 1.243.617 baris, 7 kelas, id & label identik `folds.csv` |
| 2 | EDA dipakai ulang (tidak dihitung ulang) | cetak AUC adversarial 0,5154 + IV teratas | angka cocok dengan `eda_metrics.json` |
| 3 | Fold beku + kontrak OOF | `fold_signature` cocok `oof/lgbm_oof.npz` | id, fold, dan stratifikasi identik dengan jalur GBDT |
| 4 | Matriks fitur + normalisasi NN | `nn_fase4_scale.csv` | 133 fitur, tanpa NaN/inf, share ter-clip < 5% per fitur |
| 5 | Screening arsitektur → CV penuh | `nn_fase5_screen.csv`, `oof/nn_*_{oof,test}.npz`, `oof/nn_*_cv.csv` | 5/5 fold terisi, 7/7 kelas terprediksi, tidak collapse |
| 6 | Error analysis OOF NN | `nn_fase6_{confusion,per_class,pairs}.csv` | per kelas + pembanding LightGBM |
| 7 | Blend antar-NN + class scaling honest | `nn_fase7_*.csv`, `oof/nn_fase7_test_probs*.npz` | gate gain ≥ 0,02 **atau** bukti non-overfit (5/5 fold, optimisme ≤ 0,002, skala identik) |
| 8 | Fold-mean vs refit-full, paritas, sensitivitas | `nn_fase8_*.csv` | resep dari npz mereproduksi berkas OOF/test, 0 baris beda |
| 9 | Kandidat submission + guard | `submission_nn_*.csv`, `nn_submission_log.csv` | `assert_submission` 6/6, 362.245 baris, 7 kelas, tanpa NaN |
| 10 | Wrap-up | `nn_metrics_summary.csv`, `decision_log_nn.md` | inventaris berkas + tidak menimpa artefak GBDT |

## 6. Gerbang keputusan yang didaftarkan lebih dulu

1. **Gate kandidat (Fase 5):** NN hanya dilaporkan sebagai kandidat bila OOF fold-mean ≥ 0,5045
   (best single GBDT). Di bawah itu, verdict-nya "NN kalah, tidak diusulkan".
2. **Gate post-processing (Fase 7):** sama dengan D-39/D-41 — gain ≥ 0,02 dan delta positif ≥ 4/5
   fold; jika tidak, adopsi hanya boleh lewat jalur revisi gate (5/5 fold, optimisme ≤ 0,002,
   skala identik 5/5 fold di 7/7 kelas).
3. **Gate upload (Fase 9):** **tidak ada upload otomatis**. Berkas hanya disiapkan; upload butuh
   perintah user dan OOF fold-mean ≥ 0,5166. Alasannya: kuota 3/hari dan submission terkirim
   (0,49983) sudah lebih baik daripada tiga kandidat GBDT lain yang tersimpan.
4. **Gate anti-regresi artefak:** semua keluaran baru berprefix `nn_` atau `submission_nn_`;
   `folds.csv`, `features_*.parquet`, `metrics_summary.csv`, `submission_final.csv`, dan
   `submission_log.csv` milik jalur GBDT **tidak ditulis ulang**.

## 7. Risiko dan batas kejujuran

- **Satu seed.** Tidak ada studi varians seed; selisih < 0,002 antar konfigurasi tidak akan
  ditafsirkan sebagai perbaikan.
- **Determinisme GPU parsial.** `cudnn.deterministic=True`, tetapi operasi tertentu (mis. reduksi
  atomik) bisa berbeda antar run; angka bisa bergeser di digit ke-4/5. Angka CPU dan GPU tidak
  dijamin identik.
- **Scaler float32.** Cukup untuk standardisasi, tetapi bukan presisi penuh; dicatat, bukan diklaim
  eksak.
- **Clip ±10σ** membuang informasi ekor; share baris ter-clip dilaporkan per fitur.
- **Fold-mean 5 model** lebih kecil kapasitasnya daripada satu model yang dilatih di 100% data;
  keputusan ini mengikuti D-42 dan diverifikasi lewat paritas di Fase 8.
- **Perbandingan dengan GBDT memakai OOF yang sama** (fold beku sha sama), tetapi jumlah model
  berbeda famili; kesimpulan "NN lebih baik/kalah" hanya berlaku pada konfigurasi yang diuji.
- Semua angka NN adalah **OOF**, bukan LB. Tidak ada klaim LB sebelum upload.

## 8. Artefak yang akan dibuat

```
#admin123_Task1_NN.ipynb                  notebook fase 0-10 (model: NN saja)
artifacts/nn_fase1_class_distribution.csv
artifacts/nn_fase4_scale.csv
artifacts/nn_fase5_screen.csv
artifacts/nn_fase5_cv.csv
artifacts/oof/nn_<arsitektur>_oof.npz     [N_train, 7]
artifacts/oof/nn_<arsitektur>_test.npz    [362245, 7]
artifacts/oof/nn_<arsitektur>_cv.csv
artifacts/nn_fase6_{confusion,per_class,pairs}.csv
artifacts/nn_fase7_{blend,candidates,scaling,scaling_summary}.csv
artifacts/oof/nn_fase7_test_probs{,_unscaled}.npz
artifacts/nn_fase8_{final_fit,parity,transfer}.csv
artifacts/submission_nn_*.csv
artifacts/nn_submission_log.csv
artifacts/nn_metrics_summary.csv
decision_log_nn.md
```

## 9. Urutan eksekusi

1. Tulis notebook terpisah dengan fase 0–10 di atas (sel ini selesai sebelum sel dijalankan).
2. Jalankan notebook ujung ke ujung; GATE harus lolos atau berhenti dengan pesan jelas.
3. Periksa angka: CV per fold, distribusi prediksi, hasil blend dan scaling, verdict.
4. Laporkan hasil apa adanya — termasuk bila NN kalah dari GBDT.
5. Upload hanya bila user memerintahkan dan gate (3) terpenuhi.
