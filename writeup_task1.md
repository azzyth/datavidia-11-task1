# Write-Up Task 1: Klasifikasi `status_penanganan`
**Tim:** #admin123 · **Metrik lomba:** macro F1 (7 kelas) · **Berkas submission:** `submission_final.csv`

## 1. Ringkasan

Tugas ini meminta satu label `status_penanganan` untuk setiap `shipment_id` di `test/shipments.csv`
(362.245 baris). Labelnya ada tujuh: `normal`, `konfirmasi_alamat`, `tertunda_operasional`,
`gagal_antar_awal`, `retur_pengirim`, `rusak_perjalanan`, dan `klaim_hilang`.

Model akhir adalah rata-rata probabilitas lima LightGBM dan lima XGBoost (satu model per fold), lalu
probabilitas itu dikalikan skala per kelas dan diambil argmax. Nilai OOF konfigurasi tersebut
**0,5166 ± 0,0008** dengan `StratifiedKFold(5)`. Sebagai pembanding, prediksi konstan `normal`
menghasilkan 0,0788 di CV dan 0,07290 di LB publik (ref 58750436). Submission final sudah diunggah dan mendapat LB publik **0,49983**
(ref 58765862), 0,0167 poin di bawah OOF.

## 2. Data dan titik nol

Sembilan tabel relasional: `shipments` sebagai induk berlabel (1.243.617 baris) dan delapan tabel
pendukung. `customers`, `couriers`, `hubs`, `service_packages`, dan `promotions` identik antara train
dan test (overlap 100%), jadi tabel dimensi tidak membocorkan apa pun soal split. Tiga tabel anak
(`scan_events`, `route_segments`, `invoices`) berbeda ukuran dan harus diagregasi per `shipment_id`.

Distribusinya tidak seimbang. `normal` 38,08% dari baris, `klaim_hilang` 3,03%, rasio 12,6:1. Macro F1
memberi bobot sama ke tiap kelas, sehingga model yang pintar di `normal` tapi buta di `klaim_hilang`
tetap dihukum. Karena itu titik nol diukur lebih dulu: prediksi konstan `normal` = 0,0788 di CV,
0,07290 di LB.

Adversarial validation (LightGBM, seluruh kolom `shipments` plus ID ter-encode) memberi AUC 0,5162,
artinya split train/test praktis acak di level baris dan tidak ada fitur yang membedakan keduanya.
Tidak ada duplikat baris maupun grup fitur identik dengan label berbeda, jadi tidak ada label konflik
struktural yang perlu dibersihkan.

## 3. Validasi

Skema CV dibekukan di Fase 3: `StratifiedKFold(5, shuffle=True, seed=42)` per baris, disimpan di
`folds.csv` dengan sha256 `4d6dd7c9bb7bb57b…`. Semua eksperimen di notebook memakai berkas fold yang
sama, dan setiap gate mengecek ulang sha tersebut. Metrik keputusan adalah rata-rata F1 per fold, bukan
F1 gabungan semua baris OOF; selisih keduanya kecil (2,3e-6) tetapi rata-rata per fold lebih jujur
karena tiap fold diperlakukan sebagai satu pengukuran.

## 4. Fitur

Fitur final berjumlah 133 kolom, terdiri dari 128 kolom yang tidak bergantung fold dan 5 kolom
hitungan. Isinya: atribut `shipments` setelah pembersihan tipe, agregasi tabel anak (jumlah event,
jumlah segmen, rasio durasi, status scan terakhir, ringkasan invoice), atribut tabel dimensi, dan
hitungan kemunculan entitas.

Target encoding diuji dan ditolak. Probe dengan TE gaya OOF memberi 0,5577 pada 168 fitur, sedangkan
versi honest (TE dihitung per train-fold) hanya 0,3690 pada 163 fitur. Selisih 0,1886 itu terlalu
besar untuk dijelaskan variasi fold, jadi seluruh kolom `te_*` dikeluarkan dari fitur final. Keputusan
ini tercatat sebagai D-26.

## 5. Model

Empat model diuji di fold yang sama: LightGBM 0,5045 ± 0,0014, XGBoost 0,4978 ± 0,0012, CatBoost
0,4854 ± 0,0009, dan regresi logistik 0,4540 sebagai pembanding linear. `class_weight` memakai resep
balanced dengan cap 3,0 dan dihitung dari train-fold saja, bukan dari seluruh data, supaya tidak ada
kebocoran lewat bobot.

Cap 3,0 dipilih karena bobot balanced naif mencapai 4,7 untuk `klaim_hilang`; tanpa cap, model
over-memprediksi kelas langka dan macro F1 turun.

## 6. Ensemble dan class-scaling

Blend dua model terkuat memberi kenaikan kecil: rata-rata LGBM+XGB 0,5047, blend berbobot 0,5052.
Keduanya masih di bawah harapan, jadi langkah berikutnya adalah menggeser operating point. Skala per
kelas dioptimasi di OOF dengan `normal` sebagai anchor 1,0, dan dievaluasi secara honest: skala untuk
fold *k* hanya di-fit dari prediksi fold lain. Hasilnya 0,51656, naik 0,0118 dari blend, dan positif di
5 dari 5 fold. Skala yang dipakai: normal 1,000 · konfirmasi_alamat 1,122 · tertunda_operasional 0,794
· gagal_antar_awal 0,891 · retur_pengirim 0,707 · rusak_perjalanan 0,500 · klaim_hilang 0,561. Arahnya
menekan tiga kelas langka yang over-predicted dan menaikkan `konfirmasi_alamat` serta `normal`, sama
dengan arah kenaikan F1 per kelas.

## 7. Keputusan final fit

Model yang dikirim adalah rata-rata lima model fold, bukan satu model yang dilatih ulang di 100% data.
Refit-full ditolak dengan empat alasan yang bisa diperiksa.

Pertama, angka OOF 0,5166 memang mengukur model fold-mean, jadi tetap sah sebagai estimasi konfigurasi
yang dikirim; refit-full akan menjadi model lain yang tidak punya OOF sebanding. Kedua, variasi antar
fold kecil (std 0,0011 sampai 0,0014), sehingga agregasi lima model tidak menutupi sinyal. Ketiga, cap 400
putaran mengikat di 5 dari 5 fold LightGBM dan 3 dari 5 fold XGBoost; melatih di 1,25× baris dengan cap
yang sama mengubah kapasitas efektif tanpa cara memverifikasinya. Keempat, transfer skala dari model
fold-mean ke model refit-full butuh holdout baru yang tidak tersedia, dan estimasi biayanya sekitar 402
detik untuk satu run yang skornya tidak bisa dibandingkan secara adil.

Uji parity test-time lolos 12 dari 12 pemeriksaan: kolom dan tipe fitur train/test identik (134 kolom
test = id + 133 fitur), tidak ada kolom `te_*`, urutan `shipment_id` sama dengan `sample_submission`,
probabilitas finite dan ternormalisasi, resep bisa direproduksi dari npz dengan selisih 0,00e+00, dan
7 dari 7 kelas terprediksi. Skala hasil fit ulang identik di 5 dari 5 fold, sehingga jalur honest dan
jalur deployed memberi prediksi yang sama di 1.243.617 baris (0 flip).

## 8. Submission

Tiga kandidat dibuat dari artefak beku, tanpa retraining: `final_scaled` (0,5166), `fallback_unscaled`
(0,5052), dan `best_single_lgbm` (0,5045). Ketiganya lolos enam guard submission dan memprediksi 7
kelas. Yang dikirim adalah `final_scaled` karena CV tertinggi, selisih +0,0114 dari fallback dan +0,0120
dari best single. Labelnya berbeda dari fallback di 38.293 baris (10,57%), jadi pilihan kandidat ini
mengubah isi submission secara nyata.

Distribusi prediksi test dibandingkan dengan prior train sebagai diagnostik. Rasio `final_scaled`
berada di 0,82× sampai 1,23× prior, sementara kedua fallback mencapai 1,76× sampai 1,81× di `rusak_perjalanan`.
Tidak ada kelas yang hilang, jadi tidak ada collapse.

Berkas yang salah tetap disimpan untuk jejak, tetapi diberi nama yang menyebut keadaannya:
`quarantine/QUARANTINE_collapse_1class_normal__submission_baseline_majority.csv` (baseline mayoritas,
LB 0,07290). Dua kandidat yang tidak dipilih tetap di `artifacts/` dengan status `GENERATED-LOCAL`
supaya bisa dipakai bila terjadi masalah saat upload.

## 9. Batasan

Angka CV di atas adalah OOF. Satu-satunya angka LB berasal dari submission final: 0,49983, yaitu
0,0167 poin di bawah OOF 0,5166. Selisih itu lebih besar dari std antar fold dan lebih besar
dari jarak CV ke `fallback_unscaled` (+0,0114), jadi urutan kandidat di CV tidak bisa dipakai
sebagai jaminan urutan di LB. Kuota submit harian tersisa 1, sehingga fallback tidak diuji di LB.

Notebook ini hanya mengerjakan Task 1. Bagian Task 2 tidak termasuk di sini.

## 10. Artefak

Notebook tunggal `#admin123_Task1_Notebook.ipynb` (fase 0 sampai 10, tiap fase punya gate yang di-assert) ·
`artifacts/submission_final.csv` · `fase9_candidates.csv`, `fase9_distribution.csv` ·
`fase8_parity.csv`, `fase8_transfer.csv`, `fase8_scale_identity.csv`, `fase8_final_fit.csv` ·
`fase7_scaling_summary.csv` · `fase6_per_class.csv`, `fase6_pairs.csv` · `fase5_cv.csv` ·
`fase4_fe_delta.csv` · `fase10_inventory.csv`, `fase10_quarantine.csv`, `fase10_summary.csv` ·
`metrics_summary.csv`, `submission_log.csv`.
