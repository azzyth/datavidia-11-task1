# Audit Folder `nested-te-audit` + Peringkat Follow-up

**Tanggal:** 25 November 2026
**Objek:** `nested-te-audit/` — eksperimen nested target encoding dan scaling untuk Kaggle Task 1 DataVidia (`task-1-datavidia-11-0`, tim `#admin123`)
**Kandidat utama:** `nested-te-audit/submission_fase11_lgbm.csv` (klaim OOF honest 0,57909 ± 0,0007)
**Sifat dokumen:** audit + rencana. Tidak ada submit, tidak ada unggahan, tidak ada berkas jalur GBDT yang ditimpa.

---

## 1. Ringkasan eksekutif

1. **Kenaikan +0,0625 itu nyata dan bisa direproduksi sebagian.** Fold 0 Fase 11 yang saya jalankan ulang menghasilkan macro-F1 argmax **0,57255** (klaim opus 0,5665), dan rutin scaling lama tereproduksi sampai **4,4e-11**. Jadi bukan artefak pelaporan.
2. **Esensi yang layak dipelajari: identitas entitas adalah label yang hampir-deterministik.** TE bersarang + 13 agregat LOO menambah **+0,0753** (E0→E1) lalu **+0,0106** (E1→E2) di atas basis 133 fitur. Seluruh tuning kapasitas/blend kami sebelumnya hanya bergerak ±0,01. Arah kerja yang benar adalah **menambah informasi entitas/waktu, bukan kapasitas pohon**.
3. **Submission-nya sah secara struktural** (id identik & urut, 0 duplikat, 0 NaN, 7/7 kelas, distribusi wajar) tetapi **26,28% labelnya berbeda** dari submission kita — jadi ini kandidat yang benar-benar baru, bukan salinan.
4. **Provenansinya tidak lengkap**: sel Fase 11 di notebook tidak pernah dieksekusi (0 output), dan berkas yang ditulis notebook (`submission_fase11_te_agg.csv`, 133 fitur) berbeda dari berkas yang dikirim (`submission_fase11_lgbm.csv`, 115 fitur tanpa scan).
5. **Proyeksi LB opus terlalu optimistis ±0,02.** Gap OOF→LB yang terukur di jalur ini **−0,0167**, jadi 0,579 + 0,01 ≈ **0,57 di LB**, bukan 0,59–0,60.
6. **Prioritas kerja berikutnya:** (a) CV yang menghormati waktu, (b) TE berbobot *recency* arah mundur saja. Sisanya di peringkat bawah, lihat §9.

---

## 2. Metode dan batas audit

- **Tidak menerima klaim.** Setiap angka opus dibandingkan dengan artefak repo sendiri (fold beku sha `4d6dd7c9…`, identik) dan/atau dijalankan ulang.
- **Reproduksi parsial, bukan penuh**: fold 0 Fase 11 (~4 menit) + reproduksi rutin scaling pada npz repo (bukan 5 fold Fase 11, yang butuh ~50 menit).
- **Audit kode, bukan hanya angka**: membaca 4 sel Fase 11 untuk memeriksa kebocoran TE, arah agregat LOO, dan urutan pemilihan skala.
- **Tidak diperiksa** (lihat §10): isi `scan_events` train utuh, 4 fold sisanya, dan klaim XGB/blend di luar `final_candidates.csv`.

---

## 3. Inventaris folder

Hanya **5 berkas asli** (sisanya berkas audit buatan saya):

| Berkas | Isi | Catatan |
|---|---|---|
| `#admin123_Task1_Notebook (2).ipynb` | 76 sel (52 kode) | Fase 0–10 identik hash dengan notebook kita; Fase 11 = sel 71–74 |
| `experiments_table.csv` | 21 baris (E0–E7b, D1–D3, F0/F1, R1–R3) | tabel eksperimen + gate + runtime |
| `final_candidates.csv` | 3 kandidat (lgbm/xgb/blend) | sumber angka 0,57909 / 0,58258 / 0,58326 |
| `submission_fase11_lgbm.csv` | 362.246 baris (362.245 data) | **byte-identik** dengan `_interim.csv` |
| `submission_fase11_lgbm_interim.csv` | idem | sha `9e77ab9c3b998b1ea314d11ed662ea106242aafd2c70418584e2f476529fd36d` |

**Berkas yang disebut dalam narasi opus tetapi tidak ada di folder:** `decision_log.md`, `brainstorm_task1.md`, `scripts_task1.zip`, `fase11_candidates.csv`, npz `lgbm11`/`xgb11`.

---

## 4. Validasi submission `submission_fase11_lgbm.csv`

| Pemeriksaan | Hasil |
|---|---|
| `id` vs `sample_submission.csv` | identik & urutan sama, 0 duplikat |
| Nilai kosong / NaN | 0 |
| Kelas | 7/7 lengkap |
| Distribusi prediksi | normal 0,3520 … klaim_hilang 0,0305 (prior train 0,3808 / 0,0303) |
| Diff vs `artifacts/submission_final.csv` | **95.214 baris (26,28%)** label berubah |
| `_interim` vs final | **byte-identik** → tidak ada bukti refit akhir yang mengubah hasil |

Kesimpulan: berkas ini **layak secara format**, dan berbeda cukup banyak dari submission kita sehingga berpotensi mengubah skor secara berarti.

---

## 5. Reproduksi angka

### 5.1 Fold 0 Fase 11 (`_audit_fold0.py`, 240,5 s total)

| Metrik | Hasil saya | Klaim opus |
|---|---|---|
| macro-F1 argmax fold 0 | **0,57255** | 0,5665 |
| best_iter | **400** (mentok cap) | 229 |
| detik fit | 231,7 | — |
| self-check TE (validasi / latih) | True / True | — |

Selisih +0,006 dijelaskan oleh fitur: saya memakai **133 fitur** (termasuk 18 kolom scan), sedangkan kandidat kiriman memakai **115 fitur "tanpa scan"**. Arah kesimpulan tetap: lift TE nyata dan besar.

F1 per kelas (fold 0, hasil saya): normal 0,7713 · konfirmasi_alamat 0,6830 · tertunda 0,7341 · gagal_antar_awal 0,4166 · retur 0,4960 · rusak 0,4327 · klaim 0,4741.

### 5.2 Rutin scaling (`_audit_scale_repro.py`)

| Item | Nilai |
|---|---|
| honest fold-mean | **0,5165646337558736** |
| acuan tercatat | 0,5165646338 |
| selisih | **−4,4e-11** |
| per fold | 0,516281 / 0,516359 / 0,518024 / 0,515865 / 0,516294 |
| skala rata-rata | [1,0 · 1,1225 · 0,7937 · 0,8909 · 0,7071 · 0,5 · 0,5612] |
| argmax fold-mean | 0,50474 |

Artinya: rutin lama kita (dan angka 0,5165646338 yang dilaporkan opus sebagai basis perbandingan) **identik** — jadi klaim "+0,0625 di atas 0,5166" berdiri di atas basis yang benar.

### 5.3 Cek paritas train/test

| Ukuran | Test | Train |
|---|---|---|
| `courier_id` / `hub_id` ada di train | 100% | — |
| Baris yang pelanggannya punya riwayat train | 88,58% | 88,54% |
| Rata-rata jumlah riwayat | 2,167 | 2,169 |

Angka opus (82,33% / 82,36% dan 1,735 / 1,734) tidak tereproduksi dengan definisi langsung — kemungkinan mereka memakai subset/filter berbeda. Yang penting: **paritas train/test baik**, jadi TE tidak akan "kosong" di test.

---

## 6. Pelajaran esensi: kenapa TE menang

Jalur eksperimen opus di `experiments_table.csv` (semua diukur honest 5-fold, dengan gate ditulis sebelum run):

| Langkah | Setup | honest | Δ | Gate |
|---|---|---|---|---|
| E0 | 133 fitur (acuan) | 0,49116 | — | acuan |
| E1 | + TE bersarang customer/courier/hub (24 kolom) | 0,56645 | **+0,07529** | PASS |
| E2 | + 13 agregat LOO entitas (tanpa label) | 0,57702 | **+0,01057** | PASS |
| R1 | kandidat final LGBM (115 fitur, tanpa scan) | 0,57909 | +0,06253 vs 0,5166 | TERPILIH |
| R2 | XGB fitur sama | 0,58258 | +0,00348 | REJECT (dkelas −0,0042) |
| R3 | blend 0,5/0,5 | 0,58326 | +0,00417 | REJECT (< ambang 0,005) |

F1 per kelas kandidat R1: normal 0,7883 · konfirmasi_alamat 0,6923 · tertunda_operasional 0,7364 · **gagal_antar_awal 0,4290** · retur_pengirim 0,4988 · **rusak_perjalanan 0,4227** · klaim_hilang 0,4860.

**Mekanismenya**, dan ini bagian yang layak dibawa ke jalur kita:

- Kiriman berikutnya dari pelanggan yang sama berlabel sama **43,9%** vs 23,4% kalau independen → lift ~1,9×; untuk `retur_pengirim` sampai ~5,8×.
- Kurir membawa lift 3,1× untuk `tertunda` dan 3,2× untuk `klaim`.
- Artinya label bukan proses tanpa memori: **entitas membawa riwayat kegagalan yang spesifik**, dan model berbasis pohon tidak bisa memanfaatkannya tanpa fitur yang meringkas riwayat itu.

**Yang membuatnya jujur (dan ini yang harus ditiru):**

- TE validasi dihitung dari fold ≠ v; TE latih dihitung dari fold ≠ v minus sub-fold sendiri (8 sub-fold, seed 20261123) — jadi tidak ada label baris itu sendiri.
- Label test tidak pernah jadi sumber.
- Agregat LOO memakai fitur saja (tanpa label) di train+test, jadi aman.
- Gate ditulis **sebelum** run (Δ ≥ 0,005, ≥ 4/5 fold, dkelas ≥ −0,01). Karena gate sudah ditulis, penolakan blend (+0,0042) dan XGB (+0,0035) bisa dipercaya.
- `honest11`: skala kelas dipilih di 4 fold, diskor di fold sisa — bukan argmax pada data yang sama.

---

## 7. Klaim opus vs hasil audit

| Klaim opus | Status audit |
|---|---|
| OOM dua kali (3,6 GB / 2 vCPU) | konsisten dengan runtime tabel (fit 1.646–5.845 s); di mesin ini tidak terjadi |
| XGB fold 0 = 0,5670 | tidak diverifikasi langsung (tidak ada npz XGB Fase 11) |
| XGB final honest 0,58258 | ada di `final_candidates.csv`; **tidak tereproduksi** (tidak ada artefak) |
| Blend ditolak karena +0,0042 < 0,005 | konsisten: R3 Δ +0,00417, gate < 0,005 → REJECT |
| Kandidat LGBM OOF honest 0,57909 ± 0,0007 | ada di `final_candidates.csv`; fold 0 saya 0,57255 → **arahnya benar** |
| +0,0625 di atas 0,5166 | basis 0,5166 tereproduksi sampai 4,4e-11 → **klaim berdiri** |
| Target 0,60 belum tercapai | benar; dan proyeksi "0,59–0,60 di LB" salah (lihat §8) |
| Scan train terpotong, butuh 477 MB | benar bahwa kolom scan dibuang di kandidat; D1 menunjukkan scan hanya −0,0015 |
| Rekomendasi pakai kuota berikutnya | wajar, tapi harus dengan koreksi ekspektasi LB |

---

## 8. Tiga koreksi terhadap daftar opsi opus

Opus mengirim 6 opsi (riwayat berurutan, TE bersyarat, stacking tetangga, scan utuh, blend, tuning). Tiga koreksi:

**8.1 "Label pengiriman sesudah" tidak bisa dipakai.** Untuk baris train, label kiriman berikutnya diketahui; untuk baris test, tidak ada. Fitur itu akan berisi di train dan kosong di test — ketidaksejajaran yang persis membuat mereka menutup jalur scan. Yang transferabel hanya arah **mundur**: status kiriman sebelumnya, Δhari sejak peristiwa terakhir, jumlah retur/klaim dalam jendela terakhir, "status sama dengan kiriman sebelumnya".

**8.2 Aritmetika LB bertentangan dengan pengukuran sendiri.** "±0,59–0,60 di LB" mengasumsikan LB ≈ OOF. Gap terukur di jalur ini **−0,0167** (OOF 0,5166 → LB 0,49983). Dengan gap yang sama: 0,579 + 0,01 → LB ≈ **0,57**. Selisih 0,02 ini lebih besar dari total gain yang mereka proyeksikan dari opsi #4+#5+#6.

**8.3 Biaya mereka terlalu pesimistis karena lingkungannya.** "Mahal di 2 vCPU", "2× latih", OOM — itu batas container mereka. Di mesin ini satu fold penuh (TE + 13 agregat + 400 pohon) = **232 detik**. Jadi stacking dan tuning yang mereka tandai mahal sebenarnya 20–40 menit di sini.

**Yang opus punya dan daftar saya lewatkan:** *stacking tetangga* — memakai seluruh vektor probabilitas OOF kiriman lain entitas yang sama sebagai fitur tahap 2. Bedanya dengan TE: TE meringkas masa lalu jadi 7 angka, stacking membawa ketidakpastian model. Kelemahannya asimetri (prediksi validasi dari model yang tidak melihat baris itu vs prediksi test dari rata-rata 5 model penuh).

**Yang tidak ada di kedua daftar dan paling penting:** CV yang menghormati waktu (lihat #2 di §9).

---

## 9. Peringkat follow-up gabungan

Kriteria: (potensi kenaikan × peluang berhasil) ÷ biaya, ditambah nilai keputusan.

| # | Follow-up | Asal | Perkiraan gain | Biaya di mesin ini |
|---|---|---|---|---|
| 1 | Recency / *last-event* TE, **arah mundur saja** | opus #1 ∩ saya | +0,008…0,02 | ±20 mnt (5 fold) |
| 2 | CV berbasis waktu + diagnostik umur riwayat | baru (saya) | 0 (mengoreksi taksiran) | ±10 mnt |
| 3 | Stacking tetangga (prob OOF entitas sama) | opus #3 | +0,003…0,008 | ±40 mnt |
| 4 | Fitur scan dari **prefix** urutan (tahan truncation) | baru (saya) | +0,003…0,006 | ±30 mnt |
| 5 | CatBoost dengan ordered TE native pada ID mentah | baru (saya) | +0,003…0,008 + diversitas | ±40 mnt |
| 6 | TE bersyarat (pelanggan × flag_alamat_baru, kurir × speed_class) | opus #2 | +0,002…0,005 | ±20 mnt |
| 7 | NN diberi lapisan entitas (TE + agregat LOO) | saya (lama) | diversitas, belum terukur | ±1,5 jam |
| 8 | Blend LGBM+XGB sebagai hedge kuota | opus #5 | ±0,004 | sudah ada |
| 9 | Tuning XGB/CatBoost + seed bagging | opus #6 | +0,001…0,004 | mahal, hasil kecil |

**Urutan yang disarankan:** #2 dulu (murah, mengubah cara membaca semua angka), lalu #1 (mesin gain), lalu putuskan #3 vs #4 berdasarkan hasil #1.

### Catatan per item

**#1 Recency TE.** TE sekarang rata-rata seluruh riwayat dengan smoothing tetap (m = 2/10/50). Sinyalnya peristiwa: kalau kiriman terakhir pelanggan itu `retur_pengirim`, kiriman berikutnya jauh lebih mungkin retur; rata-rata melarutkan itu. Fitur baru: one-hot status kiriman terakhir, Δhari ke peristiwa terakhir, TE berbobot `exp(−Δt/τ)` untuk beberapa τ.

**#2 CV berbasis waktu.** Semua angka 0,5166 dan 0,579 diukur pada StratifiedKFold acak, sementara test hampir pasti periode setelah train — riwayat entitas di test lebih tua daripada di validasi. Ini kandidat penjelas terkuat untuk gap −0,0167 (yang lebih besar dari std antar fold 0,0007). Bukan penambah skor; penentu apakah 0,57 atau 0,52 yang dikirim.

**#3 Stacking tetangga.** Konsepnya kuat, tapi gugur nilainya kalau #1 sudah menangkap sinyal yang sama. Harus bersarang penuh.

**#4 Scan prefix.** Kalau pemotongan terjadi di ekor urutan, fitur dari N event pertama bersifat invarian → train dan test sebanding tanpa file 477 MB. Harus diperiksa dulu apakah pemotongannya memang di ekor.

**#5 CatBoost ordered TE.** Menguji apakah +0,06 milik "info entitas" atau milik implementasi TE kami; kalau CatBoost ikut melompat, keyakinan transfer ke test naik.

**#7 NN + entitas.** NN kita kalah (0,4889) sebagian karena tidak bisa memakai ID high-cardinality — persis informasi yang sekarang terbukti bernilai +0,06. NN yang naik ke ~0,55 akan berbeda profil error dan layak di-blend lintas famili.

**Yang jangan diulang:** sapuan kapasitas (E4 cap 1000, E7a `num_leaves` 255), smoothing m lain (E1c), TE hub×bulan / courier×bulan (E3), blend tanpa TE, dan menaikkan ambang setelah melihat hasil.

---

## 10. Yang tidak diperiksa + risiko

**Tidak diperiksa:**

1. **4 fold sisanya** — hanya fold 0 yang dijalankan ulang; angka 0,57909 diambil dari `final_candidates.csv`.
2. **XGB dan blend** — tidak ada npz/artefak, jadi 0,58258 dan 0,58326 tidak terverifikasi.
3. **`scan_events` train utuh** (±477 MB) — tidak tersedia; klaim "+0,0024 dari LOO scan kurir" di E2b tidak bisa diuji.
4. **Berkas provenance** (`decision_log.md`, `scripts_task1.zip`, `fase11_candidates.csv`) — tidak disertakan opus.
5. **Perilaku LB** — tidak ada submit baru; tidak ada bukti bahwa 0,579 akan bertahan di LB.

**Risiko:**

- **Risiko terbesar: transfer OOF→LB.** Gap historis −0,0167 pada jalur tanpa TE; dengan TE yang bergantung pada riwayat entitas, gap bisa **lebih besar** kalau test lebih jauh ke depan. Tanpa #2, angka 0,579 tidak bisa dipakai untuk memprediksi LB.
- **Provenance tidak lengkap**: sel Fase 11 tidak dieksekusi, dan berkas kiriman (115 fitur) ≠ berkas yang ditulis notebook (133 fitur, nama lain). Ada kemungkinan kandidat ini hasil run manual yang tidak tercatat; kalau mau direproduksi persis, minta `decision_log.md` + `scripts_task1.zip` + npz `lgbm11`/`xgb11`.
- **F1 0,58209 (F1) vs 0,57909 (R1)**: keduanya 115 fitur tanpa scan, selisih 0,003 tanpa catatan — kemungkinan perbedaan seed/urutan fitur. Tidak material untuk keputusan, tapi mengurangi ketertelusuran.
- **Kuota submit 3/hari** (reset ±07.00 WIB). Memakai satu jatah untuk kandidat ini wajar; memakai dua (kandidat + blend) adalah hedge gratis karena hanya satu yang dipilih untuk penilaian akhir.

---

## 11. Cara mereproduksi

```bash
export PYTHONIOENCODING=utf-8

# fold 0 Fase 11 (~4 menit)  -> _audit_fold0_result.json
python -u nested-te-audit/_audit_fold0.py 2>&1 | tee nested-te-audit/_audit_fold0.log

# rutin scaling pada npz repo (~1 menit) -> _audit_scale_repro_result.json
python -u nested-te-audit/_audit_scale_repro.py
```

Hasil tercatat:

- `_audit_fold0_result.json` → `macro_f1_argmax 0.572545169638098`, `best_iter 400`, `detik_fit 231.7`, self-check TE True/True
- `_audit_scale_repro_result.json` → `honest_fold_mean 0.5165646337558736`, `selisih -4.412636922523916e-11`

---

## 12. Lampiran: parameter Fase 11

**TE (bersarang, m = smoothing):** customer_id 2,0 · courier_id 10,0 · hub_id 50,0
**Agregat LOO (13 kolom, tanpa label):** 9 untuk pelanggan, 4 untuk kurir
**LGBM:** lr 0,12 · num_leaves 127 · max_bin 127 · min_child_samples 100 · feature_fraction 0,6 · bagging 0,9/1 · reg_lambda 1,0 · n_estimators 400 · early stopping 40 · class_weight cap 3,0 · seed 42
**Matriks fold 0:** A (994.893 × 170), B (248.724 × 170), ~677 MB
**Artefak acuan repo:** `artifacts/folds.csv` (sha `4d6dd7c9bb7bb57b…`), `features_train.parquet` (1.243.617 × 136), `features_test.parquet` (362.245 × 134), `oof/lgbm_oof.npz`, `oof/xgb_oof.npz`, `submission_final.csv`
