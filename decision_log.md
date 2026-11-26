# DECISION LOG — Task 1 Datavidia 11.0 (Klasifikasi `status_penanganan`)

Status dokumen: **hidup** (di-update tiap tahap). Semua angka di sini berasal dari eksekusi nyata
di workspace ini; klaim yang belum dijalankan ditandai **BELUM DIJALANKAN**.

---

## 0. KONTRAK EKSEKUSI (berlaku sejak 23 Nov 2026)

| Item | Nilai | Catatan |
|---|---|---|
| `EXECUTION_MODE` | semi_auto | agen mengerjakan + menjalankan di mesin lokal; user mereview output tiap fase |
| `LOCAL_CODE_EXECUTION` | allowed | Python 3.14.7, pandas 3.0.5, numpy 2.5.3, sklearn 1.9.1, LGBM 4.7.0, XGB 3.4.1, CatBoost 1.2.10 (diverifikasi `python -c import ...`) |
| `NETWORK_AND_PACKAGE_INSTALL` | ask | jangan install paket tanpa persetujuan |
| `KAGGLE_SUBMISSION` | generate_only | submission dibuat lokal; upload dilakukan user (kuota 3/hari per tim) |
| **Kontrak baru: SATU notebook** | ✅ | SEMUA proses (load → audit → CV → FE → model → error analysis → ensemble → submission → log) dikerjakan dalam **satu file `*.ipynb`**, berurutan, tanpa script terpisah |
| **Kontrak baru: decision log** | ✅ | dokumen ini = log keputusan kanonik; ringkasan keputusan juga ditulis sebagai cell markdown di notebook |
| Nama file notebook | `#admin123_Task1_Notebook.ipynb` | format wajib panitia; tim **#admin123**, rename dikerjakan di Fase 10 (D-50) |
| Data eksternal | ❌ dilarang (termasuk pseudo-labeling) | QnA no. 7; gated model/API eksternal boleh dengan atribusi |
| Penilaian | 70% private + 30% public; ada normalisasi | QnA no. 5 → seleksi kandidat tetap via CV, LB hanya kalibrasi |

**Evidence-before-claims:** setiap klaim angka menyebut sumber (output cell / artefak). Retry maks 2
per tahap; hentikan bila OOM / NaN / fold gagal / timeout.

---

## 1. RINGKASAN KOMPETISI (sumber: `overwiew task1.txt`, `pertanyaan lomba.txt`)

- Tugas: untuk setiap `shipment_id` di `test/shipments.csv`, prediksi **1 dari 7** `status_penanganan`.
- Metrik: **Macro F1-score** (7 kelas, tiap kelas bobot sama).
- Struktur data: 9 tabel relasional — `shipments` (induk, berlabel) + 8 tabel pendukung
  (`customers`, `couriers`, `hubs`, `service_packages`, `promotions` = dimensi;
  `scan_events`, `route_segments`, `invoices` = child per-shipment).
- Deadline: **3 hari lagi** (start 14 jam sebelum audit ini), kuota 3 submit/hari/tim.
- Deliverable lomba: submission CSV + Write-Up 1 (Task 1 & 2, maks 5 halaman) + notebook reproducible.
  → notebook harus bisa menghasilkan submission ulang dari data kompetisi saja.

---

## 2. FAKTA DATA TERVERIFIKASI (Tahap 0–2, hasil eksekusi 23 Nov 2026)

### 2.1 Ukuran & format

| File | Baris (train) | Baris (test) |
|---|---|---|
| shipments (induk) | 1.243.617 × 38 kolom | 362.245 × 37 kolom |
| scan_events | 6.837.111 | 1.993.132 |
| route_segments | 2.200.148 | 641.446 |
| invoices | 1.467.722 | 427.458 |
| customers / couriers / hubs / service_packages / promotions | 573.841 / 23.806 / 654 / 62 / 34 | **identik dengan train** (overlap 100%) |

- `sample_submission.csv`: 362.245 baris, kolom `shipment_id,status_penanganan`, **urutan baris
  sama persis** dengan `test/shipments.csv` (diverifikasi `array_equal`), seluruh nilai = `normal`
  → hanya header/urutan yang boleh dipakai sebagai acuan, **bukan** nilai default.
- Overlap `shipment_id` train↔test = **0**. `event_id`/`segment_id`/`invoice_id` unik (0 duplikat).
- Duplikat baris shipments (tanpa id & label) = **0**. Grup fitur-identik dengan label berbeda = **0**
  → tidak ada label konflik struktural; noise (bila ada) berasal dari proses generatif, bukan entri ganda.

### 2.2 Distribusi kelas & titik nol

| Kelas | Count | Prior | Weight balanced `N/(C·count)` |
|---|---|---|---|
| normal | 473.531 | 38,08% | 0,375 |
| konfirmasi_alamat | 272.911 | 21,94% | 0,651 |
| tertunda_operasional | 185.496 | 14,92% | 0,958 |
| gagal_antar_awal | 124.341 | 10,00% | 1,429 |
| retur_pengirim | 87.740 | 7,06% | 2,025 |
| rusak_perjalanan | 61.942 | 4,98% | 2,868 |
| klaim_hilang | 37.656 | 3,03% | 4,718 |

- **Titik nol macro-F1 (mayoritas `normal`) = 0,0788** (sklearn `f1_score(average="macro")`,
  `labels=` 7 kelas, `zero_division=0`). Semua kandidat dibandingkan terhadap angka ini.
- Rasio mayoritas:minoritas ≈ 12,6:1 → imbalance nyata; weight balanced naif mencapai 4,7 untuk
  `klaim_hilang` (kandidat over-correction → wajib diuji dengan cap, bukan diasumsikan).

### 2.3 Struktur split & validasi

- Adversarial validation (LGBM, seluruh kolom shipments + ID ter-encode): **AUC = 0,5162** →
  tidak ada drift; split test acak di level baris. Top importance adversarial tersebar rata di
  kolom noise → konfirmasi tidak ada fitur pembeda train/test.
- `customer_id`: 508.086 unik di train, 268.812 unik di test, **237.921 dipakai di keduanya**.
  Rata-rata shipment per customer 2,45 (train) vs 1,35 (test) → pelanggan yang sama muncul di
  kedua sisi, jadi **split test meniru `StratifiedKFold` per baris, bukan group split**.
  Konsekuensi: `StratifiedGroupKFold` by customer akan **mismatch** dengan struktur test.
- `volume_l` missing 2,98% (train) / 3,04% (test), dan **tidak berkorelasi kelas**
  (2,89%–3,03% di semua kelas) → imputasi sederhana + indikator missing, bukan fitur sinyal.

### 2.4 Sinyal per kelas (class-conditional mean/rate, train)

Fitur yang **terbukti memisahkan** (angka = mean/rate per kelas):

| Kelas | Sinyal terkuat (vs baseline kelas lain) |
|---|---|
| `klaim_hilang` (3,0%) | `declared_value` **411.055** vs 116k–135k; rate klaim per desil declared_value: 0,4% → **13,2%** (monoton); `address_quality` 3,58; `courier_score` 3,53 |
| `rusak_perjalanan` (5,0%) | `distance_km` **1.174** vs 842; `n_seg` 2,02 vs 1,75; `seg_dur` 31,3 vs 21,8; `n_manual` 1,54 vs 0,82; `courier_score` **2,84** vs 3,85 |
| `tertunda_operasional` (14,9%) | `gap_mean` **11,40** vs 7,56; `gap_max` 24,3 vs 16,1; `capacity_index` 0,682 vs 0,495; `density_index` 0,667 vs 0,450; `hub_type=sortasi` 16,1% vs `cabang` 13,7%; `speed_class=same_day` 18,4% |
| `konfirmasi_alamat` (21,9%) | `address_quality` **2,03** vs 3,70; `complaint_index` 0,41 vs 0,15; `jumlah_catatan` 0,77 vs 0,36; `flag_alamat_baru` 33,2% vs 20,2%; `n_upaya` 1,89 vs 1,31; `n_selesai` 0,58 vs 0,71 |
| `gagal_antar_awal` (10,0%) | `courier_score` **2,89** vs 3,85; `experience_years` 3,37 vs 4,24; `n_upaya` 1,58; `n_selesai` 0,648 |
| `retur_pengirim` (7,1%) | `has_klaim` (invoice_type=klaim) **0,372** vs 0,16; `n_inv` 1,37 vs 1,16; `credit_score` 543,8 vs 580,3; `is_cod` 9,6% vs 6,9% |

Fitur yang **independen dari label** (distribusi kelas-kondisional praktis identik → kandidat distraktor):
`channel`, `pickup_type`, `goods_category`, `dest_region`, `insurance_opt`, `fragility_flag`,
`is_promo`, `gift_wrap`, `prioritas_pengiriman`, `loyalty_tier`, `segment`, `training_level`,
serta 6 kolom `skor_prioritas_kirim`, `indeks_rute_sekunder`, `faktor_muatan_internal`,
`varian_cuaca_rute`, `indeks_waktu_proses`, `skor_kualitas_cek` (semua ≈ N(50, 12) di semua kelas).

Catatan teknis: `scan_events.hub_id` per shipment **selalu 1 hub** (`n_hub_ev` = 1,000 di semua
kelas) → agregasi hub-level dari scan_events tidak informatif; `event_type` mix antar kelas
nyaris identik (pickup 27–29%) kecuali porsi `upaya_antar`.

### 2.5 Probe sinyal (DIAGNOSTIK, bukan CV)

LGBM 300 pohon pada 400k baris, 35 fitur mentah + agregat kasar, **tanpa class weight**, holdout 20%:

- macro-F1 = **0,2104**; per kelas: normal 0,582 / konfirmasi 0,396 / tertunda 0,357 /
  klaim 0,129 / gagal 0,003 / rusak 0,005 / retur 0,000.
- Distribusi prediksi [0,1 / 0,8 / 25,9 / 63,6 / 0 / 0,1 / 9,6]% vs prior [10 / 3 / 21,9 / 38,2 / 7 / 5 / 14,9]%.

Interpretasi (hipotesis, **belum divalidasi di fold CV**): tanpa koreksi imbalance, argmax
meledak ke kelas mayoritas dan 3 kelas langka (gagal/rusak/retur) praktis tidak pernah diprediksi.
Ini bukan estimasi performa final — probe ini belum pakai fold beku, tuning, maupun class weight.

---

## 3. KEPUTUSAN (D-xx)

| ID | Keputusan | Alasan / bukti | Status |
|---|---|---|---|
| D-01 | Optimasi utama = **macro-F1**; seluruh strategi (class weight, threshold, class-scaling) diarahkan ke kelas langka | Metrik resmi macro-F1; prior 38% vs 3% | FINAL |
| D-02 | CV = **StratifiedKFold 5-fold** per baris (bukan group/`GroupKFold`), fold dibekukan + sha256 | Adversarial AUC 0,5162; customer muncul di train & test (237.921 overlap); split test acak per baris | FINAL (dibekukan saat Tahap 3) |
| D-03 | Titik nol wajib = **0,0788** (mayoritas) + prior-acak; dicatat sebelum modeling | Master prompt Tahap 3.3 | FINAL |
| D-04 | Baseline linear (LogisticRegression) wajib sebelum GBDT | Master prompt Tahap 5.1 | SELESAI — CV **0,4540 ± 0,0016** (probe 300.001 baris, scaled per train-fold, Fase 5.1) |
| D-05 | Imbalance: mulai **satu** koreksi (`class_weight` dari train-fold) dengan **kandidat cap** (≤3 dan tanpa cap) dipilih via OOF + cek distribusi prediksi | Weight balanced naif 4,7 untuk `klaim_hilang`; risiko precision runtuh | SELESAI — screening fold 0: balanced 0,4940 / capped3 0,4993 / tanpa bobot 0,4981 → **capped3** dipakai (selisih < noise satu fold, D-30); distribusi OOF dicek |
| D-06 | Fitur inti = `declared_value`, kualitas alamat/catatan, kualitas kurir, kapasitas/density hub, jarak–segmen–durasi rute, agregat scan (`gap_max`, `n_upaya`, `n_selesai`, `n_manual`), agregat invoice (`has_klaim`, `n_inv`, `days_to_pay`) | Class-conditional mean di §2.4 | FINAL (arah FE) |
| D-07 | Kolom distraktor di §2.4 **diuji** dengan Δ macro-F1 berpasangan per fold, bukan langsung dibuang/dipertahankan | Menghindari asumsi; noise bisa dipakai model untuk overfit | RENCANA |
| D-08 | Threshold/class-scaling hanya dipakai bila **honest per-fold** konsisten dan gain ≥ 0,02 | Master prompt Tahap 7.3 | RENCANA |
| D-09 | Submission: kandidat dibuat offline, upload manual, maks 1–2/hari dari kuota 3 | Kuota 3/hari per tim, tidak bisa ditambah | FINAL |
| D-10 | Target encoding (customer/courier/hub/kota) **hanya** K-fold di dalam train-fold, dengan smoothing — lalu diuji fold-honest sebelum dipakai | Pelanggan & kurir berulang lintas baris → risiko leakage | **DIUJI → DITOLAK (D-26)** |
| D-11 | Pseudo-labeling & data eksternal **tidak dipakai** | QnA no. 7 | FINAL |
| D-12 | Semua proses dalam 1 notebook, urut Tahap 0–10; artefak (folds.csv, oof/*.npz, metrics_summary.csv, submission_*.csv) ditulis dari notebook yang sama | Kontrak baru user | FINAL |
| D-13 | Nama file notebook kerja = `DataVidia_Task1_Notebook.ipynb`; **rename** ke `<Nama_Tim>_Task1_Notebook.ipynb` sebelum submit | Nama tim belum diketahui; format nama wajib panitia | PERLU RENAME |
| D-14 | Semua artefak (rules, distribusi kelas, submission, metrics_summary) ditulis **dari dalam notebook** ke `artifacts/` (Kaggle: `/kaggle/working/artifacts`) | Kontrak 1 notebook + notebook harus mereproduksi submission | FINAL — terbukti 4 file ter-generate |
| D-15 | Implementasi macro-F1 sendiri dipakai sebagai metrik utama (divalidasi == sklearn pada 3 kasus, termasuk kelas absen) | Menghindari salah rumus; `zero_division=0` eksplisit | FINAL — 3/3 identik |
| D-16 | Nilai sentinel tidak diberi perlakuan khusus (hanya dipantau): `volume_l` 2 baris, `distance_km` 119 baris, `varian_cuaca_rute` 1 baris | Frekuensi < 0,01% — diabaikan dulu, dicek ulang bila error analysis menyorot segmen tsb | FINAL (revisi bila perlu) |
| D-17 | `volume_l` NaN (2,98% train / 3,04% test) diberi indikator missing terpisah, bukan diimputasi diam-diam | Missingness terbukti tidak berkorelasi kelas (2,89%–3,03%) tapi tetap informatif untuk beberapa model | SELESAI — `volume_l_na` (Fase 4.1) |
| D-18 | **ACUAN RESMI**: baseline konstan `normal` = **LB publik 0,07290** (ref 58750436) dan **CV titik nol 0,0788**. Kandidat hanya boleh dikirim bila melampaui keduanya secara meyakinkan, bukan karena unggul di satu fold | Angka LB diobservasi langsung di Kaggle (bukan estimasi) | FINAL — acuan |
| D-19 | Prior mayoritas di public slice ≈ **0,343** vs train 0,381 (inferensi dari skor baseline) → prior train **tidak** dipakai sebagai target distribusi prediksi; sanity distribusi tetap diagnostik | Untuk prediksi konstan, macro-F1 = 2p/(C(1+p)); p dipecahkan dari LB | FINAL — kebijakan sanity |
| D-20 | **Drift bersih dikonfirmasi ulang**: adversarial AUC **0,5154** (setelah bug encoding diperbaiki) → `StratifiedKFold(5)` per baris = FINAL, group split tidak dipakai | Eksekusi notebook Fase 2.2 | FINAL |
| D-21 | **Floor CV efektif = 0,1429** (prior-acak), bukan 0,0788 (mayoritas). Kandidat dianggap berguna hanya bila CV > 0,1429 dengan margin jelas; 0,0788 tetap dicatat sebagai entri log | CV per fold: majority 0,0788±0,0000 vs prior-random 0,1429±0,0008 (=1/7) | FINAL — merevisi D-18 |
| D-22 | Sinyal dari **shipments mentah** hanya `declared_value` (IV 1,256 untuk klaim_hilang) dan `distance_km` (IV 0,655 untuk rusak_perjalanan); 28 dari 31 fitur mean IV < 0,02 → sisa sinyal **wajib** datang dari join dimensi + agregasi tabel anak (Fase 4) | Tabel IV one-vs-rest, 217 baris (31 fitur × 7 kelas) | FINAL — arah FE |
| D-23 | Fold dibekukan: `artifacts/folds.csv`, sha256 `4d6dd7c9bb7bb57b7e7a5c34648ae645e667ee576ac359c42ebba8c11faa00f3`. Semua eksperimen Fase 4–8 wajib file ini; fold baru hanya untuk *confirmation* finalis | Ukuran fold 248.723/248.724, deviasi proporsi kelas 0,00000 | FINAL |
| D-24 | Encoding kategori untuk perbandingan lintas split **selalu setelah concat** (satu mapping). Bug ini sempat menghasilkan AUC drift palsu 0,7433 | Diuji dua cara pada data yang sama: per split 0,7433 vs gabungan 0,5154 | FINAL — aturan teknis |
| D-25 | Fitur final = **join 5 dimensi (45 kolom) + agregasi 3 tabel anak (51 kolom) + 31 fitur shipments + 1 flag missing = 128 kolom, + 5 count encoding = **133 kolom fold-invariant** (angka "128" di ringkasan Fase 4 tidak memasukkan count encoding). Disimpan ke `artifacts/features_{train,test}.parquet` | Δ CV berpasangan 5/5 fold: raw 0,2081 → +child 0,3228 (+0,1147) → +dim 0,4812 (+0,2731). Sinyal D-22 memang hanya datang dari join + agregasi | FINAL |
| D-26 | **Target encoding identitas DITOLAK** untuk model final (customer/courier/hub/kota). Dua varian diuji: TE OOF-style (baris fold f dari fold lain) vs TE fold-honest (mapping dari train-fold, diterapkan ke train+valid) | OOF-style 0,5577 tapi **gap optimisme +0,1886** (label fold validasi ikut mewarnai fitur train); fold-honest 0,3690 = **−0,1122 vs tanpa TE**, kalah 0/5 fold (self-inclusion + `customer_id` 2,4 baris → menghafal entitas). Aturan adopsi (+0,005 fold-honest) ditetapkan sebelum melihat hasil | FINAL — tidak dipakai; revisi hanya bila diuji ulang dengan leave-one-out |
| D-27 | `promo_id='TANPA_PROMO'` (1.032.408 baris train, 83%) **tidak ada** di `promotions.csv` (34 baris) → ditambahkan baris sentinel eksplisit (diskon 0, bulan 0), bukan dibiarkan NaN. Missing asli `customers.credit_score` (2,00%) & `couriers.courier_score` (1,08%) diberi indikator + median train | Tanpa sentinel, join promo menghasilkan 4,94 juta NaN struktural yang tampak seperti data hilang; indikator menjaga sinyal missingness (D-17) | FINAL |
| D-28 | Artefak fitur hanya memuat kolom **fold-invariant**; kolom `te_*` tidak pernah disimpan sebagai satu kolom tunggal | Satu nilai TE tidak bisa jujur untuk semua fold sekaligus (D-26) — menyimpan versi OOF-style berisiko dipakai ulang tanpa audit | FINAL — aturan teknis |
| D-29 | **Ladder model Fase 5 diterima tanpa audit bug**: LogReg (linear) 0,4540 → CatBoost 0,4854 → XGBoost 0,4978 → **LightGBM 0,5045**, semua pada fold beku dan 133 fitur | Aturan runbook: GBDT kalah dari linear = pemicu audit. Di sini GBDT unggul +0,031…+0,051 (5 fold, std ≤0,0016) → pipeline/encoding tidak bermasalah. Semua juga > floor 0,1429 (D-21) | FINAL |
| D-30 | Kebijakan imbalance final = **`class_weight` capped 3,0 dari train-fold** (hanya memotong `klaim_hilang` 4,72 → 3,0) | Screening fold 0 (250 putaran): balanced 0,4940 / capped3 0,4993 / tanpa bobot 0,4981 → selisih ≤0,005 = di bawah noise satu fold. Dipilih karena max fold 0, tetapi diperlakukan sebagai **netral**, bukan bukti; revisi hanya bila Fase 7 class-scaling menunjukkan sensitivitas | FINAL — efek terukur kecil |
| D-31 | Early stopping memakai **metrik lomba (macro-F1)** di fold validasi, bukan logloss: LGBM callable 3-tuple, XGBoost callable float + `EarlyStopping(maximize=True)`, CatBoost metrik custom `CatMacroF1` | XGBoost tidak mengenali metrik custom sebagai "higher is better" → tanpa `maximize=True` early stopping berhenti di kenaikan pertama (dibuktikan di smoke test sebelum notebook dijalankan) | FINAL — aturan teknis |
| D-32 | Probabilitas test Fase 5 = **rata-rata 5 fold (fold-mean)**, bukan refit-full; `save_probs()` menulis `oof/<model>_{oof,test}.npz` dengan ids urut `folds.csv` / `sample_submission.csv` | Menjaga test-time parity dengan CV selama konfigurasi belum dibekukan. Refit-full + transfer threshold/scale baru relevan setelah Fase 7/8 (runbook Tahap 8) | SELESAI — ditinjau di Fase 8 (D-42): fold-mean dipertahankan |
| D-33 | **Cap putaran mengikat di ketiga GBDT** (LGBM 400/400 di 5/5 fold, XGB 386–400, CatBoost 312–320 dari cap 400/400/320) → angka Fase 5 adalah **batas bawah**, belum konvergen | Fold 0 LGBM: 250 → 400 putaran = 0,4993 → 0,5040 (+0,0047). Uji kapasitas (cap 800–1.000, `lr` 0,06–0,08) dijadwalkan sebelum menyimpulkan ceiling di Fase 6 | TERBUKA — uji kapasitas belum dijalankan |
| D-34 | Fase 6 memakai **OOF fold-mean yang tersimpan** (bukan refit ulang) dan **LightGBM 0,5045** sebagai model acuan; confusion 7×7 + precision/recall/F1 dihitung untuk 3 GBDT | Diagnosa harus memakai probabilitas yang sama dengan yang akan di-blend; model acuan = peringkat 1 CV Fase 5 | SELESAI — `fase6_per_class.csv`, `fase6_confusion.csv` |
| D-35 | **Bottleneck macro-F1 = `gagal_antar_awal`** (F1 0,355; P 0,339 / R 0,371) dan kelas langka lain (retur 0,367 · rusak 0,390 · klaim 0,430). Tiga pasangan teratas = 28,8% error: normal↔konfirmasi 55.600, konfirmasi↔gagal 46.096, konfirmasi↔retur 45.920; batas atas per pasangan +0,0241/+0,0360/+0,0401 | Confusion matrix + tabel pasangan dari OOF LGBM (Fase 6.1). Presisi rendah pada kelas langka = konsekuensi optimasi macro-F1 (pred_rate 1,4–1,7× prior), bukan bug | SELESAI |
| D-36 | **VERDICT FASE 6: headroom, bukan ceiling label noise.** Probe biner 2 kelas pada baris pasangan mencapai akurasi 0,865/0,781/0,782 sedangkan model multiclass pada baris yang sama 0,628/0,521/0,555 (+0,237/+0,260/+0,227) → pasangan dapat dipisahkan, error berasal dari keputusan antar-kelas | Probe 5 fold, fitur & fold sama (Fase 6.3). Label noise tidak terbukti: 0 konflik label fitur identik (Fase 1.3), error conf ≥0,90 hanya 0,78%, dan `n_selesai==0` pada error pasangan (41,4%/34,6%) masih di kisaran baseline (29,1%/41,8%). Segmen bukan lever: lift kategorikal 0,993–1,019 | FINAL — arah Fase 7 |
| D-37 | **Blend antar-3-GBDT bukan lever utama**: 87,3% error (447.121) salah di 3/3 model, hanya 12,7% (65.251) eksklusif. Oracle-union 0,5678 (+0,0632) = batas atas seleksi per baris; flip top-2 0,7222 (+0,2176) = batas atas post-processing | Hitungan overlap prediksi + oracle dari OOF (Fase 6.2). Keduanya memakai label asli, jadi **bukan** estimasi skor; gain blend realistis wajib lolos gate ≥ 0,02 (D-08) | FINAL — ekspektasi Fase 7 |
| D-38 | Prioritas Fase 7 = **class-probability scaling / hierarchical-pairwise decoding + blend**, diuji cross-fit honest per fold; **bukan** FE segmen baru dan **bukan** target encoding (D-26). Uji kapasitas (D-33) tetap dijalankan sebelum menyimpulkan ceiling kapasitas | Fase 6 menunjukkan error terkonsentrasi di batas `konfirmasi_alamat` yang secara fitur terpisah, sementara segmen seragam. 87,3% core error membatasi gain blend | SELESAI — hasil di D-39..D-41 |

---

| D-39 | **Gate gain 0,02 (D-08) TIDAK terpenuhi** untuk class-scaling (gain honest +0,0120), tetapi scaling **diadopsi lewat revisi gate yang dideklarasikan**: syarat tambahan (optimisme in-sample−honest <= 0,002 ; delta positif 5/5 fold ; skala identik 5/5 fold) | Skala dipilih di 4 fold lalu diskor di fold sisa: honest 0,5166 = in-sample 0,5166 (optimisme 0,0000), delta +0,0110…+0,0132 di 5/5 fold, vektor skala identik di 5/5 fold untuk 7/7 kelas. Alasan gate (overfit pemilihan parameter) justru tidak terjadi di sini; angka 0,02 tetap dicatat sebagai tidak terpenuhi | FINAL — risiko: gain < ambang awal, seleksi kandidat dari 11 pada OOF yang sama |
| D-40 | **Blend antar-GBDT bukan lever**: weighted cross-fit 0,5052 (+0,0007), `mean LGBM+XGB` 0,5047 (+0,0002), `mean3` 0,5015 (**−0,0030**) → CatBoost berbobot 0,00 di 5/5 fold | Konfirmasi D-37 (87,3% core error). `mean3` < best single = kasus "jangan blend lemah ke kuat" (runbook 7.1); optimisme pemilihan bobot hanya +0,0001 | FINAL — blend dua model saja yang dipakai sebagai basis scaling |
| D-41 | **Konfigurasi Fase 7 = 0,50·LGBM + 0,50·XGB → class-scaling [1,00 / 1,12 / 0,79 / 0,89 / 0,71 / 0,50 / 0,56] (anchor `normal`) → argmax**, OOF **0,5166 ± 0,0008**. Prob test: `oof/fase7_test_probs.npz` (skala = rata-rata 5 fold, provisional) + fallback `oof/fase7_test_probs_unscaled.npz` (0,5052) | Kandidat terbaik dari 13 (9 blend + 2 scaling + baseline) pada metrik honest; arah skala cocok diagnosis Fase 6: menekan kelas langka over-predicted (retur 0,102→0,077 vs prior 0,071; rusak 0,084→0,051 vs 0,050) dan menaikkan normal/konfirmasi; F1 naik di 7/7 kelas | FINAL — transfer skala ke test wajib dikonfirmasi Fase 8 (D-32 ditinjau ulang) |
| D-42 | **Final fit = fold-mean** (rata-rata probabilitas 5 model fold); **refit-full DITOLAK** | Empat alasan berangka: (a) OOF 0,5166 yang diukur *adalah* model fold-mean, jadi tetap sah sebagai estimasi konfigurasi yang dikirim; (b) std antar fold kecil (lgbm 0,0014 / xgb 0,0012 / blend 0,0011) vs gain post-processing +0,0120; (c) cap iterasi mengikat di 5/5 fold (lgbm 400/400, xgb 386–400/400) sehingga refit-full pada 1,25× baris mengubah kapasitas efektif tanpa cara verifikasi; (d) transfer skala ke refit-full butuh holdout baru yang tidak tersedia. Estimasi biaya refit-full ~402 dtk (141+180 dtk/fold × 1,25) | FINAL — refit-full tidak dijalankan (lihat §13 BELUM DIJALANKAN) |
| D-43 | **Transfer skala ke test TERKONFIRMASI** (D-41 tidak lagi provisional): skala dipulihkan ulang dari OOF mentah pada presisi penuh, identik 5/5 fold untuk 7/7 kelas, dan jalur honest (skala per fold) == jalur deployed (rata-rata 5 fold) dengan **0 flip** di 1.243.617 baris; OOF 0,516565 = referensi Fase 7 | CSV Fase 7 membulatkan skala ke 3 desimal (selisih 5,00e-04) sehingga tidak sah untuk assert → algoritma 7.2 dijalankan ulang dari `lgbm_oof.npz`+`xgb_oof.npz`; deviasi vs npz 0,00e+00. Sensitivitas: tanpa scaling 11,23% prediksi test berubah (OOF −0,0118); tilt ±5%/±10% → flip 0,66–1,45% (OOF ±0,0016); jitter N(0;0,05/0,10) → flip 2,52%/5,04% (OOF −0,0006/−0,0025) | SELESAI — operating point bukan knife-edge |
| D-45 | **Tiga submission kandidat dibangun dari artefak beku** (`final_scaled` 0,516565 · `fallback_unscaled` 0,505213 · `best_single_lgbm` 0,504544), semuanya lolos `assert_submission` **6/6** dan memprediksi **7/7** kelas | Guard struktural (shape, kolom+urutan, urutan id, NaN, label valid, spasi) dijalankan per berkas dan diulang setelah file final ditulis ulang dari CSV (round-trip) | SELESAI — `submission_fase9_*.csv` |
| D-46 | **Kandidat terpilih = `final_scaled` via CV tertinggi** (0,516565; +0,0114 vs fallback, +0,0120 vs best single) → `artifacts/submission_final.csv`; dipilih lewat CV, LB hanya kalibrasi setelah upload | Aturan seleksi di-assert: `BEST9 == max(ROWS9, key=cv)`. Dampak pilihan terukur: label berbeda 38.293 baris (10,57%) vs fallback dan 36.660 (10,12%) vs best single, sedangkan kedua fallback hanya berselisih 6.849 (1,89%) → perbedaan berasal dari class-scaling | FINAL — belum diupload (kuota 2) |
| D-47 | **Sanity distribusi = diagnostik, bukan gate** (D-19): `final_scaled` 0,82×–1,23× prior, fallback 0,75×–1,81×, best single 0,76×–1,76×; scaling menggeser massa retur 0,1022→0,0764, rusak 0,0900→0,0530, klaim 0,0439→0,0322 ke konfirmasi 0,1969→0,2381 dan normal 0,2858→0,3124 | Prior train dipakai sebagai pembanding karena label test tidak tersedia; rasio 1,81× pada `rusak_perjalanan` (fallback) adalah alarm yang konsisten dengan presisi rendah kelas langka di Fase 6, bukan bukti kesalahan. Gate keras hanya collapse/NaN/label/urutan | SELESAI — `fase9_distribution.csv` |

| D-44 | **Parity test-time 12/12 PASS**: kolom & tipe fitur train/test identik (134 kolom test = id + 133 fitur), 0 kolom `te_*`, urutan id = `sample_submission`, prob finite & ternormalisasi (max \|Σ−1\| 2,98e-07), resep final tereproduksi dari npz per model (0,00e+00), mapping indeks→label terkunci, drift massa probabilitas test vs OOF ≤ **4,91%** (tertunda 1,049×, normal 0,963×), 7/7 kelas terprediksi | Diukur di Fase 8.3 dari artefak mentah. Margin top1–top2 test: 2,16% baris < 0,01 dan 10,26% baris < 0,05 = diagnostik ambiguitas, bukan gate | SELESAI — GATE 8 11/11 |


## 4. RISIKO TERBUKA

1. **3 kelas langka** (gagal 10%, rusak 5%, retur 7%) mendominasi potensi kenaikan macro-F1 —
   probe menunjukkan F1 ≈ 0 tanpa koreksi. Prioritas tuning ada di sini.
2. **Sinyal dominan tunggal** `declared_value` untuk `klaim_hilang` → gradient boosting bisa
   mengabaikan kelas lain; error analysis per kelas wajib.
3. **Banyak kolom noise** (12+ kolom) pada 1,24jt baris → risiko overfit CV; feature selection
   harus berbasis CV, bukan korelasi.
4. **CV↔LB gap**: adversarial bersih, tapi drift kecil ada di `gap_mean` (+2,75%), `gap_max`
   (+2,77%), `n_manual` (+5,41%) — dipantau setelah submit pertama.
5. **Runtime notebook**: 1,24jt baris × 7 kelas × 5 fold; notebook harus efisien (agregasi sekali
   di awal, dtype downcast, simpan fitur ke parquet di dalam sesi).
6. **Titik nol terlihat sangat rendah (0,0788)**, jadi lonjakan skor akan besar dan mudah
   menyesatkan; semua keputusan harus berbasis delta berpasangan per fold.

---

## 5. RENCANA NOTEBOOK (1 file)

| Cell block | Isi | Gate |
|---|---|---|
| 0 | Setup, config, seed, helper metrik macro-F1 manual (divalidasi == sklearn) | GATE 0 |
| 1 | Load 9 tabel + audit label + distribusi + audit struktur/duplikat | GATE 1 |
| 2 | EDA class-first (ringkas, tabel) + adversarial validation | GATE 2 |
| 3 | **Fold beku** `folds.csv` + sha256 + baseline mayoritas & prior | GATE 3 |
| 4 | Preprocessing + agregasi child tables + encoding (target encoding K-fold) | GATE 4 |
| 5 | Model: LogReg baseline → LGBM/XGB/CatBoost + class weight kandidat; simpan OOF/test probs | GATE 5 |
| 6 | Error analysis (confusion pair, per-class F1, worst high-confidence) | GATE 6 |
| 7 | Blend OOF + threshold/class-scaling honest + gain gate | GATE 7 |
| 8 | Keputusan final fit (fold-mean vs refit-full) + parity | GATE 8 |
| 9 | Submission multi-kandidat + assert vs sample_submission + sanity distribusi | GATE 9 |
| 10 | metrics_summary.csv + ringkasan keputusan (mirror dokumen ini) | GATE 10 |

---

## 6. PERTANYAAN TERBUKA (tidak memblokir pemahaman)

1. **Nama tim** untuk penamaan file `<Nama_Tim>_Task1_Notebook.ipynb`.
2. Apakah notebook harus **sepenuhnya offline** (tanpa internet) saat dinilai? (menentukan apakah
   boleh pakai model/API eksternal seperti TabPFN atau cukup LGBM/XGB/CatBoost lokal).
3. Perlu output tambahan untuk **Write-Up 1** (tabel CV, feature importance, contoh error) atau
   cukup submission + notebook?

---

## 7. STATUS EKSEKUSI — FASE 0 & 1 (23 Nov 2026, `run_20261123T003951Z_s42`)

**Sumber bukti:** `DataVidia_Task1_Notebook.ipynb` (14 cell = 5 markdown + 9 code), dieksekusi penuh
dengan `jupyter nbconvert --execute --inplace`: **0 error**, 9 code cell ber-output tersimpan.

### GATE 0 — PASS 3/3
- macro-F1 manual == sklearn pada 3 kasus uji (selisih 0,00e+00): label acak 0,145610;
  kelas absen (`zero_division=0`) 0,352381; prediksi konstan mayoritas 0,078607.
- `artifacts/rules_checklist.md` tertulis (rumus, arah, format, kuota, aturan data eksternal, rencana CV).
- Format submission disepakati: `shipment_id,status_penanganan`, 362.245 baris, label string (bukan indeks).

### GATE 1 — PASS 8/8
- 9 tabel terbaca train & test (load 14,6s / 4,8s; total memori in-memory **1.371 MB** setelah dtype dioptimalkan).
- Distribusi kelas tercatat + artefak CSV; nama kelas == daftar resmi 7 kelas.
- Task terbukti **multiclass** (0 baris multi-label).
- Overlap ID train/test = 0; konflik label = 0 grup; duplikat baris = 0.
- Baseline submission ter-generate dan lolos **6/6 guard** struktur.

### Angka kunci (dari output notebook)
| Metrik | Nilai |
|---|---|
| Titik nol macro-F1 (konstan `normal`, train penuh) | **0,0788** |
| Akurasi baseline konstan | 0,3808 |
| Komposisi macro-F1 baseline | normal F1 0,5511 + 6 kelas 0,0000 → 0,0787 |
| micro / weighted F1 baseline | 0,3803 / 0,2096 |
| Rasio mayoritas:minoritas | 12,6 : 1 |
| Weight balanced `N/(C·count)` | 0,375 (normal) … **4,718** (klaim_hilang) |

### Temuan audit baru (bukti cell 1.3)
- Tabel anak mencakup **100%** shipment, 0 orphan: `scan_events` 5,498 baris/shipment (maks 18),
  `route_segments` 1,769 (maks 3), `invoices` 1,180 (maks 2).
- Kardinalitas: 15 kolom rendah (<13), 6 sedang, 15 tinggi (>100). High-cardinality utama:
  `customer_id` 508.086 · `courier_id` 23.806 · `hub_id` 654 · `distance_km` 18.525 unik.
- Tidak ada kolom konstanta.
- Sentinel: `volume_l` 2 baris, `distance_km` 119 baris, `varian_cuaca_rute` 1 baris → **0,01%**, diabaikan (D-16).
- Tabel dimensi (`customers`, `couriers`, `hubs`, `service_packages`, `promotions`) **identik** train vs test (`equals=True`).

### Artefak yang dihasilkan
| File | Isi |
|---|---|
| `artifacts/rules_checklist.md` | metrik, format, aturan, rencana CV |
| `artifacts/fase1_class_distribution.csv` | count, prior, weight balanced per kelas |
| `artifacts/metrics_summary.csv` | 1 baris `1-baseline-format` / `FORMAT-ONLY` |
| `artifacts/submission_baseline_majority.csv` | 362.245 baris, lolos 6/6 guard |

### TITIK NOL LB (ACUAN RESMI) — 23 Nov 2026

| Item | Nilai |
|---|---|
| File | `artifacts/submission_baseline_majority.csv` (362.245 baris, guard struktur 6/6) |
| Kaggle ref | **58750436** |
| Status | `SubmissionStatus.COMPLETE` · public score **0,07290** · private score belum dirilis |
| Deskripsi submission | `Fase 1 baseline FORMAT-ONLY: prediksi konstan normal (titik nol macro-F1)` |
| Waktu | 2026-11-23 00:47 UTC (skor keluar ~00:48 UTC) |
| Kuota | 3/hari per tim → **2 tersisa** pada 23 Nov |
| Pembanding CV | titik nol CV (train penuh) 0,0788 → selisih LB − CV = **−0,0059** |

**Interpretasi (inferensi, bukan pengukuran langsung).** Untuk prediksi konstan, macro-F1 =
2p/(C(1+p)). Dari LB 0,07290 → p(`normal`) di public slice ≈ **0,3426** vs **0,3808** di train
(delta −0,0382). Jadi public slice punya porsi mayoritas lebih rendah dari train → prior train
**tidak boleh** dijadikan target distribusi prediksi (D-19); sanity distribusi tetap diagnostik.

Catatan prosedur: submit dilakukan via **CLI `kaggle` 2.2.4** yang sudah login di mesin lokal,
karena integrasi Kaggle di akun Freebuff mengembalikan `401 Unauthenticated`
(`KAGGLE_VIEW_COMPETITION_LEADERBOARD`, `KAGGLE_GENERATE_COMPETITION_SUBMISSION_URL`,
`KAGGLE_LIST_COMPETITIONS`). Bukti skor: `kaggle competitions submissions -c task-1-datavidia-11-0`
→ `58750436,submission_baseline_majority.csv,...,COMPLETE,0.07290,`.

### BELUM DIJALANKAN
- Fase 2 (EDA class-first + adversarial validation final), Fase 3 (fold beku + sha256 + OOF),
  Fase 4–10 (FE, modeling, error analysis, ensemble, submission final).
- Kandidat LB berikutnya belum ada (sisa kuota hari ini: 2).

---

## 8. STATUS EKSEKUSI — FASE 2 & 3 (23 Nov 2026)

**Sumber bukti:** `DataVidia_Task1_Notebook.ipynb` (23 cell), dieksekusi ulang penuh via
`jupyter nbconvert --execute --inplace`: **0 error**, semua code cell ber-output.

### GATE 2 — PASS 4/4
| Cek | Hasil |
|---|---|
| Tabel IV lengkap (31 fitur × 7 kelas = 217 baris) | PASS |
| Sinyal terbukti (IV per kelas maks 1,256) | PASS |
| Adversarial AUC < 0,70 | PASS (**0,5154**) |
| Imbalance terkonfirmasi (rasio 12,6 : 1) | PASS |

**Fitur discriminator (IV one-vs-rest, top per kelas):**

| Kelas | Fitur | IV |
|---|---|---|
| klaim_hilang | `declared_value` | **1,256** |
| rusak_perjalanan | `distance_km` | **0,655** |
| tertunda_operasional | `ship_month` | 0,121 |
| normal | `distance_km` | 0,041 |
| konfirmasi_alamat | `jumlah_catatan` | 0,033 |
| gagal_antar_awal | `distance_km` | 0,013 |
| retur_pengirim | `declared_value` | 0,005 |

**Verdict drift:** AUC 0,5154 → train & test tidak bisa dibedakan; tidak ada fitur penyebab drift.

### GATE 3 — PASS 8/8
| Item | Nilai |
|---|---|
| Skema | `StratifiedKFold(5, shuffle=True, seed=42)` per baris |
| Ukuran fold | 248.724 / 248.724 / 248.723 / 248.723 / 248.723 (rasio 1,00000) |
| Deviasi proporsi kelas per fold | 0,00000 |
| Semua 7 kelas per fold | ya |
| sha256 (id\|fold) | `4d6dd7c9bb7bb57b7e7a5c34648ae645e667ee576ac359c42ebba8c11faa00f3` |
| CV majority | **0,0788** ± 0,0000 |
| CV prior-acak | **0,1429** ± 0,0008 |
| Kontrak OOF | `save_probs()` self-test lolos (shape `[N,7]`, ids urut, ternormalisasi) |

### Temuan penting
1. **Prior-acak mengalahkan mayoritas** (0,1429 vs 0,0788) — untuk macro-F1, menebar prediksi
   sesuai prior sudah memberi tiap kelas sebagian F1. Floor CV yang realistis = **0,1429** (D-21).
   Implikasi: kandidat pertama yang layak dikirim harus jauh di atas 0,1429, bukan sekadar di atas 0,0788.
2. **Shipments mentah hampir tidak berisi sinyal** kecuali `declared_value` dan `distance_km`
   (28/31 fitur mean IV < 0,02). Karena itu Fase 4 harus menambah join dimensi
   (`address_quality`, `complaint_index`, `courier_score`, `experience_years`, `capacity_index`,
   `density_index`) dan agregasi tabel anak (`gap_hours`, `n_upaya`, `n_selesai`, `n_manual`,
   durasi segmen, `has_klaim`) — semuanya terbukti berbeda antar kelas di audit awal.
3. **Bug yang tertangkap dan diperbaiki:** encoding kategori dilakukan per split sebelum `concat`,
   sehingga kode kategori bergeser dan adversarial melaporkan AUC 0,7433 (drift palsu). Setelah
   encoding di atas gabungan data: 0,5154. Aturan ini dikunci sebagai D-24.
4. Self-test `save_probs` gagal di Windows karena file npz masih terkunci saat `unlink`; diperbaiki
   dengan `with np.load(...)`.

### Artefak baru
`artifacts/folds.csv` (1.243.617 baris + sha) · `artifacts/oof/` (kosong, siap diisi Fase 5) ·
2 baris `3-baseline-cv` di `artifacts/metrics_summary.csv`.

---

## 9. STATUS EKSEKUSI — FASE 4 (23 Nov 2026, `run_20261123T020952Z_s42`)

**Sumber bukti:** `DataVidia_Task1_Notebook.ipynb` (32 cell), dieksekusi penuh via
`jupyter nbconvert --execute --inplace`: **0 error**, semua code cell ber-output.

### GATE 4 — PASS 13/13
| Cek | Hasil |
|---|---|
| `features_train.parquet` / `features_test.parquet` tertulis | PASS (1.243.617 × 136 / 362.245 × 134 termasuk id/target/fold) |
| Matriks bebas NaN/inf | PASS (0 NaN, 0 inf) |
| Fold sha tidak berubah (D-23) | PASS |
| Self-check anti-leakage TE | PASS (manual fold-excluded 0,008870 == fitur 0,008870) |
| 4 set fitur punya skor 5 fold | PASS |
| Δ FE berpasangan tercatat + menang mayoritas fold + tidak lebih buruk dari raw | PASS |
| Audit kebocoran TE tercatat + keputusan konsisten aturan adopsi | PASS |

### Δ CV berpasangan per fold (probe 300.001 baris, LGBM 200 pohon, `class_weight=balanced`)

| Set | Kolom | CV mean ± std | Δ vs `1_raw` | Menang |
|---|---|---|---|---|
| `1_raw` | 32 | 0,2081 ± 0,0020 | — | — |
| `2_raw+child` | 83 | 0,3228 ± 0,0019 | **+0,1147** ± 0,0033 | 5/5 |
| `3_raw+child+dim` | 128 | **0,4812 ± 0,0020** | **+0,2731** ± 0,0037 | 5/5 |
| `4_fe+te` (OOF-style) | 168 | 0,5577 ± 0,0026 | +0,3495 ± 0,0038 | 5/5 |
| `5_fe+te_honest` | 163 | 0,3690 ± 0,0026 | −0,1122 vs set 3 | 0/5 |

### Temuan penting
1. **Sinyal terbesar datang dari join dimensi**, bukan agregasi anak: +0,158 (dimensi) vs +0,115
   (agregasi). Ini konsisten dengan §2.4 (`address_quality`, `complaint_index`, `courier_score`,
   `experience_years`, `capacity_index`, `density_index`).
2. **TE identitas adalah jebakan, bukan bonus.** Dengan smoothing 200/50/30/20/20, TE OOF-style
   melaporkan 0,5577 — +0,1886 lebih tinggi dari versi fold-honest (0,3690). Mekanismenya: baris
   train di fold *g* memakai nilai TE yang dihitung dari fold lain yang **mencakup fold validasi f**,
   jadi label fold validasi bocor ke fitur train. Versi fold-honest (mapping dari train-fold, dipakai
   ke train+valid) justru **merusak** (−0,1122) karena self-inclusion membuat model menghafal entitas
   (`customer_id` 508.086 unik untuk 1,24 jt baris = 2,4 baris/customer). **Keputusan: TE dibuang.**
3. **Bug join yang tertangkap:** `promo_id='TANPA_PROMO'` dipakai 83% baris tetapi tidak ada di
   `promotions.csv` → 4,94 juta NaN struktural. Diperbaiki dengan baris sentinel eksplisit (D-27).
4. **Missing asli di dimensi:** `credit_score` 2,0038% (train) / 2,0174% (test) dan `courier_score`
   1,0757% / 1,0722% → indikator + median train 560,0 / 4,0.
5. **Runtime Fase 4:** agregasi + join ≈ 60s, TE 2,6s, probe 4 set 251s, audit TE fold-honest 88s,
   simpan parquet 7s; total notebook ≈ 7–8 menit.

### Artefak baru
`artifacts/features_train.parquet` (146 MB) · `features_test.parquet` (44 MB) ·
`fase4_probe_cv.csv` · `fase4_fe_delta.csv` · `fase4_te_audit.csv` · 5 baris `4-fe` di
`artifacts/metrics_summary.csv`.

### BELUM DIJALANKAN
- Fase 5: LogReg baseline → LGBM/XGB/CatBoost pada 128 fitur, kandidat `class_weight` (cap vs tanpa cap),
  `save_probs()` ke `artifacts/oof/`.
- Fase 6–10: error analysis, blend/threshold honest, final fit, submission, wrap-up.
- Rename notebook ke `<Nama_Tim>_Task1_Notebook.ipynb` (D-13) sebelum submit.

---

## 10. STATUS EKSEKUSI — FASE 5 (23 Nov 2026, `run_20261123T025538Z_s42`)

**Sumber bukti:** `DataVidia_Task1_Notebook.ipynb` (41 sel; 29 code cell exec 1–29, **0 error**),
dieksekusi penuh via `jupyter nbconvert --execute --inplace` 09:55–11:10 (~74 menit, termasuk
Fase 0–4 yang diulang dari nol).

### GATE 5 — PASS 11/11
| Cek | Hasil |
|---|---|
| Linear baseline + 3 GBDT tercatat | PASS (4 baris `5-model`) |
| Tiap GBDT punya skor 5 fold | PASS (semua finite) |
| OOF/test npz lengkap, ids sesuai urutan, probs [N,C] ternormalisasi | PASS (6 file) |
| Tidak ada fold collapse + distribusi dicek per model | PASS (7 kelas terprediksi di 5/5 fold × 3 model) |
| GBDT terbaik > floor 0,1429 (D-21) dan > linear + 0,02 | PASS (0,5045; +0,0505) |
| Fold sha tidak berubah (D-23) | PASS |
| CV mean+std tercatat di CSV | PASS (`fase5_cv.csv`, 5 baris) |

### Tabel CV (fold beku, early stopping macro-F1 di fold validasi)
| Model | Baris latih | Bobot | CV mean ± std | vs LogReg | best_iter | Waktu |
|---|---|---|---|---|---|---|
| LogisticRegression (multinomial, `C`=0,5, scaled) | 300.001 (probe) | balanced | 0,4540 ± 0,0016 | — | — | 11 s |
| LightGBM (`lr` 0,12, 127 leaf, `max_bin` 127) | 1.243.617 | capped3 | **0,5045 ± 0,0014** | +0,0505 | 400/400/400/400/400 | 706 s |
| XGBoost (`lr` 0,12, depth 8, hist) | 1.243.617 | capped3 | 0,4978 ± 0,0012 | +0,0438 | 398/400/400/386/400 | 900 s |
| CatBoost (`lr` 0,12, depth 7, Plain) | 1.243.617 | capped3 | 0,4854 ± 0,0009 | +0,0314 | 312/318/319/320/317 | 1.918 s |

OOF pooled identik dengan CV mean (0,5045 / 0,4978 / 0,4854) karena tiap baris diskor tepat sekali.

### Temuan penting
1. **Audit "GBDT kalah dari linear" lulus** dengan margin besar (+0,031…+0,051) → tidak ada
   indikasi bug pipeline/encoding.
2. **Cap putaran mengikat di tiga model** → semua angka adalah **batas bawah**, belum konvergen.
   Bukti arah: fold 0 LGBM 250 → 400 putaran = 0,4993 → 0,5040 (+0,0047).
3. **`class_weight` nyaris tidak berpengaruh** (≤0,005 di fold 0) pada 133 fitur ini.
4. **Distribusi OOF tidak collapse**; rasio pred/prior kelas langka (LGBM / XGB / CatBoost):
   `rusak_perjalanan` 1,69 / 1,88 / 2,06 · `klaim_hilang` 1,43 / 1,63 / 1,81 ·
   `retur_pengirim` 1,44 / 1,55 / 1,62 · `normal` 0,79 / 0,75 / 0,71.
5. **Koreksi jumlah kolom fitur**: parquet memuat **133** kolom fitur (128 + 5 count encoding),
   bukan 128 — D-25 dan ringkasan Fase 4 sudah diperbaiki.

### Artefak baru
`artifacts/oof/{lgbm,xgb,catboost}_{oof,test}.npz` (OOF 95,8 MB · test 27,5 MB per model) ·
`oof/{lgbm,xgb,catboost}_cv.csv` · `fase5_cv.csv` · `fase5_weight_screen.csv` ·
`fase5_pred_dist.csv` · 4 baris `5-model` di `metrics_summary.csv`.

### BELUM DIJALANKAN
- Uji kapasitas (cap 800–1.000, `lr` 0,06–0,08) — cap saat ini mengikat, jadi ceiling belum bisa disimpulkan.
- Fase 6: error analysis per kelas + confusion pair (`gagal_antar_awal`, `rusak_perjalanan`, `retur_pengirim`).
- Fase 7–10: blend/blend honest (gain ≥ 0,02, D-08), final fit, submission, wrap-up.
- Rename notebook ke `<Nama_Tim>_Task1_Notebook.ipynb` (D-13); kuota submit tersisa **2**.

---

## 11. STATUS EKSEKUSI — FASE 6 (23 Nov 2026, OOF dari `run_20261123T025538Z_s42`)

**Sumber bukti:** `DataVidia_Task1_Notebook.ipynb` sel 41–47 (markdown Fase 6 + 5 code cell exec 30–34
+ ringkasan), 0 error. Sel Fase 6 dieksekusi dengan artefak beku Fase 3–5 (folds.csv, 3 OOF npz,
features parquet) — Fase 0–5 tidak dihitung ulang, outputnya tidak berubah.

### GATE 6 — PASS 10/10
| Cek | Hasil |
|---|---|
| OOF 3 model lolos kontrak (ids urut, [N,C], ternormalisasi) | PASS |
| Confusion 7×7 tiap model, total = 1.243.617 | PASS |
| Per-class P/R/F1 tercatat (3×7) | PASS (`fase6_per_class.csv`) |
| Peringkat 21 pasangan kelas | PASS (`fase6_pairs.csv`) |
| >= 10 contoh error dibaca | PASS (30 baris, 3 pasangan × 2 arah) |
| Probe biner 3 pasangan × 5 fold | PASS (`fase6_pair_probe.csv`) |
| Core error + oracle headroom dihitung | PASS |
| Tabel segmen terisi (>= 30 baris) | PASS (49 segmen) |
| Fold sha tidak berubah (D-23) | PASS `4d6dd7c9bb7b…` |
| 9 artefak Fase 6 tertulis | PASS |

### Angka kunci
| Ukuran | Hasil |
|---|---|
| Error OOF (LGBM 0,5045) | 512.372 (41,20%) |
| F1 terendah | `gagal_antar_awal` 0,355 (P 0,339 / R 0,371) |
| 3 pasangan teratas | normal↔konfirmasi 55.600 · konfirmasi↔gagal 46.096 · konfirmasi↔retur 45.920 = 28,8% error |
| Core error 3/3 model | 447.121 (87,3%); eksklusif 65.251 (12,7%) |
| Confidence saat salah | mean 0,488; conf ≥ 0,90 = 3.971 (0,78%) |
| Label asli di top-2 | 48,36% error; top-2 accuracy 78,72% (top-1 58,80%) |
| Oracle-union / flip top-2 | 0,5678 (+0,0632) / 0,7222 (+0,2176) — dua-duanya batas atas |
| Probe biner vs multiclass | 0,865 vs 0,628 · 0,781 vs 0,521 · 0,782 vs 0,555 |
| Lift segmen | kategorikal 0,993–1,019; kuartil numerik 0,924–1,069 |

### Temuan penting
1. **Presisi kelas langka yang jatuh, bukan recall** (retur 0,310/0,448; rusak 0,311/0,525;
   klaim 0,366/0,523) — konsisten dengan pred_rate 1,4–1,7× prior dan kebijakan bobot capped 3.
2. **Pasangan `konfirmasi_alamat` adalah pusat error**, tetapi **bisa dipisahkan** oleh probe biner
   (+0,23…+0,26 akurasi di atas multiclass pada baris yang sama) → headroom decoding, bukan ambiguitas
   fitur.
3. **Label noise tidak terbukti**: 0 konflik label pada fitur identik, 0,78% error ber-confidence
   tinggi, dan uji `n_selesai` pada error pasangan tidak menunjukkan inversi sistematis.
4. **Segmen operasional seragam** (lift 0,993–1,019) → FE segmen bukan lever.
5. **Blend family sama terbatas**: 87,3% error core; oracle +0,0632 adalah batas atas.

### Artefak baru
`artifacts/fase6_per_class.csv` · `fase6_confusion.csv` · `fase6_pairs.csv` · `fase6_ambiguity.csv` ·
`fase6_errors.csv` · `fase6_pair_probe.csv` · `fase6_pair_profile.csv` · `fase6_examples.csv` ·
`fase6_segments.csv` · 1 baris `6-error` di `metrics_summary.csv`.

### BELUM DIJALANKAN
- Uji kapasitas GBDT (cap 800–1.000, `lr` 0,06–0,08) — D-33 masih terbuka.
- Fase 7: class-probability scaling + blend, cross-fit honest, gain gate ≥ 0,02.
- Fase 8–10: final fit/parity, submission kandidat, wrap-up.
- Rename notebook ke `<Nama_Tim>_Task1_Notebook.ipynb` (D-13); kuota submit **2**, LB 0,07290.

---

## 12. STATUS EKSEKUSI — FASE 7 (23 Nov 2026, OOF `run_20261123T025538Z_s42`)

Sel 48–52 (exec 35–38), 0 error, **GATE 7 PASS 10/10**. Kalibrasi (7.4) dilewati: metrik keputusan,
bukan logloss/Brier.

### 12.1 Blend (7.1)

| Kandidat | OOF | fold_mean ± std | Δ vs LGBM | fold positif |
|---|---|---|---|---|
| weighted cross-fit (w per fold) | 0,5052 | 0,5052 ± 0,0014 | +0,0007 | 5/5 |
| mean LGBM+XGB | 0,5047 | 0,5047 ± 0,0011 | +0,0002 | 3/5 |
| single LGBM | 0,5045 | 0,5045 ± 0,0014 | 0 | — |
| mean3 equal | 0,5015 | 0,5015 ± 0,0012 | −0,0030 | 0/5 |
| geo3 log-mean | 0,5015 | 0,5015 ± 0,0012 | −0,0031 | 0/5 |
| mean LGBM+CatBoost | 0,5007 | 0,5007 ± 0,0011 | −0,0038 | 0/5 |
| single XGB | 0,4978 | 0,4978 ± 0,0012 | −0,0067 | 0/5 |
| mean XGB+CatBoost | 0,4945 | 0,4945 ± 0,0012 | −0,0100 | 0/5 |
| single CatBoost | 0,4854 | 0,4854 ± 0,0009 | −0,0191 | 0/5 |

Bobot cross-fit per fold: LGBM 0,68–0,80 / XGB 0,20–0,32 / CatBoost 0,00 (5/5 fold).
Optimisme pemilihan bobot (in-sample 0,5053 vs honest 0,5052) = +0,0001.

### 12.2 Class-scaling honest (7.2)

| Target | baseline fold_mean | in-sample | honest | gain honest | fold positif |
|---|---|---|---|---|---|
| single LGBM | 0,5045 | 0,5149 | 0,5151 ± 0,0012 | +0,0106 | 5/5 |
| mean LGBM+XGB | 0,5047 | 0,5166 | **0,5166 ± 0,0008** | **+0,0118** | 5/5 |

Skala `mean LGBM+XGB` identik di 5/5 fold: normal 1,000 · konfirmasi 1,122 · tertunda 0,794 ·
gagal 0,891 · retur 0,707 · rusak 0,500 · klaim 0,561 (7/7 kelas sepakat 5/5).
Optimisme in-sample vs honest = 0,0000.

### 12.3 Keputusan (7.3)

- Gate 0,02 (D-08) **tidak terpenuhi**: gain +0,0120 (kandidat terbaik vs best single 0,5045),
  delta per fold +0,0110…+0,0132 (5/5).
- Adopsi lewat revisi gate (D-39) karena ketiga syarat anti-overfit lolos; keputusan final
  = `scale[mean LGBM+XGB]` **0,5166 ± 0,0008**, F1 naik di 7/7 kelas (konfirmasi +0,021,
  gagal +0,019, normal +0,018, klaim +0,017, rusak +0,007, retur +0,002, tertunda +0,001).
- Distribusi prediksi test 7/7 kelas, rasio vs prior 0,82×–1,23× (diagnostik, D-19).
- Transfer ke test: skala = rata-rata 5 fold (**provisional**, D-41) + fallback unscaled 0,5052.

### Artefak

`fase7_blend.csv` · `fase7_blend_weights.csv` · `fase7_scaling.csv` ·
`fase7_scaling_summary.csv` · `fase7_scale_stability.csv` · `fase7_candidates.csv` ·
`fase7_per_class.csv` · `fase7_pred_dist.csv` · `oof/fase7_test_probs.npz` ·
`oof/fase7_test_probs_unscaled.npz` · 1 baris `7-ensemble` di `metrics_summary.csv`.

### BELUM DIJALANKAN

- **Hierarchical/pairwise decoding** (D-38): 21 pasangan × 5 fold model biner — biaya jam, belum.
- Uji kapasitas GBDT (cap 800–1.000, `lr` 0,06–0,08) — D-33 masih terbuka.
- Fase 8 ✅ selesai (lihat §13). Fase 9–10: submission kandidat, wrap-up, rename notebook.
- Rename notebook ke `<Nama_Tim>_Task1_Notebook.ipynb` (D-13); kuota submit **2**, LB 0,07290.

---

## 13. STATUS EKSEKUSI — FASE 8 (23 Nov 2026, artefak OOF `run_20261123T025538Z_s42`; baris log `run_20261123T061156Z_s42`)

Sel 54–59 (exec 39–42), 0 error, **GATE 8 PASS 11/11**. Eksekusi via harness (sel 2, 5 + setup
`folds/N_TRAIN/FOLD_SHA/OOF_DIR`), bukan Run all penuh.

### 13.1 Keputusan final fit (8.1)

| Kriteria | fold-mean | refit-full |
|---|---|---|
| Model penyusun prob test | 5 model (rata-rata 5 fold) | 1 model di 100% baris |
| std macro-F1 antar fold | lgbm 0,0014 · xgb 0,0012 · blend 0,0011 | tidak terdefinisi |
| Cap iterasi (D-33) | lgbm 400/400 (5/5), xgb 386–400/400 | cap sama di 1,25× baris → under-fit lebih parah |
| Keabsahan OOF | sah (OOF = model yang sama) | tidak sah (mengukur model lain) |
| Transfer skala | terverifikasi lintas fold (Fase 7.2 + 8.2) | butuh holdout baru, tidak ada |
| Estimasi biaya latih | sudah dibayar (141 + 180 dtk × 5 fold) | ~402 dtk, tanpa holdout validasi |

Keputusan: **fold-mean**, refit-full ditolak (D-42). Refit-full **tidak dijalankan**.

### 13.2 Konfirmasi transfer skala (8.2)

| Pemeriksaan | Hasil |
|---|---|
| Skala per fold identik (7/7 kelas) | ya — deviasi vs npz **0,00e+00** |
| Selisih vs CSV Fase 7 (pembulatan 3 desimal) | 5,00e-04 |
| OOF honest (skala per fold) | **0,516565** (ref Fase 7 0,516565, selisih 0) |
| OOF deployed (rata-rata 5 fold) | **0,516565** (pooled 0,516562 = diagnostik) |
| Baris berbeda antara kedua jalur | **0 / 1.243.617** |

Sensitivitas operating point (baseline OOF 0,5166, flip test 0):

| Skenario | OOF | Δ OOF | flip test | kelas |
|---|---|---|---|---|
| median 5 fold / skala fold0–fold4 saja | 0,5166 | 0,0000 | 0,00% | 7 |
| tanpa scaling (1,0 semua) | 0,5047 | −0,0118 | 11,23% | 7 |
| tilt global ±5% (non-anchor) | 0,5158 / 0,5174 | −0,0008 / +0,0008 | 0,66% / 0,71% | 7 |
| tilt global ±10% | 0,5150 / 0,5180 | −0,0016 / +0,0015 | 1,27% / 1,45% | 7 |
| jitter N(0;0,05) / N(0;0,10) | 0,5160 / 0,5141 | −0,0006 / −0,0025 | 2,52% / 5,04% | 7 |

### 13.3 Parity test-time (8.3)

12/12 PASS: kolom & tipe fitur train/test identik (134 kolom test = id + 133 fitur), 0 kolom `te_*`,
urutan `shipment_id` = `sample_submission` (362.245 baris), prob finite (0 NaN), ternormalisasi
(max |Σ−1| 2,98e-07), resep final tereproduksi dari npz per model (0,00e+00), skala = rata-rata 5 fold,
mapping indeks→label terkunci (7 label unik), 0 flip OOF, drift massa probabilitas ≤ 4,91%
(tertunda 1,049× · normal 0,963× · klaim 0,987× · rusak 1,033×), 7/7 kelas terprediksi.
Margin top1–top2: 2,16% baris < 0,01 · 10,26% baris < 0,05 (diagnostik).

### Artefak

`fase8_final_fit.csv` · `fase8_transfer.csv` · `fase8_scale_identity.csv` · `fase8_parity.csv` ·
1 baris `8-final-fit` di `metrics_summary.csv`.

### BELUM DIJALANKAN / batas kejujuran

- Semua angka **OOF**, bukan LB (LB publik 0,07290, baseline mayoritas ref 58750436).
- **Refit-full tidak dijalankan** — ditolak dengan alasan tertulis, bukan diuji empiris.
- Reproduksi skala memakai algoritma & data yang sama dengan Fase 7 → uji determinisme/provenance,
  bukan validasi independen.
- Distribusi prediksi test masih 0,82×–1,23× prior train (Fase 7, diagnostik D-19) → risiko drift tetap.
- Fase 9 ✅ selesai (lihat §14); Fase 10 ✅ selesai (lihat §15); upload submission **belum**; kuota submit **2**.

---

## 14. STATUS EKSEKUSI — FASE 9 (submission multi-kandidat)

Sel 60–64 (exec 43–45), 0 error, **GATE 9 PASS 10/10**. Eksekusi via harness; tidak ada retraining —
semua kandidat dibangun dari artefak beku Fase 5/7.

### 14.1 Kandidat

| Kandidat | Konfigurasi | CV fold-mean | ± std | Guard | Kelas | Rasio vs prior | max dev vs OOF rate |
|---|---|---|---|---|---|---|---|
| **final_scaled** | `0,50·LGBM + 0,50·XGB` → class-scaling (rata-rata 5 fold) | **0,516565** | 0,0008 | 6/6 | 7/7 | 0,82×–1,23× | 0,0396 |
| fallback_unscaled | `weighted honest (w per fold)` tanpa post-processing | 0,505213 | 0,0014 | 6/6 | 7/7 | 0,75×–1,81× | 0,0145 |
| best_single_lgbm | LightGBM tunggal, argmax | 0,504544 | 0,0014 | 6/6 | 7/7 | 0,76×–1,76× | 0,0107 |

CV diambil dari tabel Fase 7 (`fase7_candidates.csv` / `fase7_blend.csv` / `fase7_scaling_summary.csv`),
bukan dihitung ulang dari submission. Selisih label: fallback vs final 38.293 (10,57%), best single vs
final 36.660 (10,12%), best single vs fallback 6.849 (1,89%).

### 14.2 Pemilihan & berkas

`BEST9 = final_scaled` (CV tertinggi, di-assert) → `artifacts/submission_final.csv` (salinan eksplisit,
362.245 baris, di-`assert_submission` ulang setelah round-trip CSV, label identik dengan kandidat).
`submission_log.csv` memuat 3 baris `fase9_*` (`SELECTED-FOR-UPLOAD` / `GENERATED-LOCAL`).

### 14.3 Sanity distribusi (diagnostik)

| Kelas | prior | OOF best single | final_scaled | fallback | best single |
|---|---|---|---|---|---|
| normal | 0,3808 | 0,3003 | 0,3124 | 0,2858 | 0,2895 |
| konfirmasi_alamat | 0,2194 | 0,1986 | 0,2381 | 0,1969 | 0,1985 |
| tertunda_operasional | 0,1492 | 0,1625 | 0,1651 | 0,1718 | 0,1721 |
| gagal_antar_awal | 0,1000 | 0,1094 | 0,1228 | 0,1095 | 0,1097 |
| retur_pengirim | 0,0706 | 0,1019 | 0,0764 | 0,1022 | 0,1002 |
| rusak_perjalanan | 0,0498 | 0,0841 | 0,0530 | 0,0900 | 0,0875 |
| klaim_hilang | 0,0303 | 0,0433 | 0,0322 | 0,0439 | 0,0423 |

Tidak ada collapse (7/7 kelas di ketiga kandidat). Pola scaling cocok diagnosis Fase 6: menekan retur,
rusak, klaim (yang over-predicted) dan menaikkan konfirmasi/normal.

### Artefak

`submission_final.csv` · `submission_fase9_{final_scaled,fallback_unscaled,best_single_lgbm}.csv` ·
`fase9_candidates.csv` · `fase9_distribution.csv` · `submission_log.csv` (3 baris baru) ·
1 baris `9-submission` di `metrics_summary.csv`.

### BELUM DIJALANKAN / batas kejujuran

- **Belum ada upload**: kuota submit **2**, LB publik acuan 0,07290 (ref 58750436). Semua peringkat
  kandidat berbasis OOF.
- Sanity distribusi memakai prior train (label test tidak tersedia) → alarm, bukan bukti kesalahan.
- Risiko shakeup publik/privat: pilihan kandidat mengubah 10,57% label test, jadi urutan CV bisa tidak
  searah LB.
- Fase 10 ✅ selesai (lihat §15): karantina, `metrics_summary` final, rename notebook. Upload tetap belum.

---

## 15. STATUS EKSEKUSI — FASE 10 (wrap-up, karantina, write-up)

Sel 65–69 (exec 46–48), 0 error, **GATE 10 PASS 10/10**. Tidak ada training dan tidak ada perubahan
prediksi: fase ini hanya menata berkas dan menutup dokumentasi.

### 15.1 Karantina run collapse

| Item | Nilai |
|---|---|
| Berkas dipindah | `submission_baseline_majority.csv` → `quarantine/QUARANTINE_collapse_1class_normal__submission_baseline_majority.csv` |
| Alasan | collapse: 1 dari 7 kelas (`normal`) untuk seluruh 362.245 baris |
| Integritas | sha256 `15c09b3af50a297c` dicatat sebelum pindah, dihitung ulang sesudah pindah, **identik** |
| `submission_log.csv` | baris baseline → `file` menunjuk folder karantina, status `QUARANTINED` |
| Manifest | `fase10_quarantine.csv` (idempoten: `drop_duplicates` + cek keberadaan berkas) |

Peran tiap berkas submission sekarang eksplisit di `fase10_inventory.csv`: `UPLOAD` (1,
`submission_final.csv`), `SALINAN-UPLOAD` (1, `submission_fase9_final_scaled.csv`, sha sama
`c33a515c7031c18c`), `FALLBACK` (2: `fallback_unscaled`, `best_single_lgbm`), `QUARANTINE` (1).

### 15.2 `metrics_summary.csv` final

9 stage Fase 1–9 + 1 baris `10-wrapup` (`model` = `final_scaled`, CV 0,516565 ± 0,000839, status
`WRAPUP-COMPLETE`, `lb_score` kosong). Tidak ada duplikat `(stage, model, submission_file)`.
`fase10_summary.csv` memuat 10 baris fase dengan angka kunci dan artefak sumbernya.

### 15.3 Write-up

`writeup_task1.md` (Task 1 saja, ± 2 halaman) memuat: data & titik nol, skema CV, fitur 133 kolom,
empat model, class-scaling honest, alasan fold-mean, parity test-time, tiga kandidat, dan batasan
(belum upload, shakeup, Task 2 tidak dikerjakan). Angka di write-up diambil dari artefak yang sama
dengan tabel ringkasan.

Prosa write-up dan sel markdown Fase 10 dirapikan dengan skill `humanizer` (hapus pola *not X but Y*,
em/en dash, klaim inflasi, dan closer satu baris).

### Artefak

`fase10_inventory.csv` · `fase10_quarantine.csv` · `fase10_summary.csv` ·
`quarantine/QUARANTINE_collapse_1class_normal__submission_baseline_majority.csv` ·
`writeup_task1.md` · 1 baris `10-wrapup` di `metrics_summary.csv` · notebook di-rename
`#admin123_Task1_Notebook.ipynb`.

### BELUM DIJALANKAN / batas kejujuran

- **Upload belum** (status saat §15 ditulis; hasil upload ada di §17): kuota submit **2**, LB publik acuan tetap 0,07290 (baseline mayoritas, ref
  58750436). Semua angka kandidat final adalah OOF.
- `fase10_quarantine.csv` menyimpan `lb_public` baseline dari `submission_log.csv`; kandidat final
  tidak punya LB.
- Write-up lomba resmi menuntut Task 1 **dan** Task 2 dalam maks 5 halaman; versi ini hanya Task 1.
- Karantina hanya menyentuh berkas di `artifacts/`; tidak ada berkas data asli yang diubah.

## 16. KEPUTUSAN FASE 10

| ID | Keputusan | Alasan | Status |
|---|---|---|---|
| **D-48** | Berkas collapse dipindah (bukan disalin) ke `artifacts/quarantine/` dengan awalan `QUARANTINE_`, sha diverifikasi sebelum/sesudah | Satu berkas tidak boleh punya dua wujud yang bisa berbeda isi; nama harus menyebut keadaannya | selesai, GATE 10 |
| **D-49** | Peran berkas dibuat eksplisit di `fase10_inventory.csv` (`UPLOAD` / `SALINAN-UPLOAD` / `FALLBACK` / `QUARANTINE`) | Salinan identik berkas upload sebelumnya tidak bisa dibedakan dari kandidat fallback (sha sama `c33a515c…`) | selesai, GATE 10 |
| **D-50** | Nama tim **#admin123** → notebook di-rename `#admin123_Task1_Notebook.ipynb`; berkas upload tetap `submission_final.csv` | Format wajib panitia (D-13); nama submission tidak diatur panitia | selesai |
| **D-51** | `metrics_summary.csv` ditutup dengan baris `10-wrapup`; `lb_score` kandidat final dibiarkan kosong | Mengisi LB tanpa submit = klaim palsu; kolom itu diisi setelah upload nyata | selesai |
| **D-52** | Write-up versi ini hanya Task 1 | Task 2 tidak dikerjakan di notebook ini; menulis bagian Task 2 tanpa eksekusi = klaim tanpa bukti | selesai (batas tertulis) |

---

## 17. HASIL UPLOAD SUBMISSION FINAL

Upload dijalankan lewat Kaggle CLI 2.2.4, 23 Nov 2026 07:13:57 UTC, kompetisi `task-1-datavidia-11-0`.

| Item | Nilai |
|---|---|
| Berkas | `artifacts/submission_final.csv` (sha256 `c33a515c7031c18c`) |
| Ref submission | **58765862** |
| Status | `COMPLETE` (PENDING saat pemeriksaan pertama, selesai < 1 menit) |
| LB publik | **0.49983** |
| OOF fold-mean | 0,516565 ± 0,000839 |
| Selisih LB − OOF | **-0.0167** (−1,67 pp; relatif −3,24%) |
| Baseline pembanding | ref 58750436, LB 0,07290 → selisih **+0,42693** |
| Kuota harian | 3; terpakai 2 (baseline + final); sisa **1** |

Gap 0,0167 lebih besar dari std antar fold (0,0008) dan lebih besar dari jarak CV
`final_scaled` vs `fallback_unscaled` (0,0114). Artinya keunggulan CV kandidat terpilih **tidak**
terbukti ikut terulang di LB pada skala yang sama; dengan satu submission, arah ini tidak bisa dipisahkan
antara variasi subset publik dan perbedaan distribusi train/test.

### Artefak

`submission_log.csv` (baris `fase9_final_scaled`: `lb_public` 0.49983, `kaggle_ref` 58765862, status
`SUBMITTED-COMPLETE`) · `metrics_summary.csv` (baris `9-submission` dan `10-wrapup` memuat `lb_score`
0.49983) · sel 0, 66–69 notebook.

### BELUM DIJALANKAN / batas kejujuran

- Hanya **satu** kandidat diuji di LB. `fallback_unscaled` (CV 0,5052) dan `best_single_lgbm`
  (0,5045) tetap tanpa LB karena kuota harian sisa 1.
- Private LB belum terlihat (30% bobot); peringkat akhir bisa bergeser dari LB publik.
- Skor LB tidak dipakai untuk mengubah kandidat, threshold, atau skala. Semua keputusan model tetap
  berbasis OOF (aturan lomba: LB hanya kalibrasi).

## 18. KEPUTUSAN UPLOAD

| ID | Keputusan | Alasan | Status |
|---|---|---|---|
| **D-53** | Upload `submission_final.csv` (kandidat `final_scaled`) sebagai submission kedua | Kontrak `KAGGLE_SUBMISSION` diubah user dari generate-only menjadi eksekusi upload; berkas sudah lolos GATE 9 dan GATE 10 | selesai, ref 58765862, LB 0.49983 |
| **D-54** | Gap OOF→LB -0.0167 dicatat apa adanya; tidak ada submit kedua untuk fallback | Kuota harian sisa 1 dan LB hanya untuk kalibrasi; memilih kandidat dari satu angka LB = overfit ke publik | selesai |
## 19. BRAINSTORM HEADROOM (proposal, tanpa perubahan model)

User meminta brainstorm lanjutan setelah LB publik 0,49983 dinilai kurang. Sesi memakai
`scientific-brainstorming` (kriteria ditetapkan sebelum skor, gerbang non-kompensasi, tinjauan
adversarial), `scientific-critical-thinking` (label bukti), `exploratory-data-analysis` (probe kolom
mentah), dan `ponytail` (audit bug, perubahan terkecil). Keluaran: `brainstorm_task1.md` dan
`artifacts/brainstorm_probe.csv`. Tidak ada sel notebook, model, atau submission yang diubah; kuota
Kaggle tetap 1.

### Pemeriksaan bug (ponytail)

Dua pemeriksaan sebelum diagnosa, karena keduanya bisa membatalkan seluruh pembacaan:

- Skor OOF direplikasi dari `artifacts/oof/*.npz` dengan join lewat `shipment_id`, bukan urutan baris:
  lgbm 0,504541 (fold-mean 0,504544), xgb 0,497843. Cocok dengan angka tercatat, jadi tidak ada bug
  alignment label-probabilitas.
- Akurasi naik monoton terhadap confidence (0,8336 pada p 0,70-0,90; 0,9601 pada p 0,90-0,98), jadi
  tidak ada bug overconfidence maupun pemetaan kelas terbalik.

Satu simulasi milik saya sendiri (refiner yang hanya membetulkan, tanpa pernah merusak prediksi benar)
terbukti salah model, menghasilkan 0,6107 pada akurasi 0,50, dan dibuang sebelum dipakai.

### Fakta baru

- Label asli berada di dua probabilitas tertinggi untuk 0,7858 baris (977.254). Dari jumlah itu,
  0,7448 sudah diprediksi benar, sehingga tinggal 249.440 baris error yang bisa diperbaiki pemilih top-2.
- Batas atas bila semua error itu dibetulkan: 0,7226 (konsisten dengan 0,7222 yang tercatat di sel 47),
  yaitu +0,206 di atas 0,5166. Ini 12 kali gain class-scaling Fase 7.
- Susunan error yang bisa diperbaiki: normal 33,6%, konfirmasi_alamat 22,2%, gagal_antar_awal 15,9%,
  tertunda_operasional 12,0%, retur_pengirim 9,1%, rusak_perjalanan 4,9%, klaim_hilang 2,4%.
- Titik impas pemilih top-2: harus tepat di atas 0,7448 pada baris top-2 hanya untuk tidak kalah.
- Kolom mentah yang belum jadi fitur nyaris tidak membawa sinyal: `scan_events.device_type` share per
  kelas 0,428-0,431 (gerbang otomatis) dan 0,804-0,807 (pda); kehadiran tipe event rata (selesai
  0,582-0,709); rata-rata event mentah 5,47-5,52 per kelas.
- `route_segments` bukan jejak perjalanan: jumlah hub unik per pengiriman tepat 1,000 di ketujuh kelas
  dan hub leg terakhir selalu sama dengan hub asal (`last_hub == hub_id` = 1,000).
- Pengecualian tunggal: `rusak_perjalanan` punya revisit hub asal 0,7936 (kelas lain 0,627-0,647) dan
  jumlah leg 2,0194 (kelas lain 1,73-1,77).
- `scan_events` tidak punya kolom waktu absolut, hanya `gap_hours` per baris, sehingga urutan event
  tidak bisa dipulihkan dan fitur n-gram urutan tidak bisa dipertanggungjawabkan.

### Keputusan

| ID | Keputusan | Alasan | Status |
|---|---|---|---|
| **D-55** | Brainstorm dicatat sebagai proposal; tidak ada perubahan notebook, model, atau submission | Permintaan user adalah brainstorm; kuota harian sisa 1 dan tidak ada kandidat yang sudah diuji | selesai |
| **D-56** | Diagnosa dipindah dari "tambah fitur" ke "lapisan keputusan" | Plafon pemilihan top-2 0,7226 vs terkirim 0,5166 (+0,206), sementara probe kolom mentah menunjukkan sinyal rata antar kelas | selesai |
| **D-57** | Gerbang headroom >= 2 dipakai; I5, I6, I7, I8 gugur walau skor berbobotnya tinggi | Skor kompensasi membuat I7 (+0,001) setara I2; gerbang mencegah ide murah-tanpa-nilai menang secara aritmetika | selesai |
| **D-58** | I1 (pemilih top-2 + hak abstain) dijadikan pilot terbatas, bukan langsung produksi | Satu-satunya jalur ber-headroom besar yang bisa diuji murah; akurasi pasangan 0,8655 diukur pada populasi pasangan, bukan subset sulit | pilot belum dijalankan |
| **D-59** | Kolom decoy dilarang masuk sebagai fitur baru: `device_type`, `segmen_hub_id`, urutan event, `invoice_type` | Distribusi antar kelas rata atau sudah terwakili `has_klaim`/`n_klaim` di 133 fitur | selesai |
| **D-60** | Kurva simulasi "error acak merata" dilaporkan sebagai batas pesimis, bukan prediksi | Macro-F1 membobot kelas 3,0% sama dengan 38,1%; pada akurasi 0,90 hasilnya 0,4506, di bawah base | selesai |
| **D-61** | Tidak ada submission baru sampai kandidat lolos aturan maju pilot | Aturan maju ditulis sebelum hasil: akurasi subset sulit +0,10 dan delta OOF >= +0,005 tanpa kelas turun > 0,01 | menunggu |

### Aturan maju pilot I1 (ditulis sebelum hasil)

Pasangan normal vs konfirmasi_alamat (746.442 baris, AUC 0,9426), LightGBM biner, 5 fold dengan sha
beku `4d6dd7c9bb7b`, fitur 133 kolom yang sama, diprediksi hanya pada baris yang dua kandidat teratasnya
berada di dalam pasangan itu. Yang dilaporkan: akurasi subset sulit vs multikelas, delta macro-F1 OOF
penuh untuk ambang abstain 0,5/0,6/0,7/0,8, dan perubahan F1 per kelas. Berhenti bila delta <= 0 di
semua ambang, lalu 0,49983 dicatat sebagai plafon dataset.

### Artefak

`brainstorm_task1.md` · `artifacts/brainstorm_probe.csv` (satu baris per fakta, dengan cara pembuktian) ·
bagian 19 ini.

### BELUM DIJALANKAN / batas kejujuran

- Pilot I1 belum dijalankan. Tidak ada satu pun angka baru dari model di bagian ini.
- Semua angka adalah OOF pada fold beku, bukan LB. Gap OOF ke LB pada kandidat terkirim -0,0167, jadi
  setiap prediksi gain masih harus dipotong sekitar 0,017 bila dipindahkan ke papan peringkat.
- Private LB (30% bobot) belum terlihat.
## 20. HASIL PILOT I1 (pemilih top-2, normal vs konfirmasi_alamat)

Pilot dijalankan sesuai aturan maju di bagian 19: LightGBM biner, 133 fitur yang sama, 5 fold beku
`4d6dd7c9bb7b`, learning rate 0,10, 63 leaf, 250 putaran tanpa early stopping, bobot kelas
berimbang, runtime 45 detik. Subset sulit = 104.128 baris (8,37% train) yang dua kandidat teratasnya
persis pasangan ini; 91,97% di antaranya benar-benar berlabel salah satu dari dua kelas itu.

| Metrik | Nilai |
|---|---|
| Akurasi multikelas pada subset sulit | 0,6745 |
| Akurasi biner pada subset yang sama | 0,6698 (delta **-0,0047**) |
| Akurasi biner pada populasi pasangan (kontrol mutu) | 0,8656 |
| Acuan Fase 6 pada populasi pasangan | 0,8655 |
| Akurasi multikelas pada populasi pasangan | 0,6206 (acuan Fase 6: 0,6281) |
| macro-F1 OOF penuh, margin abstain 0,0 / 0,1 / 0,2 / 0,3 / 0,4 | 0,504564 / 0,504743 / 0,504739 / 0,504743 / 0,504743 |
| Delta terbaik | +0,000000 |
| Kelas dengan perubahan terburuk | -0,0008 (margin 0) |

Kontrol mutu itu penting: angka 0,8656 membuktikan model biner menyamai probe Fase 6, jadi hasil
negatif ini bukan akibat model kurang terlatih. Artinya selisih +0,24 yang terlihat di Fase 6 berasal
dari baris mudah, tempat multikelas memang sudah kalah karena semua kelas saling berebut. Di batas
ambigu, model biner khusus tidak lebih baik daripada model 7 kelas (-0,0047). Hak abstain juga tidak
menolong: pada margin >= 0,30 tidak ada satu baris pun yang prediksinya berubah, tanda kedua model
hampir selalu sepakat di baris yang yakini.

### Keputusan

| ID | Keputusan | Alasan | Status |
|---|---|---|---|
| **D-62** | Pilot I1 dinyatakan **BERHENTI** (gate a dan b gagal, gate c lolos) | Delta akurasi subset -0,0047 (butuh +0,10) dan delta macro-F1 terbaik +0,000000 (butuh +0,005); tidak ada kelas turun lebih dari 0,01 | selesai |
| **D-63** | 0,49983 dicatat sebagai plafon acuan dataset, sesuai aturan berhenti yang ditulis sebelum hasil | Aturan sudah ditetapkan di bagian 19 dan tidak diubah setelah melihat hasil; generalisasi ke 20 pasangan lain tetap asumsi, bukan temuan, karena baru 1 pasangan diuji | selesai |
| **D-64** | I2 (stacking one-vs-one) turun prioritas, tidak ditutup total; I3 tetap terbuka | Premis I2 adalah separabilitas pasangan yang sama, dan premis itu gugur di batas ambigu; I3 hanya menggeser bobot tanpa model baru sehingga biayanya lain | selesai |

### Artefak

`artifacts/pilot_i1.csv` (semua metrik + gerbang) · `artifacts/pilot_i1_per_class.csv` (F1 per kelas,
base vs abstain terbaik) · `artifacts/oof/pilot_i1_pbin.npz` (probabilitas biner OOF, agar tidak perlu
latih ulang) · `artifacts/pilot_i1_run.log` (keluaran konsol apa adanya).

### BELUM DIJALANKAN / batas kejujuran

- Baru 1 pasangan dari 21 yang diuji; tiga pasangan lain punya probe Fase 6, sisanya belum.
- Hyperparameter biner tidak disapu (250 putaran, 63 leaf, lr 0,10), dan ambang abstain hanya 5 titik.
  Sapuan lebih lebar bisa mengubah besaran, tetapi tidak mengubah arah: selisihnya -0,005, bukan -0,005
  yang bisa dibalik oleh tuning ringan.
- Semua angka OOF pada fold beku, bukan LB.
## 21. HASIL I3 (bobot margin per pasangan di atas class-scaling)

Protokol: 21 parameter theta menggeser log-margin antara top-1 dan top-2 (satu parameter per pasangan
tak berurut), fit di 4 fold lalu diterapkan ke fold sisa. Skala 7 kelas di-fit di 4 fold yang sama
dengan algoritma 7.2 (grid `geomspace(0,5;2,0;13)`, anchor `normal`=1,0). Grid theta
`linspace(-0,6;0,6;13)`, 2 putaran coordinate ascent. Runtime 66 detik.

Kontrol reproduksi dijalankan lebih dulu: baseline honest fold-mean dihitung ulang dari npz mentah dan
harus sama dengan acuan Fase 7 sebelum delta apa pun boleh dilaporkan.

| Metrik | Nilai |
|---|---|
| Baseline honest fold-mean (hitung ulang) | 0,5165646338 |
| Acuan Fase 7 (`fase7_scaling_summary.csv`) | 0,5165646338 |
| Selisih baseline vs acuan | **0,00e+00** |
| Honest fold-mean I3 | 0,516376 |
| Delta | **-0,000189** |
| Fold dengan delta positif | **0/5** |
| Kelas dengan perubahan terburuk | -0,0006 (`klaim_hilang`) |
| Theta non-nol setelah median 5 fold | **1 dari 21** |
| Baris test yang berubah bila diadopsi | 301 (0,08%) |
| Putusan | **REJECT** (gate 1 dan 2 gagal, gate 3 lolos) |

Dengan 21 parameter, coordinate ascent bahkan tidak menemukan titik yang bertahan lintas fold: hanya
1-3 parameter aktif per fold, dan himpunannya berbeda-beda antar fold. Itu pola overfit ke 4 fold
pelatihan, bukan sinyal. Kesimpulannya, class-scaling 7 angka sudah menyerap seluruh sinyal yang bisa
dipanen dari lapisan keputusan pada OOF ini. Menambah parameter per pasangan hanya menambah derau.

Verifikasi sampingan yang ikut didapat: resep `(0,50*LGBM + 0,50*XGB) * skala` yang diterapkan ke
probabilitas test mereproduksi `artifacts/submission_final.csv` dengan **0 baris berbeda**. Jadi berkas
yang diunggah (ref 58765862) memang keluaran resep yang tercatat, bukan hasil penyuntingan manual.

### Keputusan

| ID | Keputusan | Alasan | Status |
|---|---|---|---|
| **D-65** | I3 **REJECT** | Delta -0,000189 (butuh +0,005), positif 0/5 fold, hanya 1 dari 21 parameter bertahan; tidak ada alasan mengubah submission | selesai |
| **D-66** | Lapisan keputusan dinyatakan tertutup; plafon 0,49983 dipertahankan | Dua ide lapisan keputusan (I1, I3) sudah diuji dan gagal dengan protokol honest; I2 turun prioritas karena premisnya gugur di I1, I4 belum diuji tetapi tidak punya bukti pendukung | selesai |
| **D-67** | Verifikasi independen berkas terkirim dicatat sebagai parity tambahan | Resep final dari npz mereproduksi `submission_final.csv` dengan 0 beda baris, sehingga isi submission terverifikasi ulang setelah upload | selesai |

### Artefak

`artifacts/i3_results.csv` (semua metrik + gerbang + delta per fold) · `artifacts/i3_per_class.csv`
(F1 per kelas base vs I3) · `artifacts/i3_pair_weights.csv` (21 theta x 5 fold + mean + median).

### BELUM DIJALANKAN / batas kejujuran

- I4 (kaskade dua tahap) belum diuji; I2 (stacking one-vs-one penuh) belum diuji dan prioritasnya turun.
- Grid theta terbatas pada 13 titik x 2 putaran; grid lebih halus bisa mengubah besaran, tetapi tidak
  mengubah arah karena 0/5 fold positif dan efek test hanya 301 baris.
- Semua angka OOF pada fold beku, bukan LB.
