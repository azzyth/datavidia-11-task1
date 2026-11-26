# Task Plan: Reproduksi R1/R3 dan Bayesian Residual Nested

## Goal
Mereproduksi pipeline Fase 11 R1/R3 secara terukur, lalu mengevaluasi Bayesian entity residual dengan inner-OOF base models dan outer-validation yang tidak disentuh.

## Next Step
Selesai. Residual ditutup dengan hasil nol terukur (alpha=0); kenaikan berikutnya harus dari informasi baru (recency TE / scan prefix), bukan reweighting probabilitas.

## Current Phase
Phase 5 (complete)

## Phases

### Phase 1: Recovery Konfigurasi dan Kontrak Eksperimen
- [x] Ekstrak kode Fase 11, konfigurasi R1/R3, 18 fitur scan yang dibuang, TE, LOO, scaling, dan target submission.
- [x] Bekukan protokol reproduksi dan nested residual sebelum melihat hasil baru.
- [x] Ukur resource dan tetapkan strategi checkpoint/resume.
- **Status:** complete

### Phase 2: Implementasi dan Unit Tests
- [x] Buat modul pipeline baru dengan TE/LOO, model, metrik, scaling, entity evidence, dan artefak NPZ.
- [x] Buat driver reproduksi R1/R3 dan driver nested residual.
- [x] Tambahkan unit tests untuk leakage, LOO/prior, metric, blend/scaling, dan kontrak output.
- **Status:** complete

### Phase 3: Smoke Test dan Reproduksi R1/R3
- [x] Smoke test fold kecil untuk membuktikan end-to-end dan memory safety.
- [x] Jalankan R1/R3 pada fold beku lama dengan early stopping asli; simpan checkpoint setiap fold.
- [x] Bandingkan per-fold dengan catatan dan R1 submission existing; dokumentasikan exact vs approximate reproduction.
- **Status:** complete

### Phase 4: Bayesian Residual Nested
- [x] Jalankan outer fold baru dengan inner-OOF (LGBM; XGB tidak dijalankan karena alpha sudah nol).
- [x] Fit residual dan scales hanya pada inner OOF; evaluasi outer fold sekali.
- [x] Hasil: delta 0,000000, alphas semua 0,0 → gate gagal, jalur dihentikan sesuai kontrak.
- **Status:** complete (null result)

### Phase 5: Verifikasi dan Delivery
- [x] Verifikasi ID, probabilitas, fold, per-class, fold-mean/pooled, dan hash file lama (5/5 identik).
- [x] Laporkan hasil, batasan, dan status kandidat submission.
- **Status:** complete

## Frozen Experiment Contract

### Reproduction
- Fitur: 133 dasar; R1/R3 no-scan = 115 fitur setelah membuang 18 kolom scan yang terdokumentasi.
- TE: customer/courier/hub, tujuh class rates + count per entitas; inner-8 untuk train, outer-train penuh untuk validation/test.
- LOO: 13 fitur label-free sesuai notebook Fase 11.
- Parity reproduction: LGBM dan XGB memakai konfigurasi serta early stopping asli Fase 11; skor tetap development karena outer-validation ikut early stopping.
- Nested residual: model memakai konfigurasi sama tetapi iterasi tetap 400 tanpa outer early stopping.
- R1 = LGBM; R3 = arithmetic mean 0,5 LGBM + 0,5 XGB, lalu class scaling.
- Artefak lama hanya dibaca; semua output baru di `experiments/r1_r3_bayes/`.

### Nested Bayesian residual
- Outer split baru untuk confirmation, inner 4-fold untuk base OOF.
- Base: R1 dan R3 dievaluasi dengan protokol yang sama.
- Skor residual: `log(P_base) + alpha_customer*E_customer + alpha_courier*E_courier + alpha_hub*E_hub + log(scale)`.
- Entity evidence memakai prior dan count yang hanya berasal dari training model terkait; tidak ada label outer-validation.
- Alpha dibekukan dari grid `{0, 0.25, 0.5, 0.75, 1.0}`; smoothing `{customer:2, courier:10, hub:50}`; scale grid union grid lama dan `{0.25,0.2973,0.3536,0.4204}`.
- Semua alpha, scales, blend, dan threshold dipilih hanya dari inner OOF.
- Gate adopsi: delta >= +0,005, positif >=4/5 outer folds bila dijalankan penuh, tidak ada kelas turun >0,01, dan konsisten pada confirmation seed. Outer fold tunggal hanya bukti awal, bukan persetujuan submission.

## Decisions Made
| Decision | Rationale |
|----------|-----------|
| Tidak memakai OOF lama untuk residual final. | Base OOF lama tidak nested dan early stopping memakai outer-validation. |
| Reproduksi dan nested residual dipisahkan. | Target exact reproduction berbeda dari evaluasi metodologis residual. |
| Parity reproduction memakai early stopping asli; nested residual memakai iterasi tetap 400. | Mengejar exact reproduction dan menjalankan evaluasi honest adalah dua tujuan berbeda. |
| Output eksperimen baru terpisah dan checkpoint per fold. | Aset lama harus tetap utuh dan run panjang harus resumable. |

## Errors Encountered
| Error | Resolution |
|-------|------------|
| Unit test LOO gagal karena prior `int64` tidak bisa ditambah 0,5 in-place. | Prior dikonversi eksplisit ke `float64`. |
| Ekspektasi test macro-F1 sederhana salah karena lima kelas tidak hadir juga masuk rata-rata tujuh kelas. | Ekspektasi diperbaiki menjadi `(2/3)/7 = 2/21`; implementasi metric sesuai kontrak. |
| Test class weight salah memilih rasio yang tidak mencapai cap dan muncul divide-by-zero untuk kelas absen pada data sintetis. | Test menggunakan satu minoritas; fungsi memakai `np.divide(where=count>0)` sehingga kelas absen aman tanpa mengubah data asli. |
| Perbaikan pertama `np.divide` hanya menerima satu argumen array dan masih menghitung pembagian di luar ufunc. | Diperbaiki menjadi `np.divide(float(N), C*counts, out=..., where=counts>0)`. |
| Satu edit no-op pada pesan validasi ID gagal karena teks tujuan sudah ada. | Tidak ada perubahan yang diperlukan; dilanjutkan. |
| Audit full-scan fold 0 pertama dihentikan SIGTERM setelah timeout background 120 detik. | Diulang dengan timeout 900 detik; self-check dan shape sudah benar, checkpoint belum ditulis. |
