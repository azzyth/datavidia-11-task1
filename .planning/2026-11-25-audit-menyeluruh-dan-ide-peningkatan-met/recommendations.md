# Audit Menyeluruh DATAVIDIA dan Roadmap Peningkatan Macro-F1

## 1. Cakupan

- 197 file proyek, 2,48 GB, diinventarisasi dengan SHA-256.
- 114 CSV dibaca penuh/diprofilkan; 3 notebook dan 28 skrip Python dibedah; 15 NPZ diperiksa tanpa pickle; 2 parquet diperiksa schema dan isi pendukung; PDF, PNG, JPG, JSON, dan log dicakup.
- Setelah audit, 197/197 hash file asli tetap sama. Semua keluaran baru hanya berada di direktori plan ini.

## 2. Status performa yang harus dibedakan

| Kandidat | Skor | Status bukti |
|---|---:|---|
| GBDT lama, mean LGBM+XGB + class scale | OOF 0,516564634; public 0,49983 | OOF/submission tereproduksi; public tercatat ref 58765862 |
| Fase 11 R1 LGBM | 0,579094314 | Klaim development; submission valid, belum ada public; provenance lima fold/NPZ belum lengkap |
| Fase 11 R2 XGB | 0,582578900 | Klaim tabel, belum direproduksi; NPZ tidak tersedia |
| Fase 11 R3 blend | 0,583261609 | Klaim tabel; +0,004167 vs R1, 5/5 fold; belum direproduksi |
| NN final | 0,488864 | Artefak konsisten, tidak diupload |
| **Bayesian entity evidence baru** | **0,548400143** | Development cross-fit pada OOF lama; script direproduksi; wajib confirmation baru |

Satu fold varian Fase 11 berhasil direproduksi pada argmax 0,572545, tetapi itu bukan reproduksi penuh R1/R2/R3. Sel Fase 11 belum dieksekusi, notebook menulis nama submission lain, dan narasi 133 vs 115 fitur tidak konsisten.

## 3. Diagnosis utama

1. **Riwayat entitas adalah sinyal terbesar.** Nested TE memberi +0,07529 dan 13 agregat LOO +0,01057 pada tabel eksperimen Fase 11. Ini jauh lebih besar daripada tuning kapasitas/blend lama.
2. **Kekuatan riwayat pada test lebih besar daripada pada 5-fold OOF.** Customer test dengan riwayat train 88,583%, rata-rata history 2,167; OOF 82,326% dan 1,735. Full-train LOO 88,543% dan 2,169, hampir sama dengan test. Courier OOF rata-rata 41,79 history vs test/full 52,24.
3. **Kelas langka tetap menjadi bottleneck R1:** rusak_perjalanan 0,42270, gagal_antar_awal 0,42905, klaim_hilang 0,48600. Kenaikan 0,01 F1 pada tiga kelas tersebut secara mekanis bernilai sekitar +0,0043 macro-F1 jika kelas lain tidak berubah.
4. **Agregasi child belum mengeksploitasi struktur penuh.** Event pertama selalu pickup; event terakhir hanya selesai/upaya_antar pada train/test. Last upaya_antar berasosiasi dengan konfirmasi_alamat 27,68% vs 19,10% untuk last selesai. Gap tinggi menandai tertunda; kualitas scan rendah dan manual rate tinggi menandai rusak.
5. **Validasi dan provenance membatasi kepercayaan pada gain kecil.** Early stopping memakai outer validation, development folds dipakai berulang untuk banyak seleksi, dan notebook utama sel 56 membandingkan pooled vs fold-mean secara keliru.

## 4. Eksperimen baru yang sudah dijalankan

### A. Bayesian entity evidence — kandidat paling menarik

Skor keputusan:

```text
log P'(y) = log P_GBDT(y)
            + 0,5 log(q_customer(y)/prior(y))
            + 0,5 log(q_courier(y)/prior(y))
            + log(class_scale(y))
```

- q_customer smoothing 2; q_courier smoothing 10.
- Untuk setiap outer fold, statistik validasi hanya berasal dari outer train.
- Baris meta-train memakai leave-one-out dan mengeluarkan label dirinya sendiri.
- Alpha awal dipilih customer 0,5, courier 0,5, hub 0 pada semua fold; kandidat reproduksi membekukan alpha tersebut dan memperluas class-scale grid ke bawah.

Hasil reproduksi:

- **0,548400143 vs 0,516564634: +0,031835509.**
- Positif pada **5/5 fold**.
- Enam kelas naik; `klaim_hilang` turun 0,007769, masih di dalam batas gate lama 0,01.
- Kenaikan terbesar: retur_pengirim +0,078664, tertunda_operasional +0,040278, gagal_antar_awal +0,032725, konfirmasi_alamat +0,032219.

Interpretasi: secara angka development kandidat memenuhi gate lama, tetapi **jangan submit berdasarkan hasil ini saja**. Review independen menemukan tidak ada leakage langsung pada statistik entitas, tetapi base OOF untuk meta-train fold lain tetap dibentuk oleh model yang berlatih pada outer-validation fold evaluasi, dan early stopping base juga memakai outer validation. Dengan demikian skor ini belum fully nested. Skornya masih di bawah klaim R1; nilai terbaiknya adalah sebagai fallback yang mudah direproduksi, model diversitas, dan **residual adjustment/stacking di atas probabilitas Fase 11**. Prior meta-train telah diperbaiki menjadi LOO formal; skor validasi tidak berubah.

### B. Global tilt class scale — murah dan konsisten

- Satu faktor untuk semua kelas non-anchor dipilih pada empat fold dan dinilai pada fold sisa.
- Tilt 0,70 dipilih pada semua fold; perluasan grid menunjukkan optimum interior, bukan batas.
- **0,519355603 vs 0,516564634: +0,002790969, positif 5/5 fold.**
- Di bawah gate +0,005, sehingga lebih cocok sebagai bagian bundle atau multi-start optimizer daripada kandidat tunggal.
- Gain terutama berasal dari normal (+0,020379 F1); rusak/retur/gagal turun kecil. Ini bukan solusi rare-class.

### C. NN + GBDT — ditolak

- Bobot NN 5%: 0,516674781, hanya +0,000110 dan 1/5 fold positif.
- Bobot NN 10%: 0,516206435; bobot 30%: 0,514199752.
- Tidak layak menghabiskan kuota submission pada blend ini.

## 5. Prioritas rekomendasi

### P0 — Pulihkan exact baseline Fase 11 dan confirmation protocol

1. Reproduksi R1 no-scan dan R3 dari raw data sampai 0 baris submission berbeda.
2. Simpan daftar fitur, config, seed, OOF/test NPZ, fold metrics, class scales, dan run manifest.
3. Perbaiki pemilihan kandidat agar XGB tunggal dapat menang; saat ini kode hanya memilih LGBM atau blend.
4. Untuk confirmation, bekukan jumlah iterasi dari development atau gunakan inner early stopping. Outer fold hanya untuk evaluasi.
5. Gunakan fold lama untuk apples-to-apples dan nested/repeated CV seed baru untuk finalis. Base training, inner OOF, early stopping, entity statistics, dan scaling harus hanya memakai outer-train; outer-validation hanya untuk skor akhir. 10-fold dapat dipakai pada jalur learning curve/history parity.

### P1 — Uji Bayesian residual dan multinomial neighbor stacking

1. Terapkan formula Bayes pada probabilitas R1/R3; fit alpha residual cross-fit. Alpha 0 berarti tidak ada manfaat tambahan.
2. Bandingkan dengan stacker multinomial logistic yang menerima log-probabilities base, entity log-rates, dan log-count history.
3. Simpan OOF/test NPZ agar complementarity dan blend dapat diuji, bukan ditebak.
4. Evaluasi khusus pada kelas retur/rusak/klaim dan pada bucket customer unseen/seen.

### P2 — Uji ulang full-refit khusus pipeline entitas

Penolakan refit pada pipeline lama tidak otomatis berlaku sekarang.

- Fold ensemble hanya memakai 80% label untuk TE test; full-refit memakai 100%.
- Full-train LOO dan test mempunyai kekuatan history yang hampir identik.
- Bandingkan exact LOO TE untuk outer-train dengan inner-8 TE. LOO tetap mengeluarkan label baris sendiri tetapi memakai lebih banyak history dan memperbaiki parity dengan validation/test.
- Kandidat deployment: full-data model atau blend full-data + repeated fold ensemble. Gunakan 10-fold/repeated CV untuk mengukur learning curve dan mendekati kondisi history deployment; jangan mengklaim gain full-refit tanpa bukti tidak langsung tersebut.

### P3 — Bundle gain kecil yang sebelumnya gugur individual

Kandidat yang positif tetapi tidak lolos gate sendiri:

- R3 blend: +0,004167, 5/5 fold.
- E2b LOO courier duration/scan/days-pay: +0,002420, 5/5 fold.
- Menjaga fitur scan vs membuangnya: sekitar +0,00154 pada diagnostik D1.
- Global tilt: +0,002791, 5/5 fold pada pipeline lama.

Tetapkan satu bundle sebelum run, misalnya R3 + E2b + full scan + joint tilt/scaling. Jangan menjumlahkan delta secara teoritis; evaluasi sebagai satu pipeline pada confirmation folds dengan gate yang sama.

### P4 — Conditional TE dan history-aware decision

- Uji customer×flag_alamat_baru, customer×goods_category, courier×speed/package_class, dan hub×package dengan backoff ke parent entity.
- Hindari customer×courier/customer×hub sebagai TE langsung: terlalu sparse pada audit majority OOF.
- Hub×package layak probe kecil; entity-majority diagnostic sedikit di atas hub saja.
- Buat fitur count/entropy/uncertainty history dan class scales per bucket history (unseen, 1, 2, 3+). Test memiliki 11,42% baris customer baru; OOF memiliki sekitar 17,67% unseen sehingga cold-start perlu dievaluasi terpisah.
- Gunakan model/fallback khusus cold-start hanya jika bucket tersebut terbukti lebih lemah pada confirmation.

### P5 — Fitur scan/route yang lebih kaya

- Terminal event, penultimate event, transisi event, posisi selesai/upaya, gap/scan_quality/manual per event_type.
- Statistik per-mode dan per-posisi route, missing duration indicator, serta revisit hub asal × jumlah leg.
- Urutan scan dalam file konsisten train/test, tetapi bukan timestamp absolut. Perlakukan sebagai struktur posisi yang perlu diablation, bukan bukti kronologi test masa depan.

### P6 — Rare-class one-vs-rest dan kapasitas sebagai prioritas lanjutan

- Latih OVR untuk rusak, gagal, dan klaim; gunakan probabilitasnya sebagai fitur stack atau override ber-confidence, bukan hard flip tanpa gate.
- Threshold dan aturan konflik wajib dipelajari pada inner folds.
- Kapasitas bukan prioritas pertama: cap1000 sudah negatif pada dua fold dan 255 leaves negatif. Jika tetap diuji, gunakan lr lebih kecil + lebih banyak iterasi, bukan hanya menaikkan cap dengan lr 0,12.

## 6. Yang tidak disarankan

- Recency/time-based CV berdasarkan asumsi test berada di masa depan: tidak ada tanggal absolut dan train/test sama-sama mencakup bulan 1–12.
- Pseudo-label/data eksternal: dilarang aturan.
- Group split: tidak meniru entity overlap test.
- Mengulang TE bocor/self-inclusion, I1 top-2, I3 pair margins, atau blend NN yang baru gagal.
- Membuang scan hanya untuk menghemat resource jika tujuan utama metrik dan resource tersedia.
- Memaksa distribusi prediksi sama dengan prior, tuning ke public LB, atau menjumlahkan gain eksperimen seolah selalu aditif.

## 7. Tiga langkah eksekusi berikutnya

1. **Repro exact R1/R3 + bersihkan notebook**, simpan semua NPZ dan manifest.
2. **Confirmation matrix** pada repeated folds: R1, R3, bundle R3+E2b+scan+tilt, dan Bayesian residual. Gate ditulis sebelum run; laporkan delta per fold/kelas dan seed variance.
3. **LOO/full-refit track**: bandingkan inner-8 vs exact LOO dan 5-fold vs 10-fold learning curve. Jika konsisten, buat full-data/fold-ensemble blend sebagai kandidat deployment.

File reproduksi utama: `entity_bayes_probe.py` dan `entity_bayes_reproduction.json` di direktori ini.
