# Task Plan: Audit Menyeluruh Folder DATAVIDIA dan Ide Peningkatan Metrik

## Goal
Memahami seluruh isi folder—dokumentasi, data, notebook, skrip, artefak, prediksi OOF/test, dan hasil eksperimen—lalu menyusun ide peningkatan metrik yang berbasis bukti, terurut menurut dampak dan risiko.

## Next Step
Selesai; hasil dan roadmap disampaikan ke user.

## Current Phase
Complete

## Phases

### Phase 1: Inventarisasi dan Cakupan
- [x] Memahami intent: audit menyeluruh, bukan langsung mengubah model.
- [x] Inventarisasi seluruh file, ukuran, format, dan kelompoknya.
- [x] Tetapkan cakupan pembacaan untuk file teks, notebook, data, dan biner.
- **Status:** complete

### Phase 2: Pemahaman Dokumentasi, Data, dan Pipeline
- [x] Baca seluruh dokumen root dan audit kataopus.
- [x] Bedah notebook utama, notebook NN, duplikat kataopus, dan skrip pendukung.
- [x] Profilkan semua tabel train/test serta relasi dan kualitas datanya.
- **Status:** complete

### Phase 3: Audit Bukti Eksperimen dan Validasi
- [x] Baca seluruh artefak CSV/JSON/log/NPZ/parquet/submission yang relevan.
- [x] Rekonstruksi skor, fold, fitur, kalibrasi, blend, dan keputusan eksperimen.
- [x] Uji konsistensi metrik, leakage, reproduksibilitas, serta peluang yang belum dicoba.
- **Status:** complete

### Phase 4: Sintesis Ide Peningkatan Metrik
- [x] Susun diagnosis bottleneck berbasis bukti.
- [x] Prioritaskan ide menurut expected value, biaya, dan risiko validasi.
- [x] Rumuskan eksperimen berikutnya yang terukur dan ablation-ready.
- **Status:** complete

### Phase 5: Verifikasi dan Delivery
- [x] Verifikasi semua klaim kuantitatif terhadap file sumber.
- [x] Laporkan keterbatasan audit dan file yang tidak dapat dibaca.
- [x] Sampaikan ringkasan mendalam dan roadmap prioritas dalam Bahasa Indonesia.
- **Status:** complete

## Decisions Made
| Decision | Rationale |
|----------|-----------|
| Audit bersifat read-only terhadap aset proyek; hanya file planning yang ditulis. | User meminta pemahaman dan ide, bukan perubahan pipeline. |
| File biner dianalisis lewat struktur, statistik, dan konsistensinya, bukan dibaca sebagai teks. | NPZ/parquet/PDF/gambar menyimpan informasi dalam format khusus. |
| Rekomendasi harus ditautkan ke bukti lokal dan dipisahkan dari hipotesis. | Menghindari ide generik yang tidak sesuai kondisi kompetisi. |

## Errors Encountered
| Error | Resolution |
|-------|------------|
| `git diff --stat` gagal karena folder bukan repository Git. | Dicatat; audit dilanjutkan tanpa diff Git. |
| Sebagian array NPZ adalah object array dan gagal dibaca dengan `allow_pickle=False`. | Tidak mengaktifkan pickle; array numerik dibaca terpisah dan object array cukup ditandai. |
| Analisis awal salah menamai 224.105 duplikat pasangan shipment–customer sebagai duplikat invoice penuh karena hanya dua kolom yang dibaca. | Pemeriksaan semua kolom menunjukkan 0 duplikat penuh dan 0 duplikat invoice_id; JSON dikoreksi dan klaim awal ditarik. |
| Native reader tidak mendukung ketiga PDF. | Semua halaman diekstrak read-only dengan pypdf ke direktori planning dan isinya diperiksa. |
