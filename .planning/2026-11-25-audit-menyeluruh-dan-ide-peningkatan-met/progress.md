# Progress Log

## Session: 2026-11-25

### Current Status
- **Phase:** 4 - Sintesis Ide Peningkatan Metrik
- **Started:** 2026-11-25

### Actions Taken
- Membaca root folder dan memuat daftar file rekursif termasuk hidden files.
- Membuat plan khusus audit agar tidak menimpa dokumen proyek.
- Membuat manifest 197 file beserta ukuran dan SHA-256; menemukan duplikat byte-identik.
- Membaca ringkasan EDA, metrik tabular/NN, dan tabel eksperimen lanjutan kataopus.
- Meluncurkan tiga audit read-only independen: dokumentasi/kataopus, tabular, dan NN.
- Memprofilkan penuh 20 tabel train/test: schema, row count, missing, cardinality, numeric ranges, kategori.
- Memeriksa referential integrity, entity overlap, entity-majority OOF, duplikasi child tables, scan order, serta kekuatan history OOF vs test.
- Menerima laporan audit dokumentasi/kataopus; mengonfirmasi gap provenance dan kebutuhan validasi confirmation.
- Mengoreksi salah klasifikasi duplikat invoice awal setelah membaca seluruh kolom.
- Menerima audit tabular dan NN; memeriksa seluruh PNG/JPG, mengekstrak semua PDF, dan memprofilkan seluruh CSV.
- Menjalankan tiga eksperimen read-only baru: cross-family NN blend (reject), global tilt (+0,002791), dan Bayesian entity evidence (+0,031835 pada kandidat wide-scale).
- Menyimpan semua hasil eksperimen dan audit terstruktur di direktori plan; tidak mengubah aset proyek.
- Menulis dan menjalankan ulang `entity_bayes_probe.py`: reproduksi exact 0,5484001428809482, delta 0,0318355091250746, 5/5 fold.
- Verifikasi SHA-256 seluruh 197 file proyek asli: 0 missing, 0 changed setelah audit.
- Menyusun `recommendations.md`: status bukti, diagnosis, hasil probe baru, prioritas P0–P6, dan tiga langkah eksekusi.
- Review independen Bayes selesai: tidak ada direct entity leakage, tetapi base OOF belum nested. Prior LOO formal diperbaiki dan seluruh skor validasi tetap identik.
- Menghitung per-class global tilt; gain didominasi kelas normal.
- Semua fase audit selesai.

### Test Results
| Test | Expected | Actual | Status |
|------|----------|--------|--------|
| Pencarian AGENTS.md | Temukan instruksi proyek bila ada | Tidak ada | PASS |
| Inventory proyek | Semua format tercakup | 197 file, 2,48 GB; semua tipe diperiksa | PASS |
| Raw data | Semua tabel train/test | 18 tabel + sample submission; full profile dan integrity | PASS |
| Bayes entity probe | Delta >0, 5/5 fold | 0,548400 vs 0,516565; 5/5 | PASS-DEVELOPMENT |
| Reproduksi script Bayes | Angka sama persis | 0,5484001428809482 | PASS |
| Integritas aset setelah audit | Tidak ada perubahan | 197/197 hash cocok | PASS |
| Global tilt probe | Evaluasi cross-fit | +0,002791; 5/5 | PASS-DEVELOPMENT |
| NN blend probe | Hanya adopsi bila robust | +0,000110; 1/5 | REJECT |

### Errors
| Error | Resolution |
|-------|------------|
| `git diff --stat`: bukan repository Git | Dicatat dan dilanjutkan tanpa Git. |
