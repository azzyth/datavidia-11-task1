# Findings & Decisions

## Requirements
- Memahami seluruh isi folder DATAVIDIA secara mendalam.
- Menghasilkan ide untuk meningkatkan metrik kompetisi berdasarkan bukti lokal.
- Menjawab dalam Bahasa Indonesia.
- Tidak mengubah notebook, data, model, atau artefak proyek selama audit.

## Research Findings
- Root berisi dua notebook utama (tabular dan NN), dokumentasi eksperimen, folder data train/test, artefak tabular/NN, OOF/test predictions, submission, dan folder audit `kataopus`.
- Tidak ditemukan `AGENTS.md`.
- Manifest mencakup 197 file proyek, total 2.478.535.112 byte: 114 CSV, 28 PY, 15 NPZ, 9 MD, 9 PNG, 4 log, 3 notebook, 3 JSON, 3 PDF, 3 TXT, 3 file tanpa ekstensi, 2 parquet, 1 JPG. Rincian dan SHA-256 tersimpan di `file_manifest.json` pada direktori plan.
- Data terbesar: train scan_events 449,69 MiB, train shipments 277,74 MiB, train route_segments 146,09 MiB; fitur train/test parquet 139,27/41,57 MiB. NPZ OOF sekitar 91,32 MiB per model.
- Duplikat byte-identik: submission_final = submission_fase9_final_scaled; dua submission fase11 kataopus identik; tabel referensi customers/couriers/hubs/promotions/service_packages identik antara train dan test.
- Data memiliki 1.243.617 train dan 362.245 test, 7 kelas. Prior berkisar 38,08% normal hingga 3,03% klaim_hilang; macro-F1 mayoritas 0,07879. Satu-satunya missing utama yang tercatat: volume_l sekitar 3%.
- Child tables train: scan_events 6.837.111 rows (100% shipment coverage, rata-rata 5,50), route_segments 2.200.148 (rata-rata 1,77), invoices 1.467.722 (rata-rata 1,18).
- Pipeline root awal mencapai OOF 0,516565 dan public LB 0,49983. Fitur child+dimension adalah lompatan terbesar; TE yang tidak honest sempat menghasilkan skor semu 0,557676 vs honest 0,369033 pada probe.
- Dokumen NN root: MLP kecil OOF 0,472216, MLP sedang 0,469837; final NN 0,488864, tidak diupload.
- `kataopus/experiments_table.csv` menunjukkan pipeline lanjutan: baseline S190 0,49116 -> nested TE 0,56645 -> agregat LOO entitas 0,57702 -> XGB 0,58297 -> blend S190 0,58443; full-noscan TE+agg 0,58209; final kandidat 0,57909 dan blend final 0,58326 tetapi beberapa kandidat ditolak karena gate per-kelas. Ini lebih baru/lebih kuat daripada ringkasan root dan harus menjadi baseline rekomendasi.
- Audit dokumentasi independen menegaskan provenance R1/R2/R3 belum lengkap: sel Fase 11 belum dieksekusi, notebook menulis nama file lain, 133 vs 115 fitur tidak konsisten, NPZ Fase 11 tidak tersedia, dan early stopping memakai outer validation. Fold 0 varian 133-fitur berhasil direproduksi pada argmax 0,572545, bukan reproduksi penuh R1.
- Seluruh tabel referensi valid tanpa orphan key. Shipment train/test tidak overlap. Test: 88,583% baris memiliki customer yang terlihat di train; semua courier/hub/package/promo terlihat di train. `TANPA_PROMO` adalah sentinel yang tidak ada di tabel promosi, bukan referential error.
- Koreksi: 224.105 adalah duplikasi pasangan shipment–customer akibat hanya membaca dua kolom, bukan invoice duplikat. Pemeriksaan penuh ketiga child table train/test menunjukkan 0 exact duplicate rows dan 0 duplicate primary keys.
- Entity-majority OOF sederhana (bukan model akhir): customer macro-F1 0,2860 dengan coverage 82,33%; courier 0,2670; hub 0,1857. Courier+hub identik dengan courier karena relasi hierarkis; customer+courier/customer+hub terlalu sparse sebagai kombinasi langsung.
- Kekuatan riwayat customer: full-train LOO coverage 88,543% dan rata-rata history 2,169; OOF 80% coverage 82,326% dan rata-rata 1,735; test dari full train coverage 88,583% dan rata-rata 2,167. Courier OOF rata-rata 41,79 vs test/full 52,24. Artinya 5-fold OOF mengevaluasi fitur entitas dengan riwayat lebih lemah daripada deployment full-data; full-refit layak diuji khusus pipeline entitas.
- Urutan scan dalam file stabil dan informatif secara struktural: setiap shipment membentuk satu blok kontigu; event pertama selalu `pickup` pada train dan test; event terakhir hanya `selesai` atau `upaya_antar`, dengan proporsi train/test hampir sama. Last `upaya_antar` berasosiasi dengan konfirmasi_alamat 27,68% vs 19,10% untuk last `selesai`. Ini bukan timestamp, tetapi pola posisi train/test konsisten dan dapat diuji sebagai fitur tanpa mengklaim kronologi absolut.
- Sinyal scan yang sudah terlihat: rata-rata gap tertunda_operasional 11,40 jam vs normal 7,56; scan_quality rusak_perjalanan 3,09 vs normal 3,79; manual_rate rusak 27,83% vs normal 14,96%. Agregat sekarang menangkap sebagian, tetapi posisi/transisi dan statistik per event_type belum diuji sebagai paket pada pipeline terbaik.
- Route position: moda awal udara memiliki tertunda_operasional 18,95% vs kereta 12,49%, sehingga fitur per-mode/per-posisi berpotensi menambah sinyal di luar jumlah segmen.
- Audit tabular independen: submission lama tereproduksi 0 mismatch, tetapi notebook sel 56 membandingkan pooled OOF vs fold-mean dengan toleransi 1e-9 sehingga source sekarang gagal clean-run. Early stopping/model selection memakai outer folds; beberapa bug pelaporan ambiguity/fallback ditemukan. Kapasitas 400 memang mentok, tetapi tabel Fase 11 E4 cap1000 pada 2 fold memberi −0,00064 sehingga tuning kapasitas bukan prioritas pertama.
- Audit NN independen: final 0,488864, tidak diupload; NN menang atas LGBM single hanya pada konfirmasi/gagal tetapi kalah 7/7 kelas dari GBDT final. Ada bug distribusi OOF kandidat dan inventory hash yang kedaluwarsa, bukan bug prediksi. Semua submission NN cocok dengan NPZ.
- Eksperimen baru cross-family blend (arithmetic mean GBDT + NN, class scale cross-fit): wNN=0,05 menghasilkan 0,516674781 vs 0,516564634 (hanya +0,000110 dan 1/5 fold positif); wNN=0,10 turun ke 0,516206; wNN=0,30 ke 0,514200. REJECT, tidak layak menghabiskan kuota.
- Eksperimen baru global tilt pada class scale lama: memilih satu faktor untuk semua kelas non-anchor pada 4 fold dan menilai fold sisa. Tilt 0,70 dipilih 5/5 fold, honest development fold-mean 0,519355603 vs 0,516564634 (+0,002790969), positif 5/5. Perluasan grid 0,20–1,00 menunjukkan optimum interior 0,70. Delta di bawah gate +0,005 tetapi kandidat bagus untuk bundle/multi-start.
- Eksperimen baru Bayesian entity evidence: skor = log(base GBDT) + 0,5 log(q_customer/prior) + 0,5 log(q_courier/prior) + log(class scale), q di-smooth m=2/10. Untuk setiap outer fold, statistik hanya outer-train; baris outer-train memakai LOO. Optimasi alpha memilih customer=0,5, courier=0,5, hub=0 pada semua fold dan mencapai 0,548070506 (+0,031505872), 5/5 positif.
- Follow-up alpha tetap 0,5/0,5 dengan scale grid asli menghasilkan 0,548236234; perluasan scale ke bawah (0,25–2) menghasilkan **0,548400143**, 5/5 fold positif. Per kelas pooled: normal 0,769822, konfirmasi 0,672410, tertunda 0,684441, gagal 0,406602, retur 0,447358, rusak 0,419469, klaim 0,438997. Dibanding final lama, enam kelas naik dan klaim turun hanya 0,007769 (< gate 0,01). Ini lolos development gate lama, tetapi tetap perlu repeated/new-seed confirmation karena base early stopping dan seleksi development belum fully nested.
- Makna Bayes: sinyal entitas dapat ditambahkan pasca-model tanpa melatih ulang dan secara independen mengonfirmasi mekanisme TE. Ia masih di bawah klaim R1 0,57909, sehingga fungsi terbaiknya adalah kandidat fallback reprodusibel, model diversitas, atau residual adjustment/stacking di atas probabilitas Fase 11 setelah NPZ tersedia.
- Review independen Bayes: tidak ada label outer-validation/test yang masuk statistik entitas; LOO, smoothing, metric, dan fold-mean benar. Namun base OOF meta-train untuk fold g berasal dari model yang juga berlatih pada outer fold f, dan early stopping base memakai outer validation. Jadi angka +0,0318355 adalah development gain paket entity evidence + reoptimasi scale, bukan estimasi honest final. Jangan submit dari JSON saja; confirmation harus nested dengan inner OOF di outer-train dan seed baru.
- Review menemukan prior global belum LOO secara formal. Script diperbaiki agar prior setiap baris meta-train juga mengeluarkan label baris itu; seluruh skor validasi dan per-class tetap identik persis, hanya train_score berubah sangat kecil.
- Global tilt 0,7 terutama menaikkan normal (+0,020379 F1) dan klaim (+0,002454); tiga kelas turun kecil (maksimum rusak −0,001430). Jadi tilt bukan solusi utama rare-class, tetapi cocok sebagai komponen bundle.
- Seluruh 95 CSV non-raw telah dibaca penuh dan diprofilkan; bersama 19 CSV data/sample, seluruh 114 CSV tercakup. Schema, row counts, missing, duplicates, kategori kecil, dan ringkasan metrik disimpan di `artifact_csv_inventory.json`.
- Semua NPZ diinventarisasi tanpa pickle; probabilitas finite dan ternormalisasi. Object arrays hanya pada beberapa ID Fase 7 dan tidak dibaca dengan allow_pickle. Parquet train/test dibaca schema lengkap: 1.243.617×136 dan 362.245×134.
- Ketiga PDF diekstrak dengan pypdf setelah reader PDF native tidak didukung. Isinya konsisten dengan EDA/decision log lama dan tidak mengubah kesimpulan. Semua 9 PNG EDA dan 1 JPG lampiran telah diperiksa; JPG berisi enam rekomendasi opus yang sama dengan audit kataopus.
- Waktu/recency tidak boleh menjadi prioritas tanpa metadata baru: tidak ada tanggal absolut, train/test sama-sama mencakup bulan 1–12, dan adversarial AUC 0,5154 mendukung split acak. Scan memang memiliki urutan struktural dalam file, tetapi itu bukan bukti test berasal dari masa depan.

## Technical Decisions
| Decision | Rationale |
|----------|-----------|
| Audit dibagi menjadi dokumentasi/kataopus, pipeline tabular, pipeline NN, serta verifikasi data/artefak independen. | Cakupan luas dan saling independen. |

## Issues Encountered
| Issue | Resolution |
|-------|------------|
| Folder bukan repository Git. | Tidak ada status/diff Git yang dapat dipakai; semua file diinventarisasi langsung. |

## Resources
- `.planning/2026-11-25-audit-menyeluruh-dan-ide-peningkatan-met/` untuk working memory audit.
- `recommendations.md`: laporan akhir dan roadmap prioritas.
- `entity_bayes_probe.py` + `entity_bayes_reproduction.json`: reproduksi kandidat Bayesian entity evidence.
- `file_manifest.json`, `raw_data_profile.json`, `artifact_csv_inventory.json`, `npz_inventory.json`: bukti cakupan audit.
