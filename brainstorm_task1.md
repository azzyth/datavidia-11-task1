# Brainstorm Task 1 — DataVidia 11.0

**Status dokumen:** proposal, bukan hasil. Semua angka di bawah berasal dari artefak yang sudah ada di repo atau dari probe ulang yang tercatat di `artifacts/brainstorm_probe.csv`. Tidak ada model baru, tidak ada submission baru, kuota Kaggle tetap 1.
**Tanggal:** 2026-11-23 · **Tim:** #admin123 · **Metrik:** macro-F1, 7 kelas.
**Skill yang dipakai:** `scientific-brainstorming` (struktur sesi, kriteria sebelum skor, gerbang non-kompensasi), `scientific-critical-thinking` (label bukti dan pemeriksaan diri), `exploratory-data-analysis` (probe kolom mentah), `ponytail` (audit bug dan perubahan terkecil).

## 1. Pertanyaan fokus

Sisa headroom terbesar ada di mana: menambah informasi (fitur), mengganti model, atau memperbaiki lapisan keputusan? Batasan yang tidak bisa dinegosiasi: tanpa data eksternal, tanpa pseudo-label, tanpa kebocoran target antar-fold.

## 2. Fakta terverifikasi

Angka lengkap ada di `artifacts/brainstorm_probe.csv`. Ringkasnya:

| Temuan | Nilai | Bukti |
|---|---|---|
| OOF lgbm dihitung ulang dari npz | 0,504541 (fold-mean 0,504544) | cocok dengan angka tercatat 0,504544 |
| OOF xgb dihitung ulang | 0,497843 | sama dengan tercatat |
| argmax rata-rata lgbm+xgb | 0,504743 | rerata dua npz |
| final_scaled (kandidat terkirim) | 0,516565 OOF / 0,49983 LB | `metrics_summary.csv`, `submission_log.csv` |
| akurasi argmax model terkirim | 0,5852 | 727.814 benar dari 1.243.617 |
| kalibrasi pada p 0,90–0,98 | akurasi 0,9601 (n=64.373) | bucket max prob OOF |
| label asli ada di dua prob tertinggi | 0,7858 (977.254 baris) | argsort OOF blend |
| baris top-2 yang sudah benar | 0,7448 (727.814) | idem |
| error yang bisa diperbaiki pemilih top-2 | 249.440 baris (20,1%) | idem |
| batas atas bila semua error top-2 dibetulkan | 0,7226 | cocok dengan 0,7222 yang tercatat di sel 47 |

Susunan error yang bisa diperbaiki itu: normal 33,6%, konfirmasi_alamat 22,2%, gagal_antar_awal 15,9%, tertunda_operasional 12,0%, retur_pengirim 9,1%, rusak_perjalanan 4,9%, klaim_hilang 2,4%.

Dua pemeriksaan bug lebih dulu, karena keduanya bisa membatalkan seluruh pembacaan di atas:

1. **Skor OOF tereplikasi persis** dari `artifacts/oof/*.npz` bila digabung lewat `shipment_id`, bukan lewat urutan baris. Jadi tidak ada bug alignment label-probabilitas, dan angka 0,50 itu memang performa model.
2. **Model tidak overconfident.** Akurasi naik monoton bersama confidence (0,83 pada p 0,7–0,9; 0,96 pada p 0,9–0,98). Ini menutup dugaan "model yakin tapi salah karena bug kelas terbalik".

## 3. Diagnosa

Informasi yang dibutuhkan untuk sebagian besar baris **sudah ada** di 133 fitur. Model menempatkan label benar di dua kandidat teratas untuk 78,6% baris, tetapi argmax-nya hanya benar 58,5%. Jarak antara 0,7226 (batas atas pemilihan) dan 0,5166 (terkirim) adalah 0,206, sekitar 12 kali lipat gain class-scaling yang sudah diambil di Fase 7 (+0,0120). Jadi kebocoran terbesar ada di **lapisan keputusan**, bukan di kelangkaan fitur.

Probe kolom mentah yang belum jadi fitur menguatkan arah itu. `scan_events.device_type` hampir identik antar kelas (gerbang otomatis 0,428–0,431; pda 0,804–0,807). Kehadiran tipe event juga rata (event `selesai` 0,582–0,709), jumlah event mentah 5,47–5,52 per kelas. `route_segments` bahkan lebih keras: jumlah hub unik per pengiriman tepat 1,000 di ketujuh kelas, dan hub leg terakhir selalu sama dengan hub asal. Tabel rute di dataset ini bukan jejak perjalanan, hanya dua penggal dengan hub yang sama.

Satu-satunya kolom yang benar-benar memisahkan kelas adalah struktur rute untuk `rusak_perjalanan`: revisit hub asal 0,7936 vs 0,627–0,647 pada kelas lain, dan jumlah leg 2,0194 vs 1,73–1,77. Efeknya sempit (4,9% dari error yang bisa diperbaiki) tetapi nyata.

## 4. Kandidat ide

Label: **ide** = usulan, **asumsi** = belum diuji, **prediksi** = angka yang diharapkan, **bukti** = sudah terukur.

**I1 — Pemilih top-2 dengan hak abstain.** Untuk tiap baris, ambil dua kandidat teratas model sekarang, lalu biner kecil memutuskan di antaranya. Bila keyakinan biner di bawah ambang, pakai argmax lama. Dasar bukti: probe pasangan di Fase 6 mencapai AUC 0,9426 / 0,8651 / 0,8530 dengan akurasi 0,8655 / 0,7809 / 0,7819, sedangkan multikelas pada baris yang sama 0,6281 / 0,5212 / 0,5551. Selisih +0,226…+0,260 pada baris pasangan. Prediksi: +0,03…+0,10 macro-F1 bila ambang abstain disetel jujur per fold.

**I2 — Stacking one-vs-one penuh.** 21 model biner per fold, 21 kolom probabilitas sebagai meta-fitur, lalu LightGBM multikelas di atasnya. Asumsi: informasi pasangan yang sama bisa dipakai tanpa memilih dua kandidat lebih dulu. Prediksi searah I1 dengan biaya jauh lebih besar.

**I3 — Bobot per pasangan, tanpa model baru.** Perluas class-scaling 7 angka menjadi matriks 7×7 yang hanya boleh menaikkan/menurunkan pasangan tertentu, dioptimasi di OOF. Bukti pendukung: class-scaling 7 angka sudah memberi +0,0120, dan 46,2% massa error terkumpul di lima pasangan teratas (`fase6_pairs.csv`). Prediksi: +0,005…+0,015.

**I4 — Kaskade dua tahap.** Tahap 1 membagi tiga kelompok kasar (selesai / tertunda / gagal), tahap 2 memilih di dalam kelompok. Asumsi: hierarki kelas lebih mudah dipelajari daripada batas 7 arah. Tidak ada bukti langsung; bertentangan dengan temuan bahwa error menyebar ke semua kelas.

**I5 — Fitur dwell per hub.** Median `gap_hours` per hub dari `scan_events`, lalu dwell pengiriman dinormalisasi terhadap median hub-nya (bebas target, jadi tidak perlu target encoding). Asumsi: hub yang menahan barang punya dwell panjang. Bukti yang melemahkan: semua agregat scan hampir rata antar kelas.

**I6 — Latihan tahan label bising.** Label smoothing atau co-teaching, karena narasi lomba menyebut status diisi manual dan terburu-buru. Bukti yang melemahkan: kalibrasi bagus, jadi error bukan gejala label acak.

**I7 — Bagging seed dan sapuan hyperparameter.** Bukti: std antar-fold hanya 0,0008, jadi ruang naiknya sempit. Prediksi: +0,001…+0,003.

**I8 — Interaksi rute khusus `rusak_perjalanan`.** Tambah `n_leg`, flag revisit hub asal, dan hasil kali keduanya. Bukti: hanya kelas ini yang berbeda (0,7936 vs 0,64). Prediksi: +0,002…+0,005, terutama di F1 kelas rusak.

## 5. Klaster

- **Lapisan keputusan** (informasi sudah ada): I1, I2, I3, I4.
- **Lapisan informasi** (tambah sinyal): I5, I8.
- **Lapisan objektif** (ubah loss): I6, I7.

## 6. Kriteria, bobot, dan gerbang

Kriteria ditetapkan sebelum melihat skor. Skala 1–5, arah makin tinggi makin baik:

| Kriteria | Bobot | Arti skor 5 |
|---|---|---|
| headroom | 3 | batas atas yang tersentuh > +0,05 macro-F1 |
| biaya | 2 | selesai di bawah 1 jam, tanpa run-all notebook |
| risiko kebocoran/overfit | 3 | tidak menambah parameter yang di-fit ke OOF |
| bukti pendukung | 2 | sudah ada angka terukur di repo |

**Gerbang non-kompensasi:** headroom < 2 langsung gugur, tidak boleh diselamatkan skor biaya yang tinggi. Ini mencegah ide murah-tanpa-nilai menang secara aritmetika.

## 7. Matriks skor

| Ide | headroom | biaya | risiko | bukti | Skor berbobot | Status |
|---|---|---|---|---|---|---|
| I1 | 5 | 3 | 4 | 4 | **4,1** | lolos |
| I2 | 5 | 1 | 3 | 4 | 3,4 | lolos |
| I3 | 2 | 5 | 3 | 2 | 2,9 | lolos |
| I4 | 3 | 2 | 4 | 2 | 2,9 | lolos |
| I7 | 1 | 5 | 5 | 3 | 3,4 | **gugur gerbang** |
| I5 | 1 | 3 | 5 | 1 | 2,6 | gugur gerbang |
| I6 | 1 | 3 | 4 | 1 | 2,3 | gugur gerbang |
| I8 | 1 | 5 | 5 | 2 | 3,4 | gugur gerbang |

I7 punya skor berbobot setara I2 padahal nilainya sekitar +0,001. Itu contoh persis kenapa gerbang dipasang: skor kompensasi tidak boleh jadi satu-satunya penentu.

## 8. Tinjauan adversarial

**I1 — serangan terkuat.** Akurasi pasangan 0,8655 diukur di seluruh populasi pasangan, termasuk baris mudah. Baris yang benar-benar diputuskan pemilih adalah baris sulit, tempat multikelas ragu. Di situ akurasinya hampir pasti lebih rendah. Titik impasnya keras: 74,5% baris top-2 sudah benar, jadi pemilih harus tepat di atas 74,5% hanya untuk tidak kalah. Simulasi dengan error yang disebar acak malah lebih kejam lagi, karena macro-F1 memberi bobot sama pada kelas 3,0% dan 38,1%: pada akurasi 0,70 hasilnya 0,3467, pada 0,90 hasilnya 0,4506, keduanya di bawah 0,5047. Artinya keuntungan hanya muncul bila kesalahan pemilih terkonsentrasi di baris yang memang sudah sulit, bukan acak. Balasan: karena itu I1 wajib memakai hak abstain, dan wajib diukur pada subset sulit, bukan pada populasi pasangan.

**I2 — serangan terkuat.** Dua puluh satu model per lima fold berarti 105 latihan, dan setiap kolom meta harus out-of-fold atau OOF-nya menggelembung seperti kasus target encoding di D-26. Balasan: I2 hanya dipertimbangkan setelah I1 lolos, dan memakai fold beku yang sama.

**I3 — serangan terkuat.** Matriks 7×7 berarti 49 parameter yang di-fit ke OOF 1,24 juta baris. Risiko overfit ke OOF persis seperti yang membuat transfer ke LB turun 0,0167. Balasan: batasi ke 5 pasangan teratas, validasi dengan 5 fold terpisah, bukan satu set angka.

**I4 — serangan terkuat.** Pengelompokan kasar mengasumsikan semua pasangan lintas kelompok mudah. Data justru menunjukkan konfirmasi_alamat bertabrakan dengan gagal (28.174 baris) dan retur (30.080 baris), dua kelompok berbeda.

**I8 — serangan terkuat.** `seg_urutan_max` sudah ada di 133 fitur, jadi sebagian sinyal rute sudah masuk; gain-nya bisa nol.

## 9. Ide yang dibunuh bukti

Ini sama pentingnya dengan ide yang lolos, karena menghentikan pekerjaan yang sia-sia:

- **Fitur dari `route_segments`:** jumlah hub unik 1,000 dan hub terakhir selalu hub asal di ketujuh kelas. Tidak ada topologi untuk dieksploitasi.
- **Fitur dari `device_type`:** share per kelas berbeda di digit ketiga (0,428–0,431). Bising.
- **Urutan event sebagai fitur:** `scan_events` tidak punya kolom waktu absolut, hanya `gap_hours` per baris. Urutan tidak bisa dipulihkan dengan keyakinan, jadi fitur n-gram urutan tidak bisa dipertanggungjawabkan.
- **`invoice_type`:** kolom `klaim` memang menonjol (retur 0,372 vs normal 0,163), tetapi `has_klaim` dan `n_klaim` sudah ada di 133 fitur dan memuatnya.
- **Latihan tahan label bising (I6):** kalibrasi bagus di semua bucket confidence. Error-nya bukan label acak, melainkan ambiguitas nyata antar kelas yang berdekatan.
- **Simulasi "refiner hanya membetulkan":** saya buang. Model itu tidak pernah merusak prediksi yang sudah benar, sehingga menghasilkan 0,6107 pada akurasi 0,50, angka yang tidak mungkin dicapai pemilih nyata.

## 10. Pilot terbatas untuk I1

Aturan maju ditulis sebelum hasil dilihat.

- **Pasangan:** normal vs konfirmasi_alamat. Dipilih karena paling besar (746.442 baris) dan paling banyak menyumbang error yang bisa diperbaiki (33,6% + 22,2%), sekaligus sudah punya AUC 0,9426 sebagai pembanding.
- **Cara:** LightGBM biner, 5 fold dengan sha fold beku `4d6dd7c9…`, fitur 133 kolom yang sama. Prediksi hanya pada baris yang dua kandidat teratasnya berada di dalam pasangan ini.
- **Yang dilaporkan:** (a) akurasi pada subset sulit versus akurasi multikelas pada subset yang sama, (b) macro-F1 OOF penuh setelah abstain, untuk ambang 0,5 / 0,6 / 0,7 / 0,8, (c) perubahan F1 per kelas.
- **Aturan maju:** lanjut hanya bila akurasi subset sulit melampaui multikelas minimal +0,10 **dan** delta macro-F1 OOF ≥ +0,005 tanpa satu pun kelas turun lebih dari 0,01.
- **Aturan berhenti:** delta ≤ 0 di semua ambang berarti jalur lapisan keputusan ditutup, dan 0,49983 dicatat sebagai plafon dataset ini.
- **Hasil yang tidak informatif:** kenaikan hanya berasal dari kelas `normal` sementara kelas jarang stagnan. Macro-F1 akan tampak naik tanpa memperbaiki apa pun yang penting.

## 11. Keputusan

1. I1 dijalankan sebagai pilot terbatas lebih dulu. Ia satu-satunya jalur dengan headroom besar yang bisa diuji murah.
2. I2, I3, I4 menunggu hasil I1, bukan dikerjakan paralel.
3. I5–I8 ditutup oleh gerbang, bukan oleh skor.
4. Tidak ada submission baru sampai ada kandidat yang lolos aturan maju di atas. Kuota sisa 1 dipakai untuk kandidat terbaik, bukan untuk eksperimen.

**Pemicu tinjau ulang:** bila I1 gagal, brainstorm dibuka lagi hanya jika muncul kolom mentah baru atau bila skema validasi berubah. Tanpa itu, angka 0,49983 diperlakukan sebagai plafon yang wajar untuk dataset dengan sinyal selebar ini.

## 12. Batas dokumen

Semua angka di sini adalah OOF pada fold beku, bukan LB. Selisih OOF ke LB pada kandidat terkirim −0,0167, jadi setiap prediksi gain di atas masih harus dipotong sekitar 0,017 bila dipindahkan ke papan peringkat. Tidak ada angka private LB yang terlihat, dan tidak ada ide di sini yang sudah dijalankan.
## 13. Hasil pilot I1 (ditambahkan setelah hasil, bukan ditulis ulang)

Pilot dijalankan 2026-11-23 dan **gagal aturan maju**. Rinciannya di `decision_log.md` bagian 20.

| Yang diukur | Nilai |
|---|---|
| Akurasi multikelas pada subset sulit (n=104.128) | 0,6745 |
| Akurasi biner pada subset yang sama | 0,6698 |
| Akurasi biner pada populasi pasangan (kontrol) | 0,8656 (Fase 6: 0,8655) |
| Delta macro-F1 OOF terbaik, semua ambang abstain | +0,000000 |

Kesimpulannya mengubah diagnosa di bagian 3. Premis "headroom 0,206 ada di lapisan keputusan" benar
sebagai batas atas, tetapi tidak bisa dipanen dengan pemilih biner: keunggulan pasangan hanya muncul di
baris mudah, sementara di baris ambigu pemilih biner justru sedikit kalah. Batas atas 0,7226 tetap
angka yang sah, hanya saja pencapainya butuh informasi yang belum ada di fitur, bukan sekadar model
pemilih yang lebih pintar.

Status ide setelah hasil ini: I1 ditutup, I2 turun prioritas, I3 tetap terbuka. Angka 0,49983 dicatat
sebagai plafon acuan dataset.
## 14. Hasil I3 (ditambahkan setelah hasil, bukan ditulis ulang)

I3 diuji 2026-11-23 dan **ditolak**. Rincian di `decision_log.md` bagian 21.

| Yang diukur | Nilai |
|---|---|
| Baseline honest fold-mean (hitung ulang) | 0,516565 (selisih 0,00e+00 vs acuan Fase 7) |
| Honest fold-mean I3 (21 parameter pasangan) | 0,516376 |
| Delta | -0,000189, positif di 0/5 fold |
| Theta yang bertahan setelah median 5 fold | 1 dari 21 |

Class-scaling 7 angka ternyata sudah menyerap seluruh sinyal lapisan keputusan yang tersedia di OOF.
Tambahan 21 parameter per pasangan tidak menambah informasi, hanya menambah derau yang tidak bertahan
lintas fold.

Peta ide sekarang: I1 dan I3 ditutup dengan pengujian, I2 turun prioritas karena premisnya sama-sama
gugur, I4 belum diuji dan tanpa bukti pendukung. Sisa pekerjaan yang masuk akal bukan lagi mencari
model yang lebih pintar, melainkan menguji apakah ada informasi yang benar-benar belum masuk ke 133
fitur.
