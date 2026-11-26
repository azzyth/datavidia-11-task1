# Findings & Decisions

## Requirements
- Mulai dari reproduksi R1/R3 dan Bayesian residual nested.
- Jangan menimpa notebook, submission, atau artefak lama.
- Nested residual harus memakai inner-OOF base probabilities; outer-validation tidak boleh memengaruhi model, TE, alpha, blend, maupun scales.

## Research Findings
- Resource snapshot: 16 logical CPU (8 physical), RAM total 16 GB dengan sekitar 4,75 GB available, swap sekitar 17 GB free, disk bebas 117 GB. Satu CUDA candidate terlihat tetapi runtime compatibility tidak diuji; pipeline reproduksi tetap CPU agar setia konfigurasi.
- Strategi resource: satu training worker, tanpa model paralel, checkpoint per fold. Matriks audit sebelumnya sekitar 677 MB/fold sehingga budget harus menyisakan ruang untuk TE/LOO, XGB, dan NPZ.
- R1 existing: `kataopus/submission_fase11_lgbm.csv`; R3 hanya memiliki skor tercatat di `kataopus/final_candidates.csv`, tanpa NPZ/submission.
- Target R1 tercatat: honest fold-mean 0,5790943144540639; R3 0,5832616091417429.
- R3 tercatat unggul +0,004167294687678802 atas R1 dan positif pada 5/5 fold.
- Blok no-scan terpulihkan: 18 kolom `SCAN_DROP18` pada posisi fitur dasar 32–49; 115 + 13 LOO + 24 TE = 152 kolom model.
- LOO dihitung global train+test tanpa label, singleton -1. TE memakai inner-8 seed 20261123, kategori gabungan train+test, dan prior outer-train seperti kode asli.
- R1 scale_mean checksum: [1, 0.9782, 0.6454, 0.7937, 0.5, 0.5, 0.5]. R3: [1, 1.0245, 0.7244, 0.8326, 0.575, 0.5245, 0.5].
- Tidak ada cabang no-scan yang pernah dieksekusi/NPZ asli. Hasil harus disebut faithful reimplementation sampai parity terbukti.

## Technical Decisions
| Decision | Rationale |
|----------|-----------|
| Folder kerja baru `experiments/r1_r3_bayes/`. | Memisahkan kode/hasil baru dari aset lama. |
| Reproduksi memakai fold beku lama; residual confirmation memakai outer split baru. | Menjawab dua pertanyaan berbeda: parity dan generalisasi. |
| Parity memakai early stopping asli, residual memakai fixed 400. | R3 XGB lama berhenti sebelum cap pada sebagian fold; fixed 400 tidak akan exact, sedangkan outer early stopping tidak boleh masuk nested confirmation. |

## Issues Encountered
| Issue | Resolution |
|-------|------------|

## Resources
- Plan sebelumnya: `.planning/2026-11-25-audit-menyeluruh-dan-ide-peningkatan-met/`.
