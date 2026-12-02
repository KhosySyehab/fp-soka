# Konteks proyek: SOKA Hybrid Task Scheduling 2026

File ini merangkum diskusi awal (di claude.ai) supaya sesi Claude Code bisa langsung melanjutkan.
Bahasa kerja: **Bahasa Indonesia**.

## Siapa & apa
- Mahasiswa mata kuliah **Strategi Optimasi Komputasi Awan (SOKA)**, Departemen Teknologi Informasi ITS.
  Akun judge: kelompok **B-6**, dikerjakan **sendirian** (anggota lain tidak aktif).
- Tugas akhir: contest **Hybrid Task Scheduling 2026** di https://soka.it-its.id/c/hybrid-2026
- Jadwal: test run sudah dibuka · **graded dibuka Jum 4 Des 2026 00:00 WIB** · **ditutup Jum 11 Des 2026 23:59 WIB**
  · laporan final project minggu ke-15 (memakai halaman Compare, maks. 5 submission graded).
- Target realistis: **nilai judge ≥ 86 (huruf A)**; 100 praktis mustahil (lihat "Penilaian").

## Soal (ringkas)
- Assign n task ke m VM heterogen + urutan per VM: kirim `assign[i]` (indeks VM) dan `prio[i]` (kecil = duluan).
- Semua task tiba t=0, non-preemptive, 1 PE per task; VM 2-PE menjalankan 2 antrean paralel (task berikut ambil PE paling cepat kosong).
- `fitness = 0.35·M/M_LB + 0.25·C/C_LB + 0.10·DI + 0.30·SLA + 3.0·penalty` (minimasi)
  - M makespan · C = Σ ET×tarif · DI = (beban VM maks − min)/rata-rata (beban = busy/pes)
  - SLA = rata-rata tardiness/M_LB + porsi task telat (> deadline + 0,05 s)
  - penalty = pelanggaran `constraints.deadline_s` (makespan global) dan `constraints.cost_max`, relatif
- Durasi aktual ≠ estimasi. `problem.surrogate(assign, prio)` = rumus sama tapi pakai `est_length` (gratis).
  `evaluate([(assign, prio), ...])` = fitness aktual, **1 FE per solusi** (duplikat tetap bayar), dibulatkan 4 angka penting,
  batch maks 256. Hanya angka fitness yang kembali (tanpa rincian metrik).
- Budget: tight = 5×n FE, normal = 20×n FE. CPU limit: n≤300 → 15 s, ≤700 → 25 s, lebih → 40 s; wall limit = 2× CPU.
- Bila CPU/budget habis → dipakai schedule terbaik yang pernah dievaluasi.
- Aturan: satu file .py, hanya stdlib + numpy + scipy, tanpa internet, log ke **stderr** (stdout = protokol).
  Gunakan `rng` dari SDK. Kuota 10 graded/hari, 1 test run per 2 menit.
- **Aturan top 10**: algoritma tim top-10 (leaderboard gabungan 24 tim) tak boleh dipakai tim lain (nama sama atau kode ≥60% mirip),
  kecuali tim yang lebih dulu memakainya → kirim graded pertama sedini mungkin dengan **nama algoritma khas**.

## Hidden instance (penilaian)
| Kode | Dataset | n | m | Budget |
|---|---|---|---|---|
| H-G1 | GoCJ | 300 | 20 | 1.500 (tight) |
| H-G2 | GoCJ | 600 | 40 | 12.000 |
| H-G3 | GoCJ | 1000 | 64 | 20.000 |
| H-R1 | Synthetic | 500 | 32 | 2.500 (tight) |
| H-R2 | Synthetic | 800 | 52 | 16.000 |
| H-R3 | Synthetic | 1000 | 64 | 5.000 (tight) |
| H-S1 | SDSC | 300 | 20 | 6.000 |
| H-S2 | SDSC | 600 | 40 | 3.000 (tight) |
| H-S3 | SDSC | 1000 | 64 | 20.000 |
Setiap instance dijalankan 3 seed. Graded juga diverifikasi ulang dengan CloudSim Plus.

## Penilaian (dari soka/scoring.py)
Nilai = round(0,60·Q + 0,10·S + 0,15·E + 0,15·K), rata-rata 9 instance. Huruf: A ≥86, AB ≥76, B ≥66, BC ≥61, C ≥56.
- **Q**: median fitness antar-seed, linear antar-anchor (BKS→100, GA→80, best heuristic Max-Min+EDD→50, random→10, 2×random→0).
- **S**: CV fitness antar-seed ≤0,5% → 100, ≥5% → 0.
- **E**: rata-rata Q dari best-so-far saat FE terpakai 10/25/50% (checkpoint yang tak tercapai diisi hasil akhir,
  jadi berhenti lebih awal dengan hasil bagus tidak dirugikan).
- **K**: violation = SLA + 3·penalty; Rbest (paling patuh)→100, R1 (heuristik)→50, R0 (random)→0. K dan Q saling tarik.
- Anchor public instance ada di `instances/*.json` (`anchors`, `compliance_refs`).

## Temuan dari isi kit
- `soka/` = kode oracle/harness/scoring yang sama dengan server; `local judge` identik dengan server untuk public instance.
- `instances/*.oracle.json` berisi durasi AKTUAL public instance → boleh dipakai untuk riset/kalibrasi offline
  (tidak tersedia saat graded!).
- Konfigurasi VM tetap (`soka/vmconfig.py`): SMALL 40% (1 PE, 500 MIPS, 1 GB, 0.02/s), MEDIUM 30% (1 PE, 1000, 2 GB, 0.05),
  LARGE 20% (2 PE, 1000, 4 GB, 0.12), XLARGE 10% (2 PE, 2000, 8 GB, 0.30). Biaya per satuan kerja: SMALL termurah, XLARGE ~4×.
- Deadline (bocor di `meta`): `d_i = est_i / mean(MIPS) + U(0.15, 1.0) × makespan_norm`.
- Constraint RAM hanya aktif di P-R-N (profil "constrained"). Di public instance `deadline_s`/`cost_max` = None,
  dan tidak ada `vm_mips_actual` — tapi kode mendukung keduanya (`perturb_mips` ±%), jadi **hidden instance mungkin memakainya**.
  Solver wajib tetap benar bila cost cap / deadline global / MIPS aktual berbeda muncul.
- Galat estimasi: rasio aktual/estimasi per task 0,27–1,58 (median ≈1), tapi **total aktual 7–43% > estimasi**.
  SDSC & Synthetic: task berestimasi besar ~1,4× lebih lama; GoCJ: task besar justru dilebih-lebihkan (~0,6–0,75×).
  `calibration.json` memuat model galatnya (persentil faktor galat + tabel kondisional per bin panjang).
- Akurasi surrogate (Spearman vs oracle, 300 tetangga dari EDD-MCT): P-R-T/P-S-T 0,84–0,95 (bisa dipercaya untuk ranking);
  P-G-T 0,52–0,73; **P-R-N 0,25–0,40 (lemah)**. Nilai absolut surrogate meleset besar (mis. 1,38 vs aktual 2,00 di P-R-T).
- Kecepatan surrogate: ~0,1–0,5 ms per evaluasi penuh (SDK maupun numpy) → puluhan ribu evaluasi per run masih muat.
- Contoh program butuh `--sdk soka_sdk.py` saat dijalankan dari folder `examples/`.

## Baseline (tournament.py, 6 public instance × 3 seed)
| Solver | Nilai | Q | S | E | K |
|---|---|---|---|---|---|
| examples/local_search | 66 (B) | 61.7 | 89.8 | 60.0 | 71.1 |
| examples/edd_mct | 56 (C) | 45.0 | 100 | 45.0 | 82.8 |
Catatan: local_search menaikkan Q tapi menurunkan K (deadline dikorbankan), S kurang stabil, dan di instance normal hanya memakai
~25% FE karena CPU time habis duluan.

## Strategi yang disepakati
**Satu kerangka bersama, banyak "mesin pencari"** (agar perbandingan adil untuk laporan):
```
[surrogate numpy (+koreksi estimasi)] → [konstruktor heuristik] → [MESIN PENCARI] → [manajer FE + constraint] → schedule
```
- Bandingkan 2 sumbu: algoritma (heuristik / SA-ILS / GA / opsional Tabu) × strategi FE (evaluator mentah / surrogate / surrogate terkoreksi).
- Heuristik: EDD-MCT, Max-Min+EDD (anchor), Min-Min, 1 heuristik sadar biaya+deadline buatan sendiri.
- Metaheuristik dijalankan di surrogate; FE hanya untuk menyaring kandidat terbaik & mengukur kepercayaan surrogate.
- Kandidat heuristik terbaik dievaluasi di FE awal (E aman); tidak pernah kirim duplikat (hash); pengaman `time.process_time()` dengan cadangan ~20%.
- Algoritma hampir deterministik → S ≈ 100. Hindari instance yang "jeblok" (TLE, cost cap) — lebih merusak daripada untung kecil di instance lain.
- Setiap metaheuristik diberi batas waktu kerja (±½ hari); kalau tidak mengalahkan heuristik terbaik, catat untuk laporan lalu lanjut.

## Timeline (solo)
| Tanggal | Fokus |
|---|---|
| Sel 1 Des | ✅ analisis soal & kit, ✅ tournament.py, setup lingkungan |
| Rab 2 Des | kerangka bersama: surrogate numpy + koreksi estimasi, constraint, manajer FE; 4 heuristik; test run server |
| Kam 3 Des | mesin pencari SA/ILS + GA (+Tabu opsional); turnamen semalaman; uji ketahanan (1000 task, cost_max, MIPS ±10%, budget 5n) |
| Jum 4 Des | pilih hybrid v1 → **graded #1 pagi** (klaim nama); Strategy card |
| Sab 5 – Sen 7 | iterasi pemenang, 3–4 graded/hari, satu perubahan per graded |
| Sel 8 Des | graded 4 finalis pembanding (heuristik, SA, GA, hybrid) untuk halaman Compare |
| Rab 9 Des | code freeze, rapikan, latihan menjelaskan kode |
| Kam 10 Des | graded final, tandai ★ |
| Jum 11 Des | cadangan saja |

## Aturan kerja dengan AI (PENTING)
- Penggunaan AI boleh **asal dideklarasikan** di Strategy card (tidak memakai / konsep / debug / menulis kode).
- Ada **ujian lisan** dengan pertanyaan otomatis dari kode, trace run, dan Strategy card ("baris 41 memakai berapa FE?").
  Kode yang tidak bisa dijelaskan dapat membatalkan nilai submission.
- Ada **pemeriksa kemiripan** terhadap kode tim lain dan jawaban chatbot (mengganti nama variabel tidak menolong).
- Cara kerja: Claude boleh menulis penuh **alat bantu** (tournament.py, skrip analisis/kalibrasi, generator instance uji).
  Untuk **solver yang di-submit**: bahas ide dulu → mahasiswa menulis/mengetik ulang & memodifikasi → Claude me-review/debug.
  Jelaskan setiap komponen dengan cukup rinci agar bisa dipertanggungjawabkan saat ujian lisan.
- Catat alasan setiap perubahan (bahan laporan & ujian lisan) di `NOTES.md`.

## Perintah berguna
```bash
source .venv/bin/activate
python judge.py run solver.py --instance instances/P-G-T.json            # satu run (solver.py di root, sebelah soka_sdk.py)
python tournament.py solvers/a.py solvers/b.py                           # semua instance × seed 1 2 3, ada cache
python tournament.py solvers/a.py --instances P-G-T P-S-T --seeds 1      # uji cepat
python tournament.py --report                                            # tampilkan ulang dari cache
```
- tournament.py: default berurutan (`-j 1`); paralel berlebih → TLE palsu (wall limit = 2× CPU). Hasil: `results/summary.txt`,
  `results/runs.csv`, `results/cache.jsonl`. Solver di `solvers/` boleh memakai `soka_sdk` (otomatis disalin).
- Lingkungan: WSL Ubuntu + Antigravity IDE. Server memakai Python 3.12.
