# NOTES — catatan keputusan & eksperimen (bahan laporan + ujian lisan)

## 2026-12-02 · Eksperimen E1: koreksi estimasi untuk surrogate
Alat: `tools/surrogate_corr.py` (ditulis Claude, alat bantu, bukan solver). Mentahan: `results/surrogate_corr.{csv,txt}`,
`results/length_corr.csv`. Perintah: `python tools/surrogate_corr.py --seeds 1 2 3 --pool 300 --mc 8` (~100 s).

**Pertanyaan.** Surrogate SDK memakai `est_length` apa adanya. Bisakah panjang task dikoreksi dulu (L̂) agar ranking
kandidat oleh surrogate lebih mirip ranking oracle aktual?

**Temuan awal tentang galat (penting untuk menjelaskan desain).**
- `calibration.json → estimate_error.conditional_table`: 20 bin × 51 kuantil dari r = est/aktual. Bin disusun menurut
  **peringkat panjang AKTUAL** di dalam instance (bin 0 = terpendek). Bukti: dikelompokkan menurut aktual, median est/L
  di keenam instance hampir sama (≈1,3 → 1,2 → 1,0 → 0,8 → 0,68).
- Dikelompokkan menurut **estimasi** (yang kita lihat saat runtime), polanya berbeda per keluarga: SDSC/SYN-T task
  ber-est besar ≈1,47× lebih lama; GoCJ justru ≈0,57×. Penyebabnya *regression to the mean*: rentang panjang GoCJ sempit,
  jadi est "raksasa" kebanyakan task sedang yang kena galat besar. Rentang SDSC sangat lebar, jadi peringkatnya bertahan.
  ⇒ tabel tidak boleh dipakai langsung dengan bin = peringkat est (varian `calib-naif` membuktikannya: GoCJ rusak).

**Varian yang dibandingkan** (L̂ menggantikan est di rumus surrogate yang sama):
| varian | ide | boleh saat graded? |
|---|---|---|
| none | L̂ = est | ya |
| global | est × (Σaktual/Σest dari instance lain keluarga sama) | ya (konstanta ditanam) |
| calib-naif | est × E[1/r] dari tabel, bin = peringkat est | ya |
| calib-bayes | L̂ = E[L \| est], EM (lihat bawah) | ya (tabel ditanam) |
| bin-family | est × f[kuintil est], f dari instance lain keluarga sama | ya (5 konstanta/keluarga) |
| bin-self | sama, f dari instance itu sendiri | **tidak** (curang, batas atas) |
| mc-bayes | rata-rata fitness dari K=8 sampel posterior | ya, tapi 8× lebih mahal |

Kolam kandidat per instance × seed (1, 2, 3), masing-masing 300 schedule: `lokal(1)` = 1 langkah acak dari EDD-MCT;
`sedang(10)` = 10 langkah; `global` = EDD-MCT acak (kunci + pilih 1 dari 3 VM terbaik).

**Hasil: Spearman ρ, rata-rata 6 instance × 3 seed**
| varian | lokal(1) | sedang(10) | global | bias fitness | MAE \|log L̂/L\| (rentang) |
|---|---|---|---|---|---|
| none | 0,724 | 0,717 | 0,575 | **−24%** | 0,28–0,33 |
| global | 0,699 | 0,715 | 0,599 | −4% (tak stabil: P-R-N +17%) | 0,31–0,45 |
| calib-naif | 0,725 | 0,696 | 0,719 | +7% | 0,20–0,42 |
| **calib-bayes** | **0,792** | 0,827 | **0,795** | **−0,2%** | **0,21–0,26** |
| bin-family | 0,737 | 0,773 | 0,653 | −4% | 0,20–0,36 |
| bin-self (curang) | 0,754 | 0,782 | 0,679 | −4% | 0,18–0,32 |
| mc-bayes K=8 | 0,785 | **0,847** | 0,784 | +0,7% | – |

Regret rata-rata (kolam lokal): none 0,87% · calib-bayes 0,51% · mc-bayes 0,22%.

**Kesimpulan.**
1. `calib-bayes` paling baik secara keseluruhan, tidak bocor, dan biasnya ≈0. Lonjakan terbesar ada di instance yang
   tadinya lemah: P-G-T 0,49→0,65 (lokal) dan 0,35→0,73 (global); P-R-N 0,58→0,69 dan 0,29→0,82.
2. Faktor per kelompok ukuran (bin-*) cuma sedikit membantu. Versi curangnya pun kalah dari calib-bayes. Jadi sisa galat
   sebagian besar berupa noise per task yang tidak bisa dikoreksi; plafon realistis ρ ≈ 0,8–0,9.
3. `bin-family`/`global` rapuh: P-R-T (SYN normal) dan P-R-N (SYN constrained) punya rasio total berbeda (1,42 vs 1,11).
   Faktor yang ditanam bisa meleset di hidden instance.
4. Pengecualian: di SDSC kolam global, calib-bayes lebih buruk (P-S-T 0,84→0,66). Jangan dihapus; catat sebagai
   kelemahan, lalu diuji lagi di trajektori pencarian sungguhan.
5. mc-bayes sedikit lebih baik di regret dan kolam sedang, tapi 8× lebih mahal. Kandidat opsi untuk tahap penyaringan
   akhir (sedikit kandidat), bukan untuk loop pencarian.
6. Nilai absolut surrogate yang dikoreksi kini hampir tak bias (−24% → ±2%). Berguna untuk memprediksi pelanggaran
   `cost_max`/`deadline_s` kalau muncul di hidden instance.

**Catatan implementasi untuk solver.**
- Solver satu file → `calibration.json` tidak tersedia saat graded. Tabel harus ditanam. Tabel 20×21 kuantil (interpolasi
  dari 51) memberi MAE yang sama. L̂ per task bisa bergeser sampai ~30% di GoCJ, karena hasilnya peka terhadap kehalusan
  kepadatan r (bandwidth KDE 0,06 di log r). Jadi bandwidth adalah parameter yang perlu disebut di laporan.
- Biaya: EM 200 titik grid × 60 iterasi ≈ 40–60 ms untuk n ≤ 1000 (sekali per run).

## 2026-12-02 · Solver v0 `solvers/kalibra.py` (fondasi, belum ada mesin pencari)
Ditulis oleh Claude atas permintaan mahasiswa → di Strategy card deklarasikan AI = "menulis kode".
Isi: `TABEL_R` (20×21, dari `tools/export_calib.py`) · `koreksi_bayes()` (EM, ~25–50 ms) · `Surrogate` numpy ·
`edd_mct()` · `solve()` yang mengevaluasi EDD-MCT berbasis est dan berbasis L̂ (2 FE) lalu mengambil yang terbaik.

**Verifikasi** (`python tools/check_surrogate.py solvers/kalibra.py`): Surrogate(est) identik dengan surrogate SDK dan
Oracle(use_true=False); Surrogate(aktual) identik dengan Oracle(use_true=True), juga dengan deadline_s/cost_max aktif.
Selisih maks 5e-14. Kecepatan 0,10–0,21 ms/eval (SDK 0,24–0,68 ms) → ~3× lebih cepat.

**Bug penting yang ditemukan:** numpy di bawah batas memori judge (512 MB) → `OpenBLAS error: Memory allocation still
failed`, solver mati dengan 0 FE. Perbaikan: set `OPENBLAS_NUM_THREADS=1` (dan OMP/MKL) SEBELUM `import numpy`.
Semua solver yang memakai numpy wajib begini.

**Hasil turnamen (6 instance × 3 seed):** kalibra 57 (Q 46,3 · S 100 · E 46,3 · K 81,8) vs edd_mct 56, local_search 66.
EDD-MCT yang dibangun dengan L̂ lebih baik dari versi est di 4/6 instance (P-R-N 1,208 → 1,136; P-R-T 2,004 → 1,928;
P-S-T 1,805 → 1,739); di P-G-T sama. Log P-R-N: surrogate mentah 0,911, terkoreksi 1,180, aktual 1,208 untuk schedule
yang sama → koreksi menghapus sebagian besar bias.

## 2026-12-02 · Solver v1 `solvers/kalibra.py` (heuristik + SA surrogate + saring FE + LS-FE)
Alur `solve()`:
- **A.** 7 konstruktor (EDD-MCT, Max-Min+EDD, Min-Min, greedy sadar-fitness × est/L̂) dinilai FE.
- **B.** SA di surrogate terkoreksi selama 60% sisa CPU, dengan evaluasi delta (`Jadwal`).
- **C.** ±20 snapshot elite SA dinilai FE.
- **D.** LS-FE: tiap putaran 200 tetangga → 16 terbaik menurut surrogate dinilai FE → pindah bila fitness aktual membaik.
`v0` diarsipkan di `solvers/kalibra_v0.py`.

**Komponen & verifikasi.**
- `Jadwal` = daftar task per VM + ringkasan per VM (C, busy, tard, late, sfin). Satu langkah hanya mensimulasikan ulang
  1–2 VM. `tools/check_delta.py`: identik dengan Surrogate penuh (selisih < 1e-13), 13–19 µs per langkah vs
  0,14–0,31 ms evaluasi penuh. SA mencapai 0,6–1,5 juta langkah per run.
- Langkah SA: 45% PINDAH (separuh dari VM kritis, sisip di posisi EDD) · 30% TUKAR antar-VM · 25% URUT ulang di VM.
  Suhu: T0 = median kenaikan / ln 5, turun geometris terhadap waktu ke T0/1000.
- Max-Min memang wajib ada: di P-R-T EDD-MCT 2,00 vs Max-Min 1,47. Titik awal SA = heuristik dengan fitness AKTUAL terbaik.

**Bug 2: TLE wall time di budget normal.** Run pertama P-G-N/P-R-N TLE (50 s / 80 s) walau CPU solver hanya 80%.
Penyebab: harness menghitung tiap FE di prosesnya sendiri → tidak memakan CPU kita, tetapi memakan WALL time
(limit wall = 2× CPU). ±10 ribu FE × n=600 ≈ 30 s. Perbaikan: LS-FE juga berhenti di 75% `time_limit_s` (wall).
Akibatnya budget normal hanya terpakai ±56–60% FE.

**Hasil turnamen (6 instance × 3 seed):**
| solver | Nilai | Q | S | E | K |
|---|---|---|---|---|---|
| **kalibra v1** | **78 (AB)** | 78,7 | 84,4 | 75,6 | 74,9 |
| local_search (contoh) | 66 (B) | 61,5 | 90,8 | 59,8 | 71,1 |
| kalibra v0 | 57 (C) | 46,3 | 100 | 46,3 | 81,8 |
Q per instance: P-G-T 78 · P-G-N 74 · P-R-T 66 · P-R-N 84 · P-S-T 81 · P-S-N 89.

**Kelemahan untuk iterasi berikut (target ≥ 86):**
1. **S** 67–76 di P-G-T, P-G-N, P-R-N. Fitness antar-seed menyebar 3–4% (P-G-T 1,12–1,17; P-R-N 0,94–0,98). SA tiap
   seed berakhir di lembah berbeda, dan di GoCJ surrogate paling lemah, jadi saringan FE tidak selalu menemukan yang
   terbaik. Ide: beberapa rantai SA + saringan FE yang lebih lebar; LS-FE lebih lama di GoCJ.
2. **K** turun 81,8 → 74,9: SA mengorbankan SLA demi makespan/biaya. K berbobot 15%, Q 60%. Ide: uji bobot SLA
   sedikit dinaikkan di objektif SA (trade-off, ukur keduanya).
3. **P-R-T** (Q 66) paling jauh dari BKS: tight budget, rentang panjang SYN lebar.
4. **Budget normal hanya terpakai ±60%** karena wall time. Ide: pembagian CPU SA vs LS-FE disesuaikan dengan budget/n.

## 2026-12-02 · Eksperimen S1: multi-rantai SA (perbaikan S)
**Diagnosis (log per fase v1).** Hasil SA menurut surrogate nyaris identik antar-seed (P-G-T 1,0887 / 1,0893 / 1,0891),
tetapi fitness AKTUAL snapshot terbaiknya menyebar (1,147 / 1,215 / 1,19). Ada banyak solusi yang sama bagusnya menurut
surrogate, namun berbeda di dunia nyata karena galat per task. Satu rantai = satu "undian" → hasil bergantung
keberuntungan. LS-FE menyumbang perbaikan besar di GoCJ/P-R-N (≈ −0,04), hampir nol di SDSC.
**Ide:** beberapa rantai SA pendek dari titik awal berbeda (heuristik dengan fitness aktual ≤ 110% terbaik). Semua
snapshot disaring FE → lebih banyak undian independen. SA sudah konvergen, jadi rantai ¼ waktu tetap mencapai
surrogate ≈ 1,09 di P-G-T.
Kode: `KONFIG` di kepala solver; varian dibuat dengan `tools/make_variant.py` (hanya baris KONFIG yang berbeda).

**Jebakan metodologi: `tournament.py -j 4` TIDAK valid untuk solver yang memakai banyak FE.** Harness keempat run
berjalan sebagai thread dalam SATU proses Python → evaluasi FE antre di GIL. P-G-T: wall 10 s → 24 s, FE terpakai
100% → 7%; LS-FE kelaparan. Perbandingan antarvarian di bawah kondisi sama masih memberi arah, tetapi angka absolut
dan kesimpulan tentang porsi waktu LS-FE tidak sah. Mulai sekarang semua eksperimen berurutan (-j 1).

Hasil (-j 4, 3 instance × 5 seed, hanya untuk arah):
| varian | Q | S | K |
|---|---|---|---|
| r1 (1 rantai, porsi_sa 0,6) | 74,3 | 78,5 | 64,7 |
| **r4 (4 rantai, 0,6)** | **80,1** | **85,2** | **70,6** |
| r4_sa35 (4 rantai, 0,35) | 77,4 | 83,1 | 64,4 |
| r8_sa35 (8 rantai, 0,35, 12 snapshot) | 77,6 | 79,3 | 64,4 |
→ 4 rantai unggul di ketiga instance. Diulang berurutan (eksp S2) untuk angka yang sah.

**Eksp S2 (berurutan, sah; P-G-T, P-G-N, P-R-N × 5 seed):**
| varian | Nilai (3 inst.) | Q | S | E | K |
|---|---|---|---|---|---|
| r1 (= v1) | 78 | 82,7 | 59,9 | 76,5 | 74,7 |
| **r4** | **82** | **83,0** | **87,8** | **80,7** | **75,9** |
| r4_sa35 | 81 | 81,8 | 86,8 | 77,9 | 74,3 |
- S per instance r1 → r4: P-G-T 63 → 89, P-G-N 73 → 79, P-R-N 44 → 96. Rentang P-R-N 0,931–1,002 menjadi 0,941–0,956.
- Q praktis sama. Rantai yang lebih pendek tidak merugikan karena SA sudah konvergen.
- Porsi SA 0,35 (lebih banyak waktu LS-FE) tidak membantu → porsi_sa tetap 0,6.
**Keputusan:** `rantai = 4` menjadi default (v2).

## 2026-12-02 · Turnamen v2 (rantai = 4), 6 instance × 3 seed, berurutan
| solver | Nilai | Q | S | E | K |
|---|---|---|---|---|---|
| **kalibra v2** | **82 (AB)** | 83,8 | 88,8 | 80,8 | 74,1 |
| kalibra v1 | 78 (AB) | 78,7 | 84,4 | 75,6 | 74,9 |
| local_search | 66 (B) | 61,5 | 90,8 | 59,8 | 71,1 |
Per instance (Q / S): P-G-T 91/45 · P-G-N 81/97 · P-R-T 70/97 · P-R-N 86/94 · P-S-T 87/100 · P-S-N 88/100. Tanpa TLE.
- **Sisa masalah S: P-G-T.** Seed 3 = 1,1775 vs seed 1–2 = 1,109 / 1,104. Di eksp S2 (5 seed) S P-G-T 89; jadi
  pencilan GoCJ masih muncul sesekali (surrogate GoCJ paling lemah + budget ketat 1.500 FE).
- **P-R-T** (Q 70) dan **K** (74) adalah sumber poin berikutnya. Untuk A (≥ 86) masih butuh ±4 poin.

## 2026-12-03 · Eksperimen K1: menukar fitness dengan kepatuhan (bobot SLA tambahan)
**Alasan (hitungan dari rubrik).** Nilai = 0,6·Q + 0,15·K + …; K memakai pelanggaran v = SLA + 3·penalty, linear
Rbest → 100, R1 → 50. Turunkan v sebesar δ → nilai naik 0,15·50/(R1 − Rbest)·δ. Naikkan fitness sebesar ΔF → nilai
turun 0,6·(kemiringan Q)·ΔF. Di optimum fitness murni, menurunkan SLA "membayar" komponen lain dengan laju 0,3 (bobot
SLA di fitness). Jadi bobot TAMBAHAN yang optimal untuk nilai = 0,15·K_slope / (0,6·Q_slope):
| instance | Q_slope (ruas tempat Q kita) | K_slope | ekstra optimal |
|---|---|---|---|
| P-G-T | 222 (A2–A3) | 357 | 0,40 |
| P-G-N | 274 | 365 | 0,33 |
| P-R-T | 1079 (A1–A2, curam) | 374 | 0,09 |
| P-R-N | 247 | 269 | 0,27 |
| P-S-T | 213 | 231 | 0,27 |
| P-S-N | 226 | 441 | 0,49 |
Anchor tidak tersedia saat runtime, jadi dipilih satu konstanta lewat eksperimen.

**Implementasi.**
- Objektif pencarian (SA + penyaringan surrogate) = fitness + ekstra·v, dengan v dari surrogate terkoreksi.
- FE hanya mengembalikan fitness, jadi penyaringan FE dan LS-FE memakai skor = F_aktual + ekstra·v_surrogate.
- `ManajerFE.best` = skor terkecil; solusi final = best menurut skor.
- `tools/check_delta.py` (bagian 4) membuktikan v == SLA + λ·penalty versi oracle (L̂) dan objektif == fitness +
  ekstra·v, juga setelah langkah diterapkan (selisih ≤ 8e-14).
- Varian: e0 (kontrol = v2), e15, e30, e60; 6 instance × 3 seed, berurutan. Hasil: `results/eksp_K1.txt`.

**Hasil K1 (6 instance × 3 seed, berurutan):**
| varian | Nilai | Q | S | E | K |
|---|---|---|---|---|---|
| e0 (kontrol = v2) | 83 | 84,4 | 93,6 | 80,9 | 73,9 |
| **e15** | **84** | 84,1 | 93,7 | 81,4 | 76,4 |
| e30 | 82 | 82,8 | 92,3 | 79,5 | 77,0 |
| e60 | 82 | 82,4 | 91,1 | 79,6 | 77,2 |
- K naik konsisten seiring ekstra (73,9 → 77,2), tetapi Q turun dari e30 ke atas.
- **P-R-T** paling sensitif, sesuai hitungan (ekstra optimal 0,09; Q di ruas curam A1–A2): e30 → Q 60. Selisih fitness
  kecil di P-R-T = selisih Q besar (median e0 1,4443 vs e15 1,4515 → Q 78 vs 71). Instance ini juga paling berisik.
- Selisih 1 nilai antar e0/e15 masih dalam derau 3 seed (e0 = kode v2, kali ini 83; turnamen v2 sebelumnya 82).
**Keputusan:** `ekstra_sla = 0,15` (v3). Nilai tertinggi; kenaikan K +2,5 terlihat di 4/6 instance, Q praktis tetap.
Bobot lebih besar tidak dipakai karena merusak instance dengan Q di ruas curam (pola P-R-T bisa muncul di hidden).

## 2026-12-03 · Test run server pertama & eksperimen FE1 (pemakaian FE di budget normal)
**Test run server** (v3, nama algoritma "Multi-chain SA + surrogate Bayes + seeding Max-Min/EDD-MCT + FE local search"):
P-G-N F=1,150 (Q≈85), P-R-N F=0,9504 (Q≈83), P-R-T F=1,4512 (Q≈71); semua OK, CloudSim match, waktu 39/50 s, 61/80 s,
24/50 s. Hasil dalam rentang lokal. **Temuan:** di server budget normal hanya terpakai ±⅓ FE (P-G-N 4.353 vs lokal ±6.900).
Sebab: CPU server ±2× lebih lambat (SA 95 rb vs 220 rb langkah per rantai; CPU per putaran LS-FE 18 vs 8 ms) dan
round-trip FE lebih mahal. LS-FE di budget normal dibatasi WALL time, bukan budget → setiap detik SA = FE yang hilang.
**Alat:** `tournament.py --fe-lambat F` menambah sleep (F−1)× lama evaluasi tiap FE di harness lokal (hasil di cache
terpisah). F=4 → pemakaian FE lokal ≈ server (P-G-N ±4.900).
**Perubahan solver:** KONFIG baru `porsi_sa_n` (porsi SA untuk budget normal, > 5n FE) dan `wall` (batas wall LS-FE).
**Hasil FE1** (`--fe-lambat 4`, P-G-N/P-R-N/P-S-N × 3 seed, berurutan):

| Varian | wall | porsi_sa_n | Nilai | Q | S | E | K | FE terpakai |
|---|---|---|---|---|---|---|---|---|
| w75 (= v3) | 0,75 | 0,60 | 83 | 83,3 | 91,6 | 81,3 | 77,6 | 40–44% |
| w82 | 0,82 | 0,60 | 84 | 84,2 | 97,4 | 82,3 | 76,7 | 46–51% |
| w82_sa35 | 0,82 | 0,35 | **86** | **87,8** | 95,2 | 84,0 | 77,7 | 54–60% |
| w82_sa15 | 0,82 | 0,15 | 86 | 86,2 | 97,1 | 83,1 | 78,1 | 61–68% |

Rata-rata fitness: P-R-N 0,968 → 0,932–0,938 (semua varian w82); P-G-N berderau (GoCJ: w82 kebetulan buruk 1,181).
SA lebih pendek tetap cukup karena SA sudah konvergen; LS-FE (diputuskan fitness AKTUAL) lebih berharga per detik.
**Keputusan:** `wall = 0,82`, `porsi_sa_n = 0,35` (v4). Bukan 0,15: emulasi tidak memperlambat CPU solver, padahal di
server SA sudah hanya dapat ±½ langkah → 0,15 di server = SA sangat pendek (berisiko). Cadangan waktu di server:
P-G-N ±41 + 1,7 s overhead = ±43/50 s; budget ketat tidak berubah (porsi_sa tetap 0,6).
**Konfirmasi v4 di server (test run, 1 seed acak):** P-G-N FE 4.353 → 6.033, waktu 41,7/50 s, F 1,150 → 1,138
(Q 84,9 → 88,2). P-R-N FE 5.158 → 6.900, waktu 66,3/80 s, F 0,9504 → 0,9565 (Q 82,8 → 81,3; dalam rentang derau seed
lokal 0,925–0,968 — snapshot awal kebetulan lebih buruk 1,013 vs 0,988, LS-FE justru memperbaiki lebih banyak:
−0,057 vs −0,037). Overhead server di luar wall solver ±0,7 s. CloudSim match. → v4 dipakai untuk graded #1.

## 2026-12-05 · Graded #1 & uji kelayakan identifikasi probe (eksp P1)
**Graded #1 (v4, 4 Des 09:52):** 82 (AB), Q 83,1 · S 94,8 · E 80,3 · K 73,4 — peringkat 12. Terlemah: n=1000
(H-S3 Q 67, H-G3 S 71): FE terpakai hanya 26% (normal) / 80–86% (H-R3 ketat) karena dibatasi wall time.
**Leaderboard:** tim Q 94–99 hampir semua memakai identifikasi panjang task lewat FE ("probe", "system identification",
"ballast weighing"). Plafon pendekatan koreksi-statistik kita: galat per task tetap ±15–20% (Bayes).
**Ide probe (versi kita, `tools/probe_feas.py`):** VM probe v = VM paling lambat yang eligible. Jadwal dasar B_v = jadwal
heuristik, v dikosongkan lalu diberi "pemberat" sampai v selesai ±1,25× lebih lambat dari VM lain (v pasti penentu
makespan). Probe task i = B_v + task i dipindah ke v (urutan terakhir) → makespan naik L_i/mips_v. Δ = F(probe) − F(B_v)
(dibulatkan 4 angka penting). L_i didapat dengan INVERSI MODEL: cari x sehingga selisih Fsim (surrogate penuh dengan L̂,
L_i = x) = Δ, bisection; 3 sapuan Jacobi (L̂ ← hasil). Biaya ≈ 1 FE/task + 1 FE/jadwal dasar (≈ 1,0n FE).
Dua VM probe per kelas RAM (pemberat VM satu diprobe di VM lain); kelas RAM besar memakai VM 2-PE.
**Hasil P1** (Spearman surrogate vs fitness aktual, 300 tetangga jadwal bagus; galat = |L̂/L − 1|):

| Instance | Spearman est | Bayes | **probe** | galat median Bayes → probe | FE |
|---|---|---|---|---|---|
| P-G-T | 0,650 | 0,674 | **0,973** | 0,197 → 0,013 | 302 |
| P-G-N | 0,754 | 0,914 | **0,979** | 0,180 → 0,007 | 602 |
| P-R-T | 0,893 | 0,924 | **0,998** | 0,152 → 0,024 | 502 |
| P-R-N | 0,583 | 0,765 | **0,985** | 0,150 → 0,007 | 806 |
| P-S-T | 0,951 | 0,904 | **0,999** | 0,147 → 0,051 | 302 |
| P-S-N | 0,982 | 0,976 | **1,000** | 0,133 → 0,121 | 602 |

Resolusi: F ≈ 1,2–2,4 → satuan pembulatan 0,001 → ΔL ≈ 0,001·mips_v·M_LB/0,35. Task besar (yang menentukan makespan &
biaya) teridentifikasi ±0,1–1%; task kecil SYN/SDSC tidak (galat 40–90%) — di sana prior Bayes lebih baik. Menjepit L̂
Bayes ke interval probe ("gabung") membantu task kecil tapi merugikan task yang terukur presisi → pakai aturan: interval
sempit → nilai probe, interval lebar → Bayes dijepit. Spearman praktis sama.
**Kesimpulan:** layak. Catatan untuk solver: inversi offline 20–120 s (surrogate penuh) → di solver perlu inversi cepat
(evaluasi delta per VM + Newton/secant).

## 2026-12-05 · v5a: identifikasi probe di solver (eksp P2)
**Implementasi** (`identifikasi()`, bagian 6b): sama seperti P1, tetapi inversi memakai evaluasi DELTA Jadwal (hanya VM
asal & VM probe yang disimulasikan ulang) → ±1–2 s CPU untuk n=800 (offline 120 s). Setelah identifikasi: surrogate
memakai L_id, 4 heuristik dibangun ulang dengan L_id (dinilai FE), lalu SA → saring snapshot → LS-FE seperti v4.
**Bug & perbaikan:** selisih fitness probe TIDAK monoton di x — bila x sangat besar, task i juga menjadi penentu
makespan di jadwal DASAR (VM asalnya) sehingga selisih turun lagi → akar palsu (P-S-T: task 30 jt MI teridentifikasi
1,5 miliar, surrogate 33). Solusi `akar_dekat()`: pindai grid log 13 titik di [0,2; 5]×prior, ambil perubahan tanda
terdekat ke prior, lalu regula falsi (Illinois). Alat debug: `tools/probe_debug.py`.
**Hasil P2** (6 instance × 3 seed, kecepatan lokal; dan instance normal dengan `--fe-lambat 4`):

| Solver | Nilai | Q | S | E | K |
|---|---|---|---|---|---|
| v3 (e15) | 84 | 84,1 | 93,7 | 81,4 | 76,4 |
| **v5a** | **93** | **97,4** | **100** | 89,2 | 77,4 |
| v4 (w82_sa35), normal, lambat×4 | 86 | 87,8 | 95,2 | 84,0 | 77,7 |
| **v5a**, normal, lambat×4 | **94** | 96,0 | 100 | 95,6 | 77,2 |

Q per instance v5a: P-G-T 97,6 · P-G-N 96,5 · P-R-T 100 · P-R-N 95,5 · P-S-T 98,6 · P-S-N 96,2. S = 100 di semua.
**Kelemahan tersisa:** (1) E di instance KETAT: Q@10% = 50 karena checkpoint 10% (0,5n FE) jatuh di tengah fase
probe (best-so-far masih heuristik) → E ±82. (2) K ±77 tak berubah. P-R-T sudah Q=100 (fitness ≤ BKS) — di sana
fitness lebih baik tak menambah Q, jadi bobot kepatuhan bisa dinaikkan "gratis".

## 2026-12-06 · v5b: probe dua tahap (perbaikan E) & eksp K2
**Perbaikan E:** di budget ketat checkpoint 10% (0,5n FE) jatuh di tengah fase probe. Kelas `Penimbang` memecah
identifikasi: timbang dulu task terbesar sebanyak yang muat sebelum 10% (sisa FE − 40), inversi 1 sapuan, SA singkat
(`porsi_sa1` = 8% CPU), nilai 9 snapshot → baru timbang sisanya. Q@10%: P-R-T 50 → 96, P-S-T 50 → 92, P-G-T 52 → 65.
**K2** (bobot tambahan pelanggaran, 6 instance × 3 seed):

| Varian | Nilai | Q | S | E | K |
|---|---|---|---|---|---|
| v5a (probe satu tahap, 0,15) | 93 | 97,4 | 100 | 89,2 | 77,4 |
| **v5b, ekstra 0,15** | **94** | 97,3 | 100 | **94,9** | 78,3 |
| v5b, ekstra 0,3 | 94 | 97,1 | 100 | 94,6 | 79,1 |
| v5b, ekstra 0,6 | 92 | 94,0 | 100 | 91,9 | 78,3 |

0,3 hanya menambah K +0,8 dengan Q −0,2 (setara); 0,6 merusak Q P-R-N (95 → 76). K P-R-T tidak naik walau bobot
dinaikkan → kepatuhan di sana dibatasi hal lain, bukan bobot. **Keputusan:** tetap `ekstra_sla = 0,15` (v5b = graded #2).

## Graded #2 (v5b) · Submission #222
**95 (A)** — Q 97,5 · S 100 · E 96,5 · K 77,7 (graded #1 v4: 82). 27/27 run OK, CloudSim match semua.
Q per instance: H-G1 95,3 · H-G2 97,2 · H-G3 94,5 · H-R1 100 · H-R2 96,8 · H-R3 100 · H-S1 95,2 · H-S2 99,5 · H-S3 98,5.
Terlemah: K di H-G3 (68,0), H-R1 (71,9), H-S2 (71,8). Perkiraan lokal (94) tepat.

## 2026-12-09 · v6: urutan minim-telat, timbang ulang, porsi SA (eksp M1, diag, T1, U1, V6d)
Leaderboard 9 Des: top-10 Q 98,8–99,9; kita (graded #2) Q 97,5. Semua eksperimen 6 instance × 3 seed (lokal), plus
instance normal dengan `--fe-lambat 4`.
- **M1 Moore-Hodgson** (`Jadwal.urut_mh`, algoritma klasik 1968: urutan per VM 1-PE yang meminimalkan JUMLAH task
  telat; langkah SA URUT-MH 5% + pemoles snapshot): Q 97,3 → 97,7, nilai 94 → 95.
- **M1 porsi SA normal** (lambat×4): 0,35 → 0,6 = Q 96,6 → 97,3. Setelah identifikasi surrogate akurat, LS-FE (FE
  mahal di wall time) kalah berharga dibanding SA.
- **T1 PINDAH-TELAT** (ide sendiri, `usul_telat`: task telat → VM tempat ia tepat waktu di posisi EDD): Q 97,6 sendiri,
  97,4 digabung MH → tidak dipakai (`p_telat = 0`, kode tetap ada untuk laporan).
- **Diagnosis** (curang, panjang AKTUAL dari oracle, hanya lokal): Q 99,0 → pembatas utama = ketelitian identifikasi
  (P-R-N 95,5 → 99,3; P-G-T 97,8 → 99,7). P-R-N: task RAM besar ditimbang di VM 2-PE, galat 15% — task probe masuk ke
  PE yang paling cepat kosong; bila beban PE timpang sebesar g, task < g hanya mengisi celah (tak tertimbang).
- **U1 timbang ulang** (ide sendiri): (a) jadwal dasar VM multi-PE diberi task pengisi sampai beban PE seimbang;
  (b) task dengan setengah-lebar selang > 0,5% ditimbang LAGI dengan jadwal dasar kedua (dibangun dari L hasil
  identifikasi); selang kedua timbangan diiriskan. Galat berbobot offline: P-R-N 0,042 → 0,017; P-G-T 0,016 → 0,007.
  Biaya ±0,5–1n FE. Q 97,7 → 98,2. Efek samping: di budget ketat checkpoint 25% jatuh di tengah timbang ulang →
  SA singkat (`sa_singkat`) sebelum timbang ulang bila akan melewati 25%.
- **V6d = gabungan** (MH, ulang 0,005, porsi_sa_n 0,6): **Q 98,4 · S 100 · E 96,1 · K 78,9 → nilai mentah ±95,3**
  (v5b ±94,4). Lambat×4: Q 98,0 · E 97,4. Tanpa TLE; wall maks 65,7 s (P-R-N, batas 80).
**Keputusan:** v6 = KONFIG V6d → kandidat graded #3.

## Graded #3 (v6) · Submission #446 — 90 (A), TURUN dari 95
Q 92,4 · S 100 · E 92,5 · K 74,2. 27/27 OK, CloudSim match. Delapan instance setara/lebih baik dari #222
(H-G1 95,3 → 96,6; H-S1 95,2 → 96,8; H-S3 98,5 → 99,2; H-R3 100 → 99,4), tetapi **H-G3 (GoCJ n=1000) runtuh: Q 50**.
Ketiga seed mengembalikan jadwal yang sama, F = 1,2711 = anchor heuristik (Max-Min+EDD dengan est), padahal best-so-far
harness di checkpoint 25% = 1,21–1,23. Jadi ada DUA masalah:
1. **Pemilihan akhir memakai skor** = fitness + 0,15·pelanggaran PERKIRAAN surrogate. Pelanggaran solusi hasil SA
   diperkirakan terlalu besar (dugaan: penalty cost/deadline global yang salah diprediksi) → yang dipilih heuristik
   dengan fitness aktual JAUH lebih buruk. Perbaikan yang semestinya: skor hanya memilih di antara solusi dengan
   fitness ≤ fitness terbaik + δ kecil.
2. **Hasil SA sendiri buruk** (terbaik 1,21; graded #2 di instance yang sama 1,11) → identifikasi di H-G3 diduga gagal.
   Tidak bisa direproduksi lokal: instance tiruan n=1000 m=64 (`tools/make_big.py`, gabungan P-G-N+P-G-T+P-R-N),
   dengan dan tanpa MIPS aktual ±10%, v6 tetap normal (1,104 / 1,173) dan ≥ v5b. Dugaan: hidden H-G3 memakai
   constraint (cost_max/deadline_s) dan/atau MIPS aktual berbeda; probe mengukur L·mips_nom(v)/mips_akt(v), sehingga
   skala L salah → perkiraan biaya/penalty salah. Pengaman yang belum dibuat: cek akurasi model hasil identifikasi
   terhadap FE yang sudah ada (heuristik/snapshot) dan kembali ke model Bayes bila lebih buruk; kalibrasi skala global.
**Pelajaran:** perubahan yang menang di 6 public instance (+0,9) bisa kalah di hidden; satu instance runtuh (−4,5 nilai
rata-rata) menghapus semua kenaikan. Pilihan final: **#222 (v5b, 95)**.
