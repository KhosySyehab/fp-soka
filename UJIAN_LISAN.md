# Persiapan Ujian Lisan — SOKA Hybrid Task Scheduling 2026 (B-6)

**Submission final: #222 — nilai 95 (A)** · Q 97,5 · S 100 · E 96,5 · K 77,7
Nama: *Multi-chain SA + surrogate Bayes + identifikasi panjang task via inversi model + FE local search*

> **Kode yang dibahas = `solvers/final_222.py`** (salinan persis kode #222, sha256 `156a4bc9a43a` sama dengan di
> halaman graded). Semua nomor baris di bawah merujuk ke file ini — **buka file ini saat ujian**, bukan
> `solvers/kalibra.py` (itu sudah versi v6 / #446).

**Cara dapat skor 3:** jawab singkat dan benar → beri angka/bukti → **tunjukkan barisnya di kode** atau hasil di
NOTES.md. Jangan diam: "tidak menjawab" bernilai −5. Kalau lupa detail, jelaskan idenya dulu lalu cari di kode
(boleh bawa catatan).

---

## Bagian 0 · Kartu ringkas (hafalkan)

**Alur `solve()` (baris 808–905):**

| Fase | Isi | FE | Baris |
|---|---|---|---|
| A | 7 jadwal heuristik (EDD-MCT, Max-Min, Min-Min, greedy; dengan est & L̂ Bayes) | 7 | 820–833 |
| P | Identifikasi panjang task lewat probe ("timbangan") | ±1 per task + 1 per jadwal dasar | 835–870 |
| — | 4 heuristik dibangun ulang dengan L hasil identifikasi | ±4 | 836–849 |
| B | Simulated annealing 4 rantai di surrogate (tanpa FE) | 0 | 878–886 |
| C | Saring snapshot elite SA dengan FE | ±70–90 | 888–896 |
| D | Local search berbasis FE sampai budget/CPU/wall habis | 16 per iterasi | 898–901 |

**Angka penting:**
- Fitness: `0,35·M/M_LB + 0,25·C/C_LB + 0,10·DI + 0,30·SLA + 3·penalty` (diminimalkan).
- Nilai: `0,6·Q + 0,1·S + 0,15·E + 0,15·K`.
- Pengaman waktu: CPU 80% batas (baris 810), wall 82% batas (baris 811).
- Probe: VM probe paling lambat (SMALL 500 MIPS), pemberat sampai VM itu selesai ±1,25× lebih lambat dari VM lain
  (`margin`, baris 636), task probe diberi prio `1e18` = paling akhir (baris 595).
- SA: 4 rantai; porsi CPU 60% (budget ketat) / 35% (normal); T0 = median kenaikan / ln 5, T akhir = T0/1000.
- LS-FE: 200 tetangga, 16 terbaik dinilai FE per iterasi.
- Bobot tambahan kepatuhan `ekstra_sla = 0,15`.

**Perjalanan nilai:** v0 lokal 57 → v1 78 → v2 82 → v3 84 → **graded #1 (v4) 82** → **graded #2 (v5b) 95** →
graded #3 (v6) 90 (turun karena satu instance runtuh) → final dipilih #222.

---

## Bagian 1 · Pertanyaan umum

**1. Kenapa memilih algoritma ini?**
Masalah utamanya: durasi aktual task berbeda dari estimasi (rasio 0,27–1,58 per task, total 7–43% lebih besar),
sedangkan evaluasi resmi (FE) terbatas. Jadi kami memisahkan dua hal: (1) **mengetahui durasi sebenarnya** — awalnya
dengan koreksi statistik Bayes, lalu dengan mengukur langsung lewat probe; (2) **mencari jadwal** dengan SA di
surrogate yang gratis. FE dipakai untuk hal yang tidak bisa dilakukan surrogate: mengukur dan memutuskan.
SA dipilih karena cocok dengan evaluasi delta (satu langkah hanya mengubah 1–2 VM → ±20 µs per langkah, ratusan ribu
langkah per run).

**2. Bagaimana proses pengerjaannya sampai dapat 95?**
Bertahap, setiap perubahan diuji di turnamen lokal (6 public instance × 3 seed) dan dicatat di NOTES.md:
1. Kerangka: surrogate numpy + koreksi Bayes + heuristik + SA + local search FE → lokal 78–82.
2. Perbaikan S (4 rantai SA), K (bobot kepatuhan 0,15), pemakaian FE di server (porsi SA & batas wall) → graded #1 = 82.
3. Analisis graded #1: semua tim teratas Q 94–99 → plafon kami adalah galat estimasi. Uji kelayakan offline:
   identifikasi lewat probe menurunkan galat per task dari ±18% ke ±1%, Spearman surrogate 0,67 → 0,97.
4. Implementasi di solver + perbaikan E (probe dua tahap) → graded #2 = **95**.
5. Graded #3 (timbang ulang + Moore-Hodgson) menang di lokal tetapi satu hidden instance runtuh → 90; final tetap #222.

**3. Apa bagian tersulit?**
Inversi probe. Selisih fitness tidak selalu naik terhadap panjang task: kalau task sangat besar, ia juga menjadi
penentu makespan di jadwal dasar, sehingga muncul akar palsu (pernah: task 30 juta MI teridentifikasi 1,5 miliar).
Solusi: `akar_dekat` (baris 645) memindai grid di sekitar prior dan memilih akar terdekat.

**4. Apa yang dikerjakan sendiri dan apa yang dibantu AI?** *(jawab jujur sesuai Strategy card)*
Kode solver dan alat eksperimen ditulis dengan Claude Code. Saya menentukan arah, menjalankan eksperimen dan test run,
membaca hasil, memutuskan versi yang dikirim, dan mempelajari setiap bagian kode. Alasan setiap perubahan ada di
NOTES.md.

**5. Kalau diberi waktu lagi, apa yang akan diperbaiki?**
Pengaman model: cek akurasi surrogate hasil identifikasi terhadap FE yang sudah ada, kembali ke model Bayes bila lebih
buruk; dan pemilihan solusi akhir dibatasi ke solusi dengan fitness aktual dekat terbaik. Keduanya penyebab runtuhnya
H-G3 di graded #3.

---

## Bagian 2 · Konsep dasar

**6. Apa yang dioptimasi?**
Penempatan n task ke m VM (`assign[i]`) dan urutannya di tiap VM (`prio[i]`, kecil = duluan). Fitness diminimalkan.

**7. Jelaskan komponen fitness.**
- M/M_LB: makespan (waktu selesai VM terakhir) dibagi batas bawahnya.
- C/C_LB: biaya = Σ ET × tarif VM.
- DI: ketimpangan beban, (beban maks − min) / rata-rata.
- SLA: rata-rata keterlambatan / M_LB + porsi task yang telat (> deadline + 0,05 s).
- penalty: pelanggaran deadline global dan plafon biaya (relatif), dikali 3.
Bukti: rumus yang sama di `Surrogate.fitness`, baris 176–200.

**8. Apa itu surrogate? Kenapa tidak cukup?**
Fungsi fitness yang sama tetapi memakai durasi perkiraan, gratis dihitung. Tidak cukup karena durasi perkiraan
meleset; ranking surrogate mentah vs aktual hanya Spearman 0,25–0,95 tergantung instance.

**9. Apa itu FE dan berapa budget-nya?**
Satu evaluasi resmi = satu jadwal dinilai dengan durasi aktual, hasil dibulatkan 4 angka penting. Budget ketat = 5n,
normal = 20n. Duplikat tetap dibayar, makanya kami pakai cache (baris 567–581).

**10. Apa itu VM 2-PE?**
VM dengan 2 prosesor: dua antrean paralel, task berikut mengambil PE yang paling cepat kosong. Disimulasikan dengan
loop kecil di `Surrogate.finish_times` (baris 148–174) dan `Jadwal.sim` (baris 323–352).

**11. Apa itu EDD, MCT, Max-Min, Min-Min?**
- EDD (Earliest Due Date): urutkan berdasarkan deadline terdekat.
- MCT (Minimum Completion Time): kirim task ke VM yang membuatnya selesai paling cepat.
- Max-Min: tiap langkah pilih task yang waktu selesai minimumnya TERBESAR (task besar duluan → makespan rata).
- Min-Min: kebalikannya (task kecil duluan).
Baris 218–260.

**12. Apa itu simulated annealing?**
Pencarian lokal yang kadang menerima langkah memburuk dengan peluang `exp(−Δ/T)`; suhu T turun pelan sehingga awalnya
menjelajah, di akhir hanya menerima perbaikan. Baris 499–545, kriteria penerimaan baris 533.

**13. Apa arti Q, S, E, K?**
- Q: kualitas fitness median, dipetakan antar-anchor (BKS → 100, GA → 80, heuristik → 50, acak → 10).
- S: konsistensi antar-seed (CV ≤ 0,5% → 100).
- E: kualitas best-so-far saat FE terpakai 10/25/50%.
- K: kepatuhan (SLA + 3·penalty) dibanding referensi paling patuh.

**14. Non-preemptive artinya?**
Task yang sudah jalan tidak bisa dihentikan/dipindah; sekali mulai, jalan sampai selesai.

---

## Bagian 3 · Strategy card

### 3a. Ide utama

**15. Jelaskan ide "timbangan berpemberat" (probe).**
Kami ingin tahu durasi aktual task i. Buat **jadwal dasar**: VM paling lambat (SMALL, 500 MIPS) dikosongkan lalu diisi
"pemberat" sampai VM itu PASTI selesai paling akhir (±1,25× VM lain). Lalu **probe**: jadwal dasar yang sama, task i
dipindah ke ujung antrean VM itu. Karena VM itu penentu makespan, makespan naik tepat `L_i / 500`. Selisih fitness
(probe − dasar) yang dikembalikan evaluator menunjukkan L_i.
Bukti: `jadwal_dasar` baris 621–642, pembuatan probe baris 714–730.

**16. Bagaimana menghitung L_i dari selisih fitness?**
Inversi model: cari x sehingga selisih fitness menurut surrogate (task lain memakai perkiraan, L_i = x) sama dengan
selisih teramati. Komponen cost, DI, SLA ikut dimodelkan, bukan diabaikan. Dicari dengan `akar_dekat` (grid 13 titik
di 0,2–5× prior, lalu regula falsi Illinois). Diulang 2 sapuan karena perkiraan task lain ikut membaik.
Bukti: `Penimbang.hitung` baris 732–762, fungsi `selisih` baris 747.

**17. Kenapa pakai VM yang paling lambat?**
Resolusi. Kenaikan makespan = L/MIPS; MIPS kecil → kenaikan besar → lebih jelas terlihat di fitness yang dibulatkan
4 angka penting.

**18. Kenapa ada dua VM probe per kelas RAM?**
Task pemberat di VM probe pertama tidak bisa ditimbang di sana (sudah ada di sana), jadi ditimbang di VM kedua.
Baris 610–619.

**19. Apa peran koreksi Bayes setelah ada probe?**
Sebagai prior: titik awal pencarian akar, dan cadangan untuk task kecil yang tertimbang kasar (pengaruhnya lebih kecil
dari satuan pembulatan). Bila setengah lebar selang > 25% nilai → prior Bayes dijepit ke selang ukur (baris 755).

### 3b. Pemakaian budget dan surrogate

**20. Kapan memanggil evaluator dan berapa FE per fase?**
Lihat tabel Bagian 0. Contoh P-R-T (n = 500, budget 2.500): 7 heuristik → ±200 probe tahap 1 + SA singkat (±13) →
±300 probe sisa → 4 heuristik baru → ±80 snapshot → sisanya local search 16 per iterasi.

**21. Kenapa SA tidak memakai FE?**
FE mahal dan terbatas; setelah identifikasi surrogate hampir sama dengan penilaian resmi (Spearman 0,97–1,00),
jadi ratusan ribu langkah SA cukup dinilai surrogate.

**22. Apa itu probe dua tahap dan kenapa perlu?** (baris 851–867)
Checkpoint E pertama di 10% budget. Di budget ketat (5n) semua probe (±n FE) tidak muat sebelum 10%. Jadi: timbang
dulu task terbesar sebanyak yang muat, SA singkat (8% CPU) dengan durasi sementara, nilai snapshot-nya sebelum 10%,
baru timbang sisanya. E di instance ketat naik dari ±82 ke 95–99.

**23. Bagaimana mencegah FE terbuang?**
`ManajerFE.nilai` (baris 564–586): hash setiap jadwal, yang sudah pernah dinilai diambil dari cache; tidak pernah
meminta melebihi sisa budget (baris 573); batch ≤ 256.

**24. Kenapa di budget normal FE tidak habis (±25–50%)?**
Yang membatasi adalah wall time, bukan budget: harness server butuh ±6–11 ms per FE. Solver berhenti di 82% batas
wall supaya tidak TLE (baris 811). Ini disengaja: setelah identifikasi, tambahan FE untuk local search hanya memberi
perbaikan kecil.

**25. Bagaimana local search berbasis FE bekerja?** (baris 765–800)
Tiap iterasi: 200 tetangga dibangkitkan, diranking surrogate, 16 terbaik dinilai FE. Pindah ke tetangga terbaik bila
skor aktualnya lebih baik (baris 794). Surrogate menyaring, FE yang memutuskan.

### 3c. Deadline, cost cap, RAM

**26. Bagaimana constraint RAM dijamin?**
Matriks `elig` (task × VM). Heuristik memberi waktu tak hingga untuk VM tak eligible (baris 224, 280); langkah SA
hanya memilih dari `self.el[i]` (baris 306); surrogate mengembalikan tak hingga bila ada pelanggaran (baris 179–180).
VM probe juga dipilih per kelas RAM.

**27. Bagaimana SLA/deadline ditangani?**
Urutan antrean memakai deadline (EDD) sebagai prio; tardiness dan porsi task telat ada di fitness surrogate; plus bobot
tambahan 0,15 × (SLA + 3·penalty) di objektif pencarian (baris 379–398) untuk menaikkan K.

**28. Kenapa bobot tambahannya 0,15?**
Eksperimen (NOTES K1 & K2): 0 / 0,15 / 0,3 / 0,6. 0,15 memberi nilai tertinggi; 0,6 merusak Q (P-R-N 95 → 76) karena
mengorbankan fitness terlalu banyak.

**29. Cost cap dan deadline global?**
Di public instance tidak aktif, tetapi kode siap: penalty relatif dihitung di surrogate dan di evaluasi delta (baris
368–377, 390–396) sehingga pencarian menghindarinya; diuji dengan constraint buatan di `tools/check_delta.py`.

### 3d. Deklarasi AI

**30. Bagaimana memastikan memahami kode buatan AI?**
Setiap komponen diuji terpisah (alat di `tools/`: kecocokan surrogate dengan oracle, kecocokan evaluasi delta,
debug probe), alasan perubahan ditulis di NOTES.md, dan saya mempelajari bagian per bagian (dokumen ini).

---

## Bagian 4 · Source code (pertanyaan "tunjukkan di kode")

**31. Kenapa ada `OPENBLAS_NUM_THREADS=1` di atas?** (baris 30)
Di bawah batas memori judge (512 MB), numpy/OpenBLAS membuat banyak thread dan gagal alokasi memori → solver mati
dengan 0 FE (bug di v0). Diset 1 sebelum import numpy.

**32. Apa itu `KONFIG`?** (baris 54)
Semua parameter yang dieksperimenkan di satu baris, supaya varian bisa dibuat otomatis (`tools/make_variant.py`) dan
perbandingan adil (kode lain identik).

**33. Bagaimana `koreksi_bayes` bekerja?** (baris 94–124)
Tabel galat dari calibration.json (20 kelompok panjang × kuantil rasio est/aktual). Untuk tiap task dihitung peluang
setiap kandidat panjang aktual (grid log), bobot kandidat diperbarui berulang (EM, 60 iterasi), hasilnya rata-rata
posterior `post @ exp(lg)` (baris 124).

**34. Kenapa ada class `Jadwal` terpisah dari `Surrogate`?**
`Surrogate.fitness` menghitung ulang seluruh jadwal (±0,2–0,4 ms). `Jadwal` menyimpan ringkasan per VM (selesai,
busy, tardiness, telat) sehingga satu langkah cukup menyimulasikan 1–2 VM (`coba`, baris 400–414) → ±20 µs. Kebenarannya
diuji: selisih dengan surrogate penuh ≤ 1e-13 (`tools/check_delta.py`).

**35. Apa saja langkah SA?** (`usul`, baris 444–496)
45% PINDAH (task ke VM lain, separuhnya dari VM penentu makespan, disisipkan di posisi EDD), 30% TUKAR (dua task di VM
berbeda), 25% URUT (geser posisi dalam antrean yang sama).

**36. Bagaimana suhu SA ditentukan?** (baris 511–512, 524)
T0 = median kenaikan fitness dari 200 langkah acak / ln 5 → langkah memburuk "biasa" diterima ±20% di awal. Turun
geometris terhadap waktu sampai T0/1000.

**37. Kenapa 4 rantai, bukan satu rantai panjang?** (baris 884–886)
Banyak solusi yang sama bagusnya menurut surrogate tetapi berbeda di dunia nyata. Empat rantai dari titik awal berbeda
= lebih banyak kandidat independen untuk disaring FE → hasil lebih stabil (S naik). Eksperimen S1/S2 di NOTES.

**38. Apa itu snapshot dan kenapa dinilai FE?** (baris 539, 888–896)
Salinan solusi terbaik rantai SA secara berkala (±24 per rantai). Dinilai FE supaya pilihan akhir berdasarkan fitness
AKTUAL, bukan perkiraan.

**39. Bagaimana solver memastikan tidak TLE?**
Dua pengaman: CPU (`process_time`) 80% batas untuk SA & local search, dan wall time 82% batas untuk local search
(FE memakan wall time harness, bukan CPU solver). Pernah TLE di v1 karena hanya mengecek CPU.

**40. Di baris mana fitness resmi dipanggil?**
Hanya lewat `ManajerFE.nilai` (satu pintu): baris 709 (jadwal dasar), 726 (probe), 828 & 843 (heuristik), 866 (SA
singkat), 894 (snapshot), 790 (local search).

**41. Apa yang dikembalikan solver?** (baris 905)
`fe.best`: solusi yang pernah dinilai resmi dengan skor terbaik (fitness aktual + 0,15 × pelanggaran perkiraan).

---

## Bagian 5 · Reasoning ("kenapa tidak …?")

**42. Kenapa tidak GA?**
GA butuh evaluasi penuh per individu dan crossover pada penugasan task sering merusak keseimbangan VM. SA dengan
evaluasi delta jauh lebih murah per langkah, dan di soal ini kualitas lebih dibatasi ketepatan model daripada
keragaman populasi. Bukti: setelah identifikasi, Q 97–100 dengan SA biasa.

**43. Kenapa tidak semua FE dipakai untuk local search saja (tanpa surrogate)?**
Budget ketat hanya 5n FE; local search murni dengan FE terlalu sedikit langkahnya (baseline `local_search` hanya nilai
66). Surrogate memberi ratusan ribu langkah gratis.

**44. Kenapa identifikasi lebih baik dari koreksi statistik?**
Koreksi statistik hanya tahu rata-rata galat; galat per task tetap ±15–20%. Probe mengukur tiap task: galat ±1%,
Spearman surrogate 0,67 → 0,97 (P-G-T). Biayanya ±1 FE per task (20% budget ketat).

**45. Apa kelemahan probe?**
(1) Task kecil di SDSC/Synthetic tertimbang kasar karena fitness dibulatkan 4 angka penting — ditangani dengan prior
Bayes. (2) Bila MIPS aktual VM berbeda dari nominal, yang terukur L × MIPS_nominal / MIPS_aktual. (3) Di VM 2-PE task
kecil bisa "mengisi celah" PE tanpa menaikkan makespan.

**46. Kenapa graded #3 turun padahal lokal naik?**
Satu hidden instance (H-G3, GoCJ n = 1000) runtuh ke Q 50: solusi akhir dipilih dengan skor yang memakai perkiraan
pelanggaran yang salah, sehingga yang terpilih jadwal heuristik. Delapan instance lain justru naik. Pelajaran: perlu
pengaman bila model salah; satu instance runtuh menghapus semua kenaikan. Karena itu final = #222.

**47. Kenapa K paling rendah (77,7)?**
K dan Q saling tarik: menekan keterlambatan sering menambah makespan/biaya. Q berbobot 0,6, K 0,15, jadi kami prioritaskan
Q dan menambah bobot kepatuhan secukupnya (0,15). Menaikkan bobot lebih jauh terbukti menurunkan nilai total.

**48. Kenapa S = 100?**
Setelah durasi terukur, surrogate hampir tepat sehingga hasil antar-seed nyaris sama (selisih < 0,5%).

**49. Bagaimana tahu solver benar sebelum dikirim?**
Turnamen lokal dengan judge identik server (`tournament.py`), uji kebenaran surrogate vs oracle
(`tools/check_surrogate.py`), uji evaluasi delta (`tools/check_delta.py`), emulasi server lambat (`--fe-lambat`), dan
test run di server sebelum graded.

**50. Apa beda budget ketat dan normal dalam strategi?**
Ketat: FE yang membatasi → probe dua tahap untuk menjaga E, SA 60% CPU. Normal: wall time yang membatasi → SA 35% CPU,
sisanya untuk local search sebelum batas wall.

---

## Bagian 6 · Strategy card #222 — penjelasan kalimat per kalimat

Teks di bawah adalah card yang dikirim bersama #222. Untuk tiap kalimat: maksudnya, bukti di `solvers/final_222.py`,
dan pertanyaan lanjutan yang mungkin muncul.

### Ide utama algoritma

| Kalimat di card | Penjelasan & bukti | Kemungkinan pertanyaan |
|---|---|---|
| "Hybrid heuristik dan simulated annealing." | Heuristik konstruktif (fase A, baris 820–833) + SA (baris 499, dipanggil 884–886) + local search FE (765). | "Hybrid-nya di mana?" → tiga lapis: konstruktor → metaheuristik → perbaikan dengan FE. |
| "Durasi aktual task berbeda jauh dari estimasi, jadi kami mengukurnya dulu." | Rasio aktual/estimasi per task 0,27–1,58; total aktual 7–43% lebih besar. Pengukuran = fase P (baris 835–870). | "Dari mana tahu bedanya jauh?" → dari `instances/*.oracle.json` dan calibration.json (riset offline, NOTES E1). |
| "Kami memakai satu VM lambat yang sengaja dibuat selesai paling akhir…" | `pilih_vm_probe` (610) memilih VM paling lambat; `jadwal_dasar` (621–642) mengosongkan VM itu lalu mengisi pemberat sampai selesai ≥ 1,25× VM lain (baris 636). | "Kenapa harus selesai paling akhir?" → supaya makespan = waktu selesai VM itu, sehingga menambah task di sana menaikkan makespan tepat sebesar durasinya. |
| "…lalu memindahkan satu task ke VM itu." | `Penimbang.ukur` (714–730): task i dipindah ke VM probe dengan prio `PRIO_AKHIR` = 1e18 (baris 722) → paling akhir. | "Berapa FE?" → 1 FE per task + 1 per jadwal dasar. |
| "Selisih fitness yang dikembalikan evaluator menunjukkan durasi aktual task tersebut…" | Selisih = F(probe) − F(dasar); bagian terbesarnya 0,35 × (L_i/500)/M_LB. | "Bagaimana dengan pembulatan 4 angka penting?" → memberi ketidakpastian; dihitung sebagai lebar selang (`satuan_bulat`, baris 598; lebar, baris 753). |
| "…dan durasinya kami hitung balik dengan surrogate kami." | Inversi model `Penimbang.hitung` (732–762): cari x yang membuat selisih menurut surrogate = selisih teramati; `akar_dekat` (645). | "Kenapa tidak dibagi langsung?" → selisih juga memuat perubahan cost, DI, SLA; model menghitung semuanya. |
| "Setelah itu surrogate hampir sama dengan penilaian resmi." | Spearman surrogate vs aktual 0,67–0,98 → 0,97–1,00 (NOTES eksp P1). | "Buktinya?" → tabel P1 di NOTES; Q naik 84 → 97. |
| "Jadwal awal dibuat dengan EDD-MCT, Max-Min, Min-Min, dan greedy." | Baris 218–286; dibangun dengan est, L̂ Bayes, lalu ulang dengan L hasil identifikasi (`pakai_L`, 836). | "Mana yang biasanya terbaik?" → Max-Min atau greedy (lihat log fase A). |
| "Jadwal itu dioptimasi dengan empat rantai SA di surrogate…" | Baris 884–886; titik awal = heuristik dengan skor ≤ 110% terbaik (baris 875). | "Kenapa empat?" → lebih banyak kandidat independen, S lebih stabil (NOTES S1/S2). |
| "…lalu diperhalus dengan local search yang memakai fitness resmi." | `local_search_fe` (765–800): 200 tetangga, 16 terbaik dinilai FE. | "Kenapa perlu kalau surrogate sudah akurat?" → sisa kecil galat model; keputusan akhir pakai angka resmi. |

### Pemakaian evaluation budget & surrogate

| Kalimat di card | Penjelasan & bukti |
|---|---|
| "Sekitar 10 FE untuk jadwal heuristik di awal." | 7 heuristik di fase A (baris 828) + 4 heuristik baru setelah identifikasi (baris 843) = ±11; yang kembar tidak dibayar (cache). |
| "Sekitar 1 FE per task untuk mengukur durasi (±20% budget di instance ketat)." | n probe + 2–6 jadwal dasar; budget ketat = 5n → n/5n = 20%. |
| "Di budget ketat, sebagian task terbesar diukur dulu, lalu hasil SA singkat dinilai sebelum checkpoint 10%." | Baris 854–867: `sisa10` = FE yang masih muat sebelum 10%; SA singkat 8% CPU (`porsi_sa1`), 9 snapshot dinilai. Alasan: E dihitung dari best-so-far di 10/25/50% FE. |
| "SA tidak memakai FE sama sekali." | `simulated_annealing` hanya memanggil `jd.coba` (surrogate delta), tidak ada `fe.nilai` di dalamnya. |
| "Sekitar 80 FE untuk menyaring snapshot SA." | 4 rantai × ±20 snapshot (baris 888–896). |
| "Sisanya untuk local search: 200 tetangga diranking surrogate dan 16 terbaik dinilai per iterasi." | `KONFIG` `ls_pool` = 200, `ls_batch` = 16 (baris 54), dipakai di baris 787–790. |
| "Solusi kembar tidak pernah dievaluasi dua kali." | Cache hash di `ManajerFE.nilai` (baris 567–581). |

Pertanyaan lanjutan yang mungkin: *"Berapa FE terpakai di instance normal?"* → hanya ±25–50%, karena berhenti di 82%
batas wall time (baris 811); FE di server butuh ±6–11 ms wall per evaluasi.

### Penanganan deadline, cost cap, RAM

| Kalimat di card | Penjelasan & bukti |
|---|---|
| "RAM: task hanya ditempatkan di VM yang RAM-nya cukup, baik di heuristik maupun di setiap langkah pencarian." | Matriks `elig`; heuristik baris 224/280; langkah SA memakai `self.el[i]` (306); surrogate → tak hingga bila melanggar (179–180); VM probe dipilih per kelas RAM (616). |
| "SLA: urutan antrean memakai EDD, dan tardiness serta task telat masuk ke objektif." | Prio = deadline (`kunci_edd`, 214); langkah PINDAH menyisipkan di posisi EDD; tardiness & telat di `Jadwal.sim` (323–352) dan `rumus` (379). |
| "Pelanggaran SLA dan penalty juga diberi bobot tambahan 0,15…" | `ekstra_sla` (baris 54), `pelanggaran` (368) & `rumus` (379–398). Dipilih lewat eksperimen K1/K2. |
| "Cost cap dan deadline global dihitung sebagai penalty di surrogate." | Penalty relatif di `Surrogate.fitness` (baris 194–199) dan `Jadwal.rumus`; diuji dengan constraint buatan (`tools/check_delta.py`). |
| "Karena durasi sudah diukur, perkiraan keterlambatan dan biaya pun akurat." | Keterlambatan = waktu selesai − deadline; waktu selesai bergantung durasi → durasi terukur ±1% membuat perkiraannya tepat. |

### Deklarasi AI — PERLU DIPERBAIKI

> ⚠️ Card #222 menyatakan **"Tidak memakai AI generatif"**, padahal kode solver dan alat eksperimen ditulis dengan
> bantuan Claude Code. Aturan mata kuliah membolehkan AI **asal dideklarasikan**; deklarasi yang tidak sesuai bisa
> membatalkan nilai submission, dan ujian lisan memang dirancang untuk mencocokkan card dengan kode.
>
> Saran: hubungi dosen/asisten **sebelum** presentasi, sampaikan bahwa pilihan di dropdown keliru dan deklarasi yang
> benar adalah "menulis kode" (alat: Claude Code; untuk kode solver, alat eksperimen, dan analisis; yang kamu kerjakan:
> menentukan arah, menjalankan eksperimen & test run, memutuskan versi, mempelajari kode). Mengoreksi sendiri lebih
> dulu jauh lebih aman daripada ketahuan saat ditanya. Jawaban #4 dan #30 di dokumen ini sudah ditulis sesuai
> deklarasi yang benar.

---

## Bagian 7 · Cara nilai dihitung (halaman Soal)

**51. Bagaimana nilaimu dihitung?**
Solver dijalankan di 9 hidden instance × 3 seed. Fitness dibandingkan dengan 4 anchor: random ≈ 10, best heuristic
(Max-Min + EDD) = 50, GA standar = 80, BKS = 100; di antaranya interpolasi linear (lebih baik dari BKS tetap 100).
Nilai = 0,6·Q + 0,1·S + 0,15·E + 0,15·K, rata-rata 9 instance. #222: 0,6·97,5 + 0,1·100 + 0,15·96,5 + 0,15·77,7 ≈ 94,6 → 95.

**52. Komponen mana masuk CPMK mana?**

| Komponen | CPMK | Nilai #222 | Apa yang di kode menaikkannya |
|---|---|---|---|
| K (15%) kepatuhan deadline & cost cap | CPMK-1 | 77,7 | `ekstra_sla` 0,15, urutan EDD, penalty di surrogate |
| E (15%) kualitas saat FE 10/25/50% | CPMK-2 | 96,5 | heuristik dinilai di FE pertama, probe dua tahap + SA singkat sebelum 10% |
| Q (60%) + S (10%) | CPMK-3 | 97,5 / 100 | identifikasi probe + SA 4 rantai + local search FE |

**53. Kenapa jadwal kami bisa lebih baik dari GA (80)?**
GA referensi memakai FE untuk setiap individu dan tidak tahu durasi aktual. Kami memakai ±20% FE untuk *mengukur*
durasi, lalu mencari jadwal gratis di surrogate yang sudah tepat — jadi pencarian dengan ratusan ribu langkah tetap
dinilai dengan model yang benar.

**54. "Kapan surrogate bisa dipercaya?"** (tips di halaman Soal)
Surrogate mentah (pakai est) hanya bisa dipercaya untuk meranking di sebagian instance: Spearman vs aktual
P-R-T/P-S-T 0,84–0,95, GoCJ 0,52–0,73, P-R-N 0,25–0,40 (NOTES eksp E1). Karena itu kami tidak langsung percaya:
pertama dikoreksi Bayes, lalu durasi diukur dengan probe → Spearman 0,97–1,00. Dan keputusan akhir tetap pakai FE.

---

## Bagian 8 · Pertanyaan dari trace run #222 (per instance)

Dosen mendapat pertanyaan otomatis dari hasil run, mis. "kenapa Q-mu terendah di instance X?".

| Instance | Budget | Q | S | E | K | FE terpakai | Waktu |
|---|---|---|---|---|---|---|---|
| H-G1 GoCJ n=300 | 1.500 (ketat) | 95,3 | 100 | **91,0** | 80,9 | 100% | ±14 s |
| H-G2 GoCJ n=600 | 12.000 | 97,2 | 100 | 97,3 | 82,7 | ±47% | 41,5 s |
| H-G3 GoCJ n=1000 | 20.000 | **94,5** | 100 | 93,8 | **68,0** | ±24% | 66 s |
| H-R1 SYN n=500 | 2.500 (ketat) | 100 | 100 | 98,1 | 71,9 | 100% | ±27 s |
| H-R2 SYN n=800 | 16.000 | 96,8 | 100 | 96,7 | 85,7 | ±39% | 66 s |
| H-R3 SYN n=1000 | 5.000 (ketat) | 100 | 100 | 99,4 | 78,0 | ±70–76% | 66 s |
| H-S1 SDSC n=300 | 6.000 | 95,2 | 100 | 95,3 | 80,8 | 100% | ±24 s |
| H-S2 SDSC n=600 | 3.000 (ketat) | 99,5 | 100 | 98,4 | 71,8 | 100% | ±33 s |
| H-S3 SDSC n=1000 | 20.000 | 98,5 | 100 | 98,6 | 79,7 | ±22% | 66 s |

**55. Kenapa Q terendah di H-G3 (94,5)?**
Instance terbesar dengan budget normal: yang membatasi wall time, bukan FE — solver berhenti di 66 s (82% dari 80 s)
setelah memakai ±24% FE. CPU server ±2× lebih lambat, jadi SA untuk n = 1000 mendapat lebih sedikit langkah. Hasil
antar-seed 1,108–1,120 (masih S = 100, tetapi Q per seed berbeda).

**56. Kenapa E terendah di H-G1 (91,0)?**
Budget ketat kecil (1.500 FE): checkpoint 10% = 150 FE jatuh di tengah fase probe. Probe tahap 1 hanya menimbang
sepertiga task terbesar; di GoCJ ukuran task lebih seragam sehingga identifikasi sebagian kurang membantu. Terlihat di
checkpoint: 10% ±1,07–1,10, lalu 25% ±1,04 (setelah identifikasi penuh), akhir 1,03.

**57. Kenapa K rendah di H-G3, H-S2, H-R1 (68–72)?**
K dan Q saling tarik: menekan task telat sering menambah makespan atau biaya. Q berbobot 0,6, K 0,15, jadi bobot
tambahan kepatuhan hanya 0,15; menaikkannya (0,3; 0,6) di eksperimen K2 menurunkan nilai total.

**58. Kenapa di H-R3 (ketat) FE tidak habis padahal budget ketat?**
n = 1000 dan budget 5.000: setiap FE butuh wall time di server, dan solver berhenti di 82% batas wall (66 s) agar
tidak TLE. Q tetap 100 karena identifikasi sudah selesai lebih awal.

**59. Kenapa H-S1 tidak membaik setelah checkpoint 10%?**
Checkpoint 10/25/50% hampir sama (±1,4399): solusi terbaik sudah ditemukan setelah identifikasi + SA. Sisa FE untuk
local search hanya memberi perbaikan sangat kecil — di SDSC task kecil tertimbang kasar (pembulatan 4 angka penting),
jadi sisa galat model ada di task kecil yang pengaruhnya kecil.

**60. Kenapa S = 100 di semua instance?**
Setelah durasi terukur, model hampir tepat sehingga setiap seed sampai ke solusi yang setara (CV < 0,5%).

---

## Bagian 9 · "Baris X memanggil evaluator, berapa FE?"

Semua FE lewat satu pintu `ManajerFE.nilai` (baris 564); `evaluate(...)` sendiri dipanggil di baris 576.

| Baris | Konteks | FE |
|---|---|---|
| 709 | nilai jadwal dasar probe | 1 per VM probe (2–6) |
| 726 | probe (batch ≤ 256) | 1 per task (±n total) |
| 828 | 7 heuristik fase A | 7 |
| 843 | heuristik dibangun ulang dengan L baru | ±4 (yang lama dari cache = 0) |
| 866 | snapshot SA singkat (hanya budget ketat) | ±9 |
| 894 | snapshot elite SA (fase C) | ±70–90 |
| 790 | local search, per iterasi | ≤ 16 |

Pengurang biaya: cache hash (baris 567–581) → jadwal kembar 0 FE; `baru[: max(0, self.sisa)]` (baris 573) → tidak
pernah melebihi budget.

---

## Bagian 10 · Checklist sebelum presentasi

- [ ] **Pembuka (deklarasi AI):** "Sebelum mulai, saya ingin meluruskan deklarasi AI di Strategy card: yang tercentang
      'tidak memakai AI', yang benar 'menulis kode'. Kode solver dan alat eksperimen ditulis dengan bantuan Claude Code;
      saya menentukan arah, menjalankan eksperimen dan test run, memilih versi yang dikirim, dan mempelajari setiap
      bagian kodenya. Catatan alasan setiap perubahan ada di NOTES.md."
- [ ] Buka `solvers/final_222.py` di editor, aktifkan nomor baris.
- [ ] Buka `NOTES.md` (bukti eksperimen) dan halaman graded #222.
- [ ] Siapkan cerita 1 menit: masalah (estimasi meleset) → solusi (ukur dulu, cari di surrogate, putuskan dengan FE) →
      hasil (82 → 95).
- [ ] Latih menunjuk: rumus fitness (176), probe (621, 714, 732), SA (499), ManajerFE (564), solve (808).
