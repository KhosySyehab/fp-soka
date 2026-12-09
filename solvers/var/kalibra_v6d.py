"""KALIBRA — kerangka solver SOKA Hybrid Task Scheduling 2026 (kelompok B-6).

Versi 1: konstruktor → SA di surrogate terkoreksi → penyaringan FE → local search berbasis FE.
  1. koreksi_bayes(): perkirakan panjang AKTUAL tiap task (L̂) dari est_length memakai model galat
     calibration.json yang ditanam di bawah (TABEL_R). Lihat NOTES.md eksperimen E1.
  2. Surrogate: fitness tervektorisasi numpy, rumus identik dengan oracle, tetapi panjang task = L yang diberikan
     (est → surrogate resmi; L̂ → surrogate terkoreksi). Gratis, tidak memakai FE.
  3. Heuristik konstruktif: EDD-MCT, Max-Min+EDD, Min-Min, greedy sadar-fitness (biaya + deadline).
  4. Jadwal: representasi per VM dengan evaluasi DELTA (hanya VM yang berubah disimulasikan ulang).
  5. simulated_annealing(): pencarian di surrogate terkoreksi (0 FE), menyimpan snapshot elite.
  6. ManajerFE: pintu tunggal ke evaluate() — tanpa duplikat, tidak melebihi budget, mencatat terbaik.
  6b. identifikasi(): "timbangan berpemberat" — ±1 FE per task untuk MENGUKUR panjang aktual tiap task (inversi model
     dari selisih fitness), sehingga surrogate hampir sama dengan penilaian resmi. Lihat NOTES.md eksp P1/P2.
  7. local_search_fe(): tetangga disaring surrogate, diputuskan dengan fitness RESMI.
  8. solve(): A heuristik (FE) → P identifikasi probe (±n FE) → B SA (CPU) → C saring snapshot (FE)
     → D LS-FE (sisa FE/CPU).

Semua log ke stderr (stdout dipakai protokol SDK).
"""
from __future__ import annotations

import heapq
import math
import os
import sys
import time

# WAJIB sebelum import numpy: judge membatasi memori (512 MB untuk n ≤ 700). OpenBLAS default membuat buffer per
# thread CPU dan gagal alokasi ("OpenBLAS error: Memory allocation still failed") → solver mati tanpa FE.
# Satu thread juga lebih jujur terhadap batas CPU time (thread paralel menghabiskan CPU time lebih cepat).
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

from soka_sdk import BudgetExhausted, run

LATE_TOLERANCE_S = 0.05  # task dihitung telat bila selesai > deadline + 0,05 s (sama dengan oracle)
T_MULAI_WALL = time.monotonic()  # jam dinding sejak proses mulai (harness juga mengukur wall time sejak start)

# Parameter yang dieksperimenkan (tools/make_variant.py menimpa SATU baris ini untuk membuat varian):
#   rantai      : jumlah rantai SA independen (lebih banyak = lebih banyak "undian" untuk disaring FE → stabil)
#   porsi_sa    : porsi CPU (sisa setelah heuristik) untuk SA bila budget KETAT (≤ 5n FE); sisanya untuk LS-FE
#   porsi_sa_n  : idem untuk budget NORMAL. Di sana LS-FE dibatasi WALL time (harness butuh ±4–8 ms per FE), bukan
#                 budget, jadi setiap detik SA mengurangi FE yang sempat dipakai (lihat NOTES.md eksp FE1)
#   wall        : LS-FE berhenti pada wall × time_limit_s (cadangan untuk overhead harness/server)
#   probe/margin/sapuan : identifikasi panjang task (6b); margin = selesai VM probe ÷ makespan VM lain di jadwal
#                 dasar; sapuan = jumlah putaran inversi
#   p_mh        : peluang langkah URUT-MH (urutan Moore-Hodgson satu VM) di SA; 0 = mati (juga pemoles snapshot)
#   p_telat     : peluang langkah PINDAH-TELAT (task telat → VM tempat ia tepat waktu) di SA; 0 = mati
#   ulang       : timbang ulang task dengan setengah-lebar selang relatif > ulang (0 = mati)
#   porsi_sa1   : porsi CPU untuk SA singkat di tengah fase probe (hanya bila probe tak muat sebelum checkpoint 10%)
#   snap        : snapshot elite per rantai yang dinilai FE
#   ls_pool / ls_batch : tetangga dibangkitkan / dinilai FE per putaran LS-FE
#   ekstra_sla  : bobot TAMBAHAN untuk pelanggaran (SLA + 3·penalty) di objektif pencarian. Nilai judge memberi K
#                 (kepatuhan) bobot 15% di luar fitness; dari anchor public instance, menukar fitness dengan kepatuhan
#                 menguntungkan NILAI sampai bobot tambahan ±0,3 (lihat NOTES.md eksp K1). 0 = murni fitness.
KONFIG = {'rantai': 4, 'porsi_sa': 0.6, 'porsi_sa_n': 0.6, 'wall': 0.82, 'probe': True, 'margin': 1.25, 'sapuan': 2, 'porsi_sa1': 0.08, 'p_mh': 0.05, 'p_telat': 0.0, 'ulang': 0.005, 'snap': 24, 'ls_pool': 200, 'ls_batch': 16, 'ekstra_sla': 0.15}

# ============================================================================ 1. model galat estimasi
# r = est/aktual. Baris b = bin peringkat panjang AKTUAL di dalam instance (b=0: 5% task terpendek, b=19: 5%
# terpanjang); kolom = kuantil 0, 0.05, …, 1 dari r. Sumber: calibration.json (tools/export_calib.py).
# Cara baca: task yang aslinya pendek cenderung DILEBIH-LEBIHKAN (r > 1), yang aslinya panjang DIREMEHKAN (r ≈ 0,65).
TABEL_R = [
    [0.7558, 0.9303, 1.0926, 1.1061, 1.1306, 1.1359, 1.1413, 1.1525, 1.1525, 1.2269, 1.3111, 1.3537, 1.3743, 1.4548, 1.6909, 1.8836, 2.0884, 2.5369, 3.5876, 3.7484, 4.2125],
    [0.7266, 1.0679, 1.0679, 1.0758, 1.0758, 1.0840, 1.0840, 1.0898, 1.2606, 1.2699, 1.2795, 1.3216, 1.4099, 1.4934, 1.6395, 1.7997, 1.9495, 1.9643, 2.4839, 3.3803, 3.9530],
    [0.8577, 1.0459, 1.0459, 1.0530, 1.0530, 1.0567, 1.0603, 1.0641, 1.2346, 1.2473, 1.2606, 1.3605, 1.4492, 1.4722, 1.6057, 1.7554, 1.9081, 1.9773, 2.5297, 3.3105, 3.8639],
    [1.0081, 1.0139, 1.0199, 1.0261, 1.0325, 1.0358, 1.1377, 1.2003, 1.2112, 1.2383, 1.3037, 1.4041, 1.4296, 1.5507, 1.8003, 1.8481, 1.8710, 2.1643, 2.7193, 3.2629, 3.7596],
    [0.7964, 0.9692, 0.9764, 0.9864, 0.9916, 1.0024, 1.1413, 1.1554, 1.1704, 1.1800, 1.2699, 1.3537, 1.3796, 1.4331, 1.5065, 1.6789, 1.7874, 1.9473, 2.4651, 3.0521, 3.6268],
    [0.9081, 0.9238, 0.9410, 0.9514, 0.9623, 1.0842, 1.1061, 1.1205, 1.1324, 1.1877, 1.2346, 1.2846, 1.3285, 1.4359, 1.5542, 1.6776, 1.7278, 2.0600, 2.8243, 3.0569, 3.4818],
    [0.8446, 0.8552, 0.8693, 0.8937, 0.9996, 1.0216, 1.0459, 1.0634, 1.1115, 1.1513, 1.1899, 1.2389, 1.3225, 1.4887, 1.5752, 1.6194, 1.8090, 2.3065, 2.7243, 2.8653, 3.2735],
    [0.6611, 0.8009, 0.8378, 0.9149, 0.9382, 0.9728, 1.0024, 1.0740, 1.1061, 1.1481, 1.1991, 1.2953, 1.3987, 1.4387, 1.4773, 1.5164, 1.6909, 2.0690, 2.4495, 2.6325, 3.0558],
    [0.6844, 0.7418, 0.8201, 0.8449, 0.8761, 0.8957, 0.9524, 0.9892, 1.0376, 1.0863, 1.1306, 1.1864, 1.2560, 1.2864, 1.3208, 1.3615, 1.4455, 1.6272, 1.8684, 2.3423, 2.7268],
    [0.6138, 0.7159, 0.7448, 0.7751, 0.8060, 0.8653, 0.8774, 0.8981, 0.9358, 0.9647, 1.0203, 1.0895, 1.1272, 1.1487, 1.1714, 1.1968, 1.2200, 1.3300, 1.5412, 2.0255, 2.4678],
    [0.6202, 0.6661, 0.6919, 0.7141, 0.7545, 0.7815, 0.8299, 0.8650, 0.9081, 0.9537, 0.9967, 1.0246, 1.0489, 1.0820, 1.1163, 1.2284, 1.2908, 1.3965, 1.6707, 1.9868, 2.1993],
    [0.6106, 0.6794, 0.7008, 0.7277, 0.7477, 0.7720, 0.7927, 0.8064, 0.8355, 0.8715, 0.8918, 0.9164, 0.9436, 0.9678, 1.0253, 1.0668, 1.1281, 1.2448, 1.4174, 1.6791, 1.9498],
    [0.6277, 0.6778, 0.7049, 0.7384, 0.7753, 0.7908, 0.8129, 0.8427, 0.9194, 0.9595, 0.9969, 1.0080, 1.0212, 1.0293, 1.0369, 1.0435, 1.0523, 1.0657, 1.1329, 1.4043, 1.7012],
    [0.6223, 0.6651, 0.6837, 0.7015, 0.7200, 0.7445, 0.7653, 0.7940, 0.8227, 0.8526, 0.8758, 0.8938, 0.9235, 0.9444, 0.9631, 0.9813, 0.9946, 1.0736, 1.2185, 1.3603, 1.5342],
    [0.6297, 0.6596, 0.6959, 0.7123, 0.7287, 0.7471, 0.7615, 0.7726, 0.7962, 0.8226, 0.8384, 0.8573, 0.8760, 0.8947, 0.9588, 1.0610, 1.1319, 1.1335, 1.1348, 1.1919, 1.3109],
    [0.6292, 0.6463, 0.6539, 0.6635, 0.6763, 0.6834, 0.7013, 0.7123, 0.7234, 0.7377, 0.7550, 0.7716, 0.7888, 0.8007, 0.8157, 0.8419, 0.8719, 0.9203, 0.9854, 1.0536, 1.1624],
    [0.6299, 0.6495, 0.6586, 0.6650, 0.6730, 0.6827, 0.6919, 0.7027, 0.7121, 0.7243, 0.7358, 0.7517, 0.7637, 0.7832, 0.8062, 0.8130, 0.8282, 0.8419, 0.8987, 0.9439, 1.0314],
    [0.6298, 0.6408, 0.6467, 0.6521, 0.6562, 0.6625, 0.6689, 0.6773, 0.6882, 0.6945, 0.7045, 0.7191, 0.7273, 0.7307, 0.7354, 0.7510, 0.7752, 0.7829, 0.8048, 0.8375, 0.8944],
    [0.6297, 0.6345, 0.6419, 0.6478, 0.6513, 0.6567, 0.6610, 0.6670, 0.6743, 0.6790, 0.6826, 0.6866, 0.6918, 0.6961, 0.7025, 0.7099, 0.7162, 0.7280, 0.7428, 0.7620, 0.7889],
    [0.6298, 0.6326, 0.6356, 0.6373, 0.6399, 0.6413, 0.6431, 0.6438, 0.6442, 0.6445, 0.6450, 0.6456, 0.6473, 0.6500, 0.6536, 0.6580, 0.6621, 0.6672, 0.6730, 0.6776, 0.6892],
]


def kepadatan_log_r(xs: np.ndarray, h: float = 0.06) -> np.ndarray:
    """Tabel kepadatan p(log r = x | bin b) untuk tiap bin, di titik-titik xs. Bentuk: (n_bin, len(xs)).

    Kuantil di TABEL_R diperlakukan sebagai sampel berbobot sama, lalu dihaluskan dengan kernel Gaussian
    selebar h (di skala log). Penghalusan diperlukan karena banyak kuantil kembar (galat berupa "anak tangga")."""
    logq = np.log(np.asarray(TABEL_R))  # (n_bin, n_kuantil)
    z = (xs[None, :, None] - logq[:, None, :]) / h  # (n_bin, len(xs), n_kuantil)
    return np.exp(-0.5 * z * z).mean(axis=2) / (h * math.sqrt(2 * math.pi))


def koreksi_bayes(est: np.ndarray, n_grid: int = 200, iters: int = 60) -> np.ndarray:
    """Perkiraan panjang aktual L̂_i = E[L_i | est_i] (rata-rata posterior) dengan algoritma EM.

    Model: est = L × r, sebaran r bergantung pada bin PERINGKAT L di instance (TABEL_R). Peringkat L tidak
    diketahui, jadi sebaran L di instance ikut diperkirakan:
      - grid kandidat panjang L_g (skala log); w_g = bobot (porsi task yang panjangnya ≈ L_g);
      - E-step: post[i, g] ∝ w_g · p(est_i | L_g), dengan p(est_i | L_g) = kepadatan log r = log est_i − log L_g
        di bin milik L_g (bin dari posisi L_g di CDF w);
      - M-step: w_g = rata-rata post[:, g];  ulangi.
    Hasil: L̂_i = Σ_g post[i, g] · L_g. Rata-rata (bukan median) karena makespan/biaya adalah JUMLAH waktu eksekusi.
    Biaya: ~50 ms untuk n = 1000 (sekali per run)."""
    n_bin = len(TABEL_R)
    le = np.log(np.maximum(est, 1.0))
    # r di tabel berkisar ±0,6–4,2 → L = est/r berada di est/4,5 … est/0,55
    lg = np.linspace(le.min() - math.log(4.5), le.max() + math.log(1 / 0.55), n_grid)
    # kepadatan log r ditabulasi sekali; di dalam loop cukup dicari indeksnya (cepat)
    xs = np.linspace(math.log(0.2), math.log(6.0), 1200)
    dens = np.concatenate([kepadatan_log_r(xs), np.zeros((n_bin, 1))], axis=1)  # kolom akhir = di luar rentang
    log_r = le[:, None] - lg[None, :]  # (n, n_grid): log r bila panjang aktual task i = L_g
    idx = np.rint((log_r - xs[0]) / (xs[1] - xs[0])).astype(np.int64)
    idx[(idx < 0) | (idx >= xs.size)] = xs.size
    # bobot awal: histogram est yang dihaluskan
    w = np.exp(-0.5 * ((lg[None, :] - le[:, None]) / 0.1) ** 2).sum(axis=0)
    w /= w.sum()
    for _ in range(iters):
        cdf = np.cumsum(w) - w / 2  # posisi (peringkat) tiap L_g di sebaran L instance
        b = np.minimum((cdf * n_bin).astype(np.int64), n_bin - 1)
        post = dens[b[None, :], idx] * w[None, :]  # E-step (belum dinormalisasi)
        post /= post.sum(axis=1, keepdims=True) + 1e-300
        w = post.mean(axis=0)  # M-step
    return post @ np.exp(lg)


# ============================================================================ 2. surrogate numpy
class Surrogate:
    """Fitness tanpa FE: rumus resmi, panjang task = L (array n). Surrogate(problem, est) == problem.surrogate."""

    def __init__(self, problem, L):
        self.n, self.m = problem.n, problem.m
        self.L = np.asarray(L, dtype=float)
        self.mips = np.asarray(problem.mips, dtype=float)
        self.rate = np.asarray(problem.rate, dtype=float)
        self.pes = np.asarray(problem.pes, dtype=np.int64)
        self.ids = np.arange(self.n)
        self.elig = np.asarray(problem.ram_req)[:, None] <= np.asarray(problem.ram)[None, :]  # n×m boleh/tidak
        w = problem.weights
        self.wM, self.wC, self.wI = w["makespan"], w["cost"], w["imbalance"]
        self.wR, self.lam = w.get("response", 0.0), w.get("lambda", 3.0)
        self.dl = None if problem.deadline is None else np.asarray(problem.deadline, dtype=float)
        self.wS = w.get("sla", 0.0) if self.dl is not None else 0.0
        self.Mn, self.Cn = problem.bounds["makespan_norm"], problem.bounds["cost_norm"]
        self.D = problem.constraints.get("deadline_s")  # deadline global makespan (None = tidak ada)
        self.Cmax = problem.constraints.get("cost_max")  # plafon biaya (None = tidak ada)

    def finish_times(self, a: np.ndarray, p: np.ndarray) -> np.ndarray:
        """Waktu selesai tiap task. Di tiap VM task jalan urut (prio naik, lalu id naik).
        VM 1-PE: waktu selesai = jumlah kumulatif ET di VM itu → cumsum per segmen (tanpa loop).
        VM multi-PE: task berikut mengambil PE yang paling awal kosong → loop kecil per VM."""
        et = self.L / self.mips[a]
        order = np.lexsort((self.ids, p, a))  # kunci utama a, lalu p, lalu id
        a_s, et_s = a[order], et[order]
        baru = np.empty(self.n, dtype=bool)  # True = task pertama di VM-nya (awal segmen)
        baru[0] = True
        baru[1:] = a_s[1:] != a_s[:-1]
        starts = np.flatnonzero(baru)
        cs = np.cumsum(et_s)
        seg = np.cumsum(baru) - 1  # nomor segmen tiap posisi
        fin_s = cs - (cs[starts] - et_s[starts])[seg]  # cumsum dikurangi total sebelum segmen
        ends = np.r_[starts[1:], self.n]
        for s0, s1, j in zip(starts.tolist(), ends.tolist(), a_s[starts].tolist()):
            k = int(self.pes[j])
            if k == 1:
                continue
            f = [0.0] * k  # waktu kosong tiap PE
            for pos in range(s0, s1):
                x = f.index(min(f))  # PE yang paling awal kosong (seri → indeks terkecil)
                f[x] += et_s[pos]
                fin_s[pos] = f[x]
        fin = np.empty(self.n)
        fin[order] = fin_s
        return fin

    def fitness(self, assign, prio=None) -> float:
        a = np.asarray(assign, dtype=np.int64)
        p = self.ids if prio is None else np.asarray(prio, dtype=float)
        if not self.elig[self.ids, a].all():
            return math.inf  # melanggar RAM → tidak feasible
        fin = self.finish_times(a, p)
        et = self.L / self.mips[a]
        M = float(fin.max())  # makespan
        cost = float(np.dot(et, self.rate[a]))  # Σ ET × tarif
        B = np.bincount(a, weights=et, minlength=self.m) / self.pes  # beban per VM (busy/pes)
        meanB = B.mean()
        DI = float((B.max() - B.min()) / meanB) if meanB > 0 else 0.0
        F = self.wM * M / self.Mn + self.wC * cost / self.Cn + self.wI * DI
        if self.wR:
            F += self.wR * float(fin.mean()) / self.Mn
        if self.wS:
            lat = fin - self.dl
            F += self.wS * (float(np.maximum(lat, 0.0).mean()) / self.Mn + float((lat > LATE_TOLERANCE_S).mean()))
        pen = 0.0
        if self.D:
            pen += max(0.0, M - self.D) / self.D
        if self.Cmax:
            pen += max(0.0, cost - self.Cmax) / self.Cmax
        return F + self.lam * pen




# ============================================================================ 3. heuristik konstruktif
# Semua heuristik menerima L (est atau L̂) dan mengembalikan (assign, prio) dengan prio = deadline (urutan EDD).
def vm_kosong(sur: Surrogate) -> np.ndarray:
    """Matriks waktu-kosong PE: free[j, k]; PE yang tidak ada di VM j diisi inf supaya tak pernah terpilih."""
    free = np.full((sur.m, int(sur.pes.max())), np.inf)
    for j in range(sur.m):
        free[j, : sur.pes[j]] = 0.0
    return free


def kunci_edd(sur: Surrogate) -> np.ndarray:
    return sur.dl.copy() if sur.dl is not None else sur.ids.astype(float)


def edd_mct(sur: Surrogate, L: np.ndarray):
    """EDD-MCT: task diurutkan deadline; tiap task ke VM eligible yang membuatnya selesai paling cepat."""
    free = vm_kosong(sur)
    assign = np.zeros(sur.n, dtype=np.int64)
    for i in np.argsort(kunci_edd(sur), kind="stable"):
        t = free.min(axis=1) + L[i] / sur.mips  # completion time task i di tiap VM
        t[~sur.elig[i]] = np.inf
        j = int(np.argmin(t))
        free[j, int(np.argmin(free[j]))] = t[j]
        assign[i] = j
    return assign, kunci_edd(sur)


def min_max_min(sur: Surrogate, L: np.ndarray, maks: bool):
    """Max-Min (maks=True) / Min-Min (maks=False), lalu urutan di VM = EDD (anchor "Max-Min+EDD").
    Tiap langkah: untuk setiap task sisa hitung completion time minimum (CTmin) atas semua VM; Max-Min memilih task
    dengan CTmin TERBESAR (task besar duluan → makespan rata), Min-Min yang TERKECIL. Task dikirim ke VM argmin-nya.
    Percepatan: setelah VM j terisi hanya kolom j yang berubah, dan CTmin hanya perlu dihitung ulang untuk task
    yang VM-terbaiknya j (ready time hanya bisa naik)."""
    n = sur.n
    ET = L[:, None] / sur.mips[None, :]
    ET[~sur.elig] = np.inf
    free = vm_kosong(sur)
    ready = np.zeros(sur.m)  # kapan PE tercepat VM j kosong
    CT = ET.copy()  # CT[i, j] = ready[j] + ET[i, j]
    jb = CT.argmin(axis=1)  # VM terbaik tiap task
    cm = CT[sur.ids, jb]  # CTmin tiap task
    sisa = np.ones(n, dtype=bool)
    assign = np.zeros(n, dtype=np.int64)
    for _ in range(n):
        i = int(np.argmax(np.where(sisa, cm, -np.inf)) if maks else np.argmin(np.where(sisa, cm, np.inf)))
        j = int(jb[i])
        free[j, int(np.argmin(free[j]))] = ready[j] + ET[i, j]
        ready[j] = free[j].min()
        sisa[i] = False
        assign[i] = j
        CT[:, j] = ET[:, j] + ready[j]
        rows = np.flatnonzero(jb == j)
        if rows.size:
            jb[rows] = CT[rows].argmin(axis=1)
            cm[rows] = CT[rows, jb[rows]]
    return assign, kunci_edd(sur)


def greedy_fitness(sur: Surrogate, L: np.ndarray):
    """Heuristik buatan sendiri, sadar biaya + deadline: task diurutkan EDD, lalu tiap task dikirim ke VM yang
    menambah fitness PALING SEDIKIT, dengan perkiraan kontribusi:
        wM·(kenaikan makespan)/M_LB + wC·(biaya task)/C_LB + wS·(keterlambatan/M_LB + telat?)/n
    Berbeda dengan MCT yang hanya mengejar selesai cepat, di sini VM murah dipilih bila tidak memperpanjang makespan
    dan tidak membuat task telat."""
    n = sur.n
    free = vm_kosong(sur)
    dl = sur.dl if sur.dl is not None else np.full(n, np.inf)
    assign = np.zeros(n, dtype=np.int64)
    M = 0.0
    for i in np.argsort(kunci_edd(sur), kind="stable"):
        et = L[i] / sur.mips
        f = free.min(axis=1) + et
        skor = sur.wM * np.maximum(f - M, 0.0) / sur.Mn + sur.wC * et * sur.rate / sur.Cn
        if sur.wS:
            lat = f - dl[i]
            skor += sur.wS * (np.maximum(lat, 0.0) / sur.Mn + (lat > LATE_TOLERANCE_S)) / n
        skor[~sur.elig[i]] = np.inf
        j = int(np.argmin(skor))
        free[j, int(np.argmin(free[j]))] = f[j]
        M = max(M, float(f[j]))
        assign[i] = j
    return assign, kunci_edd(sur)


# ============================================================================ 4. jadwal dengan evaluasi delta
class Jadwal:
    """Jadwal sebagai daftar task per VM (urutan eksekusi) + ringkasan per VM, untuk evaluasi DELTA.

    Fitness hanya bergantung pada ringkasan per VM: C_j (selesai), busy_j (Σ ET), tard_j (Σ keterlambatan),
    late_j (jumlah task telat), sfin_j (Σ waktu selesai). Langkah (move) hanya mengubah 1–2 VM, jadi cukup VM itu
    yang disimulasikan ulang (±n/m task) → puluhan kali lebih cepat dari evaluasi penuh.
    Nilai self.f = Surrogate.fitness(self.solusi()) dengan panjang L milik surrogate (diuji di tools/check_delta.py).
    """

    def __init__(self, sur: Surrogate, assign, prio, ekstra: float = 0.0):
        self.s = sur
        self.ekstra = ekstra  # objektif = fitness + ekstra × pelanggaran (lihat KONFIG["ekstra_sla"])
        n, m = sur.n, sur.m
        self.etT = (sur.L[None, :] / sur.mips[:, None]).tolist()  # etT[j][i] = ET task i di VM j
        self.dl = sur.dl.tolist() if sur.dl is not None else [math.inf] * n
        self.pes = sur.pes.tolist()
        self.rate = sur.rate.tolist()
        self.el = [np.flatnonzero(sur.elig[i]).tolist() for i in range(n)]  # VM yang boleh untuk task i
        a = np.asarray(assign, dtype=np.int64)
        order = np.lexsort((sur.ids, np.asarray(prio, dtype=float), a))
        self.vm = [[] for _ in range(m)]
        for i in order.tolist():
            self.vm[int(a[i])].append(i)
        self.assign = a.tolist()
        self.hitung_ulang()

    def salin_dari(self, vm_lists) -> None:
        """Ganti isi jadwal dengan salinan vm_lists (dipakai untuk kembali ke solusi terbaik)."""
        self.vm = [lst[:] for lst in vm_lists]
        for j, lst in enumerate(self.vm):
            for i in lst:
                self.assign[i] = j
        self.hitung_ulang()

    def sim(self, j: int, lst: list) -> tuple:
        """Simulasikan VM j dengan urutan lst → (C, busy, tard, late, sfin)."""
        e, dl = self.etT[j], self.dl
        tard, late, sf = 0.0, 0, 0.0
        if self.pes[j] == 1:
            t = 0.0
            for i in lst:
                t += e[i]
                sf += t
                x = t - dl[i]
                if x > 0.0:
                    tard += x
                    if x > LATE_TOLERANCE_S:
                        late += 1
            return t, t, tard, late, sf
        f = [0.0] * self.pes[j]
        busy = 0.0
        for i in lst:
            q = e[i]
            busy += q
            k = f.index(min(f))  # PE paling awal kosong
            f[k] += q
            t = f[k]
            sf += t
            x = t - dl[i]
            if x > 0.0:
                tard += x
                if x > LATE_TOLERANCE_S:
                    late += 1
        return max(f), busy, tard, late, sf

    def hitung_ulang(self) -> None:
        """Hitung semua ringkasan dari nol (juga membuang galat pembulatan akibat ribuan update delta)."""
        self.ring = [self.sim(j, self.vm[j]) for j in range(self.s.m)]
        self.C = [r[0] for r in self.ring]
        self.B = [r[1] / self.pes[j] for j, r in enumerate(self.ring)]
        self.cost = sum(r[1] * self.rate[j] for j, r in enumerate(self.ring))
        self.tard = sum(r[2] for r in self.ring)
        self.late = sum(r[3] for r in self.ring)
        self.sfin = sum(r[4] for r in self.ring)
        self.Bsum = sum(self.B)
        self.f = self.rumus(max(self.C), self.cost, max(self.B), min(self.B), self.Bsum, self.tard, self.late,
                            self.sfin)
        self.viol = self.viol_coba

    def pelanggaran(self, M, cost, tard, late) -> float:
        """Ukuran pelanggaran versi judge (komponen K): SLA + λ·penalty, menurut surrogate."""
        s, n = self.s, self.s.n
        sla = (tard / n / s.Mn + late / n) if s.wS else 0.0
        pen = 0.0
        if s.D:
            pen += max(0.0, M - s.D) / s.D
        if s.Cmax:
            pen += max(0.0, cost - s.Cmax) / s.Cmax
        return sla + s.lam * pen

    def rumus(self, M, cost, Bmax, Bmin, Bsum, tard, late, sfin) -> float:
        """Objektif = rumus fitness resmi dari besaran agregat + ekstra × pelanggaran.
        Pelanggaran yang dihitung disimpan di self.viol_coba (dipakai penyaringan FE)."""
        if self.ekstra:
            self.viol_coba = v = self.pelanggaran(M, cost, tard, late)
        else:
            self.viol_coba = v = 0.0
        s, n = self.s, self.s.n
        meanB = Bsum / s.m
        F = s.wM * M / s.Mn + s.wC * cost / s.Cn + s.wI * ((Bmax - Bmin) / meanB if meanB > 0 else 0.0)
        if s.wR:
            F += s.wR * (sfin / n) / s.Mn
        if s.wS:
            F += s.wS * (tard / n / s.Mn + late / n)
        pen = 0.0
        if s.D:
            pen += max(0.0, M - s.D) / s.D
        if s.Cmax:
            pen += max(0.0, cost - s.Cmax) / s.Cmax
        return F + s.lam * pen + self.ekstra * v

    def coba(self, ubah: dict) -> tuple[float, dict]:
        """Fitness bila VM-VM di `ubah` (j → daftar task baru) diganti. Jadwal TIDAK diubah."""
        ring = {j: self.sim(j, lst) for j, lst in ubah.items()}
        C2, B2 = self.C[:], self.B[:]
        cost, tard, late, sfin, Bsum = self.cost, self.tard, self.late, self.sfin, self.Bsum
        for j, r in ring.items():
            old = self.ring[j]
            C2[j] = r[0]
            B2[j] = r[1] / self.pes[j]
            Bsum += B2[j] - self.B[j]
            cost += (r[1] - old[1]) * self.rate[j]
            tard += r[2] - old[2]
            late += r[3] - old[3]
            sfin += r[4] - old[4]
        return self.rumus(max(C2), cost, max(B2), min(B2), Bsum, tard, late, sfin), ring

    def terapkan(self, ubah: dict, ring: dict, F: float) -> None:
        for j, lst in ubah.items():
            old, r = self.ring[j], ring[j]
            b_new = r[1] / self.pes[j]
            self.Bsum += b_new - self.B[j]
            self.cost += (r[1] - old[1]) * self.rate[j]
            self.tard += r[2] - old[2]
            self.late += r[3] - old[3]
            self.sfin += r[4] - old[4]
            self.vm[j], self.ring[j], self.C[j], self.B[j] = lst, r, r[0], b_new
            for i in lst:
                self.assign[i] = j
        self.f = F
        if self.ekstra:
            self.viol = self.pelanggaran(max(self.C), self.cost, self.tard, self.late)

    def solusi(self, ubah: dict | None = None) -> tuple[list, list]:
        """(assign, prio) untuk dikirim ke evaluate. prio = posisi task di antrean VM-nya (bentuk kanonik, sehingga
        jadwal yang sama selalu menghasilkan daftar yang sama → duplikat bisa dideteksi)."""
        a, p = self.assign[:], [0.0] * self.s.n
        for j, lst in enumerate(self.vm):
            if ubah and j in ubah:
                lst = ubah[j]
            for pos, i in enumerate(lst):
                a[i], p[i] = j, float(pos)
        return a, p

    def urut_mh(self, j: int) -> list | None:
        """Urutan Moore-Hodgson untuk VM 1-PE j: meminimalkan JUMLAH task telat (optimal untuk satu mesin).
        Task diambil urut deadline (EDD); bila task terakhir telat, buang task TERLAMA dari himpunan tepat waktu
        (heap) ke daftar telat. Hasil: task tepat waktu (EDD) lalu task telat urut terpendek dulu (SPT, menekan
        total keterlambatan). VM multi-PE → None (algoritma ini hanya optimal untuk satu antrean)."""
        if self.pes[j] != 1 or len(self.vm[j]) < 2:
            return None
        e, dl = self.etT[j], self.dl
        edd = sorted(self.vm[j], key=lambda i: (dl[i], i))
        heap, telat, t = [], set(), 0.0
        for i in edd:
            heapq.heappush(heap, (-e[i], i))
            t += e[i]
            if t > dl[i] + LATE_TOLERANCE_S:
                q, k = heapq.heappop(heap)
                t += q  # q = −ET task terlama
                telat.add(k)
        return [i for i in edd if i not in telat] + sorted(telat, key=lambda i: (e[i], i))

    def poles_mh(self) -> int:
        """Terapkan urutan Moore-Hodgson ke setiap VM 1-PE bila objektif membaik. Mengembalikan jumlah VM berubah."""
        ubah = 0
        for j in range(self.s.m):
            baru = self.urut_mh(j)
            if baru is not None and baru != self.vm[j]:
                F, ring = self.coba({j: baru})
                if F < self.f - 1e-12:
                    self.terapkan({j: baru}, ring, F)
                    ubah += 1
        return ubah

    def usul_telat(self, rng) -> dict | None:
        """PINDAH-TELAT (langkah terarah buatan sendiri): ambil satu task yang TELAT dari VM acak yang punya task
        telat, lalu pindahkan ke VM lain tempat task itu bisa selesai sebelum deadline bila disisipkan di posisi EDD.
        Waktu selesai di VM tujuan diperkirakan = Σ ET task di depannya (dibagi jumlah PE untuk VM multi-PE)
        + ET-nya sendiri; ketepatan sebenarnya tetap diputuskan oleh coba() (rumus fitness lengkap)."""
        m, vm, dl = self.s.m, self.vm, self.dl
        j = rng.randrange(m)
        if self.ring[j][3] == 0:
            return None
        e, t, k_pe = self.etT[j], 0.0, self.pes[j]
        telat = []
        if k_pe == 1:
            for i in vm[j]:
                t += e[i]
                if t > dl[i] + LATE_TOLERANCE_S:
                    telat.append(i)
        else:
            f = [0.0] * k_pe
            for i in vm[j]:
                x = f.index(min(f))
                f[x] += e[i]
                if f[x] > dl[i] + LATE_TOLERANCE_S:
                    telat.append(i)
        if not telat:
            return None
        i = telat[rng.randrange(len(telat))]
        tujuan = [v for v in self.el[i] if v != j]
        rng.shuffle(tujuan)
        d = dl[i]
        for v in tujuan[:8]:  # cukup periksa beberapa VM acak
            ev, lv, depan, pos = self.etT[v], vm[v], 0.0, len(vm[v])
            for k, q in enumerate(lv):
                if dl[q] > d:
                    pos = k
                    break
                depan += ev[q]
            if depan / self.pes[v] + ev[i] <= d:
                lj = [q for q in vm[j] if q != i]
                lv2 = lv[:pos] + [i] + lv[pos:]
                return {j: lj, v: lv2}
        return None

    # ----------------------------------------------------------------- langkah (neighbourhood)
    def usul(self, rng) -> dict | None:
        """Usulkan satu langkah acak → {j: daftar task baru} (atau None bila tak valid). Tiga jenis langkah:
          45% PINDAH : satu task ke VM lain (separuh waktu diambil dari VM kritis = penentu makespan),
                       disisipkan di posisi EDD-nya;
          30% TUKAR  : dua task di VM berbeda bertukar tempat;
          25% URUT   : satu task dipindah posisinya di antrean VM yang sama (menggeser task telat)."""
        n, vm, assign = self.s.n, self.vm, self.assign
        if rng.random() < KONFIG["p_mh"]:  # URUT-MH: susun ulang satu VM yang punya task telat (Moore-Hodgson)
            j = rng.randrange(self.s.m)
            if self.ring[j][3] == 0:
                return None
            baru = self.urut_mh(j)
            return {j: baru} if baru is not None and baru != vm[j] else None
        if rng.random() < KONFIG["p_telat"]:
            return self.usul_telat(rng)
        r = rng.random()
        if r < 0.45:
            if rng.random() < 0.5:
                u = self.C.index(max(self.C))
                if not vm[u]:
                    return None
                i = vm[u][rng.randrange(len(vm[u]))]
            else:
                i = rng.randrange(n)
                u = assign[i]
            el = self.el[i]
            v = el[rng.randrange(len(el))]
            if v == u:
                return None
            lu = [t for t in vm[u] if t != i]
            lv, d = vm[v][:], self.dl[i]
            pos = len(lv)
            for k, t in enumerate(lv):
                if self.dl[t] > d:
                    pos = k
                    break
            lv.insert(pos, i)
            return {u: lu, v: lv}
        if r < 0.75:
            i, k = rng.randrange(n), rng.randrange(n)
            u, v = assign[i], assign[k]
            if u == v or v not in self.el[i] or u not in self.el[k]:
                return None
            lu, lv = vm[u][:], vm[v][:]
            lu[lu.index(i)] = k
            lv[lv.index(k)] = i
            return {u: lu, v: lv}
        i = rng.randrange(n)
        u = assign[i]
        lst = vm[u]
        if len(lst) < 2:
            return None
        lu = lst[:]
        p0 = lu.index(i)
        lu.pop(p0)
        p1 = max(0, min(len(lu), p0 + rng.randint(-4, 4))) if rng.random() < 0.7 else rng.randrange(len(lu) + 1)
        if p1 == p0:
            return None
        lu.insert(p1, i)
        return {u: lu}


# ============================================================================ 5. simulated annealing (surrogate)
def simulated_annealing(jd: Jadwal, rng, t_selesai: float, n_snap: int = 24):
    """SA di surrogate terkoreksi (tanpa FE) sampai process_time() = t_selesai.
    Suhu turun geometris terhadap WAKTU: T = T0·(T1/T0)^(porsi waktu). T0 = median kenaikan fitness dari 200 langkah
    acak / ln 5 (langkah memburuk "biasa" diterima ±20% di awal), T1 = T0/1000 (praktis greedy di akhir).
    Mengembalikan (jadwal terbaik per VM, fitness surrogate-nya, snapshot elite untuk disaring FE)."""
    naik = []
    for _ in range(200):
        ub = jd.usul(rng)
        if ub:
            d = jd.coba(ub)[0] - jd.f
            if d > 0:
                naik.append(d)
    T0 = (sorted(naik)[len(naik) // 2] if naik else 1e-3) / math.log(5)
    T1 = T0 / 1000
    t_mulai = time.process_time()
    durasi = max(1e-3, t_selesai - t_mulai)
    best_vm, best_f = [l[:] for l in jd.vm], jd.f
    snaps, t_snap = [], t_mulai
    it = terima = 0
    T = T0
    while True:
        if it & 255 == 0:
            now = time.process_time()
            if now >= t_selesai:
                break
            T = T0 * (T1 / T0) ** ((now - t_mulai) / durasi)
            if it & 0xFFFF == 0:
                jd.hitung_ulang()  # buang galat pembulatan
        it += 1
        ub = jd.usul(rng)
        if ub is None:
            continue
        F, ring = jd.coba(ub)
        d = F - jd.f
        if d <= 0 or rng.random() < math.exp(-d / T):
            jd.terapkan(ub, ring, F)
            terima += 1
            if F < best_f - 1e-12:
                best_f, best_vm = F, [l[:] for l in jd.vm]
                now = time.process_time()
                if now - t_snap > durasi / n_snap:  # snapshot elite secara berkala untuk penyaringan FE
                    snaps.append((best_f, best_vm))
                    t_snap = now
    snaps.append((best_f, best_vm))
    log(f"SA: {it} langkah, diterima {terima}, T0={T0:.2e}, surrogate {best_f:.4f}, snapshot {len(snaps)}")
    return best_vm, best_f, snaps


# ============================================================================ 6. manajer FE
class ManajerFE:
    """Satu-satunya pintu ke evaluate(): tidak pernah membayar FE untuk jadwal kembar (cache), tidak pernah meminta
    melebihi sisa budget, mencatat solusi terbaik yang pernah dinilai resmi."""

    def __init__(self, evaluate, ekstra: float = 0.0):
        self.ev = evaluate
        self.ekstra = ekstra
        self.cache: dict[int, float] = {}
        # best = solusi dengan SKOR terkecil, skor = fitness aktual + ekstra × pelanggaran (perkiraan surrogate);
        # dengan ekstra = 0 skor = fitness aktual. min_f = fitness aktual terkecil (untuk log).
        self.best, self.best_f, self.best_skor, self.min_f = None, math.inf, math.inf, math.inf

    @property
    def sisa(self) -> int:
        return self.ev.remaining

    def nilai(self, sols: list, viol: list | None = None) -> list:
        """sols = [(assign, prio)] → fitness resmi tiap solusi (inf bila tidak sempat dinilai).
        viol = pelanggaran surrogate tiap solusi (untuk skor); None = 0."""
        kunci = [hash((tuple(a), tuple(p))) for a, p in sols]
        baru, lihat = [], set()
        for k, h in zip(range(len(sols)), kunci):
            if h not in self.cache and h not in lihat:
                lihat.add(h)
                baru.append(k)
        baru = baru[: max(0, self.sisa)]
        if baru:
            try:
                hasil = self.ev([sols[k] for k in baru])
            except BudgetExhausted:
                hasil = []
            for k, r in zip(baru, hasil):
                f = r.fitness if (r.feasible and r.fitness is not None) else math.inf
                self.cache[kunci[k]] = f
                self.min_f = min(self.min_f, f)
                skor = f + self.ekstra * (viol[k] if viol else 0.0)
                if skor < self.best_skor:
                    self.best_skor, self.best_f, self.best = skor, f, sols[k]
        return [self.cache.get(h, math.inf) for h in kunci]


# ============================================================================ 6b. identifikasi panjang task (probe)
# Ide "timbangan berpemberat": VM probe v (VM paling lambat yang eligible) diberi pemberat sampai PASTI selesai paling
# akhir. Memindahkan task i ke ujung antrean v menaikkan makespan tepat L_i / mips_v, sehingga selisih fitness
# F(probe_i) − F(dasar_v) yang dikembalikan evaluate (1 FE) "menimbang" L_i. L_i dihitung balik dengan MODEL: cari x
# sehingga selisih fitness menurut surrogate (panjang lain = L̂, L_i = x) sama dengan selisih teramati. Suku cost, DI,
# dan SLA ikut dimodelkan; pengaruh galat task lain sebagian besar saling menghapus dalam selisih. Lihat NOTES eksp P1.
PRIO_AKHIR = 1e18  # prio task probe → selalu paling akhir di VM probe


def satuan_bulat(F: float) -> float:
    """Satuan pembulatan 4 angka penting di sekitar F (fitness yang diterima solver dibulatkan harness)."""
    return 10.0 ** (math.floor(math.log10(abs(F))) - 3) if F > 0 and math.isfinite(F) else 0.0


def selesai_vm(sur: Surrogate, a: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Waktu selesai tiap VM (C_j) menurut surrogate."""
    C = np.zeros(sur.m)
    np.maximum.at(C, a, sur.finish_times(a, p))
    return C


def pilih_vm_probe(sur: Surrogate) -> list:
    """Per kelas eligibilitas (kolom RAM yang sama) dua VM paling lambat; 1-PE diutamakan. Dua per kelas supaya task
    pemberat VM yang satu bisa ditimbang di VM yang lain."""
    urut = sorted(range(sur.m), key=lambda j: (sur.pes[j], sur.mips[j], j))
    vms = []
    for j in urut:
        if sum(np.array_equal(sur.elig[:, j], sur.elig[:, v]) for v in vms) < 2:
            vms.append(j)
    return vms


def jadwal_dasar(sur: Surrogate, a0, p0, v: int, margin: float, larang: set):
    """Jadwal dasar untuk VM probe v: task di v dipindah ke VM lain (MCT), lalu v diisi pemberat (task terbesar yang
    eligible dan tidak di `larang`) sampai selesai(v) ≥ margin × makespan VM lain, tanpa melampaui 1,1 × target."""
    a = np.array(a0, dtype=np.int64)
    for i in np.flatnonzero(a == v):
        t = selesai_vm(sur, a, p0) + sur.L[i] / sur.mips
        t[~sur.elig[i]] = np.inf
        t[v] = np.inf
        a[i] = int(np.argmin(t))
    pemberat = []
    for i in np.argsort(-sur.L):
        if not sur.elig[i, v] or int(i) in larang:
            continue
        C = selesai_vm(sur, a, p0)
        lain = np.delete(C, v).max()
        if C[v] >= margin * lain:
            break
        if C[v] + sur.L[i] / sur.mips[v] > 1.1 * margin * lain:
            continue  # terlalu besar → coba task yang lebih kecil
        a[i] = v
        pemberat.append(int(i))
    if sur.pes[v] > 1:
        # VM multi-PE: task probe masuk ke PE yang paling cepat kosong. Bila beban PE timpang sebesar g, task yang
        # lebih pendek dari g hanya "mengisi celah" tanpa menaikkan makespan → tak tertimbang. Maka celah ditutup
        # dengan task pengisi: berulang, ambil task terbesar yang ET-nya ≤ celah.
        et = sur.L / sur.mips[v]
        bebas = sur.elig[:, v].copy()
        bebas[list(larang)] = False
        for _ in range(40):
            f = beban_pe(sur, a, p0, v)
            celah = max(f) - min(f)
            if celah <= 0.002 * max(f):
                break
            ok = bebas & (a != v) & (et <= celah)
            if not ok.any():
                break
            i = int(np.flatnonzero(ok)[np.argmax(et[ok])])
            a[i] = v
            pemberat.append(i)
    return a, pemberat


def beban_pe(sur: Surrogate, a: np.ndarray, p0: np.ndarray, v: int) -> list:
    """Waktu kosong tiap PE VM v setelah semua task-nya jalan (urut prio, lalu id)."""
    idx = np.flatnonzero(a == v)
    idx = idx[np.lexsort((idx, p0[idx]))]
    f = [0.0] * int(sur.pes[v])
    for i in idx.tolist():
        k = f.index(min(f))
        f[k] += sur.L[i] / sur.mips[v]
    return f


def akar_dekat(g, x0: float, tol: float, lo_f: float = 0.2, hi_f: float = 5.0, k: int = 13) -> float:
    """Akar g yang paling dekat ke x0 (prior) di selang [lo_f·x0, hi_f·x0].
    g TIDAK selalu monoton: bila x sangat besar, task i juga menjadi penentu makespan di jadwal DASAR (di VM asalnya),
    sehingga selisih fitness turun lagi dan muncul akar palsu. Maka: pindai grid log k titik, ambil perubahan tanda
    (naik) yang terdekat ke x0, lalu persempit dengan regula falsi varian Illinois. Tanpa perubahan tanda → titik
    grid dengan |g| terkecil."""
    xs = [x0 * math.exp(math.log(lo_f) + (math.log(hi_f) - math.log(lo_f)) * t / (k - 1)) for t in range(k)]
    gs = [g(x) for x in xs]
    pilih, jarak = None, math.inf
    for t in range(k - 1):
        if gs[t] <= 0.0 < gs[t + 1]:
            dj = abs(math.log(math.sqrt(xs[t] * xs[t + 1]) / x0))
            if dj < jarak:
                pilih, jarak = t, dj
    if pilih is None:
        return xs[min(range(k), key=lambda t: abs(gs[t]))]
    lo, hi, glo, ghi = xs[pilih], xs[pilih + 1], gs[pilih], gs[pilih + 1]
    if glo == 0.0:
        return lo
    sisi, x = 0, lo
    for _ in range(30):
        x = (lo * ghi - hi * glo) / (ghi - glo)
        gx = g(x)
        if abs(gx) < tol or hi - lo < 1e-7 * hi:
            break
        if gx > 0:
            hi, ghi = x, gx
            if sisi == -1:
                glo /= 2
            sisi = -1
        else:
            lo, glo = x, gx
            if sisi == 1:
                ghi /= 2
            sisi = 1
    return x


class Penimbang:
    """Identifikasi panjang task lewat probe, bertahap:
      __init__     : bangun jadwal dasar per VM probe + tetapkan VM probe tiap task, nilai jadwal dasar (FE);
      ukur(k)      : kirim probe untuk k task berikutnya (urutan: L̂ terbesar duluan), 1 FE per task;
      hitung()     : inversi model untuk semua timbangan → L (task belum ditimbang tetap = prior);
      ukur_ulang() : TIMBANG ULANG task yang selangnya masih lebar dengan jadwal dasar KEDUA (pemberat berbeda,
                     dibangun dari L hasil identifikasi → PE VM multi-PE seimbang), lalu selang diiriskan.
    L_prior = L̂ Bayes: model awal dan cadangan untuk task yang tertimbang kasar (task kecil: satuan pembulatan
    fitness lebih besar daripada pengaruhnya)."""

    def __init__(self, problem, L_prior: np.ndarray, a0, p0, fe: ManajerFE, margin: float = 1.25):
        self.L_prior = L_prior.astype(float)
        self.sur = sur = Surrogate(problem, self.L_prior)
        self.a0, self.margin = np.asarray(a0, dtype=np.int64), margin
        self.p0 = p0 = np.asarray(p0, dtype=float)
        self.fe = fe
        vms = pilih_vm_probe(sur)
        self.dasar, larang = {}, set()  # kunci → (assign jadwal dasar, himpunan pemberat, VM probe)
        for v in vms:
            a_d, pemb = jadwal_dasar(sur, a0, p0, v, margin, larang)
            self.dasar[v] = (a_d, set(pemb), v)
            larang |= set(pemb)
        self.tugas = {}  # task → kunci jadwal dasar (VM probe paling lambat yang eligible & task bukan pemberatnya)
        for i in np.argsort(-self.L_prior).tolist():  # task terbesar duluan: paling berpengaruh
            for v in vms:
                if sur.elig[i, v] and i not in self.dasar[v][1]:
                    self.tugas[i] = v
                    break
        self.F0 = {}
        self.nilai_dasar([v for v in vms if v in self.tugas.values()])
        self.antre = [i for i, v in self.tugas.items() if math.isfinite(self.F0[v])]  # belum ditimbang
        self.obs = {}  # task → daftar timbangan (kunci jadwal dasar, selisih fitness teramati, ½ satuan pembulatan)
        self.lebar = {}  # task → setengah lebar selang hasil (relatif), diisi hitung()

    def nilai_dasar(self, kunci: list) -> None:
        F0 = self.fe.nilai([(self.dasar[k][0].tolist(), self.p0.tolist()) for k in kunci])
        self.F0.update(zip(kunci, F0))

    def kirim(self, pasangan: list) -> None:
        """pasangan = [(task, kunci jadwal dasar)] → probe (task dipindah ke ujung VM probe), 1 FE per task."""
        sols = []
        for i, k in pasangan:
            a_d, _, v = self.dasar[k]
            a = a_d.copy()
            a[i] = v
            p = self.p0.copy()
            p[i] = PRIO_AKHIR
            sols.append((a.tolist(), p.tolist()))
        Fp = []
        for k0 in range(0, len(sols), 256):  # batch ≤ 256
            Fp += self.fe.nilai(sols[k0: k0 + 256])
        for (i, k), f in zip(pasangan, Fp):
            if math.isfinite(f):
                self.obs.setdefault(i, []).append((k, f - self.F0[k], (satuan_bulat(f) + satuan_bulat(self.F0[k])) / 2))

    def ukur(self, k: int) -> None:
        ambil, self.antre = self.antre[:k], self.antre[k:]
        self.kirim([(i, self.tugas[i]) for i in ambil])

    def ukur_ulang(self, L_skrg: np.ndarray, ambang: float) -> int:
        """Timbang ulang task dengan selang relatif > ambang memakai jadwal dasar kedua per VM probe."""
        ulang = [i for i, w in self.lebar.items() if w > ambang]
        ulang = ulang[: max(0, self.fe.sisa - 2 * len(self.dasar) - 50)]
        if not ulang:
            return 0
        self.sur.L = L_skrg
        per_vm = {}
        for i in ulang:
            per_vm.setdefault(self.dasar[self.tugas[i]][2], []).append(i)
        kunci_baru = []
        for v, tasks in per_vm.items():
            a_d, pemb = jadwal_dasar(self.sur, self.a0, self.p0, v, self.margin, set(tasks))
            self.dasar[("ulang", v)] = (a_d, set(pemb), v)
            kunci_baru.append(("ulang", v))
        self.sur.L = self.L_prior
        self.nilai_dasar(kunci_baru)
        self.kirim([(i, ("ulang", self.dasar[self.tugas[i]][2])) for i in ulang
                    if math.isfinite(self.F0[("ulang", self.dasar[self.tugas[i]][2])])])
        return len(ulang)

    def hitung(self, sapuan: int = 2) -> np.ndarray:
        """Inversi model (beberapa sapuan Jacobi: L diperbarui setelah semua task satu sapuan). Tiap timbangan k
        memberi x_k ± w_k (w = satuan pembulatan / kemiringan selisih terhadap x); beberapa timbangan diiriskan."""
        sur, L, mips = self.sur, self.L_prior.copy(), self.sur.mips
        dipakai = {k for obs in self.obs.values() for k, _, _ in obs}
        for sw in range(sapuan):
            sur.L = L
            jd = {k: Jadwal(sur, self.dasar[k][0], self.p0) for k in dipakai}
            L_baru = L.copy()
            for i, daftar in self.obs.items():
                hasil = []
                for k, d_obs, u in daftar:
                    j, v = jd[k], self.dasar[k][2]
                    src = j.assign[i]
                    lu_tanpa = [t for t in j.vm[src] if t != i]
                    lv = j.vm[v] + [i]
                    et_u, et_v = j.etT[src][i], j.etT[v][i]

                    def selisih(x):
                        j.etT[src][i], j.etT[v][i] = x / mips[src], x / mips[v]
                        return j.coba({src: lu_tanpa, v: lv})[0] - j.coba({src: j.vm[src]})[0] - d_obs

                    x = akar_dekat(selisih, self.L_prior[i], u / 50)
                    kem = (selisih(1.01 * x) - selisih(0.99 * x)) / (0.02 * x)
                    hasil.append((x, u / kem if kem > 0 else math.inf))
                    j.etT[src][i], j.etT[v][i] = et_u, et_v
                lo = max(x - w for x, w in hasil)
                hi = min(x + w for x, w in hasil)
                if lo <= hi:  # selang beririsan → titik tengah irisan
                    x, w = (lo + hi) / 2, (hi - lo) / 2
                else:  # tidak beririsan (galat model) → pakai timbangan tersempit
                    x, w = min(hasil, key=lambda t: t[1])
                if sw == sapuan - 1:
                    self.lebar[i] = w / x
                    if w > 0.25 * x:  # tertimbang kasar → prior Bayes dijepit ke selang ukur
                        x = min(max(self.L_prior[i], x - w), x + w)
                L_baru[i] = max(x, 1.0)
            L = L_baru
        sur.L = self.L_prior
        return L


# ============================================================================ 7. local search berbasis FE
def local_search_fe(jd: Jadwal, f_aktual: float, fe: ManajerFE, rng, t_selesai: float, wall_selesai: float,
                    pool: int = 200, batch: int = 16):
    """Perbaikan memakai fitness RESMI: bangkitkan `pool` tetangga, ranking dengan surrogate (delta, gratis), kirim
    `batch` terbaik ke evaluate, pindah ke tetangga terbaik bila fitness aktualnya lebih baik. Surrogate menyaring,
    FE yang memutuskan → galat estimasi tidak bisa "menipu" penerimaan langkah."""
    putaran = naik = 0
    # Dua pengaman: CPU time milik solver DAN wall time. Setiap FE dihitung harness di proses lain → tidak memakan
    # CPU kita tetapi memakan wall time (limit wall = 2× CPU). Tanpa pengaman wall, budget normal (±10 ribu FE) → TLE.
    while fe.sisa > 0 and time.process_time() < t_selesai and time.monotonic() < wall_selesai:
        putaran += 1
        cand, seen = [], set()
        for _ in range(pool):
            ub = jd.usul(rng)
            if ub is None:
                continue
            key = tuple((j, tuple(l)) for j, l in sorted(ub.items()))
            if key in seen:
                continue
            seen.add(key)
            F, ring = jd.coba(ub)
            cand.append((F, ub, ring, jd.viol_coba))
        cand.sort(key=lambda c: c[0])
        cand = cand[: min(batch, fe.sisa)]
        if not cand:
            continue
        fits = fe.nilai([jd.solusi(c[1]) for c in cand], [c[3] for c in cand])
        # skor = fitness aktual + ekstra × pelanggaran surrogate (ekstra = 0 → murni fitness aktual)
        skor = [f + jd.ekstra * c[3] for f, c in zip(fits, cand)]
        k = min(range(len(cand)), key=lambda x: skor[x])
        if skor[k] < f_aktual + jd.ekstra * jd.viol:
            F, ub, ring, _ = cand[k]
            jd.terapkan(ub, ring, F)
            f_aktual = fits[k]
            naik += 1
    log(f"LS-FE: {putaran} putaran, {naik} perbaikan, aktual {f_aktual}")
    return f_aktual


# ============================================================================ 8. solve
def log(*args) -> None:
    print("[kalibra]", *args, file=sys.stderr)


def solve(problem, evaluate, rng):
    t0 = time.process_time()
    batas = 0.80 * problem.cpu_limit_s  # sisakan 20% CPU sebagai cadangan (process_time dihitung sejak proses mulai)
    batas_wall = T_MULAI_WALL + KONFIG["wall"] * problem.time_limit_s  # time_limit_s = batas WALL (2× CPU)
    est = np.asarray(problem.est_length, dtype=float)
    L_hat = koreksi_bayes(est)
    sur_est, sur = Surrogate(problem, est), Surrogate(problem, L_hat)
    ek = KONFIG["ekstra_sla"]
    fe = ManajerFE(evaluate, ek)
    log(f"n={problem.n} m={problem.m} budget={problem.budget} cpu_limit={problem.cpu_limit_s}s "
        f"ΣL̂/Σest={L_hat.sum() / est.sum():.3f}")

    # --- A. konstruktor heuristik (dengan est dan L̂), semua dinilai resmi → best-so-far aman sejak FE pertama
    heur = {
        "edd-mct/est": edd_mct(sur_est, est), "edd-mct/kal": edd_mct(sur, L_hat),
        "maxmin/est": min_max_min(sur_est, est, True), "maxmin/kal": min_max_min(sur, L_hat, True),
        "minmin/kal": min_max_min(sur, L_hat, False),
        "greedy/est": greedy_fitness(sur_est, est), "greedy/kal": greedy_fitness(sur, L_hat),
    }
    jds = {nama: Jadwal(sur, a, p, ek) for nama, (a, p) in heur.items()}
    fits = fe.nilai([jd.solusi() for jd in jds.values()], [jd.viol for jd in jds.values()])
    for (nama, jd), f in zip(jds.items(), fits):
        log(f"  {nama:<12} surrogate={jd.f:.4f} aktual={f} pelanggaran~{jd.viol:.4f}")
    skor = {nama: f + ek * jd.viol for f, (nama, jd) in zip(fits, jds.items())}
    terbaik = min(skor, key=skor.get)
    log(f"A selesai: terbaik {terbaik} ({skor[terbaik]:.4f}), cpu={time.process_time() - t0:.2f}s")

    # --- P. identifikasi panjang task lewat probe (± n FE), lalu surrogate & heuristik memakai L hasil identifikasi
    def pakai_L(L_baru, label):
        """Surrogate baru dari L hasil identifikasi + 4 heuristik dibangun ulang dengan L itu, semua dinilai FE."""
        sur_b = Surrogate(problem, L_baru)
        h2 = {f"edd-mct/{label}": edd_mct(sur_b, L_baru), f"maxmin/{label}": min_max_min(sur_b, L_baru, True),
              f"minmin/{label}": min_max_min(sur_b, L_baru, False), f"greedy/{label}": greedy_fitness(sur_b, L_baru)}
        heur.update(h2)
        jds_b = {nama: Jadwal(sur_b, a, p, ek) for nama, (a, p) in heur.items()}
        fits_b = fe.nilai([jd.solusi() for jd in jds_b.values()], [jd.viol for jd in jds_b.values()])
        for (nama, jd), f in zip(jds_b.items(), fits_b):
            skor[nama] = f + ek * jd.viol  # skor heuristik lama dinilai ulang dengan model baru (FE dari cache)
            if nama in h2:
                log(f"  {nama:<12} surrogate={jd.f:.4f} aktual={f} pelanggaran~{jd.viol:.4f}")
        return sur_b

    def sa_singkat(L_sementara, label):
        """SA singkat dengan L sementara + nilai snapshot-nya (±13 FE): menaikkan best-so-far SEBELUM checkpoint E
        berikutnya, ketika fase probe masih akan memakan FE (budget ketat)."""
        sur1 = pakai_L(L_sementara, label)
        jd1 = Jadwal(sur1, *heur[min(skor, key=skor.get)], ek)
        now = time.process_time()
        _, _, snaps1 = simulated_annealing(jd1, rng, now + KONFIG["porsi_sa1"] * (batas - now), n_snap=8)
        sols1, viol1 = [], []
        for _, vm in snaps1:
            jd1.salin_dari(vm)
            jd1.poles_mh()
            sols1.append(jd1.solusi())
            viol1.append(jd1.viol)
        fe.nilai(sols1, viol1)
        log(f"{label}: {len(tm.obs)} task ditimbang, SA singkat → aktual terbaik {fe.best_f}, FE={evaluate.used}")

    if KONFIG["probe"]:
        tm = Penimbang(problem, L_hat, *heur[terbaik], fe, KONFIG["margin"])
        # Checkpoint E ada di 10/25/50% budget. Di budget ketat (5n) probe tidak muat sebelum 10%: timbang dulu task
        # terbesar secukupnya, SA singkat dengan L sementara, nilai hasilnya SEBELUM 10%; lalu timbang sisanya.
        sisa10 = int(0.10 * problem.budget) - evaluate.used - 40  # 40 FE: heuristik ulang + snapshot SA singkat
        if len(tm.antre) > sisa10 > 0.1 * problem.n:
            tm.ukur(sisa10)
            sa_singkat(tm.hitung(1), "id1")
        tm.ukur(len(tm.antre))
        L_id = tm.hitung(KONFIG["sapuan"])
        if KONFIG["ulang"]:  # timbang ulang task yang selangnya masih lebar (dasar kedua, irisan selang)
            calon = sum(w > KONFIG["ulang"] for w in tm.lebar.values())
            if evaluate.used + calon + 60 > 0.25 * problem.budget:
                sa_singkat(L_id, "id2")  # timbang ulang akan melewati checkpoint 25% → amankan best-so-far dulu
            k_ulang = tm.ukur_ulang(L_id, KONFIG["ulang"])
            if k_ulang:
                L_id = tm.hitung(KONFIG["sapuan"])
            log(f"P-ulang: {k_ulang} task ditimbang ulang, FE={evaluate.used}")
        log(f"P: {len(tm.obs)} task ditimbang, ΣL_id/ΣL̂={L_id.sum() / L_hat.sum():.3f}, FE={evaluate.used}, "
            f"cpu={time.process_time() - t0:.2f}s, wall={time.monotonic() - T_MULAI_WALL:.1f}s")
        sur = pakai_L(L_id, "id")
    # titik awal rantai SA: heuristik yang SKOR aktualnya ≤ 110% dari yang terbaik, terurut dari yang terbaik
    urut = sorted((v, nama) for nama, v in skor.items())
    awal = [nama for f, nama in urut if f <= 1.10 * urut[0][0]]
    log(f"titik awal SA {awal}")

    # --- B. SA di surrogate terkoreksi (tanpa FE), KONFIG["rantai"] rantai bergiliran dari titik awal berbeda
    now = time.process_time()
    ketat = problem.budget <= 5 * problem.n  # tight: budget FE yang membatasi; normal: wall time yang membatasi
    t_sa = now + KONFIG["porsi_sa" if ketat else "porsi_sa_n"] * (batas - now)
    R = KONFIG["rantai"]
    snaps = []
    for r in range(R):
        jd = Jadwal(sur, *heur[awal[r % len(awal)]], ek)
        snaps += simulated_annealing(jd, rng, now + (r + 1) * (t_sa - now) / R, n_snap=KONFIG["snap"])[2]

    # --- C. saring snapshot elite dengan FE, pilih yang terbaik menurut fitness AKTUAL
    sols, viol = [], []
    for _, vm in snaps:
        jd.salin_dari(vm)
        if KONFIG["p_mh"]:
            jd.poles_mh()  # urutan Moore-Hodgson per VM bila memperbaiki objektif (gratis, tanpa FE)
        sols.append(jd.solusi())
        viol.append(jd.viol)
    fits = fe.nilai(sols, viol)
    log(f"C: {len(sols)} snapshot dinilai, terbaik aktual {min(fits)} (pilihan: fitness {fe.best_f}, "
        f"skor {fe.best_skor:.4f}), FE={evaluate.used}")

    # --- D. local search berbasis FE dari solusi terbaik sejauh ini
    a, p = fe.best
    jd = Jadwal(sur, a, p, ek)
    local_search_fe(jd, fe.best_f, fe, rng, batas, batas_wall, KONFIG["ls_pool"], KONFIG["ls_batch"])

    log(f"selesai: pilihan fitness={fe.best_f} skor={fe.best_skor:.4f} (fitness min {fe.min_f}) FE={evaluate.used}/{problem.budget} cpu={time.process_time():.2f}s "
        f"wall={time.monotonic() - T_MULAI_WALL:.1f}s")
    return fe.best


if __name__ == "__main__":
    run(solve)
