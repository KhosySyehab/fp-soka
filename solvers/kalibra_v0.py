"""KALIBRA v0 (arsip pembanding) — kerangka solver SOKA Hybrid Task Scheduling 2026 (kelompok B-6).

Versi 0: fondasi saja (belum ada mesin pencari).
  1. koreksi_bayes(): perkirakan panjang AKTUAL tiap task (L̂) dari est_length memakai model galat
     calibration.json yang ditanam di bawah (TABEL_R). Lihat NOTES.md eksperimen E1.
  2. Surrogate: fitness tervektorisasi numpy, rumus identik dengan oracle, tetapi panjang task = L yang diberikan
     (est → surrogate resmi; L̂ → surrogate terkoreksi). Gratis, tidak memakai FE.
  3. edd_mct(): heuristik awal (urut deadline, VM dengan completion time terkecil).
  4. solve(): bangun kandidat heuristik, evaluasi resmi (FE), kembalikan yang terbaik.

Semua log ke stderr (stdout dipakai protokol SDK).
"""
from __future__ import annotations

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


# ============================================================================ 3. heuristik
def edd_mct(sur: Surrogate, L: np.ndarray):
    """EDD-MCT: task diurutkan deadline (Earliest Due Date); tiap task dikirim ke VM eligible yang membuatnya
    selesai paling cepat (Minimum Completion Time) menurut panjang L. prio = deadline (urutan EDD di tiap VM)."""
    n, m = sur.n, sur.m
    free = np.full((m, int(sur.pes.max())), np.inf)  # waktu kosong tiap PE; PE yang tak ada = inf
    for j in range(m):
        free[j, : sur.pes[j]] = 0.0
    key = sur.dl if sur.dl is not None else sur.ids.astype(float)
    assign = np.zeros(n, dtype=np.int64)
    for i in np.argsort(key, kind="stable"):
        t = free.min(axis=1) + L[i] / sur.mips  # completion time task i di tiap VM
        t[~sur.elig[i]] = np.inf
        j = int(np.argmin(t))
        free[j, int(np.argmin(free[j]))] = t[j]
        assign[i] = j
    return assign, key.astype(float).copy()


# ============================================================================ 4. solve
def log(*args) -> None:
    print("[kalibra]", *args, file=sys.stderr)


def solve(problem, evaluate, rng):
    t0 = time.process_time()
    est = np.asarray(problem.est_length, dtype=float)
    L_hat = koreksi_bayes(est)
    sur_est, sur_cal = Surrogate(problem, est), Surrogate(problem, L_hat)
    log(f"n={problem.n} m={problem.m} budget={problem.budget} cpu_limit={problem.cpu_limit_s}s "
        f"koreksi: ΣL̂/Σest={L_hat.sum() / est.sum():.3f} ({time.process_time() - t0:.2f}s)")

    kandidat = {"edd-mct/est": edd_mct(sur_est, est), "edd-mct/kalibrasi": edd_mct(sur_cal, L_hat)}
    # tidak pernah membayar FE untuk solusi kembar
    unik: dict[bytes, tuple[str, tuple]] = {}
    for nama, (a, p) in kandidat.items():
        unik.setdefault(a.tobytes() + p.tobytes(), (nama, (a, p)))
    daftar = list(unik.values())

    best, best_f = daftar[0][1], math.inf
    try:
        hasil = evaluate([(a.tolist(), p.tolist()) for _, (a, p) in daftar])
        for (nama, (a, p)), r in zip(daftar, hasil):
            log(f"{nama:<18} sur_est={sur_est.fitness(a, p):.4f} sur_kal={sur_cal.fitness(a, p):.4f} "
                f"aktual={r.fitness}")
            if r.feasible and r.fitness < best_f:
                best, best_f = (a, p), r.fitness
    except BudgetExhausted:
        pass
    log(f"terbaik={best_f} FE={evaluate.used}/{problem.budget} cpu={time.process_time() - t0:.2f}s")
    return best[0].tolist(), best[1].tolist()


if __name__ == "__main__":
    run(solve)
