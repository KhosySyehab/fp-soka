"""Eksperimen: seberapa baik surrogate (+ koreksi estimasi) meranking schedule dibanding oracle aktual?

Untuk tiap public instance dibangkitkan beberapa "kolam" kandidat schedule, lalu tiap kandidat dinilai:
  - fitness AKTUAL  : soka.oracle.Oracle(use_true=True)   (memakai *.oracle.json — hanya untuk riset!)
  - fitness SURROGATE: rumus sama, tetapi panjang task = estimasi yang sudah dikoreksi varian tertentu.
Metrik per (instance, kolam, varian):
  rho    = korelasi Spearman surrogate vs aktual (ranking; yang paling penting untuk menyaring kandidat)
  regret = seberapa jauh (%) fitness aktual kandidat terbaik-menurut-surrogate dari kandidat terbaik sebenarnya
  top10  = porsi 10% teratas menurut surrogate yang memang termasuk 10% teratas aktual
  bias   = rata-rata (surrogate − aktual)/aktual (%) — nilai absolut surrogate meleset seberapa

Varian koreksi panjang task (L̂ = perkiraan panjang aktual dari est):
  none         L̂ = est
  global       L̂ = est × s; s = Σaktual/Σest dari instance LAIN keluarga sama (leave-one-out, tak bocor)
  calib-naif   L̂ = est × E[1/r | bin]; bin dari peringkat EST, dianggap = peringkat aktual (asumsi keliru,
               sengaja disertakan untuk menunjukkan efek regression-to-the-mean)
  calib-bayes  L̂ = E[L | est] (posterior mean). Model calibration.json: est = L × r, r ~ tabel kuantil per
               bin peringkat AKTUAL. Distribusi L di instance diestimasi dengan EM dari semua est.
               Hanya butuh calibration.json + est → BISA dipakai saat graded.
  bin-family   L̂ = est × f[k]; f[k] = Σaktual/Σest per kelompok ukuran (kuantil est) dari instance LAIN
               keluarga sama (leave-one-out). Bisa dipakai saat graded (faktor ditanam di kode).
  bin-self     sama, tetapi f dihitung dari instance itu sendiri → CURANG, hanya batas atas koreksi per-bin.
  mc-bayes     ekspektasi fitness atas K sampel L dari posterior calib-bayes (bukan satu L̂) — menghaluskan
               komponen SLA yang berupa tangga (porsi telat).

Pemakaian:
  python tools/surrogate_corr.py                       # 6 instance, seed 1, 300 kandidat per kolam
  python tools/surrogate_corr.py --seeds 1 2 3 --pool 300 --bins 5 --mc 8
  python tools/surrogate_corr.py --instances P-G-T P-S-T --mc 0
Keluaran: tabel di stdout + results/surrogate_corr.csv (satu baris per instance×seed×kolam×varian)
          + results/length_corr.csv (metrik level panjang task per varian).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from soka.instance import Instance  # noqa: E402
from soka.oracle import Oracle  # noqa: E402

ALL = ["P-G-T", "P-G-N", "P-R-T", "P-R-N", "P-S-T", "P-S-N"]


# =============================================================================== koreksi estimasi
def rank_bins(x: np.ndarray, k: int) -> np.ndarray:
    """Kelompok ukuran berdasarkan peringkat (kuantil) di dalam instance: 0 = terkecil … k-1 = terbesar.
    Berbasis peringkat agar tidak bergantung skala MI (n dan dataset berbeda-beda)."""
    q = np.argsort(np.argsort(x, kind="stable"), kind="stable") / len(x)
    return np.minimum((q * k).astype(int), k - 1)


def bin_factors(est: np.ndarray, L: np.ndarray, k: int) -> np.ndarray:
    """f[b] = Σ aktual / Σ est di kelompok b. Rasio jumlah (bukan median) karena makespan/biaya = jumlah ET."""
    b = rank_bins(est, k)
    return np.array([L[b == i].sum() / est[b == i].sum() for i in range(k)])


class CalibModel:
    """Model galat dari calibration.json: r = est/L, kuantil r diberikan per bin peringkat panjang AKTUAL."""

    def __init__(self, path: Path, bandwidth: float = 0.06):
        ct = json.loads(path.read_text())["estimate_error"]["conditional_table"]
        self.V = np.asarray(ct["values"], dtype=float)  # (bins, kuantil) nilai r
        self.nb = self.V.shape[0]
        self.logq = np.log(self.V)
        self.h = bandwidth

    def logr_density(self, b: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Kepadatan log r = x untuk bin b (KDE Gaussian di atas 51 kuantil; menangani kuantil kembar)."""
        q = self.logq[b]  # (..., 51)
        z = (x[..., None] - q) / self.h
        return np.exp(-0.5 * z * z).mean(axis=-1) / (self.h * np.sqrt(2 * np.pi))

    def naive(self, est: np.ndarray) -> np.ndarray:
        b = rank_bins(est, self.nb)
        inv_r_mean = (1.0 / self.V).mean(axis=1)  # E[1/r] per bin (kuantil berjarak sama ≈ sampel)
        return est * inv_r_mean[b]

    def posterior(self, est: np.ndarray, grid_n: int = 200, iters: int = 60):
        """EM: cari distribusi L (bobot w di grid log) yang paling menjelaskan semua est, lalu posterior per task.
        Langkah:
          1. grid kandidat L_g (log-spaced) menutupi est/4.5 … est/0.55 (rentang r di tabel);
          2. likelihood p(est_i | L_g) = dens_{bin(L_g)}(log est_i − log L_g), bin(L_g) dari CDF w (peringkat);
          3. E-step: post_ig ∝ w_g · p_ig;  M-step: w_g = rata-rata_i post_ig;  ulangi.
        Mengembalikan (grid, post) dengan post berukuran n×G (baris berjumlah 1).
        Percepatan: kepadatan log r tiap bin ditabulasi SEKALI di grid x halus (dens[b, x]); di dalam loop
        cukup lookup dens[bin(g), idx[i, g]] — tidak ada KDE yang dihitung ulang."""
        le = np.log(est)
        lo, hi = le.min() + np.log(1 / 4.5), le.max() + np.log(1 / 0.55)
        lg = np.linspace(lo, hi, grid_n)
        diff = le[:, None] - lg[None, :]  # log r untuk tiap (task, kandidat L)
        xs = np.linspace(np.log(0.2), np.log(6.0), 1200)  # grid log r
        dens = self.logr_density(np.arange(self.nb)[:, None], np.broadcast_to(xs, (self.nb, xs.size)))
        dens = np.concatenate([dens, np.zeros((self.nb, 1))], axis=1)  # kolom terakhir = di luar rentang → 0
        idx = np.rint((diff - xs[0]) / (xs[1] - xs[0])).astype(np.int64)
        idx[(idx < 0) | (idx >= xs.size)] = xs.size
        w = np.exp(-0.5 * ((lg[None, :] - le[:, None]) / 0.1) ** 2).sum(0)  # awal: histogram halus est
        w /= w.sum()
        for _ in range(iters):
            F = np.cumsum(w) - w / 2  # CDF tengah → peringkat L_g di populasi instance
            b = np.minimum((F * self.nb).astype(int), self.nb - 1)
            lik = dens[b[None, :], idx]
            post = lik * w[None, :]
            post /= post.sum(1, keepdims=True) + 1e-300
            w = post.mean(0)
        return np.exp(lg), post

    def bayes_mean(self, est: np.ndarray):
        grid, post = self.posterior(est)
        return post @ grid, (grid, post)


def sample_posterior(grid: np.ndarray, post: np.ndarray, K: int, rng: np.random.Generator) -> np.ndarray:
    """K realisasi panjang (K×n) dari posterior per task (inverse-CDF per baris)."""
    cdf = np.cumsum(post, axis=1)  # n×G
    u = rng.random((K, post.shape[0], 1))
    idx = (cdf[None, :, :] < u).sum(axis=2)  # inverse-CDF tervektorisasi
    return grid[np.minimum(idx, len(grid) - 1)]


# =============================================================================== kolam kandidat
def edd_mct(o: Oracle, est: np.ndarray, dl: np.ndarray, noise=None, topk: int = 1, rng=None):
    """EDD-MCT (bisa diacak): urut deadline, pilih VM completion time terkecil (dari ESTIMASI).
    noise: simpangan relatif kunci urutan; topk>1: pilih acak di antara k VM terbaik (untuk keragaman)."""
    n, m = o.n, o.m
    mips = o.inst.mips_nominal  # MIPS nominal (yang terlihat solver)
    key = dl if noise is None else dl * (1 + noise * rng.standard_normal(n))
    free = [[0.0] * int(o.pes[j]) for j in range(m)]
    assign = np.zeros(n, dtype=np.int64)
    for i in np.argsort(key, kind="stable"):
        cand = np.flatnonzero(o.elig[i])
        t = np.array([min(free[j]) for j in cand]) + est[i] / mips[cand]
        sel = np.argsort(t)[:topk]
        c = sel[0] if topk == 1 else rng.choice(sel)
        j = int(cand[c])
        k = free[j].index(min(free[j]))
        free[j][k] = float(t[c])
        assign[i] = j
    return assign, key.astype(float).copy()


def mutate(o: Oracle, a: np.ndarray, p: np.ndarray, moves: int, rng: np.random.Generator):
    """moves langkah acak: 60% pindah task ke VM eligible lain, 40% tukar prio dua task di VM yang sama."""
    a, p = a.copy(), p.copy()
    for _ in range(moves):
        i = int(rng.integers(o.n))
        if rng.random() < 0.6:
            a[i] = int(rng.choice(np.flatnonzero(o.elig[i])))
        else:
            same = np.flatnonzero(a == a[i])
            if same.size > 1:
                k = int(rng.choice(same))
                p[i], p[k] = p[k], p[i]
    return a, p


def build_pools(o: Oracle, est, dl, size: int, rng):
    base_a, base_p = edd_mct(o, est, dl)
    pools = {
        "lokal(1)": [mutate(o, base_a, base_p, 1, rng) for _ in range(size)],
        "sedang(10)": [mutate(o, base_a, base_p, 10, rng) for _ in range(size)],
        "global": [edd_mct(o, est, dl, noise=0.3, topk=3, rng=rng) for _ in range(size)],
    }
    return pools


# =============================================================================== evaluasi
def fitness_with(o_sur: Oracle, L: np.ndarray, sols) -> np.ndarray:
    o_sur.L = L
    return np.array([o_sur.evaluate(a, p, count=False).fitness for a, p in sols])


def metrics(sur: np.ndarray, true: np.ndarray) -> dict:
    rho = spearmanr(sur, true).statistic
    best_true = true.min()
    regret = (true[np.argmin(sur)] - best_true) / best_true * 100
    k = max(1, len(true) // 10)
    top = len(set(np.argsort(sur)[:k]) & set(np.argsort(true)[:k])) / k
    bias = float(np.mean((sur - true) / true) * 100)
    return {"rho": float(rho), "regret": float(regret), "top10": top, "bias": bias}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instances", nargs="+", default=ALL)
    ap.add_argument("--seeds", nargs="+", type=int, default=[1])
    ap.add_argument("--pool", type=int, default=300, help="kandidat per kolam")
    ap.add_argument("--bins", type=int, default=5, help="jumlah kelompok ukuran untuk bin-family/bin-self")
    ap.add_argument("--mc", type=int, default=8, help="sampel posterior untuk mc-bayes (0 = lewati)")
    ap.add_argument("--out", default=str(ROOT / "results" / "surrogate_corr.csv"))
    args = ap.parse_args()

    calib = CalibModel(ROOT / "calibration.json")
    insts = {k: Instance.load(ROOT / "instances" / f"{k}.json") for k in ALL}
    fam = {k: k.split("-")[1] for k in ALL}

    rows, len_rows = [], []
    for name in args.instances:
        inst = insts[name]
        est, L = inst.est_length.astype(float), inst.length.astype(float)
        sib = [k for k in ALL if fam[k] == fam[name] and k != name]  # instance lain keluarga sama
        s_est = np.concatenate([insts[k].est_length for k in sib]).astype(float)
        s_L = np.concatenate([insts[k].length for k in sib]).astype(float)

        t0 = time.perf_counter()
        bayes_L, (grid, post) = calib.bayes_mean(est)
        t_bayes = time.perf_counter() - t0
        variants = {
            "none": est,
            "global": est * (s_L.sum() / s_est.sum()),
            "calib-naif": calib.naive(est),
            "calib-bayes": bayes_L,
            "bin-family": est * bin_factors(s_est, s_L, args.bins)[rank_bins(est, args.bins)],
            "bin-self": est * bin_factors(est, L, args.bins)[rank_bins(est, args.bins)],
        }
        for v, Lh in variants.items():  # kualitas di level panjang task
            len_rows.append({"instance": name, "variant": v,
                             "sum_ratio": Lh.sum() / L.sum(),
                             "mae_log": float(np.mean(np.abs(np.log(Lh / L)))),
                             "pearson_log": float(np.corrcoef(np.log(Lh), np.log(L))[0, 1])})
        print(f"[{name}] n={inst.n} m={inst.m}  EM calib-bayes {t_bayes*1000:.0f} ms", file=sys.stderr)

        o_true = Oracle(inst, use_true=True)
        o_sur = Oracle(inst, use_true=False)
        dl = inst.deadline.astype(float)
        for seed in args.seeds:
            rng = np.random.default_rng(seed)
            pools = build_pools(o_true, est, dl, args.pool, rng)
            mc_L = sample_posterior(grid, post, args.mc, rng) if args.mc > 0 else None
            for pname, sols in pools.items():
                true = np.array([o_true.evaluate(a, p, count=False).fitness for a, p in sols])
                for v, Lh in variants.items():
                    sur = fitness_with(o_sur, Lh, sols)
                    rows.append({"instance": name, "seed": seed, "pool": pname, "variant": v, **metrics(sur, true)})
                if mc_L is not None:
                    sur = np.mean([fitness_with(o_sur, Lk, sols) for Lk in mc_L], axis=0)
                    rows.append({"instance": name, "seed": seed, "pool": pname, "variant": f"mc-bayes(K={args.mc})",
                                 **metrics(sur, true)})
            print(f"   seed {seed} selesai ({time.perf_counter()-t0:.1f} s)", file=sys.stderr)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with (out.parent / "length_corr.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(len_rows[0]))
        w.writeheader()
        w.writerows(len_rows)
    report(rows, len_rows, args.instances)


def report(rows, len_rows, instances) -> None:
    variants = list(dict.fromkeys(r["variant"] for r in rows))
    pools = list(dict.fromkeys(r["pool"] for r in rows))

    def agg(metric, inst, pool, v):
        xs = [r[metric] for r in rows if r["instance"] == inst and r["pool"] == pool and r["variant"] == v]
        return float(np.mean(xs))

    print("\n== Level panjang task: Σ L̂/Σ L (ideal 1) · MAE |log L̂/L| (kecil = baik)")
    print(f"{'varian':<14}" + "".join(f"{i:>16}" for i in instances))
    for v in dict.fromkeys(r["variant"] for r in len_rows):
        cells = []
        for i in instances:
            r = next(x for x in len_rows if x["instance"] == i and x["variant"] == v)
            cells.append(f"{r['sum_ratio']:6.2f} · {r['mae_log']:.3f}")
        print(f"{v:<14}" + "".join(f"{c:>16}" for c in cells))

    for metric, label in [("rho", "Spearman ρ (tinggi = baik)"), ("regret", "regret % (rendah = baik)"),
                          ("top10", "presisi top-10% (tinggi = baik)"), ("bias", "bias % surrogate vs aktual")]:
        print(f"\n== {label}, rata-rata antar-seed")
        for pool in pools:
            print(f"-- kolam {pool}")
            print(f"{'varian':<18}" + "".join(f"{i:>8}" for i in instances) + f"{'rerata':>9}")
            for v in variants:
                vals = [agg(metric, i, pool, v) for i in instances]
                print(f"{v:<18}" + "".join(f"{x:8.3f}" for x in vals) + f"{np.mean(vals):9.3f}")


if __name__ == "__main__":
    main()
