"""Uji kelayakan IDENTIFIKASI PANJANG TASK LEWAT PROBE (offline, memakai *.oracle.json sebagai kunci jawaban).

  python tools/probe_feas.py [--instances P-G-T ...] [--margin 1.25] [--sweeps 3]

Ide ("timbangan dengan beban pemberat"):
  * Pilih VM probe v (VM 1-PE paling lambat yang eligible). Jadwal dasar B_v = jadwal heuristik yang bagus, tetapi v
    dikosongkan lalu diisi "pemberat" (ballast) sampai v PASTI selesai paling akhir (± margin × makespan lainnya).
  * Probe task i = B_v dengan task i dipindah ke v (urutan paling akhir). Karena v = VM terakhir selesai, makespan naik
    tepat L_i / mips_v → fitness naik ≈ 0,35·L_i/(mips_v·M_LB) + perubahan kecil cost/DI/SLA.
  * Δ_obs = F(probe_i) − F(B_v) (keduanya dibulatkan 4 angka penting oleh harness).
  * Inversi berbasis model: cari x sehingga Fsim(probe_i; L̂ dengan L_i=x) − Fsim(B_v; L̂ dengan L_i=x) = Δ_obs
    (bisection; fungsi naik monoton di x). Pengaruh task lain ikut dimodelkan oleh L̂ dan sebagian besar saling
    menghapus dalam selisih. Diulang beberapa sapuan: L̂ ← hasil identifikasi (Jacobi).
  * Biaya: 1 FE per task + 1 FE per jadwal dasar.
Laporan: galat relatif per task (median/p90, berbobot panjang) untuk est, L̂ (koreksi Bayes) dan hasil probe; Spearman
surrogate vs fitness aktual di 300 tetangga jadwal bagus; besar F jadwal dasar (F<1 → resolusi 10× lebih halus).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from soka.instance import Instance  # noqa: E402
from soka.oracle import Oracle, round_sig  # noqa: E402
from soka_sdk import Problem  # noqa: E402

ALL = ["P-G-T", "P-G-N", "P-R-T", "P-R-N", "P-S-T", "P-S-N"]
spec = importlib.util.spec_from_file_location("kal", ROOT / "solvers" / "kalibra.py")
K = importlib.util.module_from_spec(spec)
spec.loader.exec_module(K)

PRIO_AKHIR = 1e18


def unit(F: float) -> float:
    """Satuan pembulatan 4 angka penting di sekitar F."""
    return 10.0 ** (math.floor(math.log10(abs(F))) - 3)


def fin_vm(sur, a, p, L):
    """Waktu selesai tiap VM menurut model L."""
    sur.L = L
    fin = sur.finish_times(a, p)
    C = np.zeros(sur.m)
    np.maximum.at(C, a, fin)
    return C


def buat_dasar(sur, a0, p0, L, v, margin, larang):
    """Jadwal dasar untuk VM probe v: kosongkan v (task-nya dipindah ke VM lain dengan MCT), lalu isi pemberat dari
    task terbesar yang eligible di v (bukan anggota `larang`) sampai selesai(v) ≥ margin × maks selesai VM lain."""
    a = a0.copy()
    mips = sur.mips
    for i in np.flatnonzero(a == v):
        C = fin_vm(sur, a, p0, L)
        t = C + L[i] / mips
        t[~sur.elig[i]] = np.inf
        t[v] = np.inf
        a[i] = int(np.argmin(t))
    ballast = []
    kand = [i for i in np.argsort(-L) if sur.elig[i, v] and i not in larang]
    # target: margin × makespan VM lain (dihitung ulang karena pemberat diambil dari VM lain)
    for i in kand:
        C = fin_vm(sur, a, p0, L)
        lain = np.delete(C, v).max()
        if C[v] >= margin * lain:
            break
        if C[v] + L[i] / mips[v] > 1.1 * margin * lain:  # task terlalu besar → pakai task lebih kecil
            continue
        a[i] = v
        ballast.append(int(i))
    C = fin_vm(sur, a, p0, L)
    return a, ballast, C[v] / np.delete(C, v).max()


def selisih(sur, a_dasar, a_probe, p_dasar, p_probe, L, i, x):
    Lx = L.copy()
    Lx[i] = x
    sur.L = Lx
    return sur.fitness(a_probe, p_probe) - sur.fitness(a_dasar, p_dasar)


def balik(sur, a_dasar, a_probe, p_dasar, p_probe, L, i, target, lo, hi, it=34):
    """x dengan selisih(x) = target (bisection di skala log; selisih naik monoton terhadap x)."""
    flo = selisih(sur, a_dasar, a_probe, p_dasar, p_probe, L, i, lo)
    if flo >= target:
        return lo
    fhi = selisih(sur, a_dasar, a_probe, p_dasar, p_probe, L, i, hi)
    if fhi <= target:
        return hi
    for _ in range(it):
        mid = math.sqrt(lo * hi)
        if selisih(sur, a_dasar, a_probe, p_dasar, p_probe, L, i, mid) < target:
            lo = mid
        else:
            hi = mid
    return math.sqrt(lo * hi)


def galat(Lx, L):
    r = np.abs(Lx / L - 1)
    return np.median(r), np.percentile(r, 90), np.abs(Lx - L).sum() / L.sum()


def tetangga(sur, a0, p0, rng, k=300, frac=0.03):
    out = []
    for _ in range(k):
        a = a0.copy()
        idx = rng.choice(sur.n, max(1, int(frac * sur.n)), replace=False)
        for i in idx:
            el = np.flatnonzero(sur.elig[i])
            a[i] = rng.choice(el)
        p = p0 + rng.normal(0, 0.05 * sur.Mn, sur.n)
        out.append((a, p))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", nargs="+", default=ALL)
    ap.add_argument("--margin", type=float, default=1.25)
    ap.add_argument("--sweeps", type=int, default=3)
    args = ap.parse_args()
    for name in args.instances:
        t0 = time.time()
        raw = json.loads((ROOT / "instances" / f"{name}.json").read_text())
        inst = Instance.load(ROOT / "instances" / f"{name}.json")
        prob = Problem({"instance": raw, "budget": 1, "time_limit_s": 30, "seed": 1})
        o = Oracle(inst, use_true=True)
        obs = lambda a, p: round_sig(o.evaluate(a, p, count=False).fitness)  # noqa: E731
        L = inst.true_lengths().astype(float)
        est = np.asarray(prob.est_length, dtype=float)
        Lh = K.koreksi_bayes(est)
        sur = K.Surrogate(prob, Lh)
        a0, p0 = K.edd_mct(sur, Lh)
        p0 = np.asarray(p0, dtype=float)
        n = sur.n

        # VM probe: per kelas RAM, dua VM 1-PE paling lambat (dua → pemberat VM satu bisa diprobe di VM lain)
        satu = sorted(range(sur.m), key=lambda j: (sur.pes[j], sur.mips[j], j))
        vms = []
        for j in satu:
            if not any(np.array_equal(sur.elig[:, j], sur.elig[:, v]) for v in vms) or \
                    sum(np.array_equal(sur.elig[:, j], sur.elig[:, v]) for v in vms) < 2:
                vms.append(j)
        dasar, ballast_all = {}, set()
        for v in vms:
            a_d, bal, rasio = buat_dasar(sur, a0, p0, Lh, v, args.margin, ballast_all)
            dasar[v] = (a_d, bal, rasio)
            ballast_all |= set(bal)
        # tugas probe: VM probe paling lambat yang eligible & task bukan pemberatnya
        tugas = {}
        for i in range(n):
            for v in vms:
                if sur.elig[i, v] and i not in dasar[v][1]:
                    tugas[i] = v
                    break
        tak = n - len(tugas)
        # observasi (FE)
        F0 = {v: obs(dasar[v][0], p0) for v in vms if any(t == v for t in tugas.values())}
        probes = {}
        for i, v in tugas.items():
            a = dasar[v][0].copy()
            a[i] = v
            p = p0.copy()
            p[i] = PRIO_AKHIR
            probes[i] = (a, p, obs(a, p) - F0[v], unit(obs(a, p)) / 2 + unit(F0[v]) / 2)
        fe = len(F0) + len(probes)
        # inversi berulang
        Lid = Lh.copy()
        for sw in range(args.sweeps):
            Lnew = Lid.copy()
            lebar, batas = [], []
            for i, (a, p, d, u) in probes.items():
                v = tugas[i]
                lo, hi = 0.05 * Lh[i], 50 * Lh[i]
                Lnew[i] = balik(sur, dasar[v][0], a, p0, p, Lid, i, d, lo, hi)
                if sw == args.sweeps - 1:
                    xl = balik(sur, dasar[v][0], a, p0, p, Lid, i, d - u, lo, hi, 24)
                    xh = balik(sur, dasar[v][0], a, p0, p, Lid, i, d + u, lo, hi, 24)
                    lebar.append((xh - xl) / 2 / L[i])
                    batas.append((i, xl, xh))
            Lid = Lnew
            if sw == args.sweeps - 1:
                Lgab = Lid.copy()
                for i, xl, xh in batas:
                    Lgab[i] = min(max(Lh[i], xl), xh)
            m_, p90, w = galat(Lid[list(probes)], L[list(probes)])
            print(f"  sapuan {sw + 1}: galat relatif median {m_:.3f}  p90 {p90:.3f}  berbobot {w:.4f}")
        ids = np.array(list(probes))
        for nm, X in (("est", est), ("L̂ bayes", Lh), ("probe", Lid), ("gabung", Lgab)):
            m_, p90, w = galat(X[ids], L[ids])
            print(f"  {nm:<8} galat median {m_:.3f}  p90 {p90:.3f}  berbobot {w:.4f}")
        # galat per kuartil panjang (task pendek vs panjang)
        q = np.quantile(L[ids], [0, .25, .5, .75, 1])
        for k in range(4):
            sel = ids[(L[ids] >= q[k]) & (L[ids] <= q[k + 1])]
            print(f"    kuartil {k + 1} (L {q[k]:.0f}–{q[k + 1]:.0f}): probe galat median "
                  f"{np.median(np.abs(Lid[sel] / L[sel] - 1)):.3f}, gabung "
                  f"{np.median(np.abs(Lgab[sel] / L[sel] - 1)):.3f}, bayes {np.median(np.abs(Lh[sel] / L[sel] - 1)):.3f}")
        # Spearman di sekitar jadwal bagus
        rng = np.random.default_rng(0)
        nb = tetangga(sur, a0, p0, rng)
        tru = [o.evaluate(a, p, count=False).fitness for a, p in nb]
        rho = {}
        for nm, X in (("est", est), ("bayes", Lh), ("probe", Lid), ("gabung", Lgab), ("aktual", L)):
            sur.L = X
            rho[nm] = spearmanr([sur.fitness(a, p) for a, p in nb], tru).statistic
        print(f"{name}: n={n} FE probe={fe} ({fe / n:.2f}n), tak terprobe={tak}, VM probe={vms} "
              f"rasio pemberat={[round(dasar[v][2], 2) for v in vms]}, F dasar={list(F0.values())}, "
              f"½lebar interval median={np.median(lebar):.3f}\n  Spearman: " +
              "  ".join(f"{k}={v:.3f}" for k, v in rho.items()) + f"   ({time.time() - t0:.0f}s)\n")


if __name__ == "__main__":
    main()
