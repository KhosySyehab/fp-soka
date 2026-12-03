"""Uji evaluasi DELTA (class Jadwal) dan heuristik di solver terhadap Surrogate penuh.

  python tools/check_delta.py solvers/kalibra.py [--moves 3000]

Per public instance (normal + constraints deadline_s/cost_max aktif):
  1. tiap heuristik: Jadwal(...).f == Surrogate.fitness(solusi) dan semua assign eligible (RAM);
  2. rantai langkah acak: setiap `coba()` dibandingkan dengan Surrogate.fitness(solusi(ubah)), setiap langkah
     diterapkan, lalu Jadwal.f dibandingkan lagi dengan evaluasi penuh;
  3. kecepatan: µs per coba() vs ms per Surrogate.fitness.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from soka.instance import Instance  # noqa: E402
from soka.oracle import Oracle  # noqa: E402
from soka_sdk import Problem  # noqa: E402

ALL = ["P-G-T", "P-G-N", "P-R-T", "P-R-N", "P-S-T", "P-S-N"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("solver")
    ap.add_argument("--moves", type=int, default=3000)
    args = ap.parse_args()
    spec = importlib.util.spec_from_file_location("solver_under_test", args.solver)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    worst = 0.0
    for name in ALL:
        raw0 = json.loads((ROOT / "instances" / f"{name}.json").read_text())
        for mode in ("normal", "constraints"):
            raw = copy.deepcopy(raw0)
            if mode == "constraints":
                raw["constraints"] = {"deadline_s": raw["bounds"]["makespan_norm"] * 1.3,
                                      "cost_max": raw["bounds"]["cost_norm"] * 1.2}
            prob = Problem({"instance": raw, "budget": 1, "time_limit_s": 30, "seed": 1})
            est = np.asarray(prob.est_length, dtype=float)
            L = mod.koreksi_bayes(est)
            sur = mod.Surrogate(prob, L)
            heur = {"edd-mct": mod.edd_mct(sur, L), "maxmin": mod.min_max_min(sur, L, True),
                    "minmin": mod.min_max_min(sur, L, False), "greedy": mod.greedy_fitness(sur, L)}
            dh = 0.0
            for nm, (a, p) in heur.items():
                assert sur.elig[sur.ids, a].all(), f"{name} {nm}: assign melanggar RAM"
                jd = mod.Jadwal(sur, a, p)
                dh = max(dh, abs(jd.f - sur.fitness(a, p)), abs(jd.f - sur.fitness(*jd.solusi())))
            jd = mod.Jadwal(sur, *heur["edd-mct"])
            rng = random.Random(1)
            dc = dt = 0.0
            tried = 0
            t_coba = 0.0
            while tried < args.moves:
                ub = jd.usul(rng)
                if ub is None:
                    continue
                tried += 1
                t = time.perf_counter()
                F, ring = jd.coba(ub)
                t_coba += time.perf_counter() - t
                a, p = jd.solusi(ub)
                assert all(sur.elig[i, a[i]] for i in range(sur.n)), "langkah melanggar RAM"
                dc = max(dc, abs(F - sur.fitness(a, p)))
                if rng.random() < 0.5:
                    jd.terapkan(ub, ring, F)
                    dt = max(dt, abs(jd.f - sur.fitness(*jd.solusi())))
            assert sorted(i for l in jd.vm for i in l) == list(range(sur.n)), "task hilang/ganda"
            t = time.perf_counter()
            for _ in range(50):
                sur.fitness(*jd.solusi())
            t_full = (time.perf_counter() - t) / 50
            # 4. objektif dengan ekstra > 0: viol == SLA + λ·penalty (oracle dengan L̂), f == fitness + ekstra·viol
            dv = 0.0
            if "ekstra" in mod.Jadwal.__init__.__code__.co_varnames:
                inst = Instance.load(ROOT / "instances" / f"{name}.json")
                inst.constraints = raw["constraints"]
                o = Oracle(inst, use_true=False)
                o.L = L
                jx = mod.Jadwal(sur, *heur["maxmin"], 0.5)
                for step in range(400):
                    ub = jx.usul(rng)
                    if ub is None:
                        continue
                    F, ring = jx.coba(ub)
                    jx.terapkan(ub, ring, F)
                    if step % 40 == 0:
                        a, p = jx.solusi()
                        met = o.evaluate(a, p, count=False).metrics
                        v = met.get("sla", 0.0) + o.lam * met["penalty"]
                        dv = max(dv, abs(jx.viol - v), abs(jx.f - (sur.fitness(a, p) + 0.5 * v)))
            worst = max(worst, dh, dc, dt, dv)
            print(f"{name} {mode:<11} heuristik={dh:.1e} coba={dc:.1e} terapkan={dt:.1e} ekstra={dv:.1e}  "
                  f"coba {1e6 * t_coba / tried:.0f} µs vs penuh {1e3 * t_full:.2f} ms")
    ok = worst < 1e-9
    print(f"\n{'LULUS' if ok else 'GAGAL'}: selisih terbesar {worst:.2e}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
