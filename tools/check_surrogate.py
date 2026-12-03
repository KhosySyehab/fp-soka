"""Uji kebenaran & kecepatan Surrogate milik solver terhadap oracle resmi.

  python tools/check_surrogate.py solvers/kalibra.py [--n 200]

Untuk tiap public instance, pada schedule acak (prio None / acak / bilangan bulat kembar / deadline):
  A. Surrogate(problem, est)    vs SDK problem.surrogate   → harus identik (selisih ~1e-12)
  B. Surrogate(problem, est)    vs Oracle(use_true=False)  → harus identik
  C. Surrogate(problem, aktual) vs Oracle(use_true=True)   → harus identik (membuktikan rumus = penilaian resmi)
  D. sama seperti A–C tetapi dengan constraints deadline_s & cost_max diaktifkan (uji penalty)
Juga: waktu per evaluasi (ms) Surrogate numpy vs SDK, dan waktu koreksi_bayes bila ada.
Keluar dengan kode 1 bila ada selisih > 1e-9.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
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


def load_solver(path: str):
    spec = importlib.util.spec_from_file_location("solver_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def random_schedules(inst: Instance, k: int, rng: np.random.Generator):
    elig = inst.eligible()
    n, dl = inst.n, inst.deadline
    out = []
    for t in range(k):
        a = np.array([rng.choice(np.flatnonzero(elig[i])) for i in range(n)])
        kind = t % 4
        p = (None if kind == 0 else rng.random(n) if kind == 1
             else rng.integers(0, 5, n).astype(float) if kind == 2 else dl.copy())
        out.append((a, p))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("solver")
    ap.add_argument("--n", type=int, default=200, help="schedule acak per instance")
    args = ap.parse_args()
    mod = load_solver(args.solver)
    worst = 0.0

    for name in ALL:
        raw = json.loads((ROOT / "instances" / f"{name}.json").read_text())
        inst = Instance.load(ROOT / "instances" / f"{name}.json")
        rng = np.random.default_rng(0)
        scheds = random_schedules(inst, args.n, rng)
        est, L = inst.est_length.astype(float), inst.length.astype(float)

        for mode in ("normal", "constraints"):
            r = copy.deepcopy(raw)
            I = copy.deepcopy(inst)
            if mode == "constraints":  # aktifkan penalty dengan nilai yang pasti terlanggar sebagian
                o_tmp = Oracle(inst, use_true=False)
                ref = o_tmp.evaluate(*scheds[0], count=False).metrics
                cons = {"deadline_s": round(ref["makespan"] * 0.7, 3), "cost_max": round(ref["cost"] * 0.9, 3)}
                r["constraints"] = cons
                I.constraints = cons
            prob = Problem({"instance": r, "budget": 1, "time_limit_s": 30, "seed": 1})
            o_est, o_true = Oracle(I, use_true=False), Oracle(I, use_true=True)
            s_est, s_true = mod.Surrogate(prob, est), mod.Surrogate(prob, L)
            dA = dB = dC = 0.0
            for a, p in scheds:
                f = s_est.fitness(a, p)
                dA = max(dA, abs(f - prob.surrogate(a.tolist(), None if p is None else p.tolist())))
                dB = max(dB, abs(f - o_est.evaluate(a, p, count=False).fitness))
                dC = max(dC, abs(s_true.fitness(a, p) - o_true.evaluate(a, p, count=False).fitness))
            worst = max(worst, dA, dB, dC)
            print(f"{name} {mode:<11} maks selisih  A(SDK)={dA:.1e}  B(oracle-est)={dB:.1e}  C(oracle-aktual)={dC:.1e}")

        prob = Problem({"instance": raw, "budget": 1, "time_limit_s": 30, "seed": 1})
        s = mod.Surrogate(prob, est)
        t = time.perf_counter()
        for a, p in scheds:
            s.fitness(a, p)
        t_np = (time.perf_counter() - t) / len(scheds) * 1000
        sub = scheds[:40]
        lists = [(a.tolist(), None if p is None else p.tolist()) for a, p in sub]
        t = time.perf_counter()
        for a, p in lists:
            prob.surrogate(a, p)
        t_sdk = (time.perf_counter() - t) / len(sub) * 1000
        extra = ""
        if hasattr(mod, "koreksi_bayes"):
            t = time.perf_counter()
            Lh = mod.koreksi_bayes(est)
            extra = (f"  koreksi_bayes {1000 * (time.perf_counter() - t):.0f} ms, ΣL̂/Σaktual={Lh.sum() / L.sum():.3f},"
                     f" MAE|log L̂/L|={np.mean(np.abs(np.log(Lh / L))):.3f} (est: {np.mean(np.abs(np.log(est / L))):.3f})")
        print(f"{name} kecepatan: numpy {t_np:.3f} ms/eval vs SDK {t_sdk:.3f} ms/eval{extra}")

    ok = worst < 1e-9
    print(f"\n{'LULUS' if ok else 'GAGAL'}: selisih terbesar {worst:.2e}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
