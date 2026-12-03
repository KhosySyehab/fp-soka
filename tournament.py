"""Turnamen lokal SOKA: banyak solver × public instance × seed, dinilai dengan rumus resmi kit.

Contoh:
    python tournament.py examples/edd_mct.py examples/local_search.py
    python tournament.py solvers/*.py --instances P-G-T P-S-T --seeds 1 2 3 -j 2
    python tournament.py --report                      # tampilkan ulang hasil dari cache saja

Catatan:
- Penilaian memakai soka/harness.py + soka/scoring.py, jadi angkanya sama dengan local judge
  (dan dengan server untuk public instance). "Nilai" di sini adalah PERKIRAAN dari 6 public
  instance, bukan nilai graded (yang memakai 9 hidden instance).
- Default berurutan (-j 1). Batas CPU diterapkan per proses, tetapi batas WALL time = 2× CPU,
  jadi menjalankan terlalu banyak paralel bisa menimbulkan TLE palsu. Jangan pakai -j lebih
  dari jumlah core fisik dikurangi satu.
- Hasil disimpan di results/cache.jsonl. Kunci cache = hash isi solver + SDK, instance, seed;
  bila berkas solver berubah, run lama tidak dipakai lagi.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from soka.harness import run_solver, solver_argv  # noqa: E402
from soka.instance import Instance  # noqa: E402
from soka.scoring import (  # noqa: E402
    CHECKPOINT_KEYS, W_E, W_K, W_Q, W_S, compliance, efficiency, letter, quality, stability,
    violation_measure,
)

INSTANCE_DIR = ROOT / "instances"
SDK = ROOT / "soka_sdk.py"
RESULTS = ROOT / "results"
CACHE = RESULTS / "cache.jsonl"
ALL_INSTANCES = ["P-G-T", "P-G-N", "P-R-T", "P-R-N", "P-S-T", "P-S-N"]


# ----------------------------------------------------------------------------- util
def file_hash(*paths: Path) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def load_cache() -> dict:
    out = {}
    if CACHE.exists():
        for line in CACHE.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[(r["hash"], r["instance"], r["seed"])] = r
    return out


def append_cache(rec: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    with CACHE.open("a") as f:
        f.write(json.dumps(rec) + "\n")


def load_public(inst_id: str) -> dict:
    return json.loads((INSTANCE_DIR / f"{inst_id}.json").read_text())


# ----------------------------------------------------------------------------- emulasi server lambat
LAMBAT = 1.0  # --fe-lambat: faktor waktu wall per FE relatif terhadap mesin lokal (server ±1,7×, lihat NOTES eksp FE1)


def pasang_lambat(f: float) -> None:
    """Perlambat harness lokal: setiap FE ditambah sleep (f−1) × lama evaluasinya → meniru server yang lebih lambat
    menilai FE. Hanya memengaruhi wall time (sleep di proses harness), bukan CPU solver."""
    global LAMBAT
    LAMBAT = f
    if f <= 1.0:
        return
    import soka.harness as H
    asli = H._Budget.eval_one

    def eval_lambat(self, sol):
        t = time.perf_counter()
        out = asli(self, sol)
        time.sleep((f - 1.0) * (time.perf_counter() - t))
        return out
    H._Budget.eval_one = eval_lambat


def kunci_hash(p: Path) -> str:
    """Hash cache: isi solver + SDK, ditandai faktor lambat agar hasil emulasi tidak tercampur dengan hasil normal."""
    h = file_hash(p, SDK)
    return h if LAMBAT <= 1.0 else f"{h}~x{LAMBAT:g}"


# ----------------------------------------------------------------------------- satu run
def run_one(solver: Path, inst_id: str, seed: int, h: str) -> dict:
    inst = Instance.load(INSTANCE_DIR / f"{inst_id}.json")
    pub = load_public(inst_id)
    lim = inst.limits
    with tempfile.TemporaryDirectory() as td:
        wd = Path(td)
        for f in solver.parent.glob("*.py"):  # sama seperti judge_cli: modul sebelah solver ikut tersalin
            shutil.copy(f, wd / f.name)
        shutil.copy(SDK, wd / "soka_sdk.py")
        cmd, env, pre = solver_argv("python", solver.name, "local", wd, None,
                                    int(lim.get("cpu_time_limit_s", 30)), int(lim.get("mem_mb", 1024)))
        res = run_solver(cmd, inst, seed, cwd=wd, env=env, preexec_fn=pre)
    lam = inst.weights.get("lambda", 3.0)
    meas = violation_measure(res.metrics, lam) if res.feasible else None
    m = {k: v for k, v in res.metrics.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    return {
        "hash": h, "solver": solver.stem, "instance": inst_id, "seed": seed,
        "status": res.status, "fe_used": res.fe_used, "budget": lim.get("budget_fe"),
        "wall_s": res.wall_s, "fitness": res.fitness if math.isfinite(res.fitness) else None,
        "checkpoints": {k: (v if math.isfinite(v) else None) for k, v in res.checkpoints.items()},
        "violation": meas, "metrics": m, "message": res.message,
        "stderr_tail": res.stderr_tail[-1500:], "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


# ----------------------------------------------------------------------------- penilaian
def score_cell(runs: list[dict], pub: dict) -> dict:
    """Q/S/E/K untuk satu solver × satu instance (semua seed), meniru scoring.score_instance."""
    A, refs = pub["anchors"], pub.get("compliance_refs")
    fits = [r["fitness"] if r["fitness"] is not None else math.inf for r in runs]
    cps = [{k: (v if v is not None else math.inf) for k, v in r["checkpoints"].items()} for r in runs]
    q = quality(median(fits), A)
    s = stability(fits)
    e = efficiency(cps, A)
    k = (sum(compliance(r["violation"], refs) for r in runs) / len(runs)) if refs else None
    total = W_Q * q + W_S * s + W_E * e + (W_K * k if k is not None else 0.0)
    bad = sorted({r["status"] for r in runs if r["status"] != "OK"})
    return {
        "Q": q, "S": s, "E": e, "K": k, "total": total, "fit_med": median(fits),
        "n": len(runs), "bad": bad,
        "fe": median([r["fe_used"] / r["budget"] for r in runs if r.get("budget")] or [0]),
        "wall": max(r["wall_s"] for r in runs),
        "late": median([r["metrics"].get("sla_violations", 0) for r in runs]),
        "cp": {key: quality(median([c.get(key, math.inf) for c in cps]), A) for key in CHECKPOINT_KEYS},
    }


def fmt(x, w=6, d=1):
    if x is None:
        return "-".rjust(w)
    if isinstance(x, float) and not math.isfinite(x):
        return "inf".rjust(w)
    return f"{x:{w}.{d}f}"


def report(cache: dict, solvers: list[str] | None, instances: list[str], seeds: list[int] | None) -> str:
    # ambil run TERBARU per (solver, instance, seed)
    latest: dict = {}
    for r in cache.values():
        if solvers and r["solver"] not in solvers:
            continue
        if r["instance"] not in instances or (seeds and r["seed"] not in seeds):
            continue
        key = (r["solver"], r["instance"], r["seed"])
        if key not in latest or r["time"] > latest[key]["time"]:
            latest[key] = r
    names = sorted({k[0] for k in latest}, key=lambda s: (solvers.index(s) if solvers and s in solvers else 999, s))
    pubs = {i: load_public(i) for i in instances}

    cells = {}
    for s in names:
        for i in instances:
            runs = [latest[k] for k in latest if k[0] == s and k[1] == i]
            if runs:
                cells[(s, i)] = score_cell(runs, pubs[i])

    lines = []
    P = lines.append
    P("=" * 100)
    P("RINGKASAN (perkiraan dari public instance; nilai graded memakai 9 hidden instance)")
    P("=" * 100)
    P(f"{'solver':<22}{'Nilai':>6}{'Huruf':>6}{'Q':>7}{'S':>7}{'E':>7}{'K':>7}   lengkap  catatan")
    rows = []
    for s in names:
        cs = [cells[(s, i)] for i in instances if (s, i) in cells]
        if not cs:
            continue
        avg = {c: sum(x[c] for x in cs) / len(cs) for c in ("Q", "S", "E")}
        ks = [x["K"] for x in cs if x["K"] is not None]
        avg["K"] = sum(ks) / len(ks) if ks else 0.0
        nilai = max(1, min(100, round(W_Q * avg["Q"] + W_S * avg["S"] + W_E * avg["E"] + W_K * avg["K"])))
        full = len(cs) == len(instances)
        bad = sorted({b for x in cs for b in x["bad"]})
        rows.append((nilai, s, avg, full, bad, len(cs)))
    for nilai, s, avg, full, bad, ncell in sorted(rows, key=lambda r: -r[0]):
        P(f"{s:<22}{nilai:>6}{letter(nilai):>6}{fmt(avg['Q'],7)}{fmt(avg['S'],7)}{fmt(avg['E'],7)}{fmt(avg['K'],7)}"
          f"   {ncell}/{len(instances):<6} {'' if full else 'BELUM LENGKAP '}{' '.join(bad)}")

    P("")
    P("QUALITY (Q) per instance  [random 10 · heuristic 50 · GA 80 · BKS 100]")
    P(f"{'solver':<22}" + "".join(f"{i:>9}" for i in instances))
    for s in names:
        P(f"{s:<22}" + "".join(fmt(cells[(s, i)]["Q"], 9) if (s, i) in cells else "-".rjust(9) for i in instances))

    P("")
    P("COMPLIANCE (K) per instance  [random 0 · heuristic 50 · paling patuh 100]")
    P(f"{'solver':<22}" + "".join(f"{i:>9}" for i in instances))
    for s in names:
        P(f"{s:<22}" + "".join(fmt(cells[(s, i)]["K"], 9) if (s, i) in cells else "-".rjust(9) for i in instances))

    P("")
    P("DETAIL per sel: fitness median | Q | S | E (Q@10/25/50%) | K | FE terpakai | task telat | wall max | status")
    for s in names:
        P(f"-- {s}")
        for i in instances:
            c = cells.get((s, i))
            if not c:
                continue
            cp = "/".join(f"{c['cp'][k]:.0f}" for k in CHECKPOINT_KEYS)
            P(f"   {i:<7} F={c['fit_med']:<8.4g} Q={c['Q']:5.1f} S={c['S']:5.1f} E={c['E']:5.1f} ({cp}) "
              f"K={fmt(c['K'],5)} FE={c['fe']*100:5.1f}% telat={c['late']:<4g} wall={c['wall']:5.1f}s "
              f"seed={c['n']} {' '.join(c['bad'])}")
    return "\n".join(lines)


def write_csv(cache: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    keys = ["time", "solver", "hash", "instance", "seed", "status", "fitness", "fe_used", "budget", "wall_s",
            "violation", "makespan", "cost", "di", "sla", "sla_violations", "penalty",
            "cp10", "cp25", "cp50"]
    with (RESULTS / "runs.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for r in sorted(cache.values(), key=lambda r: (r["solver"], r["instance"], r["seed"], r["time"])):
            m, cp = r["metrics"], r["checkpoints"]
            w.writerow([r["time"], r["solver"], r["hash"], r["instance"], r["seed"], r["status"], r["fitness"],
                        r["fe_used"], r["budget"], r["wall_s"], r["violation"], m.get("makespan"), m.get("cost"),
                        m.get("di"), m.get("sla"), m.get("sla_violations"), m.get("penalty"),
                        cp.get("10%"), cp.get("25%"), cp.get("50%")])


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("solvers", nargs="*", help="berkas solver .py")
    ap.add_argument("--instances", nargs="+", default=ALL_INSTANCES)
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("-j", "--jobs", type=int, default=1, help="run paralel (default 1 = paling akurat)")
    ap.add_argument("--force", action="store_true", help="abaikan cache, jalankan ulang")
    ap.add_argument("--report", action="store_true", help="hanya tampilkan laporan dari cache")
    ap.add_argument("--fe-lambat", type=float, default=1.0,
                    help="emulasi server: waktu wall per FE ×faktor (mis. 1.7); hasil disimpan terpisah di cache")
    a = ap.parse_args()
    pasang_lambat(a.fe_lambat)

    cache = load_cache()
    solver_paths = [Path(s).resolve() for s in a.solvers]
    names = [p.stem for p in solver_paths] or None

    if not a.report:
        if not solver_paths:
            ap.error("sebutkan minimal satu solver, atau pakai --report")
        if len(set(names)) != len(names):
            ap.error("nama berkas solver harus unik (nama berkas dipakai sebagai nama di tabel)")
        jobs = []
        for p in solver_paths:
            h = kunci_hash(p)
            for i in a.instances:
                for sd in a.seeds:
                    if a.force or (h, i, sd) not in cache:
                        jobs.append((p, i, sd, h))
        print(f"{len(jobs)} run baru ({len(solver_paths)} solver × {len(a.instances)} instance × "
              f"{len(a.seeds)} seed, sisanya dari cache), paralel={a.jobs}", file=sys.stderr)
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
            futs = {ex.submit(run_one, *jb): jb for jb in jobs}
            for n, fu in enumerate(as_completed(futs), 1):
                p, i, sd, h = futs[fu]
                try:
                    rec = fu.result()
                except Exception as e:  # noqa: BLE001
                    print(f"[{n}/{len(jobs)}] {p.stem} {i} seed={sd}: GAGAL {e!r}", file=sys.stderr)
                    continue
                append_cache(rec)
                cache[(rec["hash"], i, sd)] = rec
                f = rec["fitness"]
                print(f"[{n}/{len(jobs)}] {p.stem:<20} {i} seed={sd}  {rec['status']:<4} "
                      f"F={f if f is None else round(f, 4)}  FE={rec['fe_used']}/{rec['budget']}  "
                      f"{rec['wall_s']:.1f}s  ({time.time() - t0:.0f}s total)", file=sys.stderr)
                if rec["status"] != "OK" and rec["stderr_tail"]:
                    print("   stderr: " + rec["stderr_tail"][-300:].replace("\n", "\n   "), file=sys.stderr)

    # laporan hanya untuk versi solver TERKINI bila solver disebutkan
    if solver_paths:
        cur = {kunci_hash(p) for p in solver_paths}
        view = {k: v for k, v in cache.items() if v["hash"] in cur}
    else:
        view = cache
    text = report(view, names, a.instances, a.seeds)
    print(text)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "summary.txt").write_text(text + "\n")
    write_csv(cache)
    print(f"\n(disimpan: {RESULTS / 'summary.txt'}, {RESULTS / 'runs.csv'}, {CACHE})", file=sys.stderr)


if __name__ == "__main__":
    main()
