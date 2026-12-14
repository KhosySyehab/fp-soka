"""Buat instance uji besar dengan MENGGABUNG dua public instance (task + VM), untuk meniru hidden n=1000.
  python tools/make_big.py P-G-N P-G-T X-G3 --budget 20000 --cpu 40
Deadline dihitung ulang dengan aturan meta (d_i = est_i/mean(MIPS) + U(0,15; 1,0) × makespan_norm baru); bounds
dihitung ulang dari est. Anchor & compliance_refs disalin dari instance pertama (hanya agar tournament tidak error —
angka Q/K untuk instance ini TIDAK bermakna; lihat fitness & log)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from soka.instance import Instance  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("a")
ap.add_argument("b")
ap.add_argument("--c", default=None, help="instance ketiga (opsional)")
ap.add_argument("--mips-pct", type=float, default=0.0, help="perturbasi MIPS aktual ±pct (seperti soka.vmconfig.perturb_mips)")
ap.add_argument("out")
ap.add_argument("--budget", type=int, default=20000)
ap.add_argument("--cpu", type=int, default=40)
ap.add_argument("--n", type=int, default=1000)
ap.add_argument("--m", type=int, default=64)
ap.add_argument("--seed", type=int, default=0)
g = ap.parse_args()
rng = np.random.default_rng(g.seed)
A = json.loads((ROOT / "instances" / f"{g.a}.json").read_text())
B = json.loads((ROOT / "instances" / f"{g.b}.json").read_text())
LA = json.loads((ROOT / "instances" / f"{g.a}.oracle.json").read_text())["length_mi"]
LB = json.loads((ROOT / "instances" / f"{g.b}.oracle.json").read_text())["length_mi"]
tasks = [(t, l) for t, l in zip(A["tasks"], LA)] + [(t, l) for t, l in zip(B["tasks"], LB)]
vms_all = A["vms"] + B["vms"]
if g.c:
    C = json.loads((ROOT / "instances" / f"{g.c}.json").read_text())
    LC = json.loads((ROOT / "instances" / f"{g.c}.oracle.json").read_text())["length_mi"]
    tasks += [(dict(t, ram_req_mb=min(t["ram_req_mb"], 1024)), l) for t, l in zip(C["tasks"], LC)]
    vms_all += C["vms"]
tasks = [tasks[k] for k in rng.permutation(len(tasks))[: g.n]]
vms = vms_all[: g.m]
vms = [dict(v, id=k) for k, v in enumerate(vms)]
out = dict(A)
out["id"] = g.out
out["vms"] = vms
out["tasks"] = [dict(t, id=k) for k, (t, _) in enumerate(tasks)]
out["limits"] = dict(A["limits"], cpu_time_limit_s=g.cpu, wall_time_limit_s=2 * g.cpu, budget_fe=g.budget)
out.pop("bounds", None)
d = ROOT / "instances"
(d / f"{g.out}.json").write_text(json.dumps(out))
orc = {"id": g.out, "length_mi": [l for _, l in tasks]}
if g.mips_pct:
    from soka.vmconfig import perturb_mips
    orc["vm_mips_actual"] = perturb_mips(vms, rng, g.mips_pct)
(d / f"{g.out}.oracle.json").write_text(json.dumps(orc))
inst = Instance.load(d / f"{g.out}.json")
b = inst.compute_bounds()
est = np.array([t["est_length_mi"] for t in out["tasks"]], float)
mean_mips = float(np.mean([v["mips"] for v in vms]))
dl = est / mean_mips + rng.uniform(0.15, 1.0, len(est)) * b["makespan_norm"]
for t, x in zip(out["tasks"], dl):
    t["deadline_s"] = round(float(x), 3)
out["bounds"] = b
(d / f"{g.out}.json").write_text(json.dumps(out))
print(g.out, "n", len(out["tasks"]), "m", len(vms), b)
