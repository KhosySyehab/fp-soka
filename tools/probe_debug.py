"""Debug identifikasi() milik solver secara offline: FE disimulasikan dengan oracle aktual (dibulatkan 4 angka penting).
  python tools/probe_debug.py solvers/kalibra.py P-S-T
Mencetak galat L_id vs panjang aktual dan task dengan galat terbesar."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from soka.instance import Instance  # noqa: E402
from soka.oracle import Oracle, round_sig  # noqa: E402
from soka_sdk import Problem  # noqa: E402


class Ev:
    def __init__(self, o, budget):
        self.o, self.used, self.budget = o, 0, budget

    @property
    def remaining(self):
        return self.budget - self.used

    def __call__(self, sols):
        out = []
        for a, p in sols:
            self.used += 1
            r = self.o.evaluate(a, p, count=False)
            out.append(type("R", (), {"fitness": round_sig(r.fitness), "feasible": True})())
        return out


spec = importlib.util.spec_from_file_location("kal", sys.argv[1])
K = importlib.util.module_from_spec(spec)
spec.loader.exec_module(K)
name = sys.argv[2]
raw = json.loads((ROOT / "instances" / f"{name}.json").read_text())
inst = Instance.load(ROOT / "instances" / f"{name}.json")
prob = Problem({"instance": raw, "budget": 10 ** 6, "time_limit_s": 30, "seed": 1})
L = inst.true_lengths().astype(float)
est = np.asarray(prob.est_length, float)
Lh = K.koreksi_bayes(est)
sur = K.Surrogate(prob, Lh)
a0, p0 = K.min_max_min(sur, Lh, True)
fe = K.ManajerFE(Ev(Oracle(inst, use_true=True), 10 ** 6))
import time
t = time.process_time()
tm = K.Penimbang(prob, Lh, a0, p0, fe, K.KONFIG["margin"])
tm.ukur(len(tm.antre))
Lid, k = tm.hitung(K.KONFIG["sapuan"]), len(tm.obs)
if len(sys.argv) > 3:  # ambang timbang ulang
    e0 = np.abs(Lid - L).sum() / L.sum()
    nu = tm.ukur_ulang(Lid, float(sys.argv[3]))
    Lid = tm.hitung(K.KONFIG["sapuan"])
    print(f"timbang ulang {nu} task (ambang {sys.argv[3]}): galat berbobot {e0:.4f} → {np.abs(Lid - L).sum() / L.sum():.4f}")
print(f"{name}: {k} task ditimbang, FE {fe.ev.used}, cpu {time.process_time() - t:.2f}s")
r = Lid / L
for nm, X in (("bayes", Lh), ("id", Lid)):
    e = np.abs(X / L - 1)
    print(f"  {nm}: galat median {np.median(e):.3f} p90 {np.percentile(e, 90):.3f} maks {e.max():.2f} "
          f"berbobot {np.abs(X - L).sum() / L.sum():.4f}")
for i in np.argsort(-np.abs(np.log(r)))[:8]:
    print(f"  task {i}: L={L[i]:.0f} est={est[i]:.0f} bayes={Lh[i]:.0f} id={Lid[i]:.0f}")
