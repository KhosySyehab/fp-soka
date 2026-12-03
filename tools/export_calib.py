"""Cetak tabel galat estimasi calibration.json sebagai literal Python untuk DITANAM di solver (solver = 1 file,
calibration.json tidak tersedia saat graded).

  python tools/export_calib.py            # 21 kuantil per bin (default)
  python tools/export_calib.py --nq 51    # tabel penuh

Isi: TABEL_R[b][k] = kuantil ke-k (k/(nq-1)) dari r = est/aktual untuk task di bin peringkat panjang AKTUAL b
(b = 0 → 5% task terpendek … b = 19 → 5% terpanjang). Kuantil diinterpolasi linear dari 51 kuantil asli.
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

ap = argparse.ArgumentParser()
ap.add_argument("--nq", type=int, default=21)
args = ap.parse_args()

V = np.asarray(json.loads((ROOT / "calibration.json").read_text())["estimate_error"]["conditional_table"]["values"])
g, t = np.linspace(0, 1, V.shape[1]), np.linspace(0, 1, args.nq)
T = np.array([np.interp(t, g, row) for row in V])
print(f"# r = est/aktual; {T.shape[0]} bin peringkat panjang aktual × {args.nq} kuantil (sumber: calibration.json)")
print("TABEL_R = [")
for row in T:
    print("    [" + ", ".join(f"{x:.4f}" for x in row) + "],")
print("]")
