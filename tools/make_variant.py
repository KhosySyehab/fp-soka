"""Buat varian solver dengan KONFIG berbeda (untuk eksperimen parameter yang adil: kode lain identik).

  python tools/make_variant.py solvers/kalibra.py r4 rantai=4
  python tools/make_variant.py solvers/kalibra.py r4_sa35 rantai=4 porsi_sa=0.35
→ menulis solvers/var/kalibra_r4.py dst. (baris `KONFIG = {...}` diganti; nilai lain tetap dari file asal).
Lalu: python tournament.py solvers/var/kalibra_r4.py ... --instances P-G-T P-G-N P-R-N --seeds 1 2 3 4 5 -j 4
"""
import ast
import re
import sys
from pathlib import Path

src, tag, *kv = sys.argv[1:]
src = Path(src)
text = src.read_text()
m = re.search(r"^KONFIG = (\{.*\})$", text, flags=re.M)
if not m:
    sys.exit("baris `KONFIG = {...}` (satu baris) tidak ditemukan")
konf = ast.literal_eval(m.group(1))
for item in kv:
    k, v = item.split("=", 1)
    if k not in konf:
        sys.exit(f"kunci tidak dikenal: {k} (ada: {list(konf)})")
    konf[k] = ast.literal_eval(v)
out = src.parent / "var" / f"{src.stem}_{tag}.py"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(text[: m.start()] + f"KONFIG = {konf!r}" + text[m.end():])
print(out)
