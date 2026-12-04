"""Print reference / raw / folded beat times in one window. usage: probe.py arm slug_prefix t0 [t1]"""

import importlib.util
import sys
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("diag_lib", Path(__file__).parent / "diag_lib.py")
lib = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lib)

arm, pre, t0 = sys.argv[1], sys.argv[2], float(sys.argv[3])
t1 = float(sys.argv[4]) if len(sys.argv) > 4 else t0 + 10
x = next(r for r in lib.bench if r["arm"] == arm and r["slug"].startswith(pre))
d = lib.arm_data(x)
print("level bpm", round(d["lvl"].bpm, 2), "switches", [(round(a, 1), round(b, 1), f) for a, b, f in d["switches"]])
for name in ("ref_all", "raw", "folded", "kept"):
    a = d[name]
    w = a[(a >= t0) & (a < t1)]
    print(f"{name:7}", " ".join(f"{t:.2f}" for t in w))
    if len(w) > 2:
        print("   ibi", " ".join(f"{v:.2f}" for v in np.diff(w)))
