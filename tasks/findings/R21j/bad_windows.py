"""List the baseline_clamp windows (hit share < 0.5) after the fix, grouped into runs, with class.

cd engine; PYTHONPATH=. python ../tasks/findings/R21j/bad_windows.py
"""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("diag_lib", Path(__file__).parent / "diag_lib.py")
lib = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lib)
dw = lib

for x in lib.bench:
    d = lib.arm_data(x)
    wk = dw.window_hits(d["kept"], d["ref_all"], d["lo"], d["hi"])
    bad = [t for t, h in wk if h < 0.5]
    if not bad:
        continue
    runs, start = [], bad[0]
    for a, b in zip(bad, bad[1:] + [None]):
        if b is None or b - a > 1.01:
            runs.append((start, a))
            start = b
    for s, e in runs:
        cls, sk, sr, sf, ins = dw.classify(d, s, s + 10)
        print(x["arm"], x["slug"][:10], f"starts {s}-{e}", cls, "kept", sk["hit"], "raw", sr["hit"], "raw_period/ref", round(sr["cand_period_s"] / sr["ref_period_s"], 2))
