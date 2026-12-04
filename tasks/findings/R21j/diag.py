"""R21j diagnosis: which 10 s windows set worst10 for baseline_clamp, and why.

cd engine; PYTHONPATH=. python ../tasks/findings/R21j/diag.py [--out diag.json]
Controls first (C1 chart beats = 1.000, C2 known-shift negatives fail, C3 worst10 on a synthetic
case with a known worst window), then, per arm, the worst window of baseline_clamp and of raw
beat-this, and for every window of every arm where baseline_clamp hit share < 0.5 a classification.
"""

import json
import sys
from pathlib import Path

import numpy as np

from t2.bench import tempo_bench as B
from t2.bench import tempo_metrics as M
from t2.schema.events import Beat
from t2.tempo import beatmap as bm

from diag_lib import HERE, HIT, arm_data, bench, charts, classify, offs, win_stats, window_hits  # noqa: F401

bench = json.load(open(HERE.parent / "R21i" / "tempo-bench.json"))
out: dict = {}

# ---- controls ------------------------------------------------------------------------------
# C3: worst10 definition on a synthetic case with a known worst window: 120 BPM (0.5 s), 100 s,
# candidate = truth except 40..50 s shifted by 0.25 s (half a beat). Windows are 10 s, hop 1 s,
# worst window must start in [31, 40] (every window fully inside 40..50 only when start=40; windows
# overlapping partly have partial hit share), minimum exactly at start 40 with hit share 0.
truth = np.arange(0.0, 100.0, 0.5)
cand = truth.copy()
m = (cand >= 40) & (cand < 50)
cand[m] += 0.25
c3 = M.beat_metrics(cand, truth, 0.0, 100.0)
out["C3_worst10_synthetic"] = {k: c3[k] for k in ("hit35", "worst10_hit35", "worst10_at_s", "windows")}
# a sub-4-beat window is skipped: sparse reference (1 beat per 4 s), shifted -> worst10 stays 1.0
sparse = np.arange(0.0, 100.0, 4.0)
c3b = M.beat_metrics(sparse + 0.25, sparse, 0.0, 100.0)
out["C3b_sparse_windows_skipped"] = {k: c3b[k] for k in ("worst10_hit35", "windows")}
# a candidate at double rate scores recall 1.0 (hit share is reference recall only)
dbl = np.arange(0.0, 100.0, 0.25)
c3c = M.beat_metrics(dbl, truth, 0.0, 100.0)
out["C3c_double_rate_candidate"] = {k: c3c[k] for k in ("hit35", "prec35", "worst10_hit35", "octave")}


rows = []
c1 = {}
for x in bench:
    if "baseline_clamp" not in x:
        rows.append({"arm": x["arm"], "slug": x["slug"], "blocked": x.get("blocked")})
        continue
    d = arm_data(x)
    ref, lo, hi = d["ref_all"], d["lo"], d["hi"]
    rr = ref[(ref >= lo) & (ref <= hi)]
    # C1: chart's own beats, kept as candidate -> 1.000
    c1[f"{x['arm']}/{x['slug'][:10]}"] = M.beat_metrics(rr, ref, lo, hi)["worst10_hit35"]
    # C2: known shifts, half a period and +60 ms, must fail
    per = float(np.median(np.diff(rr)))
    neg_half = M.beat_metrics(rr + per / 2, ref, lo, hi)
    neg_60 = M.beat_metrics(rr + 0.06, ref, lo, hi)
    assert neg_half["hit35"] < 0.1 or per < 0.14, (x["slug"], neg_half)
    wk = window_hits(d["kept"], ref, lo, hi)
    wr = window_hits(d["raw"], ref, lo, hi)
    mk = M.beat_metrics(d["kept"], ref, lo, hi)
    assert abs(min(h for _, h in wk) - mk["worst10_hit35"]) < 1e-3, "my window list != metric"
    worst_k = min(wk, key=lambda w: w[1])
    worst_r = min(wr, key=lambda w: w[1])
    # classify the worst window of kept
    cls, sk, sr, sf, ins = classify(d, worst_k[0], worst_k[0] + M.WIN_S)
    # and raw's worst window, scored on both methods
    clsr, skr, srr, sfr, insr = classify(d, worst_r[0], worst_r[0] + M.WIN_S)
    # all windows where kept < 0.5 : count by class (non-overlapping starts every window; count seconds)
    bad = [(t, h) for t, h in wk if h < 0.5]
    bycls: dict = {}
    for t, h in bad:
        cc = classify(d, t, t + M.WIN_S)[0]
        bycls[cc] = bycls.get(cc, 0) + 1
    # raw vs kept: windows where raw worse than kept, kept worse than raw
    rd_ = dict(wr)
    kd_ = dict(wk)
    n_k_lt_r = sum(1 for t in kd_ if kd_[t] < rd_.get(t, 1) - 0.25)
    rows.append({
        "arm": x["arm"], "slug": x["slug"], "span": [lo, hi],
        "raw_worst10": round(worst_r[1], 3), "raw_worst_at": worst_r[0],
        "kept_worst10": round(worst_k[1], 3), "kept_worst_at": worst_k[0],
        "kept_worst_class": cls, "kept_worst_in_switch": ins,
        "kept_worst_win": {"kept": sk, "raw": sr, "folded": sf},
        "raw_worst_win": {"class_if_kept": clsr, "kept": skr, "raw": srr},
        "kept_windows_lt_half": len(bad), "kept_windows_lt_half_by_class": bycls,
        "windows_total": len(wk), "windows_kept_worse_than_raw_by_>.25": n_k_lt_r,
        "level_bpm": round(d["lvl"].bpm, 2), "switches": [(round(a, 1), round(b, 1), f) for a, b, f in d["switches"]],
        "fold_dropped": d["dropped"], "fold_inserted": d["inserted"],
        "clamp_dropped": d["cdrop"], "clamp_filled": d["cfill"],
        "raw_class": M.beat_metrics(d["raw"], ref, lo, hi)["octave"],
    })
out["C1_chart_beats_worst10"] = c1
out["rows"] = rows
dest = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else HERE / "diag.json"
dest.write_text(json.dumps(out, indent=1, default=str))
print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
for r in rows:
    if "blocked" in r:
        print(r)
        continue
    print(
        f"{r['arm']:5} {r['slug'][:14]:14} raw {r['raw_worst10']:.2f}@{r['raw_worst_at']:<6} kept {r['kept_worst10']:.2f}@{r['kept_worst_at']:<6} "
        f"cls={r['kept_worst_class']} sw={r['kept_worst_in_switch']} <.5 wins={r['kept_windows_lt_half']}/{r['windows_total']} {r['kept_windows_lt_half_by_class']} rawcls={r['raw_class']}"
    )
