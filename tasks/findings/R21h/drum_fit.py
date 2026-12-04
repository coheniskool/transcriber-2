"""R21h: drum grid fit of v5 onset times vs STRUM-snapped times, per method map.

python tasks/findings/R21h/drum_fit.py TEMPO-BENCH-WITH-V5.json

grid_fit = share of onset-backed hits within 10 ms of the map's 32nd / 16th-triplet grid minus the same
share with the grid shifted half a step (chance), R20.md 3.5. `old` is the v4 hits stored in analysis.json
(snapped to STRUM's own grid); `strum_time` is the same v5 hits at the STRUM-snapped position; `time` is
the v5 pre-snap onset.
"""

import json
import statistics as st
import sys

rows = [r for r in json.load(open(sys.argv[1])) if "blocked" not in r and r["offset_accepted"]]
rows = [r for r in rows if isinstance(r.get("drums_v5"), dict) and "grid_fit_onset_time" in r["drums_v5"]]
methods = ("strum", "beat_this", "beatmap", "reference")
key = {"beat_this": "beat_this_raw"}
print(f"arms with v5: {len(rows)}")
print("| map (lines) | grid_fit old v4 time | grid_fit strum_time | grid_fit v5 onset time | median dist ms onset | median dist ms strum_time |")
print("|---|---|---|---|---|---|")
for m in methods:
    k = key.get(m, m)
    a, b, c, da, db = [], [], [], [], []
    for r in rows:
        old = r.get("drums_map", {}).get("grid_fit", {}).get(k)
        v5 = r["drums_v5"]
        on = v5["grid_fit_onset_time"].get(k)
        sn = v5["grid_fit_strum_time"].get(k)
        if old and old["grid_fit"] is not None:
            a.append(old["grid_fit"])
        if on and on["grid_fit"] is not None:
            c.append(on["grid_fit"])
            da.append(on["median_dist_ms"])
        if sn and sn["grid_fit"] is not None:
            b.append(sn["grid_fit"])
            db.append(sn["median_dist_ms"])
    f = lambda x: f"{st.mean(x):.3f}" if x else "-"  # noqa: E731
    g = lambda x: f"{st.median(x):.1f}" if x else "-"  # noqa: E731
    print(f"| {m} | {f(a)} | {f(b)} | {f(c)} | {g(da)} | {g(db)} |")

print("\nper arm, grid_fit on the beatmap lines and on the chart (reference) lines, v5 onset time:")
for r in rows:
    v5 = r["drums_v5"]
    bm = v5["grid_fit_onset_time"].get("beatmap", {}).get("grid_fit")
    ref = v5["grid_fit_onset_time"].get("reference", {}).get("grid_fit")
    st_ = v5["grid_fit_onset_time"].get("strum", {}).get("grid_fit")
    print(f"  {r['arm']:5} {r['slug'][:26]:26} n={v5['n_onset_backed']:5d} rule-added {v5['rule_added_share']:.3f} "
          f"strum {st_} beatmap {bm} chart {ref}  F1 time {v5['f1_50_time']} strum_time {v5['f1_50_strum_time']}")
