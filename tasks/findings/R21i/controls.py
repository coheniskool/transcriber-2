"""R21i controls: run before reading any method result.

cd engine; PYTHONPATH=. python ../tasks/findings/R21i/controls.py
C1: the chart's own beats as candidate -> `baseline` and `baseline_clamp` paths must score 1.000 and the
    clamp must change nothing. C2: negative controls (double, half, +60 ms, +10 ms). C3: the clamp on a
    synthetic song with double-fired beats and missed beats must fix both and nothing else.
"""

import json
from pathlib import Path

import numpy as np

from t2.bench import tempo_bench as B
from t2.bench import tempo_metrics as M
from t2.schema.events import Beat
from t2.tempo import beatmap as bm

offs = json.load(open(r"F:\transcriber-2\out\r21i\offsets.json"))
charts = Path(r"M:\_Organized\Songs")
out = {}

# C1: chart's own beats through baseline (fold only) and baseline_clamp.
rows = []
for slug, name in B.DEV_SONGS.items():
    folder = charts / name
    tm = B.chart_tempo(folder)
    off = offs[str(folder)]["offset_s"]
    ref = B.chart_beats(tm, 330.0, off)
    beats = [Beat(time=float(t), downbeat=(i % 4 == 0)) for i, t in enumerate(ref)]
    folded, lvl, d, i = bm.baseline(beats)
    kept, n_drop, n_fill = bm.clamp_beats(folded)
    lo, hi = 20.0, 200.0
    mb = M.beat_metrics(np.array([b.time for b in folded]), ref, lo, hi)
    mc = M.beat_metrics(np.array([b.time for b in kept]), ref, lo, hi)
    rows.append((slug, mb["hit35"], mb["prec35"], mc["hit35"], mc["prec35"], mc["octave"], d, i, n_drop, n_fill))
out["C1_chart_beats_baseline_and_clamp"] = {
    "cols": "slug, base hit35, base prec35, clamp hit35, clamp prec35, class, fold dropped, fold inserted, clamp dropped, clamp filled",
    "rows": rows,
}

# C2: negative controls on Di-Rect.
folder = charts / B.DEV_SONGS["direct-johnny"]
tm = B.chart_tempo(folder)
off = offs[str(folder)]["offset_s"]
ref = B.chart_beats(tm, 250, off)
neg = {}
for name, cand in {
    "double (per_beat=2)": B.chart_beats(tm, 250, off, per_beat=2),
    "half (every 2nd)": ref[::2],
    "shift +60ms": ref + 0.060,
    "shift +10ms": ref + 0.010,
}.items():
    m = M.beat_metrics(np.asarray(cand), ref, 20.0, 200.0)
    keys = ("hit35", "prec35", "octave", "windows_octave_wrong")
    neg[name] = {k: m[k] for k in keys} | {"implausible_windows": M.implausible(np.asarray(cand), 20.0, 200.0)["windows"]}
out["C2_negative_controls"] = neg

# C3: synthetic 120 BPM song, 8 ms jitter; beats double-fired at 30-40 s and 90-95 s; 60-75 s missing
# (a break or missed beats). The raw lines must show implausible windows, the clamped ones none.
rng = np.random.default_rng(0)
truth = [0.5 * k for k in range(320)]
beats = []
for t in truth:
    if 60 <= t < 75:
        continue
    beats.append(t)
    if 30 <= t < 40 or 90 <= t < 95:
        beats.append(t + 0.08)
beats = sorted(b + rng.normal(0, 0.008) for b in beats)
bl = [Beat(time=b, downbeat=(i % 4 == 0)) for i, b in enumerate(beats)]
folded, lvl, d, i = bm.baseline(bl)
kept, n_drop, n_fill = bm.clamp_beats(folded)
ref = np.asarray(truth)
raw_t = np.array([b.time for b in folded])
cl_t = np.array([b.time for b in kept])
out["C3_synthetic_clamp"] = {
    "level_bpm": round(lvl.bpm, 2),
    "clamp_dropped": n_drop,
    "clamp_filled": n_fill,
    "raw": {k: M.beat_metrics(raw_t, ref, 1.0, 158.0)[k] for k in ("hit35", "prec35")}
    | {"implausible_windows": M.implausible(raw_t, 1.0, 158.0)["windows"]},
    "clamped": {k: M.beat_metrics(cl_t, ref, 1.0, 158.0)[k] for k in ("hit35", "prec35")}
    | {"implausible_windows": M.implausible(cl_t, 1.0, 158.0)["windows"]},
}
print(json.dumps(out, indent=1, default=str))
