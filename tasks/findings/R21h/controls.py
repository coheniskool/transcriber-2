"""R21h controls: run before reading any method result.

cd engine; PYTHONPATH=. python ../tasks/findings/R21h/controls.py
"""

import json
from pathlib import Path

import numpy as np

from t2.bench import tempo_bench as B
from t2.bench import tempo_metrics as M
from t2.schema.events import Beat, TempoChange, TempoMap
from t2.tempo import beatmap as bm

out = {}
offs = json.load(open(r"F:\transcriber-2\out\r21h\control\offsets.json"))
charts = Path(r"M:\_Organized\Songs")

# C1: the chart's own TempoMap pushed through map_beat_lines (the path every method's map takes),
# scored against chart_beats. Must be ~1.000.
rows = []
for slug, name in B.DEV_SONGS.items():
    folder = charts / name
    tm = B.chart_tempo(folder)
    off = offs[str(folder)]["offset_s"]
    hi = 330.0
    ref = B.chart_beats(tm, hi, off)
    cand_tm = TempoMap(
        resolution=tm.resolution,
        tempos=[TempoChange(c.time + off, c.bpm, c.tick) for c in tm.tempos],
    )
    cand = np.asarray(B.map_beat_lines(cand_tm, hi))
    m = M.beat_metrics(cand, ref, 20.0, 200.0)
    rows.append(
        (slug, m["hit35"], m["prec35"], m["median_abs_ms"], m["octave"], m["worst10_hit35"])
    )
out["C1_chart_map_through_map_beat_lines"] = rows

# C2: negative controls on one song (Di-Rect).
folder = charts / B.DEV_SONGS["direct-johnny"]
tm = B.chart_tempo(folder)
off = offs[str(folder)]["offset_s"]
ref = B.chart_beats(tm, 250, off)
neg = {}
for name, cand in {
    "identity": ref,
    "double (per_beat=2)": B.chart_beats(tm, 250, off, per_beat=2),
    "half (every 2nd)": ref[::2],
    "shift +60ms": ref + 0.060,
    "shift +10ms": ref + 0.010,
}.items():
    m = M.beat_metrics(np.asarray(cand), ref, 20.0, 200.0)
    keys = ("hit35", "prec35", "folded_hit35", "octave", "windows_octave_wrong", "median_abs_ms")
    neg[name] = {k: m[k] for k in keys}
out["C2_negative_controls"] = neg

# C3: beatmap on a synthetic song: 120 BPM, 8 ms jitter, double-rate stretch 40-70 s, half-rate 100-120 s.
rng = np.random.default_rng(0)
t, beats, truth = 0.0, [], []
while t < 160:
    truth.append(t)
    if 40 <= t < 70:
        beats += [t, t + 0.25]
    elif 100 <= t < 120:
        if int(round(t / 0.5)) % 2 == 0:
            beats.append(t)
    else:
        beats.append(t)
    t += 0.5
beats = sorted(b + rng.normal(0, 0.008) for b in beats)
bl = [Beat(time=b, downbeat=(i % 4 == 0)) for i, b in enumerate(beats)]
res = bm.build_map(bl, duration=160.0)
lines = np.asarray(B.map_beat_lines(res.tempo_map, 160.0))
keys = ("hit35", "prec35", "octave", "windows_octave_wrong", "median_abs_ms")
m = M.beat_metrics(lines, np.asarray(truth), 1.0, 158.0)
raw = M.beat_metrics(np.asarray(beats), np.asarray(truth), 1.0, 158.0)
out["C3_synthetic_beatmap"] = {
    "level_bpm": round(res.level.bpm, 2),
    "share": round(res.level.share, 3),
    "switches": [(round(s.start, 1), round(s.end, 1), s.factor) for s in res.level.switches],
    "dropped": res.dropped,
    "inserted": res.inserted,
    "tempo_events": len(res.tempo_map.tempos),
    "review": [list(r.flags) for r in res.review],
    "map": {k: m[k] for k in keys},
    "raw_beats": {k: raw[k] for k in keys},
}
print(json.dumps(out, indent=1, default=str))
