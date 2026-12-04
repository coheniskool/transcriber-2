"""R21h diagnostic: does D3's refit lose the BEAT (which 16th is the beat) or the TEMPO/PHASE?

cd engine; PYTHONPATH=. python ../tasks/findings/R21h/refit_diag.py

Scores the refit map's beat lines and the same lines subdivided into 16ths against the chart's 16ths.
If 16th-hit35 is high while beat hit35 is low, the grid is right and only its beat label is off.
"""

import json
import statistics as st
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("R21h", 1)[0] + "R21h")
import tune  # noqa: E402  (same folder)
from t2.bench import tempo_bench as B  # noqa: E402
from t2.bench import tempo_metrics as M  # noqa: E402

rows = []
for c in tune.contexts():
    _l, _r, _w, bm = B._beatmap_lines(c["beats"], c["audio_end"], c["hi"] + 5)
    ln, _rev, why = B._refit_lines(bm, c["af"], c["run"], c["hi"] + 5, tune.CACHE)
    ln = np.asarray(ln)
    m = M.beat_metrics(ln, c["ref"], c["lo"], c["hi"])
    s16c = M.subdivide(c["ref"], 4)
    s16 = M.subdivide(ln, 4)
    m16 = M.beat_metrics(s16, s16c, c["lo"], c["hi"])
    # which 16th of the beat does the refit call the beat? median phase of refit lines within the chart beat
    j = np.searchsorted(c["ref"], ln) - 1
    ok = (j >= 0) & (j < len(c["ref"]) - 1)
    per = np.diff(c["ref"])[j[ok]]
    frac = ((ln[ok] - c["ref"][j[ok]]) / per) % 1.0
    frac = frac[(ln[ok] >= c["lo"]) & (ln[ok] <= c["hi"])]
    rows.append((c["arm"], c["slug"], m["hit35"], m16["hit35"], m16["prec35"], round(float(np.median(frac)), 2)))
    print(rows[-1], flush=True)
print("mean beat hit35", round(st.mean(r[2] for r in rows), 3), "mean 16th hit35", round(st.mean(r[3] for r in rows), 3))
json.dump(rows, open(r"F:\transcriber-2\out\r21h\refit-diag.json", "w"))
