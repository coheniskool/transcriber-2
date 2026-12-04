"""R21i summary of a `t2 bench tempo` run (dev songs only).

cd engine; PYTHONPATH=. python ../tasks/findings/R21i/summarize.py tempo-bench.json [--per-arm]
Means over arms; per-song paired differences (arms of a song averaged), n = songs; MDE = 2.8 SD / sqrt(n).
"""

import json
import math
import statistics
import sys
from collections import defaultdict

rows = [r for r in json.load(open(sys.argv[1])) if "blocked" not in r]
M = ["strum", "beat_this", "baseline", "baseline_clamp", "beatmap", "beatmap_fixed", "reference"]
M = [m for m in M if all(isinstance(r.get(m), dict) and "hit35" in r[m] for r in rows)]
print(f"arms {len(rows)}")
print(
    "method | hit35 | prec35 | worst10 | octave_s | whole-song not ok | implaus windows s (arms>0)"
    " | implaus events (arms>0) | min window bpm"
)
for m in M:
    xs = [r[m] for r in rows]
    imp = [x["implausible"] for x in xs]

    def mean(k, xs=xs):
        return sum(x[k] for x in xs) / len(xs)

    print(
        f"{m} | {mean('hit35'):.3f} | {mean('prec35'):.3f} | {mean('worst10_hit35'):.3f} | "
        f"{sum(x['windows_octave_wrong'] for x in xs)} | {sum(x['octave'] != 'ok' for x in xs)} | "
        f"{sum(i['windows'] for i in imp)} ({sum(i['windows'] > 0 for i in imp)}) | "
        f"{sum(i['events'] for i in imp)} ({sum(i['events'] > 0 for i in imp)}) | "
        f"{min((i['min_bpm'] or 0) for i in imp):.1f}"
    )


def persong(m, key="hit35"):
    d = defaultdict(list)
    for r in rows:
        d[r["slug"]].append(r[m][key])
    return {k: sum(v) / len(v) for k, v in d.items()}


def paired(a, b, key="hit35"):
    pa, pb = persong(a, key), persong(b, key)
    diffs = [pa[k] - pb[k] for k in pa]
    n = len(diffs)
    sd = statistics.stdev(diffs)
    return statistics.mean(diffs), sd, n, 2.8 * sd / math.sqrt(n)


for a, b in [
    ("beatmap_fixed", "beat_this"),
    ("baseline", "beat_this"),
    ("baseline_clamp", "beat_this"),
    ("baseline_clamp", "beatmap_fixed"),
    ("baseline_clamp", "baseline"),
    ("beatmap", "beat_this"),
    ("beatmap_fixed", "baseline"),
    ("beatmap_fixed", "beatmap"),
    ("baseline", "beatmap"),
]:
    if a in M and b in M:
        mu, sd, n, mde = paired(a, b)
        print(
            f"hit35 {a} - {b}: mean {mu:+.4f} SD {sd:.4f} n {n} MDE {mde:.4f}; "
            f"mean >= -MDE: {mu >= -mde}"
        )
if "--per-arm" in sys.argv:
    print("arm song | " + " | ".join(M) + "   (hit35/prec35/octave_s/class/implaus_w)")
    for r in rows:
        cells = " | ".join(
            f"{r[m]['hit35']:.3f}/{r[m]['prec35']:.3f}/{r[m]['windows_octave_wrong']}/"
            f"{r[m]['octave']}/{r[m]['implausible']['windows']}"
            for m in M
        )
        print(r["arm"], r["slug"], "|", cells)
