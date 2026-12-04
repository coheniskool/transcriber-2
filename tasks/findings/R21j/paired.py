"""Paired per-song differences (arms of a song averaged), n = songs; MDE = 2.8 SD / sqrt(n).

usage: paired.py tempo-bench.json  -> worst10 and hit35, baseline / baseline_clamp minus raw beat-this
"""

import json
import math
import statistics
import sys
from collections import defaultdict

rows = [r for r in json.load(open(sys.argv[1])) if "blocked" not in r]


def per_song(m, k):
    d = defaultdict(list)
    for r in rows:
        d[r["slug"]].append(r[m][k])
    return {s: sum(v) / len(v) for s, v in d.items()}


for k in ("worst10_hit35", "hit35"):
    for a in ("baseline", "baseline_clamp"):
        x, y = per_song(a, k), per_song("beat_this", k)
        diff = [x[s] - y[s] for s in x]
        sd, n = statistics.stdev(diff), len(diff)
        mde = 2.8 * sd / math.sqrt(n)
        mean = statistics.mean(diff)
        print(
            f"{k} {a} - beat_this: mean {mean:+.4f} SD {sd:.4f} n {n} MDE {mde:.4f}"
            f"  mean >= -MDE: {mean >= -mde}  mean+MDE {mean + mde:+.4f}"
        )
