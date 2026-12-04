"""R21h: paired statistics for R21g's backfill (time vs strum_time) and BPM A/B, from r21g-summary.json.

python tasks/findings/R21h/ab_stats.py   (no engine import needed)

SD is of per-song (or per-arm) differences, as R25 says to do. MDE = 2.8 x SD / sqrt(n), the R25 formula
(arithmetic on the SD of differences, not an interval invented here). n is small: read as spread.
"""

import json
import math
import statistics as st
from collections import defaultdict

S = json.load(open(r"F:\transcriber-2\out\r21g\r21g-summary.json"))
arms = S["arms"]


def song(a):
    for suf in ("-stems", "-mix", "-t13d"):
        if a.endswith(suf):
            return a[: -len(suf)]
    return a


def report(name, diffs):
    n = len(diffs)
    sd = st.stdev(diffs) if n > 1 else float("nan")
    print(
        f"{name}: n={n} mean={st.mean(diffs):+.4f} sd={sd:.4f} mde(2.8*sd/sqrt(n))={2.8 * sd / math.sqrt(n):.4f} "
        f"min={min(diffs):+.3f} max={max(diffs):+.3f} positive={sum(d > 0 for d in diffs)}"
    )


def per_song(pairs):
    g = defaultdict(list)
    for a, d in pairs:
        g[song(a)].append(d)
    return {k: st.mean(v) for k, v in g.items()}


# 1. v5 onset time vs STRUM-snapped time, STRUM's own BPM, 17 arms, F1@50 and MAE
f1 = [(a["arm"], a["backfill"]["f1_50_time"] - a["backfill"]["f1_50_strum_time"]) for a in arms]
mae = [
    (a["arm"], a["backfill"]["mae_ms_time"] - a["backfill"]["mae_ms_strum_time"])
    for a in arms
    if a["backfill"]["mae_ms_time"] is not None
]
print("== backfill: onset time minus strum_time (same hits, same run)")
report("F1@50 diff, arms", [d for _, d in f1])
report("F1@50 diff, per song (arms averaged)", list(per_song(f1).values()))
report("MAE ms diff, arms", [d for _, d in mae])
report("MAE ms diff, per song", list(per_song(mae).values()))
for a, d in f1:
    print(f"  {a:44s} dF1 {d:+.3f}")
rs = [a["backfill"]["rule_added_share"] for a in arms]
print(
    f"rule-added share: median {st.median(rs):.3f} mean {st.mean(rs):.3f} min {min(rs):.3f} max {max(rs):.3f}"
)
sh = [a["backfill"]["shift"]["median_ms"] for a in arms]
p90 = [a["backfill"]["shift"]["p90_ms"] for a in arms]
mx = [a["backfill"]["shift"]["max_ms"] for a in arms]
print(
    f"onset shift (|time - strum_time|) per arm: median of medians {st.median(sh):.1f} ms "
    f"(range {min(sh):.1f}-{max(sh):.1f}); p90 range {min(p90):.1f}-{max(p90):.1f}; max over arms {max(mx):.1f}"
)

# 2. A/B: corrected BPM vs own BPM (F1@50 on onset time)
ab = [(a["arm"], a["ab_delta"]["f1_50_time"], a) for a in arms if a.get("ab_delta")]
print("\n== A/B corrected BPM minus STRUM's own BPM, F1@50 of `time`")
report("arms", [d for _, d, _ in ab])
ps = per_song([(a, d) for a, d, _ in ab])
report("per song (arms averaged)", list(ps.values()))
for k, v in ps.items():
    print(f"  {k:36s} {v:+.3f}")
for a, d, row in ab:
    b, c = row["backfill"], row["ab"]
    print(
        f"  {a:44s} bpm {row['ab_delta']['bpm'][0]:7.2f}->{row['ab_delta']['bpm'][1]:7.2f} dF1 {d:+.3f} "
        f"rule-added {b['rule_added_share']:.3f}->{c['rule_added_share']:.3f} "
        f"median shift {b['shift']['median_ms']:.1f}->{c['shift']['median_ms']:.1f} ms "
        f"F1 strum_time {b['f1_50_strum_time']:.3f}->{c['f1_50_strum_time']:.3f}"
    )
oct_fix = [d for a, d, _ in ab if song(a).startswith(("blink", "kings"))]
print("octave-fix songs (Blink-182, Kings and Queens), arm gains:", [round(x, 3) for x in oct_fix])
