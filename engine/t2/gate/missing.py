"""Check 4: missing parts (R10 section 2.4).

U: the most uncharted-but-playing audio (seconds) inside one gap between events (gaps over 4 s, 1 s trimmed
at each edge; a sustain counts as charted to its end). Sparse run: the longest run of 10 s windows where the
stem is active but the chart's density is under 0.15 of the song's median density over active windows.
A simplified chart is uniformly sparser, so its median falls with it and the sparse rule does not fire.
"""

from __future__ import annotations

import numpy as np

from t2.gate.audiosig import FRAME_RMS_S, Signal
from t2.gate.events import Events
from t2.gate.phantom import union_run
from t2.gate.sync import FAIL, PASS, CheckResult


def missing_stats(ev: Events, a: float, sig: Signal, th: dict) -> dict:
    n = len(sig.rms)
    if n == 0 or len(ev) == 0:
        return {"U": 0.0, "sparse_run": 0.0, "median_density": 0.0}
    act = sig.active(th["floor_db"])
    tf = np.arange(n) * FRAME_RMS_S + FRAME_RMS_S / 2
    starts = ev.t + a
    ends = np.maximum(ev.end + a, starts)
    order = np.argsort(starts)
    starts, ends = starts[order], ends[order]
    run_end = np.maximum.accumulate(ends)  # charted until here, counting sustains
    gaps = [(0.0, float(starts[0]))]
    gaps += [(float(run_end[i]), float(starts[i + 1])) for i in range(len(starts) - 1)]
    gaps.append((float(run_end[-1]), float(tf[-1])))
    u = 0.0
    edge = th["edge_s"]
    for g0, g1 in gaps:
        if g1 - g0 < th["gap_min_s"]:
            continue
        m = (tf > g0 + edge) & (tf < g1 - edge)
        u = max(u, float(act[m].sum()) * FRAME_RMS_S)
    win, hop = 10.0, 2.0
    wins = []
    s = 0.0
    while s + win <= tf[-1]:
        m = (tf >= s) & (tf < s + win)
        dens = float(((starts >= s) & (starts < s + win)).sum()) / win
        wins.append((s, float(act[m].mean()), dens))
        s += hop
    active_d = [d for _s, share, d in wins if share >= th["win_active"]]
    med = float(np.median(active_d)) if active_d else 0.0
    sparse = [
        (s0, s0 + win)
        for s0, share, d in wins
        if share >= th["win_active"] and d < th["sparse_frac"] * med
    ]
    return {"U": u, "sparse_run": union_run(sparse), "median_density": med}


def check_missing(ev: Events, a: float, sig: Signal, th: dict) -> CheckResult:
    kind = ev.kind
    st = missing_stats(ev, a, sig, th)
    fails = []
    if st["U"] >= th["uncharted_s"][kind]:
        fails.append("missing_section")
    if st["sparse_run"] >= th["sparse_run_s"][kind]:
        fails.append("sparse_section")
    vals = {"U": round(st["U"], 1), "sparse_run": round(st["sparse_run"], 1)}
    return CheckResult(FAIL if fails else PASS, fails, [], vals)
