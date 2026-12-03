"""R25 noise floor, minimum detectable effect and regression-rule check over repeat runs.

Pure functions, no I/O and no detector. Input per repeat is `scores[instrument][metric][song] = value`
(the shape `eval_report.baseline_scores` and the baseline file use). SPEC section 5 (*A2*):

- noise floor F = sample SD (ddof 1) of the per-repeat means (`eval_stats.noise_floor`);
- MDE = 2.8 * SD of paired differences / sqrt(n songs), the SD taken over repeat pairs of the same songs;
- regression threshold T = max(2 F, point), `point` = 0.01 for rate metrics and 1 ms for timing metrics;
- the verdict is `eval_stats.verdict` (paired bootstrap interval, T, 70% of songs the same way).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from itertools import combinations

import numpy as np

from t2.bench import eval_stats as st

# metric -> (higher_is_better, point). Metrics with no direction (bias) are not rule inputs.
METRICS: dict[str, tuple[bool, float]] = {
    "onset_f1_25": (True, 0.01),
    "onset_f1_50": (True, 0.01),
    "onset_f1_100": (True, 0.01),
    "lane_f1_50": (True, 0.01),
    "lane_accuracy": (True, 0.01),
    "median_abs_ms": (False, 1.0),
}
INSTRUMENT_ORDER = ("drums", "guitar", "bass", "keys", "vocals")  # drums and guitar first
MDE_K = 2.8

Scores = Mapping[str, Mapping[str, Mapping[str, float]]]


def common_songs(reps: Sequence[Mapping[str, float]]) -> list[str]:
    """Songs scored in every repeat, sorted."""
    sets = [set(r) for r in reps]
    return sorted(set.intersection(*sets)) if sets else []


def paired_sd(reps: Sequence[Mapping[str, float]], songs: Sequence[str]) -> float | None:
    """RMS over repeat pairs of the SD (ddof 1) of the per-song differences."""
    if len(reps) < 2 or len(songs) < 2:
        return None
    vs = []
    for a, b in combinations(reps, 2):
        d = np.array([a[s] - b[s] for s in songs], dtype=float)
        vs.append(float(d.var(ddof=1)))
    return math.sqrt(sum(vs) / len(vs))


def cell(reps: Sequence[Mapping[str, float]], *, point: float) -> dict | None:
    """Noise floor, MDE and threshold for one (instrument, metric) over the repeats; None if unusable."""
    songs = common_songs(reps)
    if len(reps) < 2 or not songs:
        return None
    means = [float(np.mean([r[s] for s in songs])) for r in reps]
    nf = st.noise_floor(means)
    sd_d = paired_sd(reps, songs)
    within = float(np.mean([np.std([r[s] for r in reps], ddof=1) for s in songs]))
    n = len(songs)
    mde = None if sd_d is None else MDE_K * sd_d / math.sqrt(n)
    f = nf["F"]
    return {
        "n_songs": n,
        "n_runs": len(reps),
        "run_means": means,
        "mean": float(np.mean(means)),
        "F": f,
        "max_pair": nf["max_pair"],
        "within_song_sd": within,
        "paired_sd": sd_d,
        "MDE": mde,
        "T": max(2 * f, point),
        "point": point,
    }


def aggregate(rep_scores: Sequence[Scores]) -> dict:
    """`out[instrument][metric]` = `cell(...)` over the repeats that have that instrument and metric."""
    out: dict = {}
    insts = [i for i in INSTRUMENT_ORDER if any(i in r for r in rep_scores)]
    for inst in insts:
        for metric, (_hib, point) in METRICS.items():
            reps = [r[inst][metric] for r in rep_scores if metric in r.get(inst, {})]
            c = cell(reps, point=point)
            if c is not None:
                out.setdefault(inst, {})[metric] = c
    return out


def baseline_from(rep_scores: Sequence[Scores]) -> dict:
    """Per-song mean over repeats, in the baseline-file shape."""
    out: dict = {}
    for inst in INSTRUMENT_ORDER:
        for metric in METRICS:
            reps = [r[inst][metric] for r in rep_scores if metric in r.get(inst, {})]
            if not reps:
                continue
            songs = common_songs(reps)
            if songs:
                out.setdefault(inst, {})[metric] = {s: float(np.mean([r[s] for r in reps])) for s in songs}
    return out


def degrade(values: Mapping[str, float], amount: float, *, higher_is_better: bool) -> dict[str, float]:
    """A deliberately worse run: every song worse by `amount` (a rate cannot go below 0)."""
    sign = -1.0 if higher_is_better else 1.0
    out = {s: v + sign * amount for s, v in values.items()}
    return {s: max(v, 0.0) for s, v in out.items()} if higher_is_better else out


def rule_check(rep_scores: Sequence[Scores], agg: Mapping, *, factor: float = 3.0) -> list[dict]:
    """The regression rule applied to controls, per instrument and metric.

    - `degraded`: repeat 1 with every song worse by max(factor * T, 5 points) against the baseline (mean of the other
      repeats) must be a `regression` (when a rate stays above 0 after the drop);
    - `unchanged`: each repeat against the mean of the others must NOT be a `regression`.
    """
    rows = []
    for inst, metrics in agg.items():
        for metric, c in metrics.items():
            hib, point = METRICS[metric]
            reps = [r[inst][metric] for r in rep_scores if metric in r.get(inst, {})]
            songs = common_songs(reps)
            if len(reps) < 3 or len(songs) < 2:
                continue
            base = {s: float(np.mean([r[s] for r in reps[1:]])) for s in songs}
            amount = max(factor * c["T"], 0.05 if hib else 5.0)
            deg = degrade({s: reps[0][s] for s in songs}, amount, higher_is_better=hib)
            floor_hit = hib and all(v == 0.0 for v in deg.values())
            vd = st.verdict(deg, base, noise_f=c["F"], point=point, higher_is_better=hib)
            unchanged = []
            for k in range(len(reps)):
                others = [r for i, r in enumerate(reps) if i != k]
                b = {s: float(np.mean([o[s] for o in others])) for s in songs}
                unchanged.append(
                    st.verdict({s: reps[k][s] for s in songs}, b, noise_f=c["F"], point=point, higher_is_better=hib)[
                        "verdict"
                    ]
                )
            rows.append(
                {
                    "instrument": inst,
                    "metric": metric,
                    "degraded_amount": amount,
                    "degraded_verdict": vd["verdict"],
                    "degraded_is_regression": vd["verdict"] == "regression",
                    "degraded_floored_at_zero": bool(floor_hit),
                    "unchanged_verdicts": unchanged,
                    "unchanged_false_regressions": sum(v == "regression" for v in unchanged),
                }
            )
    return rows
