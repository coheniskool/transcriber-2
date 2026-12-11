"""Tempo-map metrics (R21f): pure functions on beat-line arrays, no I/O.

Ported from `tasks/findings/R20/measure_existing.py`; the definitions are R20.md section 1 and stay
bit-compatible with it (the acceptance check is that `t2 bench tempo` reproduces `r20-measure.json`
to 3 decimals). New here: `grid_fit_measure` (R20.md 3.5), `subdivide`, `octave_summary`.

Times are audio seconds. A "reference" is the chart's quarter-note lines shifted by the aligner offset;
a "candidate" is a method's beat lines (STRUM grid, raw beat-this beats, or a map's `map_beat_lines`).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from t2.bench.onset_f1 import match_times

HIT_MS = 35.0  # beat hit window (follow-ups D)
GRID_FIT_MS = 5.0  # R19/R20 drum grid fit: hit within 5 ms of a 32nd line
GRID_FIT_MAP_MS = 10.0  # R20.md 3.5 grid_fit: within 10 ms of the map's 32nd / 16th-triplet grid
OCT_TOL = 0.08  # same tolerance as reconcile.Thresholds.octave_tol
WIN_S, HOP_S, WIN_MIN_BEATS = 10.0, 1.0, 4
BAD_RUN = 4  # consecutive wrong reference beats that make a "truly bad" span

Spans = list[tuple[float, float]]


def nearest_abs(q: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """|q - nearest ref| per element of q (inf when ref is empty)."""
    if len(ref) == 0:
        return np.full(len(q), np.inf)
    i = np.searchsorted(ref, q)
    lo = np.abs(q - ref[np.clip(i - 1, 0, len(ref) - 1)])
    hi = np.abs(q - ref[np.clip(i, 0, len(ref) - 1)])
    return np.minimum(lo, hi)


def octave_class(ratio: float, tol: float = OCT_TOL) -> str:
    """ratio = reference rate / candidate rate (as `rate_ratio` returns it)."""
    for name, lv in (("ok", 1.0), ("double", 2.0), ("half", 0.5), ("x1.5", 1.5), ("x0.67", 2 / 3)):
        if abs(ratio / lv - 1) <= tol:
            return name
    return "other"


def rate_ratio(cand: np.ndarray, ref: np.ndarray) -> float:
    """Median reference interval over median candidate interval (2.0: the candidate runs at double rate)."""
    ci, ri = np.diff(cand), np.diff(ref)
    if len(ci) < 2 or len(ri) < 2:
        return float("nan")
    return float(np.median(ri) / np.median(ci))


def beat_metrics(cand: np.ndarray, ref: np.ndarray, lo: float, hi: float) -> dict:
    """hit35, prec35, folded hit35, worst10, octave class and octave seconds over [lo, hi].

    `worst10_hit35` counts reference beats only, so a double-rate candidate scores 1.00 on it. `worst10_f35` is
    the lowest window F of that hit share and the share of the window's candidate beats within 35 ms."""
    c = cand[(cand >= lo - 0.5) & (cand <= hi + 0.5)]
    r = ref[(ref >= lo) & (ref <= hi)]
    rd = nearest_abs(r, c) * 1000
    cd = nearest_abs(c[(c >= lo) & (c <= hi)], r) * 1000
    ratio = rate_ratio(c, r)
    # folded hit share: reference lines at the candidate's level (phase error without octave error)
    cls = octave_class(ratio)
    folded = None
    if cls == "double":
        mids = (r[:-1] + r[1:]) / 2
        rr = np.sort(np.concatenate([r, mids]))
        folded = float(np.mean(nearest_abs(rr, c) * 1000 <= HIT_MS))
    elif cls == "half":
        folded = max(float(np.mean(nearest_abs(r[p::2], c) * 1000 <= HIT_MS)) for p in (0, 1))
    elif cls == "ok":
        folded = float(np.mean(rd <= HIT_MS))
    # worst 10 s window (hit share of reference beats)
    worst, worst_at, wins_oct_bad = 1.0, None, 0
    worst_f, worst_f_at = 1.0, None  # R22: the same windows, scored on hits and precision together
    in_span = c[(c >= lo) & (c <= hi)]
    n_win = 0
    t = lo
    while t + WIN_S <= hi + 1e-9:
        m = (r >= t) & (r < t + WIN_S)
        if m.sum() >= WIN_MIN_BEATS:
            n_win += 1
            h = float(np.mean(rd[m] <= HIT_MS))
            if h < worst:
                worst, worst_at = h, round(t, 1)
            cm = (in_span >= t) & (in_span < t + WIN_S)
            p = float(np.mean(cd[cm] <= HIT_MS)) if cm.any() else 0.0
            f = 2 * p * h / (p + h) if p + h else 0.0
            if f < worst_f:
                worst_f, worst_f_at = f, round(t, 1)
            cw = c[(c >= t) & (c < t + WIN_S)]
            if octave_class(rate_ratio(cw, r[m])) != "ok":
                wins_oct_bad += 1
        t += HOP_S
    return {
        "hit35": round(float(np.mean(rd <= HIT_MS)), 3),
        "prec35": round(float(np.mean(cd <= HIT_MS)), 3) if len(cd) else None,
        "median_abs_ms": round(float(np.median(rd)), 1),
        "rate_ratio": round(ratio, 3),
        "octave": cls,
        "folded_hit35": None if folded is None else round(folded, 3),
        "worst10_hit35": round(worst, 3),
        "worst10_at_s": worst_at,
        "worst10_f35": round(worst_f, 3),
        "worst10_f35_at_s": worst_f_at,
        "windows": n_win,
        "windows_octave_wrong": wins_oct_bad,
        "n_ref_beats": len(r),
    }


def tap_level(cand: np.ndarray, taps: Sequence[float], half_s: float = 4.0) -> dict:
    """A candidate's metrical level against Aaron's tapped one (R20t). Only tap intervals matter, so the
    player's and the keyboard's constant delay do not.

    Per tap interval, the median tap and candidate intervals within +-`half_s` give a ratio (2.0: the candidate
    runs at double the tapped rate). Pauses longer than 2.5 median intervals are left out. `ratio`/`octave` are
    over the whole song, `ok_share` is the share of tapped time at the tapped level."""
    t = np.sort(np.asarray(taps, float))
    iv = np.diff(t)
    ci = np.diff(cand)
    if len(iv) < 4 or len(ci) < 2:
        return {"n_taps": len(t), "ratio": None, "octave": None, "ok_share": None}
    keep = iv <= 2.5 * np.median(iv)
    mid, cmid = (t[:-1] + t[1:]) / 2, (cand[:-1] + cand[1:]) / 2
    ratios, weights = [], []
    for m, own in zip(mid[keep], iv[keep], strict=True):
        near = np.abs(cmid - m) <= half_s
        if near.any():
            ratios.append(
                float(np.median(iv[keep & (np.abs(mid - m) <= half_s)]) / np.median(ci[near]))
            )
            weights.append(float(own))
    if not ratios:
        return {"n_taps": len(t), "ratio": None, "octave": None, "ok_share": None}
    med = float(np.median(ratios))
    ok = sum(w for r, w in zip(ratios, weights, strict=True) if octave_class(r) == "ok")
    return {"n_taps": len(t), "ratio": round(med, 3), "octave": octave_class(med),
            "ok_share": round(ok / sum(weights), 3)}  # fmt: skip


def implausible(lines: np.ndarray, lo: float, hi: float, tempos: Sequence[float] = ()) -> dict:
    """R21i plausibility count of a candidate's beat lines (and, for a map, its tempo events).

    Rule (`t2.tempo.beatmap.plausible_range`, DEV-TUNED): no tempo outside 0.5x to 2x the song's
    duration-weighted median tempo, nothing under 40 or over 300 BPM. A window is a 10 s span (1 s hop)
    with at least 3 lines; its tempo is the median interval's BPM. `windows` counts those outside the
    range (seconds); `events` counts `tempos` (a map's tempo events) outside it; `intervals` counts single
    inter-line intervals outside it (stricter than windows; `beatmap.clamp_beats` enforces this one).
    """
    from t2.tempo import beatmap as bmod

    c = np.sort(lines[(lines >= lo - 0.5) & (lines <= hi + 0.5)])
    if len(c) < 4:
        return {"median_bpm": None, "windows": 0, "events": 0, "min_bpm": None, "max_bpm": None}
    med = bmod.median_bpm(c)
    low, high = bmod.plausible_range(med)
    bad, lo_bpm, hi_bpm = 0, float("inf"), 0.0
    t = lo
    while t + WIN_S <= hi + 1e-9:
        w = c[(c >= t) & (c < t + WIN_S)]
        if len(w) >= 3:
            bpm = 60.0 / float(np.median(np.diff(w)))
            lo_bpm, hi_bpm = min(lo_bpm, bpm), max(hi_bpm, bpm)
            bad += int(not low <= bpm <= high)
        t += HOP_S
    ev = sum(1 for b in tempos if not low <= b <= high)
    ivs = np.diff(c)
    ivs = ivs[ivs > 0]
    n_iv = int(np.sum((60.0 / ivs < low - 1e-6) | (60.0 / ivs > high + 1e-6)))
    return {
        "intervals": n_iv,
        "median_bpm": round(med, 2),
        "range_bpm": [round(low, 1), round(high, 1)],
        "windows": bad,
        "events": ev,
        "min_bpm": None if hi_bpm == 0.0 else round(lo_bpm, 1),
        "max_bpm": None if hi_bpm == 0.0 else round(hi_bpm, 1),
    }


def octave_summary(rows: Sequence[dict]) -> dict:
    """The D4 criterion count over per-arm `beat_metrics` rows: arms whose whole-song class is not ok,
    and the octave seconds (windows, 1 s hop) that are not ok, summed."""
    return {
        "arms": len(rows),
        "arms_octave_not_ok": sum(1 for r in rows if r["octave"] != "ok"),
        "octave_seconds": sum(r["windows_octave_wrong"] for r in rows),
    }


def bad_spans(ref: np.ndarray, cand: np.ndarray, lo: float, hi: float) -> Spans:
    """Truth for flag scoring: runs of >= BAD_RUN reference beats where the candidate map is wrong.

    Wrong = no candidate beat within 35 ms, or the candidate's local rate (10 s around the beat) is
    not within 8% of the reference's (octave or other rate error even when every beat is hit).
    """
    r = ref[(ref >= lo) & (ref <= hi)]
    miss = nearest_abs(r, cand) * 1000 > HIT_MS
    wrong = np.zeros(len(r), bool)
    for i, t in enumerate(r):
        m = (r >= t - WIN_S / 2) & (r < t + WIN_S / 2)
        cw = cand[(cand >= t - WIN_S / 2) & (cand < t + WIN_S / 2)]
        wrong[i] = miss[i] or octave_class(rate_ratio(cw, r[m])) != "ok"
    spans, i = [], 0
    while i < len(r):
        if not wrong[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(r) and wrong[j + 1]:
            j += 1
        if j - i + 1 >= BAD_RUN:
            end = r[j + 1] if j + 1 < len(r) else r[j]
            spans.append((float(r[i]), float(end)))
        i = j + 1
    return spans


def union_len(spans: Spans) -> float:
    tot, cur = 0.0, None
    for s, e in sorted(spans):
        if cur is None or s > cur[1]:
            if cur:
                tot += cur[1] - cur[0]
            cur = [s, e]
        else:
            cur[1] = max(cur[1], e)
    if cur:
        tot += cur[1] - cur[0]
    return tot


def overlap(a: Spans, b: Spans) -> float:
    pieces = [
        (max(s1, s2), min(e1, e2)) for s1, e1 in a for s2, e2 in b if min(e1, e2) > max(s1, s2)
    ]
    return union_len(pieces)


#: flag kinds scored: name -> predicate on a review span's `flags`
FLAG_KINDS = (
    ("all", lambda f: True),
    ("octave", lambda f: "octave" in f),
    ("bpm_phase", lambda f: "bpm" in f or "phase" in f),
    ("meter", lambda f: "meter" in f),
)
FLAG_NAMES = ("tempo_disagreement", "tempo_level")  # R20.md section 4: both are scored, pooled


def flag_scores(review: Sequence[dict], truth: Spans, lo: float, hi: float) -> dict:
    """Flag precision and recall in seconds against `truth`, per kind and pooled.

    `review` items are dicts with `start`, `end`, `flags`; only spans carrying a tempo flag count.
    """
    out = {}
    for name, keep in FLAG_KINDS:
        fl = [
            (max(r["start"], lo), min(r["end"], hi))
            for r in review
            if any(n in r["flags"] for n in FLAG_NAMES)
            and keep(r["flags"])
            and min(r["end"], hi) > max(r["start"], lo)
        ]
        f_len, t_len, ov = union_len(fl), union_len(truth), overlap(fl, truth)
        out[name] = {
            "flagged_s": round(f_len, 1),
            "bad_s": round(t_len, 1),
            "overlap_s": round(ov, 1),
            "precision": round(ov / f_len, 3) if f_len else None,
            "recall": round(ov / t_len, 3) if t_len else None,
        }
    return out


# -- drums ----------------------------------------------------------------------------------------


def subdivide(lines: np.ndarray, n: int) -> np.ndarray:
    """`n` equal steps inside each beat (linear in time): n=8 gives 32nd lines, n=6 16th triplets."""
    if len(lines) < 2:
        return lines
    sub = [lines[:-1] + (lines[1:] - lines[:-1]) * k / n for k in range(n)]
    return np.sort(np.concatenate([*sub, lines[-1:]]))


def grid32(lines: np.ndarray) -> np.ndarray:
    """32nd-note lines from beat lines (8 per beat, linear inside each beat)."""
    return subdivide(lines, 8)


def strum_drum_grid(bpm: float, phase_ms: float, end: float) -> np.ndarray:
    step = 60.0 / bpm / 8
    ph = (phase_ms / 1000.0) % step
    return np.arange(ph, end + step, step)


def resnap(hits: Sequence[dict], grid: np.ndarray) -> np.ndarray:
    """STRUM's rule on a new grid: nearest 32nd line, except same-lane rolls (neighbour within 1.1 steps)."""
    times = np.array([h["time"] for h in hits])
    lanes = [(h["lane"], h.get("cymbal")) for h in hits]
    out = times.copy()
    by_lane: dict = {}
    for i, k in enumerate(lanes):
        by_lane.setdefault(k, []).append(i)
    gi = np.clip(np.searchsorted(grid, times), 1, len(grid) - 1)
    step = grid[gi] - grid[gi - 1]
    for idx in by_lane.values():
        ts = times[idx]
        for n, i in enumerate(idx):
            win = 1.1 * step[i]
            prev_ = n > 0 and 0.0005 < ts[n] - ts[n - 1] <= win
            next_ = n + 1 < len(idx) and 0.0005 < ts[n + 1] - ts[n] <= win
            if prev_ or next_:
                continue
            a, b = grid[gi[i] - 1], grid[gi[i]]
            out[i] = a if abs(times[i] - a) <= abs(b - times[i]) else b
    return out


def onset_f1(ref: np.ndarray, pred: np.ndarray, tol: float = 0.050) -> tuple[float, float | None]:
    """Lane-agnostic F1 and mean absolute error in ms over unique onset times."""
    r, p = sorted(set(np.round(ref, 4))), sorted(set(np.round(pred, 4)))
    tp, err = match_times(r, p, tol)
    prec, rec = tp / len(p), tp / len(r)
    f = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return round(f, 3), round(1000 * err / tp, 1) if tp else None


def fit(times: np.ndarray, grid: np.ndarray, tol_ms: float = GRID_FIT_MS) -> float:
    """Share of `times` within `tol_ms` of a grid line."""
    return round(float(np.mean(nearest_abs(times, grid) * 1000 <= tol_ms)), 3)


def grid_fit_measure(times: np.ndarray, lines: np.ndarray, tol_ms: float = GRID_FIT_MAP_MS) -> dict:
    """R20.md 3.5 `grid_fit` of onset times against a map's beat lines.

    Share within `tol_ms` of the 32nd or 16th-triplet grid, minus the same share with each grid shifted
    half of its own step (chance), plus the median distance in ms. Empty input gives Nones.
    """
    times = np.asarray(times, float)
    if len(times) == 0 or len(lines) < 2:
        return {"n": len(times), "grid_fit": None, "chance": None, "median_dist_ms": None}
    g32, g6 = subdivide(lines, 8), subdivide(lines, 6)
    g = np.sort(np.concatenate([g32, g6]))
    # half-step shift: midpoints inside each grid's own step, so chance has the same density
    shifted = np.sort(np.concatenate([(g32[:-1] + g32[1:]) / 2, (g6[:-1] + g6[1:]) / 2]))
    hit = float(np.mean(nearest_abs(times, g) * 1000 <= tol_ms))
    chance = float(np.mean(nearest_abs(times, shifted) * 1000 <= tol_ms))
    return {
        "n": len(times),
        "grid_fit": round(hit - chance, 3),
        "hit": round(hit, 3),
        "chance": round(chance, 3),
        "median_dist_ms": round(float(np.median(nearest_abs(times, g)) * 1000), 1),
    }


def snare_pattern(snare: np.ndarray, beats: np.ndarray) -> dict:
    """Where the snare lands relative to a beat sequence: on-beat vs half-beat share, and how the on-beat
    snares spread over beat index mod 4 (two residues = backbeat 2-and-4; one residue = every 4th beat)."""
    s = snare[(snare > beats[0]) & (snare < beats[-1])]
    k = np.searchsorted(beats, s) - 1
    frac = (s - beats[k]) / (beats[k + 1] - beats[k])
    on = (frac < 0.12) | (frac > 0.88)
    half = np.abs(frac - 0.5) < 0.12
    idx = np.where(frac > 0.88, k + 1, k)[on]
    res = np.bincount(idx % 4, minlength=4) / max(on.sum(), 1)
    top2 = np.sort(res)[::-1]
    return {
        "n": len(s),
        "on_beat": round(float(on.mean()), 3) if len(s) else None,
        "half_beat": round(float(half.mean()), 3) if len(s) else None,
        "mod4_top1": round(float(top2[0]), 3),
        "mod4_top2": round(float(top2[0] + top2[1]), 3),
        "parity_imbalance": round(float(abs((idx % 2 == 0).mean() * 2 - 1)), 3)
        if on.any()
        else None,
    }
