"""D1 beat map (R20 section 3.1, R21b): a bounded-error tempo map fitted to beat-this's beats.

The map is a piecewise-linear fit of beat index against beat time. A knot is a tempo event, placed on
a detected downbeat; every segment is re-anchored at its own knots, so the map cannot drift. Two
steps come first (D4a):

1. `choose_level` weights each inter-beat interval (IBI) by its own length to find the dominant
   metrical level, then finds stretches where beat-this switched to double or half that rate.
2. `fold_beats` drops every other beat in a double-rate stretch and inserts midpoints in a half-rate
   one, so the fit sees one level.

Nothing is rescaled automatically. `build_map` returns `tempo_level` review spans (kinds `switch` and
`ambiguous`) so the user can decide, e.g. with `t2 tempo-scale`. The backbeat inference of D4b is
not built (R20 section 3.2).

`map_beat_lines` turns any `TempoMap` (this one, STRUM's, a refit) into beat lines for the checker and
the bench.
"""

import statistics
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Literal

import numpy as np

from t2.schema.analysis import ReviewSpan
from t2.schema.events import Beat, Section, TempoChange, TempoMap
from t2.tempo import reconcile

DETECTOR = "t2.tempo.beatmap"
VERSION = "1"
TARGET = "song.tempo"
#: Review flag of D4a/D4b (R20 section 3.2), with kinds `switch` and `ambiguous`.
LEVEL_FLAG = "tempo_level"


# Level target (ADR-010, Aaron's call at Checkpoint 2, R30). The map's level is the CHART's convention,
# which is a charting choice and not a fact about the song: Andy Timmons 238, Cauldron 256 and Hyperdrive
# 156 BPM are charted fast, Jonathan Lee 87, Mada 80 and Underoath 90 slow. `choose_level` implements it
# as the duration-weighted dominant beat-this level (it matched the chart on 15 of 15 dev arms and on 11
# of 12 locked songs; the miss is Underoath, whose beat-this level is double the chart's). No automatic
# rescale and no tempo-range prior: the data cannot say which octave a chart picked. The song is instead
# flagged `tempo_level` / `ambiguous` (`_level_review`) and a persisted per-song override
# (`t2.tempo.level_override`, D5) fixes it for good.


@dataclass(frozen=True, slots=True)
class MapSettings:
    smooth: Literal["bar", "section"] = "bar"  # knots on any downbeat, or only at section starts
    max_err_ms: float = (
        20.0  # a segment may grow while >=90% of its beats are within this of the fit
    )
    outlier_share: float = 0.10  # share of beats allowed beyond max_err_ms (missed / extra beats)
    min_bars: int = 2  # shortest segment between knots
    level_tol: float = 0.08  # IBI ratio tolerance for level classes (= octave_tol)
    level_window_s: float = 10.0  # window for local level classes (1 s hop)
    min_switch_s: float = 4.0  # a level switch shorter than this is left alone (noise)
    ambiguous_share: float = 0.75  # flag when the dominant level covers less than this share
    #: BPM band in which the dominant level is taken as the chart's. Outside it, half or double the
    #: level would sit in the usual 85 to 170 BPM range, so the octave is a coin toss the data cannot
    #: settle (R30). A prior, not a fit.
    level_band: tuple[float, float] = (60.0, 170.0)


DEFAULT = MapSettings()

#: R21i plausibility rule (one rule, no per-song tuning; DEV-TUNED, re-confirm on R13's locked set).
#: Not applied to the D1 fit (a clamp inside the fit was tried and dropped, see tasks/findings/R21i.md):
#: no window tempo outside 0.5x to 2x the song's duration-weighted median tempo, and nothing under
#: 40 or over 300 BPM.
PLAUSIBLE_REL = (0.5, 2.0)
PLAUSIBLE_BPM = (40.0, 300.0)
# A kept beat of a double-rate stretch must lie within this share of a dominant IBI of where the previous
# kept beat predicts it. A quarter is halfway between a beat and the half-beat the tracker also fires on.
FOLD_TRACK_TOL = 0.25


def plausible_range(median_bpm: float) -> tuple[float, float]:
    """(lowest, highest) plausible BPM for a song whose median tempo is `median_bpm`."""
    return (
        max(PLAUSIBLE_BPM[0], PLAUSIBLE_REL[0] * median_bpm),
        min(PLAUSIBLE_BPM[1], PLAUSIBLE_REL[1] * median_bpm),
    )


def median_bpm(times: Sequence[float]) -> float:
    """Duration-weighted median tempo of beat times (long gaps are silence, as in `choose_level`)."""
    return 60.0 / _dominant_ibi(times)


@dataclass(frozen=True, slots=True)
class LevelSpan:
    start: float
    end: float
    factor: float  # beat-this rate / dominant rate in this span: 2.0 or 0.5


@dataclass
class LevelReport:
    bpm: float  # duration-weighted median of 60/IBI over the song
    share: float  # share of duration at the dominant level
    switches: list[LevelSpan] = field(default_factory=list)


@dataclass
class BeatMap:
    tempo_map: TempoMap  # tempos (tick None), time_signatures, beats = folded beats
    level: LevelReport
    dropped: int  # beats removed by folding
    inserted: int  # beats added by folding (Beat.confidence = None)
    max_err_ms: float  # worst |fit - beat| over non-outlier beats
    review: list[ReviewSpan] = field(default_factory=list)  # `tempo_level` flags
    outliers: int = 0  # beats beyond max_err_ms of their segment's fit


# -- level -----------------------------------------------------------------------------------------


def _weighted_median(values: Sequence[float], weights: Sequence[float]) -> float:
    order = sorted(range(len(values)), key=lambda i: values[i])
    half = sum(weights) / 2.0
    acc = 0.0
    for i in order:
        acc += weights[i]
        if acc >= half:
            return values[i]
    return values[order[-1]]


def _dominant_ibi(times: Sequence[float]) -> float:
    ibis = [b - a for a, b in pairwise(times) if b > a]
    if not ibis:
        raise ValueError("need at least two beats")
    med = statistics.median(ibis)
    kept = [x for x in ibis if x <= 3.0 * med]  # a long gap is silence, not a level
    return _weighted_median(kept, kept)


def _ibi_class(ibi: float, dominant: float, tol: float) -> float | None:
    """2.0 / 0.5 when this IBI is half / double the dominant one, 1.0 when near it, else None."""
    r = ibi / dominant
    if abs(r / 0.5 - 1) <= tol:
        return 2.0
    if abs(r / 2.0 - 1) <= tol:
        return 0.5
    return 1.0 if abs(r - 1) <= tol else None


def choose_level(
    beats: Sequence[Beat], *, settings: MapSettings = DEFAULT, level_factor: float = 1.0
) -> LevelReport:
    """Dominant metrical level (each IBI weighted by its own length) and its switched stretches.

    `level_factor` (0.5 or 2, R30 override) moves the target level an octave from the detected one: at
    0.5 the dominant IBI is doubled, so the whole song reads as a double-rate stretch and is folded.
    """
    times = [b.time for b in sorted(beats, key=lambda b: b.time)]
    dom = _dominant_ibi(times) / level_factor
    bpm = 60.0 / dom
    total = times[-1] - times[0]
    ibis = [b - a for a, b in pairwise(times)]
    cls = [_ibi_class(x, dom, settings.level_tol) for x in ibis]
    w = min(settings.level_window_s, total)

    # Window classes (1 s hop): the local median IBI against the dominant one.
    windows: list[tuple[float, float | None]] = []  # (centre, class)
    s = times[0]
    while s + w <= times[-1] + 1e-9:
        loc = [
            x for (a, _), x in zip(pairwise(times), ibis, strict=True) if a >= s and a + x <= s + w
        ]
        if len(loc) >= 3:
            windows.append(
                (s + w / 2.0, _ibi_class(statistics.median(loc), dom, settings.level_tol))
            )
        else:
            windows.append((s + w / 2.0, None))
        s += 1.0

    spans: list[LevelSpan] = []
    i = 0
    while i < len(windows):
        f = windows[i][1]
        j = i
        while j + 1 < len(windows) and windows[j + 1][1] == f:
            j += 1
        if f in (2.0, 0.5):
            span = _refine(times, cls, windows[i][0] - 0.5, windows[j][0] + 0.5, f)
            if span is not None and span.end - span.start >= settings.min_switch_s:
                if spans and span.start < spans[-1].end:
                    span = LevelSpan(spans[-1].end, span.end, span.factor)
                if span.end > span.start:
                    spans.append(span)
        i = j + 1
    covered = sum(sp.end - sp.start for sp in spans)
    share = 1.0 - covered / total if total > 0 else 1.0
    return LevelReport(bpm=bpm, share=max(share, 0.0), switches=spans)


def _refine(
    times: Sequence[float], cls: Sequence[float | None], a: float, b: float, f: float
) -> LevelSpan | None:
    """Snap a coarse window run [a, b] to the beats: the IBIs of class `f` in and around it."""
    idx = [i for i in range(len(cls)) if times[i] >= a - 1.0 and times[i + 1] <= b + 1.0]
    hits = [i for i in idx if cls[i] == f]
    if not hits:
        return None
    lo, hi = hits[0], hits[-1]
    while lo > 0 and cls[lo - 1] == f:
        lo -= 1
    while hi + 1 < len(cls) and cls[hi + 1] == f:
        hi += 1
    return LevelSpan(float(times[lo]), float(times[hi + 1]), f)


def _fold_double(seg: Sequence[Beat], prev: float | None, dom: float) -> list[Beat]:
    """Keep the beats of a double-rate stretch that continue the dominant level's phase.

    Strict alternation (every other beat) goes half a beat off the moment the tracker skips one beat
    in the stretch (R21j: Doors, Foolin', Blink-182). Instead each kept beat anchors the next: the
    one nearest `kept + dom` within `FOLD_TRACK_TOL * dom`; when none is that close (the tracker
    missed a beat there) the target steps on by `dom` and no beat is invented here (`clamp_beats`
    fills gaps). The first pick continues the previous beat (nearest to `prev + dom`, any distance,
    as before) or is the first beat of the stretch when nothing precedes it.
    """
    times = [b.time for b in seg]
    if prev is None:
        first = 0
    else:
        first = min(range(len(seg)), key=lambda k: abs(times[k] - (prev + dom)))
    kept = [seg[first]]
    anchor, target, tol = times[first], times[first] + dom, FOLD_TRACK_TOL * dom
    while target <= times[-1] + tol:
        near = min(
            (k for k in range(first + 1, len(seg)) if times[k] > anchor + tol),
            key=lambda k: abs(times[k] - target),
            default=None,
        )
        if near is not None and abs(times[near] - target) <= tol:
            kept.append(seg[near])
            first, anchor, target = near, times[near], times[near] + dom
        else:
            target += dom
    return kept


def fold_beats(beats: Sequence[Beat], level: LevelReport) -> tuple[list[Beat], int, int]:
    """Beats at the dominant level: `(folded beats, dropped, inserted)`.

    Factor-2 span: keep the beats that continue the dominant level's phase (`_fold_double`: each kept
    beat anchors the next at one dominant IBI, so a skipped beat cannot flip the parity).
    Factor-0.5 span: insert midpoints
    (`downbeat=False`, `confidence=None`). Surviving downbeats keep their flag.
    """
    src = sorted(beats, key=lambda b: b.time)
    dom = 60.0 / level.bpm
    out: list[Beat] = []
    dropped = inserted = 0
    i = 0
    spans = sorted(level.switches, key=lambda s: s.start)
    eps = 1e-6
    for sp in spans:
        first = next((k for k in range(i, len(src)) if src[k].time >= sp.start - eps), len(src))
        last = max((k for k in range(first, len(src)) if src[k].time <= sp.end + eps), default=-1)
        if last < first:
            continue
        out.extend(src[i:first])
        seg = src[first : last + 1]
        if sp.factor == 2.0:
            kept = _fold_double(seg, out[-1].time if out else None, dom)
            dropped += len(seg) - len(kept)
            out.extend(kept)
        else:
            for k, b in enumerate(seg):
                out.append(b)
                if k + 1 < len(seg):
                    out.append(Beat(time=round((b.time + seg[k + 1].time) / 2.0, 6)))
                    inserted += 1
        i = last + 1
    out.extend(src[i:])
    return out, dropped, inserted


def baseline(
    beats: Sequence[Beat], *, settings: MapSettings = DEFAULT, level_factor: float = 1.0
) -> tuple[list[Beat], LevelReport, int, int]:
    """R21i baseline: raw beat-this beats with only the D4a level choice and fold, no fit.

    Returns `(folded beats, level, dropped, inserted)`. The folded beats are the method's beat lines.
    """
    srt = sorted(beats, key=lambda b: b.time)
    level = choose_level(srt, settings=settings, level_factor=level_factor)
    folded, dropped, inserted = fold_beats(srt, level)
    return folded, level, dropped, inserted


def clamp_beats(beats: Sequence[Beat]) -> tuple[list[Beat], int, int]:
    """Enforce the plausibility rule on beat lines: `(beats, dropped, filled)`.

    The song's median tempo is the duration-weighted one of `beats` (call this on folded beats). An
    interval shorter than the fastest plausible one (tempo above `plausible_range`) drops the later beat
    (beat-this double-fires on a beat); an interval longer than the slowest plausible one (tempo
    below it: missed beats, a break) gets `round(gap / median interval) - 1` evenly spaced beats
    (`confidence=None`, `downbeat=False`). One rule, no per-song value.
    """
    src = sorted(beats, key=lambda b: b.time)
    if len(src) < 4:
        return src, 0, 0
    med = median_bpm([b.time for b in src])
    low, high = plausible_range(med)
    min_ibi, max_ibi, dom = 60.0 / high, 60.0 / low, 60.0 / med
    out: list[Beat] = [src[0]]
    dropped = filled = 0
    for b in src[1:]:
        gap = b.time - out[-1].time
        if gap < min_ibi:
            dropped += 1
            continue
        if gap > max_ibi:
            n = max(round(gap / dom), 2)
            step = gap / n
            t0 = out[-1].time
            for k in range(1, n):
                out.append(Beat(time=round(t0 + k * step, 6)))
                filled += 1
        out.append(b)
    return out, dropped, filled


# -- fit -------------------------------------------------------------------------------------------


def _nearest_index(times: np.ndarray, t: float) -> int:
    return int(np.argmin(np.abs(times - t)))


def _knot_candidates(beats: Sequence[Beat], extra: Sequence[int] = ()) -> list[int]:
    """Beat indices a knot may sit on: downbeats (every 4th beat where there are none), the first
    beat, the last beat (terminal), and any `extra`. Gaps over 6 beats are filled every 4th beat."""
    n = len(beats)
    down = [i for i, b in enumerate(beats) if b.downbeat]
    cand = set(down) | set(extra) | {0, n - 1}
    if not down:
        cand |= set(range(0, n, 4))
    ordered = sorted(cand)
    for a, b in pairwise(list(ordered)):
        if b - a > 6:
            cand |= set(range(a + 4, b, 4))
    return sorted(cand)


def _fits(T: np.ndarray, a: int, b: int, tol_s: float, share: float) -> bool:
    j = np.arange(a, b + 1)
    pred = T[a] + (j - a) * (T[b] - T[a]) / (b - a)
    return float(np.mean(np.abs(T[a : b + 1] - pred) <= tol_s)) >= 1.0 - share - 1e-9


def _segments_bar(T: np.ndarray, cand: list[int], st: MapSettings) -> list[tuple[int, int]]:
    tol, share = st.max_err_ms / 1000.0, st.outlier_share
    segs: list[tuple[int, int]] = []
    p = 0
    while p < len(cand) - 1:
        q_min = min(p + st.min_bars, len(cand) - 1)
        best = q_min  # forced when even the shortest segment misses the bound
        q = q_min
        while q < len(cand) and _fits(T, cand[p], cand[q], tol, share):
            best = q
            q += 1
        segs.append((cand[p], cand[best]))
        p = best
    merged = True
    while merged:
        merged = False
        for k in range(len(segs) - 1):
            (a, b), (_, c) = segs[k], segs[k + 1]
            bpm1 = (b - a) / (T[b] - T[a])
            bpm2 = (c - b) / (T[c] - T[b])
            if abs(bpm1 / bpm2 - 1) < 0.005 and _fits(T, a, c, tol, share):
                segs[k : k + 2] = [(a, c)]
                merged = True
                break
    return segs


def _line(T: np.ndarray, seg: tuple[int, int], lsq: bool) -> tuple[float, float]:
    """(time of the segment's first beat on its line, seconds per beat)."""
    a, b = seg
    if lsq and b - a >= 2:
        j = np.arange(a, b + 1)
        slope, icpt = np.polyfit(j, T[a : b + 1], 1)
        return float(icpt + slope * a), float(slope)
    return float(T[a]), float((T[b] - T[a]) / (b - a))


def _fit(
    beats: Sequence[Beat], knots_at: Sequence[float] | None, st: MapSettings
) -> tuple[TempoMap, float, int]:
    srt = sorted(beats, key=lambda b: b.time)
    n = len(srt)
    if n < 2:
        raise ValueError("fit_map needs at least two beats")
    T = np.array([b.time for b in srt])
    extra = [_nearest_index(T, t) for t in knots_at or ()]
    if st.smooth == "section":
        idx = sorted({0, n - 1, *extra})
        segs = [(a, b) for a, b in pairwise(idx)] or [(0, n - 1)]
        lsq = True
    else:
        segs = _segments_bar(T, _knot_candidates(srt, extra), st)
        lsq = False
    tempos: list[TempoChange] = []
    tol = st.max_err_ms / 1000.0
    worst = 0.0
    outliers = 0
    for k, seg in enumerate(segs):
        t0, spb = _line(T, seg, lsq)
        tempos.append(TempoChange(time=round(t0, 4), bpm=round(60.0 / spb, 4)))
        a = seg[0]
        b = seg[1] if k + 1 < len(segs) else n - 1  # the last line also covers any tail
        j = np.arange(a, b + 1)
        err = np.abs(T[a : b + 1] - (t0 + (j - a) * spb))
        out = err > tol
        outliers += int(out.sum())
        if (~out).any():
            worst = max(worst, float(err[~out].max()))
    return TempoMap(tempos=tempos, beats=list(srt)), worst * 1000.0, outliers


def fit_map(
    beats: Sequence[Beat],
    *,
    knots_at: Sequence[float] | None = None,
    settings: MapSettings = DEFAULT,
) -> TempoMap:
    """Tempo changes (no time signatures) fitted to `beats` with a bounded error.

    `knots_at` adds knots at the beats nearest those times (section starts); with
    `settings.smooth == "section"` they are the only knots, and each section is a least-squares line
    with the seam beat shared. Otherwise knots sit on downbeats and segments grow greedily.
    """
    return _fit(beats, knots_at, settings)[0]


def _level_review(
    level: LevelReport,
    folded: Sequence[Beat],
    t0: float,
    t1: float,
    total: float,
    total_in: float,
    settings: MapSettings,
    strum: reconcile.StrumGrid | None,
) -> list[ReviewSpan]:
    """The `tempo_level` review spans (`switch` per folded stretch, `ambiguous` per song), sorted."""
    review: list[ReviewSpan] = []
    for sp in level.switches:
        word = "double" if sp.factor == 2.0 else "half"
        review.append(
            ReviewSpan(
                target=TARGET,
                start=round(sp.start, 3),
                end=round(sp.end, 3),
                detector=DETECTOR,
                score=round(1.0 - (sp.end - sp.start) / total_in, 3),
                flags=(LEVEL_FLAG, "switch"),
                message=(
                    f"beat-this ran at {word} the song's {level.bpm:.1f} BPM level here; "
                    f"beats were folded to that level"
                ),
            )
        )
    why = None
    lo, hi = settings.level_band
    if level.share < settings.ambiguous_share:
        why = f"the dominant {level.bpm:.1f} BPM level covers only {level.share:.0%} of the song"
    elif not lo <= level.bpm <= hi:
        why = (
            f"the {level.bpm:.1f} BPM level lies outside {lo:.0f} to {hi:.0f} BPM, so the chart may "
            f"use {'half' if level.bpm > hi else 'double'} of it"
        )
    elif strum is not None and total > 0:
        lv = reconcile.metrical_level([b.time for b in folded], strum, settings.level_tol)
        if lv != 1.0:
            why = (
                f"STRUM's {strum.tempo_bpm:.1f} BPM is "
                f"{'half' if lv > 1 else 'double'} the map's {level.bpm:.1f} BPM"
            )
    if why:
        review.append(
            ReviewSpan(
                target=TARGET,
                start=round(t0, 3),
                end=round(t1, 3),
                detector=DETECTOR,
                score=round(level.share, 3),
                flags=(LEVEL_FLAG, "ambiguous"),
                message=f"metrical level is ambiguous: {why}; check with `t2 tempo-scale`",
            )
        )
    review.sort(key=lambda r: (r.start, r.flags))
    return review


def build_map(
    beats: Sequence[Beat],
    *,
    sections: Sequence[Section] = (),
    duration: float | None = None,
    settings: MapSettings = DEFAULT,
    strum: reconcile.StrumGrid | None = None,
) -> BeatMap:
    """Level choice, fold, fit, time signatures and `tempo_level` flags, in one call.

    `strum` (optional, D1 `beatmap` only) adds a third `ambiguous` trigger: STRUM's metrical level
    against the map is 0.5 or 2. `duration` is accepted for the stage's sake and not otherwise needed.
    """
    srt = sorted(beats, key=lambda b: b.time)
    level = choose_level(srt, settings=settings)
    folded, dropped, inserted = fold_beats(srt, level)
    knots = [s.start for s in sections] if settings.smooth == "section" else None
    tm, max_err_ms, outliers = _fit(folded, knots, settings)
    sigs, _ = reconcile.time_signatures(folded, 1.0, folded[0].time, reconcile.DEFAULT)
    tm.time_signatures = sigs
    total = folded[-1].time - folded[0].time if len(folded) > 1 else 0.0
    t0, t1 = srt[0].time, srt[-1].time
    total_in = max(t1 - t0, 1e-9)

    review = _level_review(level, folded, t0, t1, total, total_in, settings, strum)
    return BeatMap(tm, level, dropped, inserted, round(max_err_ms, 3), review, outliers)


# -- beat lines ------------------------------------------------------------------------------------


def map_beat_lines(tm: TempoMap, end: float, sub: int = 1) -> list[float]:
    """Beat lines (seconds) of a tempo map up to `end`, `sub` lines per beat.

    Each tempo change restarts the grid at its own time (as the map is anchored), and the first
    tempo's grid extends back to 0 (as STRUM's `grid_lines` does). The checker and the bench use this
    for any method's map.
    """
    ch = sorted(tm.tempos, key=lambda c: c.time)
    if not ch or sub < 1:
        return []
    lines: list[float] = []
    p0 = 60.0 / ch[0].bpm / sub
    back = ch[0].time - p0
    while back >= -1e-9:
        lines.append(round(max(back, 0.0), 6))
        back -= p0
    lines.reverse()
    for i, c in enumerate(ch):
        p = 60.0 / c.bpm / sub
        stop = ch[i + 1].time - 0.25 * p if i + 1 < len(ch) else end + 1e-9
        k = 0
        while c.time + k * p <= min(stop, end + 1e-9):
            lines.append(round(c.time + k * p, 6))
            k += 1
    return lines


def interval_map(beats: Sequence[Beat]) -> TempoMap:
    """One tempo event per beat interval (ADR-010 decision 2): no smoothing.

    Event k sits on beat k and carries `60 / (t[k+1] - t[k])` BPM, so `map_beat_lines` renders the
    beats back exactly (bpm is stored unrounded). `beats` are the map's beats, as given.
    """
    src = sorted(beats, key=lambda b: b.time)
    tempos = [
        TempoChange(time=a.time, bpm=60.0 / (b.time - a.time))
        for a, b in pairwise(src)
        if b.time > a.time
    ]
    return TempoMap(tempos=tempos, time_signatures=[], beats=list(src))


def build_baseline_clamp(
    beats: Sequence[Beat],
    *,
    settings: MapSettings = DEFAULT,
    strum: reconcile.StrumGrid | None = None,
    level_factor: float = 1.0,
) -> BeatMap:
    """`baseline_clamp` (R21i, ADR-010): level choice, fold, plausibility clamp, one event per interval.

    `BeatMap.dropped` / `inserted` count the fold and the clamp together; `max_err_ms` is 0 (the map
    passes through every beat) and `outliers` is 0.
    """
    srt = sorted(beats, key=lambda b: b.time)
    # `strum` is accepted for call compatibility and never used: STRUM's grid is wrong on about half
    # the songs (R22), so it must not drive the octave flag (R30).
    del strum
    folded, level, d_fold, i_fold = baseline(srt, settings=settings, level_factor=level_factor)
    clamped, d_clamp, f_clamp = clamp_beats(folded)
    tm = interval_map(clamped)
    sigs, _ = reconcile.time_signatures(clamped, 1.0, clamped[0].time, reconcile.DEFAULT)
    tm.time_signatures = sigs
    t0, t1 = srt[0].time, srt[-1].time
    total = clamped[-1].time - clamped[0].time if len(clamped) > 1 else 0.0
    review = _level_review(level, folded, t0, t1, total, max(t1 - t0, 1e-9), settings, None)
    return BeatMap(tm, level, d_fold + d_clamp, i_fold + f_clamp, 0.0, review, 0)
