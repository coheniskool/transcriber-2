"""Tempo reconciliation (T13a, ADR-010): STRUM's beat grid cross-checked against `beat-this`.

STRUM transcribes every instrument against one grid: a BPM (sometimes a few tempo events) and a phase
offset from its own analysis of the mix (`t2.transcribe.strum_drums.strum_tempo`). Its notes are
snapped to that grid, so the tempo map written to `analysis.json` keeps STRUM's tempo; replacing it
would misalign every snapped note. `beat-this` (T9) is the independent check. Where the two disagree,
the span becomes a `ReviewSpan` with flag `tempo_disagreement`, which T18 turns into a review flag.

Rule (thresholds in `Thresholds`, reasons in ADR-010):

1. **Metrical level.** Compare beat-this's median inter-beat interval with STRUM's beat period. If one
   is about double the other, compare at the finer level and raise one whole-song span (`octave`):
   the alignment may be fine, but the chart's beat would be half or double the felt beat.
2. **Windows.** Slide over beat-this beats, `window_beats` at a time (hop `hop_beats`). In each window:
   - `coverage`: share of beats with a grid line within `match_ms`;
   - `offset`: median distance from beat to nearest grid line;
   - `bpm_dev`: |local beat-this BPM / STRUM BPM at that level - 1|.
   A window disagrees on `bpm` when `bpm_dev > bpm_rel`, else on `phase` when `offset > phase_ms` or
   `coverage < min_coverage`. Windows with too few beats or a long gap are not judged.
3. **Spans.** `min_windows` or more consecutive disagreeing windows make one span (a single window is
   a fill or a tracker slip). Its score is the lowest window coverage in it.
4. **Meter.** Bars are counted from beat-this downbeats, in STRUM beats. The baseline is 4/4, or, when
   step 1 found double/half time, the most common bar length (the octave span already covers the
   whole song, and that length puts bar lines where beat-this hears them). A different bar length that
   holds for `meter_min_bars` bars becomes a time-signature change (n/4) and a `meter` span.

Field-level confidence for `song.tempo` is the share of all beat-this beats that agree with the grid.
"""

import bisect
import math
import statistics
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any

from t2.schema.analysis import ReviewSpan
from t2.schema.events import Beat, TempoChange, TempoMap, TimeSignature

DETECTOR = "t2.tempo.reconcile"
VERSION = "1"
TARGET = "song.tempo"
FLAG = "tempo_disagreement"
#: Second flag naming the kind of disagreement (documented in ADR-010).
KINDS = ("bpm", "phase", "octave", "meter")


@dataclass(frozen=True, slots=True)
class StrumGrid:
    """STRUM's tempo analysis: what its notes were snapped to."""

    tempo_bpm: float
    phase_offset_ms: float = 0.0
    #: (seconds, bpm) tempo segments; empty means one tempo for the whole song.
    tempo_events: tuple[tuple[float, float], ...] = ()
    source: str = "strum.analyze_audio"

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "StrumGrid":
        """From `strum_tempo()`'s dict (or the drums stage outputs)."""
        events = tuple((float(t), float(b)) for t, b in d.get("tempo_events") or ())
        return cls(
            tempo_bpm=float(d["tempo_bpm"]),
            phase_offset_ms=float(d.get("phase_offset_ms", 0.0)),
            tempo_events=events,
            source=str(d.get("source", "strum.analyze_audio")),
        )

    def segments(self) -> list[tuple[float, float]]:
        """Sorted (start seconds, bpm), the first starting at 0."""
        segs = sorted(self.tempo_events) or [(0.0, self.tempo_bpm)]
        if segs[0][0] > 0:
            segs.insert(0, (0.0, self.tempo_bpm))
        return [(t, b) for t, b in segs if b > 0]

    def bpm_at(self, t: float) -> float:
        segs = self.segments()
        i = max(bisect.bisect_right([s[0] for s in segs], t) - 1, 0)
        return segs[i][1]


@dataclass(frozen=True, slots=True)
class Thresholds:
    """The disagreement rule's numbers (ADR-010 gives the reason for each)."""

    match_ms: float = 70.0  # a beat agrees when a grid line is this close (mir_eval beat F window)
    phase_ms: float = 35.0  # median offset above this is a phase disagreement (half the window)
    min_coverage: float = 0.75  # share of agreeing beats below this is a disagreement
    bpm_rel: float = 0.03  # local BPM off by more than 3% after octave folding
    octave_tol: float = 0.08  # ratio within 8% of 2 or 1/2 counts as double/half time
    window_beats: int = 8
    hop_beats: int = 4
    min_beats: int = 6  # a window needs this many beats to be judged
    max_gap_s: float = 4.0  # a gap longer than this inside a window: not judged
    min_windows: int = 2  # consecutive disagreeing windows needed for a span
    meter_min_bars: int = 4  # a non-4/4 bar length must hold this many bars


DEFAULT = Thresholds()


@dataclass(slots=True)
class Reconciled:
    """Result of `reconcile_tempo`."""

    tempo_map: TempoMap
    review: list[ReviewSpan] = field(default_factory=list)
    confidence: float | None = None  # share of beat-this beats that agree with the grid
    stats: dict[str, Any] = field(default_factory=dict)


# -- grid ------------------------------------------------------------------------------------------


def grid_lines(grid: StrumGrid, end: float, level: float = 1.0) -> list[float]:
    """STRUM's beat grid from its phase to `end` (seconds), `level` lines per STRUM beat.

    Lines before the phase are included (the grid extends back to 0), so pickups can be judged.
    """
    segs = grid.segments()
    start = grid.phase_offset_ms / 1000.0
    period0 = 60.0 / segs[0][1] / level
    t = start - math.floor(start / period0) * period0  # first line at or after 0
    lines: list[float] = []
    while t <= end + 1e-9:
        lines.append(round(t, 6))
        t += 60.0 / grid.bpm_at(t) / level
    return lines


def _nearest_offset(t: float, lines: Sequence[float]) -> float:
    """Signed distance (s) from t to the nearest grid line."""
    i = bisect.bisect_left(lines, t)
    cands = [lines[j] for j in (i - 1, i) if 0 <= j < len(lines)]
    if not cands:
        return math.inf
    g = min(cands, key=lambda x: abs(t - x))
    return t - g


def metrical_level(beat_times: Sequence[float], grid: StrumGrid, tol: float) -> float:
    """2.0 when beat-this hears double STRUM's tempo, 0.5 for half, else 1.0."""
    if len(beat_times) < 3:
        return 1.0
    ibis = [b - a for a, b in pairwise(beat_times) if b > a]
    mid = beat_times[len(beat_times) // 2]
    ratio = (60.0 / grid.bpm_at(mid)) / statistics.median(ibis)  # >1: beat-this is faster
    for level in (2.0, 0.5):
        if abs(ratio / level - 1) <= tol:
            return level
    return 1.0


# -- meter -----------------------------------------------------------------------------------------


def _bar_lengths(beats: Sequence[Beat]) -> list[tuple[float, int]]:
    """(downbeat time, beats in that bar) for each complete bar."""
    idx = [i for i, b in enumerate(beats) if b.downbeat]
    return [(beats[i].time, j - i) for i, j in pairwise(idx)]


def time_signatures(
    beats: Sequence[Beat], level: float, start: float, th: Thresholds
) -> tuple[list[TimeSignature], list[tuple[float, float, int]]]:
    """Time signatures from beat-this downbeats, plus (start, end, n) runs off the baseline meter.

    A bar length counts once it holds for `meter_min_bars` bars; shorter deviations are ignored.
    Bar lengths are converted to STRUM beats when beat-this runs at double or half time.
    """
    bars = []
    for t, n in _bar_lengths(beats):
        n_strum = n / level
        bars.append(
            (t, int(n_strum) if abs(n_strum - round(n_strum)) < 1e-9 and n_strum >= 1 else n)
        )
    base = 4
    if level != 1.0 and bars:
        base = statistics.mode(n for _, n in bars)
    sigs = [TimeSignature(time=round(start, 4), numerator=base, denominator=4)]
    runs: list[tuple[float, float, int]] = []
    current = base
    i = 0
    while i < len(bars):
        j = i
        while j + 1 < len(bars) and bars[j + 1][1] == bars[i][1]:
            j += 1
        n, length = bars[i][1], j - i + 1
        if n != current and length >= th.meter_min_bars:
            sigs.append(TimeSignature(time=round(bars[i][0], 4), numerator=n, denominator=4))
            current = n
        if current != base and n == current:
            end = bars[j + 1][0] if j + 1 < len(bars) else bars[j][0] + 60.0 / 120 * n
            if runs and runs[-1][2] == n and abs(runs[-1][1] - bars[i][0]) < 1e-6:
                runs[-1] = (runs[-1][0], end, n)
            else:
                runs.append((bars[i][0], end, n))
        i = j + 1
    if len(sigs) > 1 and sigs[1].time <= sigs[0].time + 1e-6:
        sigs = sigs[1:]
    return sigs, runs


# -- windows ---------------------------------------------------------------------------------------


@dataclass(slots=True)
class _Window:
    i: int
    j: int  # exclusive
    start: float
    end: float
    coverage: float
    offset_ms: float
    bpm_bt: float
    bpm_grid: float
    kinds: tuple[str, ...]


def _judge(
    times: Sequence[float], lines: Sequence[float], grid: StrumGrid, level: float, th: Thresholds
):
    windows: list[_Window] = []
    n = len(times)
    if n < th.min_beats:
        return windows
    starts = list(range(0, max(n - th.window_beats, 0) + 1, th.hop_beats))
    if starts[-1] + th.window_beats < n:
        starts.append(n - th.window_beats)
    for i in starts:
        w = times[i : i + th.window_beats]
        if len(w) < th.min_beats:
            continue
        ibis = [b - a for a, b in pairwise(w)]
        if max(ibis) > th.max_gap_s or min(ibis) <= 0:
            continue
        offs = [abs(_nearest_offset(t, lines)) * 1000.0 for t in w]
        coverage = sum(o <= th.match_ms for o in offs) / len(offs)
        offset_ms = statistics.median(offs)
        bpm_bt = 60.0 / statistics.median(ibis)
        bpm_grid = grid.bpm_at((w[0] + w[-1]) / 2) * level
        kinds: tuple[str, ...] = ()
        if abs(bpm_bt / bpm_grid - 1) > th.bpm_rel:
            kinds = ("bpm",)
        elif offset_ms > th.phase_ms or coverage < th.min_coverage:
            kinds = ("phase",)
        windows.append(
            _Window(i, i + len(w), w[0], w[-1], coverage, offset_ms, bpm_bt, bpm_grid, kinds)
        )
    return windows


def _runs(windows: list[_Window], th: Thresholds) -> list[list[_Window]]:
    """Consecutive (overlapping or touching) disagreeing windows, at least `min_windows` long."""
    runs: list[list[_Window]] = []
    cur: list[_Window] = []
    for w in windows:
        if w.kinds and cur and w.i <= cur[-1].j:
            cur.append(w)
            continue
        if len(cur) >= th.min_windows:
            runs.append(cur)
        cur = [w] if w.kinds else []
    if len(cur) >= th.min_windows:
        runs.append(cur)
    return runs


def _span(run: list[_Window], who: str = "beat-this") -> ReviewSpan:
    kinds = sorted({k for w in run for k in w.kinds})
    worst = min(run, key=lambda w: w.coverage)
    msg = (
        f"{who} vs STRUM grid: {', '.join(kinds)}; worst window {worst.start:.1f}-{worst.end:.1f}s "
        f"coverage {worst.coverage:.0%}, median offset {worst.offset_ms:.0f} ms, "
        f"{who} {worst.bpm_bt:.1f} BPM vs grid {worst.bpm_grid:.1f}"
    )
    return ReviewSpan(
        target=TARGET,
        start=round(run[0].start, 3),
        end=round(run[-1].end, 3),
        detector=DETECTOR,
        score=round(min(w.coverage for w in run), 3),
        flags=(FLAG, *kinds),
        message=msg,
    )


def _octave_span(times: Sequence[float], grid: StrumGrid, level: float, who: str = "beat-this"):
    """Whole-song `octave` span: the tracker is at double or half STRUM's tempo."""
    bt_bpm = round(grid.tempo_bpm * level, 1)
    return ReviewSpan(
        target=TARGET,
        start=round(times[0], 3),
        end=round(times[-1], 3),
        detector=DETECTOR,
        score=0.5,
        flags=(FLAG, "octave"),
        message=(
            f"{who} hears {bt_bpm} BPM, STRUM's grid is {grid.tempo_bpm:.1f} BPM "
            f"({'double' if level > 1 else 'half'} time); check which the chart should use"
        ),
    )


def _meter_spans(sigs: Sequence[TimeSignature], runs: Sequence[tuple[float, float, int]]):
    return [
        ReviewSpan(
            target=TARGET,
            start=round(s, 3),
            end=round(e, 3),
            detector=DETECTOR,
            score=None,
            flags=(FLAG, "meter"),
            message=f"beat-this downbeats give {n} beats per bar against {sigs[0].numerator}/4",
        )
        for s, e, n in runs
    ]


# -- entry point -----------------------------------------------------------------------------------


def beats_from_times(times: Iterable[float], downbeats: Iterable[float] = ()) -> list[Beat]:
    """Build `Beat`s from beat-this's two arrays (downbeats are a subset of beats, matched to 1 ms)."""
    down = sorted(downbeats)
    out = []
    for t in sorted(times):
        i = bisect.bisect_left(down, t - 0.001)
        out.append(Beat(time=float(t), downbeat=i < len(down) and abs(down[i] - t) <= 0.001))
    return out


def reconcile_tempo(
    strum_grid: StrumGrid | dict[str, Any],
    beat_this: Sequence[Beat],
    *,
    duration: float | None = None,
    thresholds: Thresholds = DEFAULT,
) -> Reconciled:
    """Cross-check STRUM's grid against beat-this; return the tempo map and disagreement spans.

    The map keeps STRUM's tempo segments (its notes were snapped to them); `tempos[0]` sits on STRUM's
    first grid beat (its phase), so T17 can anchor bar 1 there. `beats` are beat-this's beats. Time
    signatures come from beat-this downbeats (4/4 unless another bar length holds). With no beat-this
    beats the map is STRUM's alone, with no spans and `confidence=None`.
    """
    grid = strum_grid if isinstance(strum_grid, StrumGrid) else StrumGrid.from_dict(strum_grid)
    th = thresholds
    beats = sorted(beat_this, key=lambda b: b.time)
    times = [b.time for b in beats]
    end = max([duration or 0.0, *(times[-1:] or [0.0])]) + 1.0
    phase_s = grid.phase_offset_ms / 1000.0
    tempos = [TempoChange(time=round(phase_s, 4), bpm=round(grid.segments()[0][1], 3))]
    tempos += [TempoChange(time=round(t, 4), bpm=round(b, 3)) for t, b in grid.segments()[1:]]

    stats: dict[str, Any] = {
        "strum_bpm": grid.tempo_bpm,
        "strum_phase_ms": grid.phase_offset_ms,
        "strum_source": grid.source,
        "beat_this_beats": len(beats),
        "thresholds": {k: getattr(th, k) for k in th.__slots__},
        "version": VERSION,
    }
    if len(beats) < th.min_beats:
        stats["note"] = "too few beat-this beats; not cross-checked"
        tm = TempoMap(
            tempos=tempos, time_signatures=[TimeSignature(round(phase_s, 4), 4, 4)], beats=beats
        )
        return Reconciled(tm, [], None, stats)

    level = metrical_level(times, grid, th.octave_tol)
    lines = grid_lines(grid, end, level=max(level, 1.0))
    windows = _judge(times, lines, grid, level, th)
    review = [_span(r) for r in _runs(windows, th)]

    agree = sum(abs(_nearest_offset(t, lines)) * 1000.0 <= th.match_ms for t in times)
    confidence = round(agree / len(times), 3)
    if level != 1.0:
        review.insert(0, _octave_span(times, grid, level))

    sigs, meter_runs = time_signatures(beats, level, phase_s, th)
    review += _meter_spans(sigs, meter_runs)
    review.sort(key=lambda r: (r.start, r.flags))
    stats.update(
        level=level,
        windows=len(windows),
        windows_disagreeing=sum(bool(w.kinds) for w in windows),
        spans=len(review),
    )
    return Reconciled(
        TempoMap(tempos=tempos, time_signatures=sigs, beats=beats), review, confidence, stats
    )


def check_map(
    tm: TempoMap,
    strum_grid: StrumGrid | dict[str, Any],
    *,
    thresholds: Thresholds = DEFAULT,
) -> list[ReviewSpan]:
    """Checker for a beat-derived map (D1): the map's beat lines against STRUM's grid.

    The same window judge as `reconcile_tempo`, with the roles swapped: the map's beat lines
    (`beatmap.map_beat_lines`, from the map's first beat) are the candidate and STRUM's grid is the
    second opinion. Flag `tempo_disagreement`, kinds `bpm`, `phase`, `octave`, `meter` as before.
    With no beats on the map there is nothing to judge and the result is empty.
    """
    from t2.tempo.beatmap import map_beat_lines  # beatmap imports this module

    grid = strum_grid if isinstance(strum_grid, StrumGrid) else StrumGrid.from_dict(strum_grid)
    th = thresholds
    if not tm.beats or not tm.tempos:
        return []
    start = min(b.time for b in tm.beats)
    end = max(b.time for b in tm.beats)
    times = [t for t in map_beat_lines(tm, end) if t >= start - 1e-6]
    if len(times) < th.min_beats:
        return []
    level = metrical_level(times, grid, th.octave_tol)
    lines = grid_lines(grid, end + 1.0, level=max(level, 1.0))
    review = [_span(r, "map") for r in _runs(_judge(times, lines, grid, level, th), th)]
    if level != 1.0:
        review.insert(0, _octave_span(times, grid, level, "the map"))
    sigs, meter_runs = time_signatures(tm.beats, level, start, th)
    review += _meter_spans(sigs, meter_runs)
    review.sort(key=lambda r: (r.start, r.flags))
    return review
