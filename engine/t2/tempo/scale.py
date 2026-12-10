"""Tempo halve/double override and note re-gridding (R21a; follow-ups D5).

Why: a tempo tracker sometimes lands an octave off (80 instead of 160 BPM). The cure is to scale the
tempo map by 2 or 0.5 while every note keeps its time in seconds. Seconds stay fixed, BPM changes, so
the tick positions change: at x2 a note is twice as many beats from the start, at x0.5 half as many.

Two entry points share one core:

- `regrid_chart(chart, factor, ranges)`: a `Chart` with ticks (S2's parse, T17's write) in, a new
  `Chart` out. Tempo events, time signatures, notes, hits, lyrics, spans, text events and sections all
  get new ticks. R21 reuses this function.
- `scale_analysis(af, factor, ranges, version)`: an `analysis.json` model. Its times are seconds with no
  ticks, so only `song.tempo` changes (BPMs, beats), and the field is marked `source: override`.

A scale applies to the whole song (`ranges=()`, `factor` set) or to time ranges in seconds, one factor
each (`ScaleRange`). Outside every range the tempo is untouched. Ranges must not overlap.

Tick maths: a uniform segment [a, b) of old ticks with factor f maps t to new_a + round((t - a) * f),
where `new_a` is the new tick of the segment start. For x2 this is exact. For x0.5 an odd tick lands
on a half tick and is rounded (half up); `ScaleReport.rounded` counts these and `max_time_error_s`
is the largest resulting shift in seconds (at most half a new tick). x2 then x0.5 restores the
original exactly because every x2 tick is even.
"""

from __future__ import annotations

import bisect
import copy
import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from t2.schema.analysis import AnalysisFile
from t2.schema.events import Beat, Chart, Section, TempoChange, TempoMap, Track

ALLOWED_FACTORS = (0.5, 2.0)
DETECTOR = "override.tempo_scale"


def check_factor(factor: float) -> float:
    """The factor as a float, or ValueError unless it is 0.5 or 2."""
    f = float(factor)
    if f not in ALLOWED_FACTORS:
        raise ValueError(f"tempo scale must be 0.5 or 2, got {factor!r}")
    return f


@dataclass(frozen=True, slots=True)
class ScaleRange:
    """Scale the tempo between two chart times (seconds from tick 0). `end=None` runs to the end."""

    start: float
    end: float | None
    factor: float

    def __post_init__(self) -> None:
        check_factor(self.factor)
        if self.start < 0 or (self.end is not None and self.end <= self.start):
            raise ValueError(f"bad scale range {self.start}..{self.end}")


@dataclass(slots=True)
class ScaleReport:
    events_moved: int = 0  # tick-bearing events given a new tick
    rounded: int = 0  # events whose new tick was a half tick that got rounded
    max_time_error_s: float = 0.0  # largest |new time - old time| over moved events
    tempo_events_before: int = 0
    tempo_events_after: int = 0


def _plan(ranges: Sequence[ScaleRange], factor: float | None) -> list[ScaleRange]:
    if factor is not None:
        if ranges:
            raise ValueError("give a whole-song factor or ranges, not both")
        return [ScaleRange(0.0, None, check_factor(factor))]
    rs = sorted(ranges, key=lambda r: r.start)
    for a, b in itertools.pairwise(rs):
        if a.end is None or a.end > b.start:
            raise ValueError(f"scale ranges overlap: {a} and {b}")
    return rs


def _half_up(x: Fraction) -> int:
    return math.floor(x + Fraction(1, 2))


class _TickMap:
    """Old tick -> new tick for a list of (old_start, factor) segments (factor 1 where unscaled)."""

    def __init__(self, breaks: list[tuple[int, Fraction]]):
        self.old = [b for b, _ in breaks]
        self.f = [f for _, f in breaks]
        self.new = [0]
        for i in range(1, len(breaks)):
            self.new.append(
                self.new[-1] + _half_up((self.old[i] - self.old[i - 1]) * self.f[i - 1])
            )

    def exact(self, tick: int) -> Fraction:
        i = max(bisect.bisect_right(self.old, tick) - 1, 0)
        return self.new[i] + (tick - self.old[i]) * self.f[i]

    def __call__(self, tick: int) -> int:
        return _half_up(self.exact(tick))

    def factor_at(self, tick: int) -> Fraction:
        return self.f[max(bisect.bisect_right(self.old, tick) - 1, 0)]


def _breaks(old: TempoMap, plan: list[ScaleRange]) -> list[tuple[int, Fraction]]:
    """Segment starts in old ticks, each with its factor; merges neighbours with the same factor."""
    pts: list[tuple[int, Fraction]] = [(0, Fraction(1))]
    for r in plan:
        pts.append((old.tick_at(r.start), Fraction(r.factor)))
        if r.end is not None:
            pts.append((old.tick_at(r.end), Fraction(1)))
    out: list[tuple[int, Fraction]] = []
    for tick, f in pts:
        if out and out[-1][0] == tick:
            out[-1] = (tick, f)  # a later break at the same tick wins (zero-length segment)
        elif not out or out[-1][1] != f:
            out.append((tick, f))
    return out


def regrid_chart(
    chart: Chart,
    factor: float | None = None,
    ranges: Sequence[ScaleRange] = (),
    *,
    report: ScaleReport | None = None,
) -> Chart:
    """A copy of `chart` with its tempo map scaled and every tick re-gridded; seconds are unchanged.

    `factor` (0.5 or 2) scales the whole song; `ranges` scales only those time ranges. Every
    `TempoChange.bpm` inside a scaled stretch is multiplied by the factor; where a range starts or ends
    an event is added carrying the BPM in force there. The chart's `resolution` is kept.
    """
    plan = _plan(ranges, factor)
    rep = report if report is not None else ScaleReport()
    old = chart.tempo
    if not old.resolution:
        raise ValueError("regrid_chart needs chart.tempo.resolution")
    out = copy.deepcopy(chart)
    tm = _TickMap(_breaks(old, plan))

    changes = _tempo_changes(old)
    rep.tempo_events_before = len(old.tempos)
    deduped = _scaled_tempos(old, changes, tm)
    out.tempo.tempos = deduped
    rep.tempo_events_after = len(deduped)
    new_secs_map = TempoMap(tempos=deduped, resolution=old.resolution)

    def move(tick: int | None, time: float | None) -> int | None:
        if tick is None:
            return None
        n = tm(tick)
        rep.events_moved += 1
        if tm.exact(tick).denominator != 1:
            rep.rounded += 1
        if time is not None:
            rep.max_time_error_s = max(rep.max_time_error_s, abs(new_secs_map.seconds_at(n) - time))
        return n

    _move_events(out, move)
    out.tempo.beats = rescale_beats(out.tempo.beats, plan)
    return out


def _tempo_changes(old: TempoMap) -> list[TempoChange]:
    """`old.tempos` sorted by tick, starting at tick 0."""
    changes = sorted(old.tempos, key=lambda c: c.tick if c.tick is not None else -1)
    if any(c.tick is None for c in changes):
        raise ValueError("every TempoChange needs a tick to re-grid a chart")
    if not changes or changes[0].tick != 0:
        changes.insert(0, TempoChange(time=0.0, bpm=120.0, tick=0))  # the implicit default
    return changes


def _scaled_tempos(old: TempoMap, changes: list[TempoChange], tm: _TickMap) -> list[TempoChange]:
    """Tempo events with the BPM scaled by the factor in force, plus events at segment boundaries."""
    new_changes: list[TempoChange] = []

    def bpm_at(tick: int) -> float:
        i = max(bisect.bisect_right([c.tick for c in changes], tick) - 1, 0)
        return changes[i].bpm

    have = {c.tick for c in changes}
    for c in changes:
        f = float(tm.factor_at(c.tick))
        new_changes.append(TempoChange(time=c.time, bpm=_clean(c.bpm * f), tick=tm(c.tick)))
    # a range start or end adds an event with the BPM in force there, unless it repeats the BPM before
    extra = []
    for t in (t for t in tm.old if t > 0 and t not in have):
        f = float(tm.factor_at(t))
        extra.append(TempoChange(time=old.seconds_at(t), bpm=_clean(bpm_at(t) * f), tick=tm(t)))
    # an event on a range edge that repeats the BPM before it changes nothing: drop it (this is also
    # what lets a range scale undone by the opposite range give back the original events)
    edges = {tm(t) for t in tm.old if t > 0}
    deduped: list[TempoChange] = []
    for c in sorted(new_changes + extra, key=lambda c: c.tick):
        if c.tick in edges and deduped and deduped[-1].bpm == c.bpm:
            continue
        deduped.append(c)
    return deduped


def _move_events(out: Chart, move: Callable[[int | None, float | None], int | None]) -> None:
    """Give every tick-bearing event of `out` its new tick (`move(old tick, time in seconds)`)."""
    for ts in out.tempo.time_signatures:
        ts.tick = move(ts.tick, ts.time)
    for sec in out.sections:
        sec.tick = move(sec.tick, sec.start)
    for ev in out.events:
        ev.tick = move(ev.tick, ev.time)
    for tr in out.tracks:
        _move_track(tr, move)


def _move_track(tr: Track, move: Callable[[int | None, float | None], int | None]) -> None:
    for n in tr.notes:
        n.tick = move(n.tick, n.onset)
        n.tick_end = move(n.tick_end, n.offset)
    for h in tr.hits:
        h.tick = move(h.tick, h.time)
    for ly in tr.lyrics:
        ly.tick = move(ly.tick, ly.time)
    for sp in tr.spans:
        sp.tick = move(sp.tick, sp.start)
        sp.tick_end = move(sp.tick_end, sp.end)
    for te in tr.text_events:
        te.tick = move(te.tick, te.time)


def _clean(bpm: float) -> float:
    return round(bpm, 9)


def rescale_beats(beats: Sequence[Beat], plan: Sequence[ScaleRange]) -> list[Beat]:
    """Beats after a scale: x2 adds a midpoint between neighbouring beats inside the range, x0.5 keeps
    every other beat (always keeping downbeats). Midpoint beats carry no confidence."""
    out = list(beats)
    for r in plan:
        end = math.inf if r.end is None else r.end
        inside = [i for i, b in enumerate(out) if r.start <= b.time < end]
        if not inside:
            continue
        lo, hi = inside[0], inside[-1]
        seg = out[lo : hi + 1]
        if r.factor == 2.0:
            new: list[Beat] = []
            for a, b in itertools.pairwise(seg):
                new += [a, Beat(time=round((a.time + b.time) / 2, 6), downbeat=False)]
            new.append(seg[-1])
        else:
            new = [b for k, b in enumerate(seg) if k % 2 == 0 or b.downbeat]
        out[lo : hi + 1] = new
    return out


# -- analysis.json -------------------------------------------------------------------------------


def scale_tempo_map(
    tm: TempoMap, factor: float | None = None, ranges: Sequence[ScaleRange] = ()
) -> TempoMap:
    """A seconds-only tempo map (no ticks, as a detector writes it) with BPMs scaled.

    Used on `analysis.json`, where notes are in seconds and need no change.
    """
    plan = _plan(ranges, factor)
    out = copy.deepcopy(tm)

    def f_at(t: float) -> float:
        for r in plan:
            if r.start <= t and (r.end is None or t < r.end):
                return r.factor
        return 1.0

    src = sorted(tm.tempos, key=lambda c: c.time)
    if not src:
        return out
    bpm_of = [c.bpm for c in src]
    times = [c.time for c in src]
    new: dict[float, float] = {}
    for c in src:
        new[c.time] = _clean(c.bpm * f_at(c.time))
    for r in plan:
        for t in (r.start, r.end):
            if t is None or t in new or t <= times[0]:
                continue
            i = bisect.bisect_right(times, t) - 1
            new[t] = _clean(bpm_of[i] * f_at(t))
    out.tempos = []
    for t in sorted(new):
        if out.tempos and out.tempos[-1].bpm == new[t] and t not in times:
            continue
        out.tempos.append(TempoChange(time=t, bpm=new[t], tick=None))
    out.beats = rescale_beats(out.beats, plan)
    return out


def scale_analysis(
    af: AnalysisFile,
    factor: float | None = None,
    ranges: Sequence[ScaleRange] = (),
    *,
    version: str = "",
) -> dict[str, Any]:
    """Scale `song.tempo` in place and mark it `source: override`. Returns what changed.

    Notes in an analysis file are in seconds, so they do not move. Review spans on `song.tempo` and
    the per-part `tempo_bpm` settings still describe the detector's original grid.
    """
    field_ = af.song.tempo
    if field_.status != "ok" or field_.value is None:
        raise ValueError(f"song.tempo is {field_.status}; nothing to scale")
    plan = _plan(ranges, factor)
    before = [c.bpm for c in field_.value.tempos]
    field_.value = scale_tempo_map(field_.value, factor, ranges)
    by = field_.by
    history = list(by.settings.get("tempo_scale", {}).get("steps", []))
    history.append(
        {
            "factor": factor,
            "ranges": [{"start": r.start, "end": r.end, "factor": r.factor} for r in ranges],
        }
    )
    prior = by.settings.get("tempo_scale", {}).get("detected_by") or {
        "detector": by.detector,
        "version": by.version,
        "source": by.source,
    }
    by.detector = DETECTOR
    by.source = "override"
    by.version = version
    by.settings = {
        **by.settings,
        "tempo_scale": {"steps": history, "detected_by": prior},
    }
    field_.confidence = None  # the detector's confidence no longer describes this map
    return {
        "bpm_before": before,
        "bpm_after": [c.bpm for c in field_.value.tempos],
        "ranges": [{"start": r.start, "end": r.end, "factor": r.factor} for r in plan],
    }


def resolve_section(sections: Sequence[Section], name: str) -> tuple[float, float | None]:
    """(start, end) in seconds of the first section called `name` (case-insensitive)."""
    ordered = sorted(sections, key=lambda s: s.start)
    for i, s in enumerate(ordered):
        if s.name.strip().lower() == name.strip().lower():
            end = (
                s.end
                if s.end is not None
                else (ordered[i + 1].start if i + 1 < len(ordered) else None)
            )
            return s.start, end
    raise ValueError(f"no section named {name!r}")
