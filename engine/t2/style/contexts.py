"""S4b: the rule vocabulary (`t2.style.rules.VOCAB`) computed on the event model, one context per opportunity.

`contexts(chart)` returns `{(part, difficulty, scope): [(time_s, context), ...]}`; song scope is keyed
`("song", "none", "song")`. A context holds only the names that make sense for its part, so a rule pointed
at a part that lacks a name fails loudly (NameError) and never passes silently.

Choices the VOCAB text leaves open (S4b):
- `between_timekeeping`: a steady cymbal pattern is two or more equal gaps (within 1/64 note) of at most a
  quarter note between consecutive cymbal onsets; an onset strictly inside such a gap is "between".
- `hands_in_{20,40,60}ms`: hand gems of this onset and of every later onset starting within the window.
- `raw_len_beats` is the shortest written length at the onset (the rule it serves is a minimum).
"""

from __future__ import annotations

import bisect
import itertools
import math
from typing import Any

from t2.charts.midi_notes import sustain_ticks
from t2.schema.events import Chart, NoteFlag, SpanKind, Track
from t2.style.features import (
    _LANE_LETTER,
    FRET_PARTS,
    VOCAL_PARTS,
    Ctx,
    Onset,
    grid_codes,
    make_ctx,
    track_onsets,
)

INF = math.inf
GRID = ("4th", "8th", "16th", "32nd", "triplet", "other")
_DRUM_LETTER = {0: "K", 1: "R", 2: "Y", 3: "B", 4: "G", 5: "O"}
HAND_WINDOWS_MS = (20, 40, 60)
_PHRASE_KINDS = {
    SpanKind.STAR_POWER: "star_power",
    SpanKind.SOLO: "solo",
    SpanKind.FILL: "fill",
    SpanKind.ROLL: "roll",
    SpanKind.SWELL: "swell",
    SpanKind.PHRASE: "vocal_phrase",
}
_FORCE_HOPO = {NoteFlag.FORCE_HOPO, NoteFlag.FORCE_FLIP}
Context = dict[str, Any]
Opportunities = list[tuple[float, Context]]


def measure_pos(tick: int, ts: list[tuple[int, int]]) -> float:
    """Position of `tick` in measures from tick 0; `ts` is (tick, measure length) sorted, first at 0."""
    done = 0.0
    for i, (start, length) in enumerate(ts):
        end = ts[i + 1][0] if i + 1 < len(ts) else None
        if end is None or tick < end:
            return done + (tick - start) / length
        done += (end - start) / length
    return done


def runs(ticks: list[int], step: float, tol: float) -> list[int]:
    """Length of the run of exactly-`step` spacing ending at each tick (1 when not in a run)."""
    out: list[int] = []
    for i, t in enumerate(ticks):
        out.append(out[-1] + 1 if i and abs(t - ticks[i - 1] - step) <= tol else 1)
    return out


def steady_gaps(ticks: list[int], res: int) -> list[tuple[int, int]]:
    """(start, end) cymbal gaps that belong to a steady time-keeping pattern (module docstring)."""
    gaps = [b - a for a, b in itertools.pairwise(ticks)]
    tol = res / 16
    out = []
    for i, g in enumerate(gaps):
        near = gaps[max(i - 1, 0) : i] + gaps[i + 1 : i + 2]
        if g <= res + tol and any(abs(g - x) <= tol for x in near):
            out.append((ticks[i], ticks[i + 1]))
    return out


def _common(part: str, diff: str, ctx: Ctx, fmt: str) -> Context:
    return {
        "part": part,
        "difficulty": diff,
        "song_bpm": ctx.bpm_median,
        "source_format": fmt,
    }


class _Track:
    """One track's onsets with the timing values every onset context shares."""

    def __init__(self, track: Track, ctx: Ctx):
        self.track, self.ctx = track, ctx
        self.on: list[Onset] = track_onsets(track)
        self.ticks = [o.tick for o in self.on]

    def timing(self, tempos: list[tuple[int, float]]) -> list[Context]:
        on, res = self.on, self.ctx.res
        if not on:
            return []
        codes = grid_codes(_array(self.ticks), res)
        eighths = runs(self.ticks, res / 2, res * 0.006)
        tempo_ticks = [t for t, _ in tempos]
        out = []
        for i, o in enumerate(on):
            prev = on[i - 1] if i else None
            nxt = on[i + 1] if i + 1 < len(on) else None
            k = max(0, bisect.bisect_right(tempo_ticks, o.tick) - 1)
            out.append(
                {
                    "t_s": o.time,
                    "bpm": tempos[k][1] if tempos else 120.0,
                    "has_prev": prev is not None,
                    "has_next": nxt is not None,
                    "ioi_prev_beats": (o.tick - prev.tick) / res if prev else INF,
                    "ioi_next_beats": (nxt.tick - o.tick) / res if nxt else INF,
                    "ioi_prev_ms": (o.time - prev.time) * 1000 if prev else INF,
                    "on_quarter": bool(codes[i] == 0),
                    "grid": GRID[codes[i]],
                    "eighth_run": eighths[i],
                }
            )
        return out


def _array(values: list[int]):
    import numpy as np

    return np.asarray(values)


def _fret_onsets(t: _Track, base: list[Context]) -> list[Context]:
    ctx, on, res = t.ctx, t.on, t.ctx.res
    cutoff_of = t.track
    gems: dict[int, list] = {}
    for n in t.track.notes:
        if n.tick is not None:
            gems.setdefault(n.tick, []).append(n)
    lanes = [frozenset(_LANE_LETTER.get(x, "?") for x in o.lanes) for o in on]
    held: list[tuple[int, bool]] = []  # (end tick, is open) of earlier sustains still sounding
    last_end: float = -INF  # latest end of an earlier non-open sustain that is over
    out = []
    for i, o in enumerate(on):
        here = gems[o.tick]
        nxt = on[i + 1] if i + 1 < len(on) else None
        lens = [(n.tick_end - n.tick) / res for n in here if n.tick_end is not None]
        sus = o.sus
        for end, is_open in held:
            if end <= o.tick and not is_open:
                last_end = max(last_end, end)
        held = [(e, op) for e, op in held if e > o.tick]
        flags = {f for n in here for f in n.flags}
        c = base[i]
        c.update(
            lanes=lanes[i],
            prev_lanes=lanes[i - 1] if i else frozenset(),
            chord_size=len(lanes[i]),
            prev_chord_size=len(lanes[i - 1]) if i else 0,
            kind=o.kind,
            forced_hopo=o.kind == "hopo" and bool(flags & _FORCE_HOPO),
            sustain_beats=sus / res,
            sustain_ms=float(ctx.anchors.sec(o.tick + sus) - ctx.anchors.sec(o.tick)) * 1000
            if sus
            else 0.0,
            raw_len_beats=min(lens, default=0.0),
            chord_len_spread_beats=max(lens) - min(lens) if lens else 0.0,
            gap_after_sustain_beats=(nxt.tick - (o.tick + sus)) / res if nxt else INF,
            overlaps_next=bool(nxt and o.tick + sus > nxt.tick),
            held_gems=len(here) + len(held),
            ms_since_sustain_end=(o.time - float(ctx.anchors.sec(last_end))) * 1000
            if last_end > -INF
            else INF,
            prev_open_mismatch=bool(i) and (("open" in lanes[i]) != ("open" in lanes[i - 1])),
            next_open_hopo_or_tap=bool(
                nxt
                and ("open" in lanes[i + 1] or nxt.kind in ("hopo", "tap"))
                and nxt.tick < o.tick + sus
            ),
        )
        for n in here:
            if n.tick_end is not None and sustain_ticks(n, cutoff_of):
                held.append((n.tick_end, n.lane is not None and _LANE_LETTER.get(n.lane) == "open"))
        out.append(c)
    return out


def _drum_onsets_ctx(t: _Track, base: list[Context]) -> list[Context]:
    ctx, on, res = t.ctx, t.on, t.ctx.res
    cym_ticks = [o.tick for o in on if o.cymbals]
    cym_run = dict(zip(cym_ticks, runs(cym_ticks, res / 2, res * 0.006), strict=True))
    steady = steady_gaps(cym_ticks, res)
    starts = [a for a, _ in steady]
    fills = [s for s in t.track.spans if s.kind == SpanKind.FILL and s.tick is not None]
    measure = [math.floor(measure_pos(o.tick, ctx.ts) + 1e-6) for o in on]
    kicks: dict[int, int] = {}
    for o, m in zip(on, measure, strict=True):
        kicks[m] = kicks.get(m, 0) + (0 in o.lanes)
    out = []
    for i, o in enumerate(on):
        letters = frozenset(
            _DRUM_LETTER.get(x, "?") + ("c" if x in o.cymbals else "") for x in o.lanes
        )
        k = bisect.bisect_right(starts, o.tick) - 1
        c = base[i]
        hands = sum(x != 0 for x in o.lanes)
        c.update(
            lanes=letters,
            prev_lanes=out[-1]["lanes"] if out else frozenset(),
            prev_open_mismatch=False,
            kick=0 in o.lanes,
            double_kick=o.double_kick,
            hands=hands,
            toms=sum(x in (2, 3, 4) and x not in o.cymbals for x in o.lanes),
            in_fill=any(f.tick <= o.tick <= f.tick_end for f in fills),
            kicks_in_measure=kicks[measure[i]],
            cymbal_eighth_run=cym_run.get(o.tick, 0),
            between_timekeeping=k >= 0 and steady[k][0] < o.tick < steady[k][1],
            has_cymbal=bool(o.cymbals),
        )
        for w in HAND_WINDOWS_MS:
            total, j = hands, i + 1
            while j < len(on) and (on[j].time - o.time) * 1000 <= w:
                total += sum(x != 0 for x in on[j].lanes)
                j += 1
            c[f"hands_in_{w}ms"] = total
        out.append(c)
    return out


def _vocal_onsets(track: Track, ctx: Ctx, base_common: Context) -> Opportunities:
    notes = sorted((n for n in track.notes if n.tick is not None), key=lambda n: n.tick)
    lyrics = {x.tick: x.text for x in track.lyrics if x.tick is not None}
    firsts = set()
    ticks = [n.tick for n in notes]
    for s in track.spans:
        if s.kind == SpanKind.PHRASE and s.tick is not None:
            i = bisect.bisect_left(ticks, s.tick)
            if i < len(ticks) and ticks[i] < s.tick_end:
                firsts.add(ticks[i])
    out = []
    for i, n in enumerate(notes):
        nxt = notes[i + 1] if i + 1 < len(notes) else None
        pitched = n.pitch is not None and NoteFlag.PITCHLESS not in n.flags
        out.append(
            (
                n.onset,
                {
                    **base_common,
                    "pitch": n.pitch if n.pitch is not None else -1,
                    "pitched": pitched,
                    "has_next": nxt is not None,
                    "gap_after_note_ms": (nxt.onset - n.offset) * 1000 if nxt else INF,
                    # a note with no lyric cannot be judged on its capital letter
                    "phrase_start": n.tick in firsts and n.tick in lyrics,
                    "lyric": lyrics.get(n.tick, ""),
                },
            )
        )
    return out


def _phrases(track: Track, t: _Track, common: Context, last_tick: int) -> Opportunities:
    ctx, res = t.ctx, t.ctx.res
    spans = [
        s
        for s in track.spans
        if s.kind in _PHRASE_KINDS and s.tick is not None and s.tick_end is not None
    ]
    by: dict[SpanKind, list] = {}
    for s in spans:
        by.setdefault(s.kind, []).append(s)
    fills, sps = by.get(SpanKind.FILL, []), by.get(SpanKind.STAR_POWER, [])
    lanes = by.get(SpanKind.ROLL, []) + by.get(SpanKind.SWELL, [])
    solos = by.get(SpanKind.SOLO, [])
    ticks = t.ticks
    tickset = set(ticks)

    def overlap(a, b) -> bool:
        return a.tick < b.tick_end and b.tick < a.tick_end

    out = []
    for s in spans:
        out.append(
            (
                s.start,
                {
                    **common,
                    "kind": _PHRASE_KINDS[s.kind],
                    "len_beats": (s.tick_end - s.tick) / res,
                    "n_notes_in": bisect.bisect_left(ticks, s.tick_end)
                    - bisect.bisect_left(ticks, s.tick),
                    "overlaps_same_kind": any(o is not s and overlap(s, o) for o in by[s.kind]),
                    "touches_fill": any(
                        f.tick <= s.tick_end and s.tick <= f.tick_end for f in fills
                    ),
                    "overlaps_roll": any(overlap(s, r) for r in lanes),
                    "in_drum_solo": track.part == "drums" and any(overlap(s, x) for x in solos),
                    "measures_to_end": measure_pos(last_tick, ctx.ts) - measure_pos(s.tick, ctx.ts),
                    "n_sp_in": sum(s.tick <= p.tick < s.tick_end for p in sps),
                    "fill_end_on_onset": s.tick_end in tickset,
                },
            )
        )
    return out


def _signature(on: list[Onset]) -> list[tuple]:
    return [(o.tick, o.lanes, o.sus, o.kind, o.cymbals, o.double_kick) for o in on]


def _track_context(t: _Track, common: Context, expert: _Track | None) -> Context:
    drums = t.track.part == "drums"
    letter = _DRUM_LETTER if drums else _LANE_LETTER
    used = frozenset(letter.get(x, "?") for o in t.on for x in o.lanes)
    kinds = [s.kind for s in t.track.spans]
    return {
        **common,
        "lanes_used": used,
        "expert_lanes_used": frozenset(letter.get(x, "?") for o in expert.on for x in o.lanes)
        if expert
        else frozenset(),
        "n_onsets": len(t.on),
        "identical_to_expert": bool(expert) and _signature(t.on) == _signature(expert.on),
        "has_expert": expert is not None,
        "n_sp_phrases": kinds.count(SpanKind.STAR_POWER),
        "n_fills": kinds.count(SpanKind.FILL),
        "span_s": t.on[-1].time - t.on[0].time,
    }


def _song_context(chart: Chart, ctx: Ctx, fmt: str) -> Context | None:
    firsts, lasts = [], []
    for tr in chart.tracks:
        times = [n.onset for n in tr.notes] + [h.time for h in tr.hits]
        if times:
            firsts.append(min(times))
            lasts.append(max(times))
    if not firsts:
        return None
    ends = sorted(
        e.time
        for e in chart.events
        if e.text.strip().strip("[]").strip().strip('"').lower() == "end"
    )
    tempos, ts = chart.tempo.tempos, chart.tempo.time_signatures
    misaligned = 0
    prev_tick, length = 0, ctx.res * 4
    for s in sorted(ts, key=lambda s: s.tick or 0):
        if ((s.tick or 0) - prev_tick) % length:
            misaligned += 1
        prev_tick = s.tick or 0
        length = max(1, ctx.res * 4 * s.numerator // max(s.denominator, 1))
    return {
        **_common("song", "none", ctx, fmt),
        "n_end_events": len(ends),
        "end_before_last_note": bool(ends) and ends[0] < max(lasts),
        "n_sections": len(chart.sections),
        "default_tempo_only": len(tempos) <= 1
        and all(abs(c.bpm - 120.0) < 1e-6 for c in tempos)
        and len(ts) <= 1
        and all((s.numerator, s.denominator) == (4, 4) for s in ts),
        "misaligned_time_signatures": misaligned,
        "first_note_s": min(firsts),
    }


def contexts(chart: Chart) -> dict[tuple[str, str, str], Opportunities]:
    """Every opportunity of one chart, keyed (part, difficulty, scope)."""
    ctx = make_ctx(chart)
    fmt = chart.format or ""
    tempos = sorted((c.tick or 0, c.bpm) for c in chart.tempo.tempos)
    tracks: dict[tuple[str, str], _Track] = {}
    for tr in chart.tracks:
        tracks.setdefault((tr.part, tr.difficulty or "none"), _Track(tr, ctx))
    last_tick = max((t.ticks[-1] for t in tracks.values() if t.ticks), default=0)
    out: dict[tuple[str, str, str], Opportunities] = {}
    for (part, diff), t in tracks.items():
        common = _common(part, diff, ctx, fmt)
        out[part, diff, "phrase"] = _phrases(t.track, t, common, last_tick)
        if not t.on:
            continue
        if part in VOCAL_PARTS:
            out[part, diff, "onset"] = _vocal_onsets(t.track, ctx, common)
        elif part == "drums" or part in FRET_PARTS:
            base = [{**common, **c} for c in t.timing(tempos)]
            fill = _drum_onsets_ctx if part == "drums" else _fret_onsets
            out[part, diff, "onset"] = [(c["t_s"], c) for c in fill(t, base)]
        expert = tracks.get((part, "expert"))
        if expert and not expert.on:
            expert = None
        out[part, diff, "track"] = [(t.on[0].time, _track_context(t, common, expert))]
    song = _song_context(chart, ctx, fmt)
    if song:
        out["song", "none", "song"] = [(song["first_note_s"], song)]
    return out


def has_cymbal_info(chart: Chart) -> bool:
    return any(h.cymbal is not None for t in chart.tracks if t.part == "drums" for h in t.hits)
