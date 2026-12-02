"""The one canonicalisation path of `eval-v2` (R4 section 9), used on the reference and the prediction alike.

`canonicalise(track, side=...)` turns a `Track` (a chart read by `t2.overrides.chart_ref`, or a detector's
`analysis.json` part) into a `CanonTrack`: a sorted list of `Gem`s that every metric reads. Nothing is
canonicalised anywhere else. In order:

1. Expert only, gems only (the readers already drop markers, star power and fills).
2. Drums: 2x kick (`DOUBLE_KICK`) dropped and counted; pro markers become `cymbal` (None without pro
   information); a 5-lane chart is flagged.
3. 5-fret: opens are lane `OPEN` (7) from both `.chart` N 7 and `.mid` (the reader decodes them); HOPO and tap are
   ignored.
4. Duplicate gems collapse: same tick and lane in the reference, same lane within 1 ms in the prediction.
5. Sustains (5-fret): scan-chart's rules as SPEC A2 quotes them, in `a2_metrics.canonicalise_sustains` (at least
   40 ms before the next onset of the part, then under 100 ms is a tap). song.ini `sustain_cutoff_threshold` is
   not applied: a recorded limit.

Clocks: the reference stays in chart seconds, the prediction in audio seconds; the offset `a` is applied in one
place, the scorer's `pred - a`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from t2.bench.a2_metrics import canonicalise_sustains
from t2.schema.events import DrumHit, Note, NoteFlag, Track

DUP_MS_PRED = 0.001
DRUM_PARTS = ("drums",)


@dataclass(slots=True)
class Gem:
    """One scored onset: a drum hit or a fret note. `lane` is the chart lane (drums 0-4, 5 five-lane green;
    frets 0-4, 7 open); `cymbal` is the pro-drums flag (None when unknown)."""

    time: float
    lane: int
    cymbal: bool | None = None
    end: float | None = None


@dataclass(slots=True)
class CanonTrack:
    part: str
    kind: Literal["drums", "fret"]
    gems: list[Gem] = field(default_factory=list)
    #: canonical notes for `fret` (sustain rules applied); empty for drums
    notes: list[Note] = field(default_factory=list)
    five_lane: bool = False
    #: any drum hit has a known cymbal/tom flag
    has_pro: bool = False
    dropped: dict[str, int] = field(default_factory=dict)

    @property
    def times(self) -> list[float]:
        return [g.time for g in self.gems]


def canonicalise(
    track: Track, *, side: Literal["reference", "prediction"] = "reference"
) -> CanonTrack:
    """Canonical form of `track` (module docstring). Drums use `track.hits`, other parts `track.notes`."""
    if track.part == "drums":
        return _drums(track, side)
    return _frets(track, side)


def from_gems(part: str, gems: Sequence[Gem], *, five_lane: bool = False) -> CanonTrack:
    """A `CanonTrack` straight from gems (tests and synthetic charts); no dedupe or sustain rules."""
    gs = sorted(gems, key=lambda g: (g.time, g.lane))
    if part == "drums":
        return CanonTrack(
            part, "drums", gs, [], five_lane, any(g.cymbal is not None for g in gs), {}
        )
    notes = [Note(g.time, g.end if g.end is not None else g.time, lane=g.lane) for g in gs]
    return CanonTrack(part, "fret", gs, canonicalise_sustains(notes), False, False, {})


def _dedupe_pred(items: list, key_lane) -> tuple[list, int]:
    """Collapse same-lane items closer than 1 ms (items sorted by time)."""
    last: dict[int, float] = {}
    out, dropped = [], 0
    for it in items:
        t, lane = it[0], key_lane(it)
        if lane in last and t - last[lane] <= DUP_MS_PRED + 1e-9:
            dropped += 1
            continue
        last[lane] = t
        out.append(it)
    return out, dropped


def _drums(track: Track, side: str) -> CanonTrack:
    kept: list[DrumHit] = []
    dropped = {"double_kick": 0, "duplicates": 0}
    seen: set[tuple[int | None, int]] = set()
    for h in sorted(track.hits, key=lambda h: (h.time, h.lane)):
        if NoteFlag.DOUBLE_KICK in h.flags:
            dropped["double_kick"] += 1
            continue
        if side == "reference" and h.tick is not None:
            if (h.tick, h.lane) in seen:
                dropped["duplicates"] += 1
                continue
            seen.add((h.tick, h.lane))
        kept.append(h)
    if side == "prediction" or any(h.tick is None for h in kept):
        pairs = [(h.time, h) for h in kept]
        pairs, d = _dedupe_pred(pairs, lambda p: p[1].lane) if side == "prediction" else (pairs, 0)
        dropped["duplicates"] += d
        kept = [h for _, h in pairs]
    gems = [Gem(h.time, h.lane, h.cymbal) for h in kept]
    five = bool(track.settings.get("five_lane_drums")) or any(h.lane == 5 for h in kept)
    return CanonTrack(
        "drums", "drums", gems, [], five, any(g.cymbal is not None for g in gems), dropped
    )


def _frets(track: Track, side: str) -> CanonTrack:
    notes = [n for n in track.notes if n.lane is not None]
    notes.sort(key=lambda n: (n.onset, n.lane))
    dropped = {"duplicates": 0}
    if side == "reference":
        seen: set[tuple[object, int]] = set()
        kept = []
        for n in notes:
            key = (n.tick if n.tick is not None else round(n.onset, 6), n.lane)
            if key in seen:
                dropped["duplicates"] += 1
                continue
            seen.add(key)
            kept.append(n)
    else:
        pairs, d = _dedupe_pred([(n.onset, n) for n in notes], lambda p: p[1].lane)
        dropped["duplicates"] = d
        kept = [n for _, n in pairs]
    canon = canonicalise_sustains(kept)
    gems = [Gem(n.onset, n.lane, None, n.offset) for n in canon]
    return CanonTrack(track.part, "fret", gems, canon, False, False, dropped)
