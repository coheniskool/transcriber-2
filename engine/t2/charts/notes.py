"""Read note-level data (time, lane, sustain) from ``.chart`` and ``.mid`` files.

`t2.data.chartio` keeps only onset times for the library index. Chart diff (R26)
needs every gem with its lane and sustain, per instrument and difficulty, so this
module reads those. It reuses chartio's section names, track names and tempo map.

Lanes are strings: ``"0"``..``"4"`` for the fret lanes, ``"open"``, and for drums
``"0"`` kick, ``"1"`` red, ``"2"`` yellow, ``"3"`` blue, ``"4"``/``"5"`` green or
orange, ``"2x"`` expert+ kick; a cymbal gets a ``"c"`` suffix (``"2c"``) when the
chart marks cymbals (pro drums). Forced/tap flags and star power are not read.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from pathlib import Path

import mido

from t2.data.chartio import (
    _CHART_SUFFIX,
    _DIFF_NAME,
    _EVENT_RE,
    _MIDI_DIFF_BASE,
    _MIDI_TRACK,
    _SECTION_RE,
    _TempoMap,
    read_text,
)

_CYMBAL_MARK_CHART = {66: "2", 67: "3", 68: "4"}
_TOM_MARK_MIDI = {110: "2", 111: "3", 112: "4"}  # yellow, blue, green tom markers


@dataclass(frozen=True)
class Gem:
    """One note on one lane. Times in seconds; ``beat_s`` is seconds per beat there."""

    t: float
    lane: str
    sus: float
    beat_s: float


# (instrument, difficulty letter) -> gems sorted by (t, lane)
Tracks = dict[tuple[str, str], list[Gem]]


def read_notes(path: Path) -> Tracks:
    """Read gems from a ``.chart`` or ``.mid`` file; the suffix picks the parser."""
    suffix = Path(path).suffix.lower()
    if suffix == ".chart":
        return _read_chart(Path(path))
    if suffix in (".mid", ".midi"):
        return _read_midi(Path(path))
    raise ValueError(f"unsupported chart file (want .chart or .mid): {path}")


def _finish(raw: dict[tuple[str, str], list[tuple[int, str, int]]], tm: _TempoMap) -> Tracks:
    """Convert (tick, lane, length_ticks) triples to seconds and sort."""
    out: Tracks = {}
    for key, items in raw.items():
        gems = []
        for tick, lane, length in items:
            t = tm.at(tick)
            sus = tm.at(tick + length) - t if length > 0 else 0.0
            i = max(0, bisect.bisect_right(tm.ticks, tick) - 1)
            gems.append(Gem(round(t, 6), lane, round(sus, 6), tm.spq[i]))
        gems.sort(key=lambda g: (g.t, g.lane))
        out[key] = gems
    return out


def _read_chart(path: Path) -> Tracks:
    resolution, bpms, notes = _scan_chart(path)
    tm = _TempoMap(resolution, [(t, 60.0 / b) for t, b in bpms if b > 0] or [(0, 0.5)])
    raw: dict[tuple[str, str], list[tuple[int, str, int]]] = {}
    for (inst, diff), items in notes.items():
        cymbals = {(t, _CYMBAL_MARK_CHART[n]) for t, n, _ in items if n in _CYMBAL_MARK_CHART}
        out = []
        for tick, n, length in items:
            lane = _chart_lane(inst, n, tick, cymbals)
            if lane is not None:
                out.append((tick, lane, length))
        if out:
            raw[(inst, diff)] = out
    return _finish(raw, tm)


def _scan_chart(path: Path) -> tuple[int, list, dict[tuple[str, str], list[tuple[int, int, int]]]]:
    """(resolution, (tick, bpm) changes, (tick, note number, length) per instrument and difficulty)."""
    resolution = 192
    bpms: list[tuple[int, float]] = []
    section = ""
    notes: dict[tuple[str, str], list[tuple[int, int, int]]] = {}
    for line in read_text(path).splitlines():
        s = line.strip()
        m = _SECTION_RE.match(s)
        if m:
            section = m.group(1)
            continue
        if s in ("{", "}"):
            continue
        if section == "Song":
            k, _, v = line.partition("=")
            if k.strip().lower() == "resolution" and v.strip().isdigit():
                resolution = int(v.strip())
            continue
        em = _EVENT_RE.match(line)
        if not em:
            continue
        tick, kind, rest = int(em.group(1)), em.group(2), em.group(3).split()
        if section == "SyncTrack":
            if kind == "B" and rest and rest[0].isdigit():
                bpms.append((tick, int(rest[0]) / 1000.0))
            continue
        if kind != "N" or len(rest) < 1:
            continue
        found = _chart_note(section, rest)
        if found is not None:
            key, lane, length = found
            notes.setdefault(key, []).append((tick, lane, length))
    return resolution, bpms, notes


def _chart_note(section: str, rest: list[str]) -> tuple[tuple[str, str], int, int] | None:
    """((instrument, difficulty), note number, length) of an `N` line, or None to skip it."""
    diff_name = next((n for n in _DIFF_NAME if section.startswith(n)), None)
    inst = _CHART_SUFFIX.get(section[len(diff_name) :]) if diff_name else None
    if inst is None or inst.startswith("ghl"):
        return None
    try:
        lane = int(rest[0])
        length = int(rest[1]) if len(rest) > 1 else 0
    except ValueError:
        return None
    return (inst, _DIFF_NAME[diff_name]), lane, length


def _chart_lane(inst: str, n: int, tick: int, cymbals: set[tuple[int, str]]) -> str | None:
    if inst == "drums":
        if n == 32:
            return "2x"
        if n in (0, 1, 2, 3, 4, 5):
            return f"{n}c" if (tick, str(n)) in cymbals else str(n)
        return None
    if n in (0, 1, 2, 3, 4):
        return str(n)
    return "open" if n == 7 else None


def _read_midi(path: Path) -> Tracks:
    mf = mido.MidiFile(str(path), clip=True)
    ppq = mf.ticks_per_beat or 480
    tempos: list[tuple[int, float]] = []
    raw: dict[tuple[str, str], list[tuple[int, str, int]]] = {}
    for tr in mf.tracks:
        name, events = _midi_events(tr, tempos)
        inst = _MIDI_TRACK.get(name.upper())
        if inst is None or inst in ("vocals", "ghl_guitar", "ghl_bass") or inst.startswith("pro_"):
            continue
        spans = _note_spans(events)
        toms = [(a, b, _TOM_MARK_MIDI[n]) for a, b, n in spans if n in _TOM_MARK_MIDI]
        for a, b, n in spans:
            gem = _midi_gem(inst, n, a, toms)
            if gem is not None:
                diff, lane = gem
                raw.setdefault((inst, diff), []).append((a, lane, b - a))
    return _finish(raw, _TempoMap(ppq, tempos))


def _midi_events(track, tempos: list) -> tuple[str, list[tuple[int, int, bool]]]:
    """(track name, (tick, note, on) events); tempo changes are appended to `tempos`."""
    tick = 0
    name = ""
    events: list[tuple[int, int, bool]] = []
    for msg in track:
        tick += msg.time
        if msg.type == "set_tempo":
            tempos.append((tick, msg.tempo / 1e6))
        elif msg.type == "track_name" and not name:
            name = msg.name.strip()
        elif msg.type in ("note_on", "note_off"):
            events.append((tick, msg.note, msg.type == "note_on" and msg.velocity > 0))
    return name, events


def _midi_gem(inst: str, n: int, start: int, toms: list) -> tuple[str, str] | None:
    """(difficulty, lane) of MIDI note `n`, or None when it is not a gem."""
    for base, d in _MIDI_DIFF_BASE.items():
        if inst == "drums" and n == base - 1 and d == "X":
            return d, "2x"
        if base <= n < base + 5:
            lane = str(n - base)
            is_tom = any(x <= start < y and ln == lane for x, y, ln in toms)
            if inst == "drums" and toms and lane in ("2", "3", "4") and not is_tom:
                lane += "c"
            return d, lane
    return None


def _note_spans(events: list[tuple[int, int, bool]]) -> list[tuple[int, int, int]]:
    """Pair note-on/off into (start, end, note); a note-on with no off gets length 0."""
    open_: dict[int, list[int]] = {}
    spans: list[tuple[int, int, int]] = []
    for tick, note, on in sorted(events, key=lambda e: (e[0], e[2])):  # offs before ons
        if on:
            open_.setdefault(note, []).append(tick)
        elif open_.get(note):
            spans.append((open_[note].pop(0), tick, note))
    for note, starts in open_.items():
        spans.extend((s, s, note) for s in starts)
    return spans
