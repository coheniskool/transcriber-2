"""`.mid` instrument-note decoder (S2a): guitar, bass, rhythm, co-op, 5-lane keys and drums.

Follows the encoding table in `docs/chart-encoding.md` exactly; that table cites the rules (scan-chart,
MIT, and the CC0 GuitarGame_ChartFormats docs). Read it before changing anything here.

`read_midi_chart(path, ini)` returns S2c's `read_midi_meta` chart (tempo, sections, global events,
vocals) plus one `Track` per (part, charted difficulty). Per ADR-008 every event keeps its raw encoding
(lane as written, `velocity`, `tick_end`, `flags`, marker `Span`s) next to its resolved meaning
(`Note.kind`, the open lane, `DrumHit.cymbal`, star power / solo spans). Two resolutions have no typed
field and live here as the one shared rule: `sustain_ticks` (sustain cutoff) and `played_drum`
(disco flip).
"""

from __future__ import annotations

import bisect
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import groupby
from pathlib import Path

import mido

from t2.charts.midi_meta import decode_text, read_midi_meta
from t2.schema import Chart, DrumHit, Note, NoteFlag, Span, SpanKind, TempoMap, TextEvent, Track
from t2.schema.events import OPEN

_FRET_TRACKS = {
    "PART GUITAR": "guitar",
    "T1 GEMS": "guitar",
    "PART GUITAR COOP": "guitar_coop",
    "PART RHYTHM": "rhythm",
    "PART BASS": "bass",
    "PART KEYS": "keys",
}
_DRUM_TRACKS = {"PART DRUMS": "drums", "PART DRUM": "drums"}

#: Index = the difficulty number used by sysex and `mix` events.
_DIFFS = ("easy", "medium", "hard", "expert")
_OUTPUT_ORDER = ("expert", "hard", "medium", "easy")
#: base+0: 5-fret open (with ENHANCED_OPENS), green is base+1; drums: base+0 is the kick.
_FRET_BASE = {"easy": 59, "medium": 71, "hard": 83, "expert": 95}
_DRUM_BASE = {"easy": 60, "medium": 72, "hard": 84, "expert": 96}
#: Roll / tremolo / trill lanes reach lower difficulties only at velocity 21..max.
_LANE_MAX_VELOCITY = {"easy": 30, "medium": 40, "hard": 50}
_TOM_MARKERS = {
    110: (2, SpanKind.TOM_YELLOW),
    111: (3, SpanKind.TOM_BLUE),
    112: (4, SpanKind.TOM_GREEN),
}
_MIX_RE = re.compile(r"^\s*\[?mix[ _]([0-3])[ _]drums([0-5])(d|dnoflip|easy|easynokick|)\]?\s*$")
_SYSEX_OPEN, _SYSEX_TAP = 0x01, 0x04
_SYSEX_HEADER = (0x50, 0x53, 0x00, 0x00)


@dataclass(slots=True)
class _Raw:
    """A paired MIDI note (or sysex phrase) in ticks."""

    note: int
    start: int
    end: int
    velocity: int = 127


@dataclass
class _Scan:
    notes: list[_Raw] = field(default_factory=list)
    sysex: list[tuple[int, int, _Raw]] = field(
        default_factory=list
    )  # (difficulty byte, kind, span)
    texts: list[tuple[int, str]] = field(default_factory=list)
    unterminated: int = 0


class _Clock:
    """`TempoMap.seconds_at` with the anchors built once (same arithmetic, so identical results).

    `TempoMap` rebuilds its anchors on every call; a Rock Band chart with ~100 tempo changes and ~20k
    events spent ~75% of its decode time there.
    """

    def __init__(self, tempo: TempoMap):
        self.resolution = tempo.resolution
        self._ticks, self._secs, self._spt = tempo._anchors()

    def seconds_at(self, tick: int) -> float:
        i = max(bisect.bisect_right(self._ticks, tick) - 1, 0)
        return self._secs[i] + (tick - self._ticks[i]) * self._spt[i]


# ── Public helpers ──────────────────────────────────────────────────────────────


def sustain_ticks(note: Note, track: Track) -> int:
    """Resolved sustain length: 0 when the written length is at or under the track's cutoff."""
    if note.tick is None or note.tick_end is None:
        raise ValueError("sustain_ticks needs a chart note with ticks")
    length = note.tick_end - note.tick
    return 0 if length <= int(track.settings.get("sustain_cutoff_ticks", 0)) else length


def played_drum(hit: DrumHit, drum_type: str) -> tuple[int, bool | None]:
    """(lane, cymbal) as played: on pro drums a disco flip swaps red and yellow (table row "Disco flip")."""
    if drum_type == "four_lane_pro" and NoteFlag.DISCO in hit.flags:
        if hit.lane == 1:
            return 2, True
        if hit.lane == 2:
            return 1, False
    return hit.lane, hit.cymbal


def read_midi_chart(path: Path | str, ini: Mapping[str, object] | None = None) -> Chart:
    """Decode a Clone Hero / Rock Band `.mid`: S2c's meta plus every 5-fret and drum note track.

    `ini` holds song.ini values as written (strings are fine): `hopo_frequency`, `eighthnote_hopo`,
    `sustain_cutoff_threshold`, `pro_drums`, `five_lane_drums`, `multiplier_note`/`star_power_note`.
    """
    ini = dict(ini or {})
    mid = mido.MidiFile(str(path), clip=True)  # clip: Phase Shift sysex difficulty byte 0xFF
    chart = read_midi_meta(mid)
    coda = [e.tick for e in chart.events if e.text.strip().strip("[]").strip().lower() == "coda"]
    coda_tick = min(coda) if coda else None
    clock = _Clock(chart.tempo)
    seen: set[str] = set()
    for track in mid.tracks:
        name = _track_name(track).upper()
        part = _FRET_TRACKS.get(name) or _DRUM_TRACKS.get(name)
        if part is None or part in seen:
            continue
        seen.add(part)
        scan = _scan(track, name)
        if part == "drums":
            chart.tracks.extend(_drums(scan, clock, ini, coda_tick))
        else:
            chart.tracks.extend(_frets(part, scan, clock, ini))
    return chart


# ── Reading a track ─────────────────────────────────────────────────────────────


def _track_name(track: mido.MidiTrack) -> str:
    for msg in track:
        if msg.type == "track_name":
            return msg.name.strip()
    return ""


def _scan(track: mido.MidiTrack, name: str) -> _Scan:
    """Pair note-on/off (most recent open one, per note and channel) and sysex phrases; collect text."""
    out = _Scan()
    open_notes: dict[tuple[int, int], list[tuple[int, int]]] = {}
    open_sysex: dict[tuple[int, int], list[int]] = {}
    tick = 0
    for msg in track:
        tick += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            open_notes.setdefault((msg.note, msg.channel), []).append((tick, msg.velocity))
        elif msg.type in ("note_on", "note_off"):
            starts = open_notes.get((msg.note, msg.channel))
            if starts:
                start, vel = starts.pop()
                out.notes.append(_Raw(msg.note, start, tick, vel))
        elif msg.type == "sysex":
            data = tuple(msg.data)
            if len(data) > 6 and data[:4] == _SYSEX_HEADER and data[5] in (_SYSEX_OPEN, _SYSEX_TAP):
                key = (data[4], data[5])
                if data[6] == 0x01:
                    open_sysex.setdefault(key, []).append(tick)
                elif open_sysex.get(key):
                    start = open_sysex[key].pop()
                    out.sysex.append((data[4], data[5], _Raw(-1, start, tick)))
            else:
                out.texts.append((tick, "sysex:" + " ".join(f"{b:02x}" for b in data)))
        elif msg.type in ("text", "marker", "lyrics", "cue_marker"):
            text = decode_text(msg.text)
            if not (tick == 0 and text.strip().upper() == name):  # a copy of the track name
                out.texts.append((tick, text))
    out.unterminated = sum(len(v) for v in open_notes.values()) + sum(
        len(v) for v in open_sysex.values()
    )
    out.notes.sort(key=lambda r: (r.start, r.note))
    return out


def _bucket(note: int) -> str | None:
    """Difficulty whose note range holds `note` (scan-chart's split), or None above 102."""
    for limit, diff in ((66, "easy"), (78, "medium"), (90, "hard"), (102, "expert")):
        if note <= limit:
            return diff
    return None


def _sysex_diffs(byte: int) -> tuple[str, ...]:
    # 0xFF = all difficulties; mido's clip=True reads it as 0x7F.
    if byte in (0xFF, 0x7F):
        return _DIFFS
    return (_DIFFS[byte],) if byte < 3 else ("expert",)


def _covers(spans: list[_Raw], tick: int) -> bool:
    """Half-open coverage; a zero-length marker covers only its own tick."""
    return any(s.start == tick or s.start <= tick < s.end for s in spans)


def _span(kind: SpanKind, raw: _Raw, tm: _Clock, value: str | None = None) -> Span:
    return Span(
        kind=kind,
        start=tm.seconds_at(raw.start),
        end=tm.seconds_at(raw.end),
        value=value,
        tick=raw.start,
        tick_end=raw.end,
    )


def _raw_span(raw: _Raw, tm: _Clock) -> Span:
    return _span(SpanKind.RAW_NOTE, raw, tm, f"{raw.note}:{raw.velocity}")


def _lane_reaches(diff: str, velocity: int) -> bool:
    return diff == "expert" or 21 <= velocity <= _LANE_MAX_VELOCITY[diff]


def _ini_bool(ini: Mapping[str, object], key: str) -> bool:
    return str(ini.get(key, "")).strip().lower() in ("1", "true", "yes")


def _ini_int(ini: Mapping[str, object], key: str) -> int | None:
    try:
        return int(str(ini[key]).strip())
    except (KeyError, ValueError):
        return None


def _new_tracks(
    part: str, charted: list[str], scan: _Scan, tm: _Clock
) -> tuple[dict[str, Track], Track]:
    """One Track per charted difficulty, plus the home track that gets instrument-level data."""
    tracks = {d: Track(part=part, difficulty=d) for d in _OUTPUT_ORDER if d in charted}  # type: ignore[arg-type]
    home = next(iter(tracks.values()))
    if scan.unterminated:
        home.settings["unterminated_notes"] = scan.unterminated
    return tracks, home


def _texts(scan: _Scan, home: Track, tm: _Clock, skip: set[int] = frozenset()) -> None:
    for i, (tick, text) in enumerate(scan.texts):
        if i not in skip:
            home.text_events.append(TextEvent(time=tm.seconds_at(tick), text=text, tick=tick))


# ── 5-fret ──────────────────────────────────────────────────────────────────────


def _frets(part: str, scan: _Scan, tm: _Clock, ini: Mapping[str, object]) -> list[Track]:
    enhanced = any(t.strip() in ("ENHANCED_OPENS", "[ENHANCED_OPENS]") for _, t in scan.texts)
    gems, force, wide, raw = _split_fret_notes(scan, enhanced)

    charted = [d for d in _DIFFS if gems[d]] or (["expert"] if scan.notes or scan.texts else [])
    if not charted:
        return []
    tracks, home = _new_tracks(part, charted, scan, tm)

    threshold, cutoff = _fret_settings(tm.resolution or 480, ini)
    mult = _ini_int(ini, "multiplier_note") or _ini_int(ini, "star_power_note")
    solos, sp = wide.pop(103, []), wide.pop(116, [])
    legacy = mult != 116 and (mult == 103 or (not sp and len(solos) > 1))
    taps = wide.pop(104, [])

    for diff, track in tracks.items():
        track.settings.update(
            hopo_threshold_ticks=threshold, sustain_cutoff_ticks=cutoff, enhanced_opens=enhanced
        )
        _fill_frets(track, diff, gems[diff], force[diff], taps, scan, threshold, tm)
        track.spans += _phrase_spans(diff, solos, sp, legacy, wide, tm)

    if legacy:
        raw += sp  # a 116 phrase overruled by multiplier_note=103
    _home_extras(home, wide, raw, (104, 120, 126, 127), scan, tm)
    for track in tracks.values():
        track.spans.sort(key=lambda s: (s.tick, s.kind))
    return list(tracks.values())


def _fill_frets(
    track: Track,
    diff: str,
    gems: list[tuple[_Raw, int]],
    force: dict[SpanKind, list[_Raw]],
    taps: list[_Raw],
    scan: _Scan,
    threshold: int,
    tm: _Clock,
) -> None:
    # the notes of one difficulty and the open / tap / forcing spans that shaped them
    opens = [s for b, k, s in scan.sysex if k == _SYSEX_OPEN and diff in _sysex_diffs(b)]
    sys_taps = [s for b, k, s in scan.sysex if k == _SYSEX_TAP and diff in _sysex_diffs(b)]
    hopos = force.get(SpanKind.FORCE_HOPO, [])
    strums = force.get(SpanKind.FORCE_STRUM, [])
    track.notes = _resolve_frets(gems, opens, taps + sys_taps, hopos, strums, threshold, tm, track)
    spans = track.spans
    spans += [_span(SpanKind.OPEN, s, tm, "sysex") for s in opens]
    spans += [_span(SpanKind.TAP, s, tm) for s in taps]
    spans += [_span(SpanKind.TAP, s, tm, "sysex") for s in sys_taps]
    spans += [_span(SpanKind.FORCE_HOPO, s, tm) for s in hopos]
    spans += [_span(SpanKind.FORCE_STRUM, s, tm) for s in strums]


def _fret_settings(res: int, ini: Mapping[str, object]) -> tuple[int, int]:
    """(HOPO threshold, sustain cutoff) in ticks."""
    threshold = _ini_int(ini, "hopo_frequency") or (
        (1 + res // 2) if _ini_bool(ini, "eighthnote_hopo") else 1 + res // 3
    )
    cutoff = _ini_int(ini, "sustain_cutoff_threshold")
    return threshold, res // 3 + 1 if cutoff is None or cutoff == -1 else cutoff


def _split_fret_notes(scan: _Scan, enhanced: bool) -> tuple[dict, dict, dict, list[_Raw]]:
    """(gems per difficulty as (raw, lane), forcing per difficulty, notes above 102, the rest)."""
    gems: dict[str, list[tuple[_Raw, int]]] = {d: [] for d in _DIFFS}
    force: dict[str, dict[SpanKind, list[_Raw]]] = {d: {} for d in _DIFFS}
    wide: dict[int, list[_Raw]] = {}
    raw: list[_Raw] = []
    for r in scan.notes:
        diff = _bucket(r.note)
        if diff is None:
            wide.setdefault(r.note, []).append(r)
            continue
        off = r.note - _FRET_BASE[diff]
        if 1 <= off <= 5 or (off == 0 and enhanced):
            gems[diff].append((r, OPEN if off == 0 else off - 1))
        elif off in (6, 7):
            kind = SpanKind.FORCE_HOPO if off == 6 else SpanKind.FORCE_STRUM
            force[diff].setdefault(kind, []).append(r)
        else:
            raw.append(r)  # hand animations (40-59) and unmapped notes
    return gems, force, wide, raw


def _phrase_spans(
    diff: str,
    solos: list[_Raw],
    sp: list[_Raw],
    legacy: bool,
    wide: dict[int, list[_Raw]],
    tm: _Clock,
) -> list[Span]:
    """Star power, solo, tremolo / trill and big-rock-ending spans of one 5-fret difficulty."""
    if legacy:
        spans = [_span(SpanKind.STAR_POWER, s, tm, "103") for s in solos]
    else:
        spans = [_span(SpanKind.STAR_POWER, s, tm) for s in sp]
        spans += [_span(SpanKind.SOLO, s, tm) for s in solos]
    for note_no, kind in ((126, SpanKind.TREMOLO), (127, SpanKind.TRILL)):
        spans += _lane_spans(diff, kind, wide.get(note_no, []), tm)
    spans += [_span(SpanKind.BIG_ROCK_ENDING, s, tm) for s in wide.get(120, [])]
    return spans


def _lane_spans(diff: str, kind: SpanKind, raws: list[_Raw], tm: _Clock) -> list[Span]:
    return [_span(kind, s, tm, str(s.velocity)) for s in raws if _lane_reaches(diff, s.velocity)]


def _resolve_frets(
    gems: list[tuple[_Raw, int]],
    opens: list[_Raw],
    taps: list[_Raw],
    hopos: list[_Raw],
    strums: list[_Raw],
    threshold: int,
    tm: _Clock,
    track: Track,
) -> list[Note]:
    """Apply sysex opens, forcing, taps and the natural-HOPO rule per tick group."""
    notes: list[Note] = []
    dropped = 0
    prev: tuple[int, frozenset[int]] | None = None
    for tick, grp in groupby(
        sorted(gems, key=lambda g: (g[0].start, g[1])), key=lambda g: g[0].start
    ):
        group = list(grp)
        flags: list[NoteFlag] = []
        if _covers(opens, tick):
            longest = max(group, key=lambda g: g[0].end - g[0].start)
            dropped += len(group) - 1
            group = [(longest[0], OPEN)]
        if any(lane == OPEN for _, lane in group):
            flags.append(NoteFlag.OPEN)
        forced_hopo, forced_strum, tap = (
            _covers(hopos, tick),
            _covers(strums, tick),
            _covers(taps, tick),
        )
        flags += [
            f
            for f, on in (
                (NoteFlag.FORCE_HOPO, forced_hopo),
                (NoteFlag.FORCE_STRUM, forced_strum),
                (NoteFlag.TAP, tap),
            )
            if on
        ]
        lanes = frozenset(lane for _, lane in group)
        natural = False
        if prev is not None and tick - prev[0] <= threshold and len(lanes) == 1:
            prev_chord = len(prev[1]) > 1
            same_single = not prev_chord and lanes == prev[1]
            in_chord = prev_chord and lanes <= prev[1]  # .mid-only exception (rule 5)
            natural = not (same_single or in_chord)
        kind = (
            "tap"
            if tap
            else "hopo"
            if forced_hopo
            else "strum"
            if forced_strum
            else ("hopo" if natural else "strum")
        )
        for r, lane in group:
            notes.append(
                Note(
                    onset=tm.seconds_at(r.start),
                    offset=tm.seconds_at(r.end),
                    lane=lane,
                    velocity=r.velocity,
                    kind=kind,  # type: ignore[arg-type]
                    flags=tuple(flags),
                    tick=r.start,
                    tick_end=r.end,
                )
            )
        prev = (tick, lanes)
    if dropped:
        track.settings["sysex_open_dropped"] = dropped
    return notes


def _home_extras(
    home: Track,
    wide: dict[int, list[_Raw]],
    raw: list[_Raw],
    handled: tuple[int, ...],
    scan: _Scan,
    tm: _Clock,
    skip_texts: set[int] = frozenset(),
) -> None:
    """Versus phrases, unmapped notes and track text go once to the home track."""
    for note_no, value in ((105, "1"), (106, "2")):
        home.spans += [_span(SpanKind.VERSUS, s, tm, value) for s in wide.pop(note_no, [])]
    for note_no, items in wide.items():
        if note_no not in handled:
            raw += items
    home.spans += [_raw_span(r, tm) for r in raw]
    _texts(scan, home, tm, skip_texts)


# ── Drums ───────────────────────────────────────────────────────────────────────


def _drums(
    scan: _Scan, tm: _Clock, ini: Mapping[str, object], coda_tick: int | None
) -> list[Track]:
    gems, wide, raw = _split_drum_notes(scan)

    charted = [d for d in _DIFFS if gems[d]] or (["expert"] if scan.notes or scan.texts else [])
    if not charted:
        return []
    tracks, home = _new_tracks("drums", charted, scan, tm)

    dynamics = any(
        t.strip() in ("ENABLE_CHART_DYNAMICS", "[ENABLE_CHART_DYNAMICS]") for _, t in scan.texts
    )
    drum_type = _drum_type(ini, wide, gems)
    mix, mix_texts = _disco_mix(scan, tracks, tm)

    toms = {n: wide.get(n, []) for n in _TOM_MARKERS}
    flams = wide.get(109, [])
    for diff, track in tracks.items():
        track.settings.update(
            drum_type=drum_type,
            pro_drums=drum_type == "four_lane_pro",
            five_lane_drums=drum_type == "five_lane",
            chart_dynamics=dynamics,
        )
        for r, lane, double in sorted(gems[diff], key=lambda g: (g[0].start, g[1])):
            flags = _drum_flags(r, lane, double, toms, flams, dynamics, mix[diff])
            track.hits.append(
                DrumHit(
                    time=tm.seconds_at(r.start),
                    lane=lane,
                    velocity=r.velocity,
                    cymbal=_cymbal(lane, drum_type, NoteFlag.TOM_MARKER in flags),
                    flags=tuple(flags),
                    tick=r.start,
                )
            )
        track.spans += _drum_spans(diff, toms, flams, wide, coda_tick, tm)

    handled = (*_TOM_MARKERS, 109, 116, 103, 120, 126, 127)
    _home_extras(home, wide, raw, handled, scan, tm, mix_texts)
    for track in tracks.values():
        track.spans.sort(key=lambda s: (s.tick, s.kind))
        track.text_events.sort(key=lambda e: e.tick)
    return list(tracks.values())


def _split_drum_notes(scan: _Scan) -> tuple[dict, dict[int, list[_Raw]], list[_Raw]]:
    """(gems per difficulty as (raw, lane, 2x), notes above 102, the rest)."""
    gems: dict[str, list[tuple[_Raw, int, bool]]] = {d: [] for d in _DIFFS}
    wide: dict[int, list[_Raw]] = {}
    raw: list[_Raw] = []
    for r in scan.notes:
        diff = _bucket(r.note)
        if diff is None:
            wide.setdefault(r.note, []).append(r)
            continue
        off = r.note - _DRUM_BASE[diff]
        if -1 <= off <= 5:
            gems[diff].append((r, max(off, 0), off == -1))
        else:
            raw.append(r)  # animations (24-51) and unmapped notes
    return gems, wide, raw


def _drum_type(ini: Mapping[str, object], wide: dict[int, list[_Raw]], gems: dict) -> str:
    """ini, then tom markers, then a lane-5 gem."""
    if _ini_bool(ini, "five_lane_drums"):
        return "five_lane"
    if _ini_bool(ini, "pro_drums") or any(n in wide for n in _TOM_MARKERS):
        return "four_lane_pro"
    has_lane5 = any(lane == 5 for d in _DIFFS for _, lane, _ in gems[d])
    return "five_lane" if has_lane5 else "four_lane"


def _disco_mix(scan: _Scan, tracks: dict[str, Track], tm: _Clock) -> tuple[dict, set[int]]:
    """Disco flip: `mix` text events per difficulty, kept verbatim on that difficulty's track.
    Also returns the indices of the texts consumed that way."""
    mix: dict[str, list[tuple[int, NoteFlag | None]]] = {d: [] for d in _DIFFS}
    mix_texts: set[int] = set()
    for i, (tick, text) in enumerate(scan.texts):
        m = _MIX_RE.match(text)
        if m:
            diff = _DIFFS[int(m.group(1))]
            flag = {"d": NoteFlag.DISCO, "dnoflip": NoteFlag.DISCO_NOFLIP}.get(m.group(3))
            mix[diff].append((tick, flag))
            if diff in tracks:
                tracks[diff].text_events.append(
                    TextEvent(time=tm.seconds_at(tick), text=text, tick=tick)
                )
                mix_texts.add(i)
    return mix, mix_texts


def _drum_flags(
    r: _Raw,
    lane: int,
    double: bool,
    toms: dict[int, list[_Raw]],
    flams: list[_Raw],
    dynamics: bool,
    mix: list[tuple[int, NoteFlag | None]],
) -> list[NoteFlag]:
    flags: list[NoteFlag] = []
    if double:
        flags.append(NoteFlag.DOUBLE_KICK)
    marker = next((n for n, (ln, _) in _TOM_MARKERS.items() if ln == lane), None)
    if marker is not None and _covers(toms[marker], r.start):
        flags.append(NoteFlag.TOM_MARKER)
    if _covers(flams, r.start):
        flags.append(NoteFlag.FLAM)
    if dynamics and r.velocity in (127, 1):
        flags.append(NoteFlag.ACCENT if r.velocity == 127 else NoteFlag.GHOST)
    disco = _state_at(mix, r.start)
    if disco is not None and lane in (1, 2):
        flags.append(disco)
    return flags


def _drum_spans(
    diff: str,
    toms: dict[int, list[_Raw]],
    flams: list[_Raw],
    wide: dict[int, list[_Raw]],
    coda_tick: int | None,
    tm: _Clock,
) -> list[Span]:
    spans: list[Span] = []
    for n, (_, kind) in _TOM_MARKERS.items():
        spans += [_span(kind, s, tm) for s in toms[n]]
    spans += [_span(SpanKind.FLAM, s, tm) for s in flams]
    spans += [_span(SpanKind.STAR_POWER, s, tm) for s in wide.get(116, [])]
    spans += [_span(SpanKind.SOLO, s, tm) for s in wide.get(103, [])]
    for s in wide.get(120, []):
        bre = coda_tick is not None and s.start >= coda_tick
        spans.append(_span(SpanKind.BIG_ROCK_ENDING if bre else SpanKind.FILL, s, tm))
    for note_no, kind in ((126, SpanKind.ROLL), (127, SpanKind.SWELL)):
        spans += _lane_spans(diff, kind, wide.get(note_no, []), tm)
    return spans


def _state_at(events: list[tuple[int, NoteFlag | None]], tick: int) -> NoteFlag | None:
    state = None
    for t, flag in events:
        if t > tick:
            break
        state = flag
    return state


def _cymbal(lane: int, drum_type: str, tom_marked: bool) -> bool | None:
    if drum_type == "four_lane":
        return None
    if drum_type == "five_lane":
        return lane in (2, 4)  # yellow and orange are the 5-lane cymbals
    return lane in (2, 3, 4) and not tom_marked
