"""`.chart` text reader (S2b): Clone Hero / Moonscraper charts into the shared event model.

Follows the `.chart` column of `docs/chart-encoding.md` and produces the same events as the `.mid`
decoder (`midi_notes.read_midi_chart`) wherever the two formats overlap: same `Note` / `DrumHit` fields,
same `Span` kinds, the same half-open `[tick, tick_end)` rule (so an inclusive `.chart` phrase end,
`E soloend` and drum activation `S 64`, is stored as end + 1), and the same shared helpers
(`sustain_ticks`, `played_drum`) resolve the sustain cutoff and disco flip.

Layout read: `[Song]` (Resolution, Offset, other keys into `Chart.meta`), `[SyncTrack]` (`B` millibpm,
`TS`), `[Events]` (`section` / `prc_` into `Chart.sections`, the rest into `Chart.events`), and one track
section per part and difficulty (`ExpertSingle`, `HardDoubleBass`, `EasyDrums`, ...), each with `N`
(note), `S` (special phrase) and `E` (text event) lines.

Nothing is dropped silently: unknown note numbers become `RAW_NOTE` spans (`"<lane>:<length>"`),
unknown special phrases likewise (`"S<n>:<length>"`), other text events stay verbatim in
`Track.text_events`, and unreadable lines / modifiers with no gem are counted in
`Track.settings["unparsed_lines"]` / `["orphan_modifiers"]`. Not read: GHL 6-fret sections, pro keys and
`.chart` tracks other than the ones named above.
"""

from __future__ import annotations

import codecs
import re
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path

from t2.charts.midi_notes import _MIX_RE, _Clock, _ini_bool, _ini_int, _state_at
from t2.schema import (
    Chart,
    DrumHit,
    Note,
    NoteFlag,
    Section,
    Span,
    SpanKind,
    TempoChange,
    TempoMap,
    TextEvent,
    TimeSignature,
    Track,
)
from t2.schema.events import OPEN

_DEFAULT_RESOLUTION = 192
_DIFFS = {"easy": "easy", "medium": "medium", "hard": "hard", "expert": "expert"}
_OUTPUT_ORDER = ("expert", "hard", "medium", "easy")
_PARTS = {
    "single": "guitar",
    "doublebass": "bass",
    "doublerhythm": "rhythm",
    "doubleguitar": "guitar_coop",
    "keyboard": "keys",
    "drums": "drums",
}
_TRACK_RE = re.compile(
    r"^(easy|medium|hard|expert)(single|doublebass|doublerhythm|doubleguitar|keyboard|drums)$"
)
_HEADER_RE = re.compile(r"^\[([^\]]+)\]$")
_LINE_RE = re.compile(r"^(\d+)\s*=\s*([A-Za-z]+)\s*(.*)$")
_KV_RE = re.compile(r"^([^=\s][^=]*?)\s*=\s*(.*)$")
_SECTION_RE = re.compile(r"^\[?(?:section|prc)[ _](.*?)\]?$", re.IGNORECASE)
_FRETS = (0, 1, 2, 3, 4, OPEN)
_CYMBAL_MARKERS = {66: 2, 67: 3, 68: 4}  # marker note -> yellow / blue / green lane
_VERSUS = {0: "1", 1: "2"}
_DRUM_GEMS = (0, 1, 2, 3, 4, 5, 32)
#: gems, accents (34-39), ghosts (40-45) and cymbal markers
_DRUM_KNOWN = (*_DRUM_GEMS, *range(34, 46), *_CYMBAL_MARKERS)


def read_chart_file(path: Path | str, ini: Mapping[str, object] | None = None) -> Chart:
    """Parse a `.chart` into a `Chart` with `format="chart"`.

    `ini` holds song.ini values as written (strings are fine): `hopo_frequency`, `eighthnote_hopo`,
    `sustain_cutoff_threshold`, `pro_drums`, `five_lane_drums`. Raises `ValueError` when the file has no
    `[Section]` blocks at all.
    """
    ini = dict(ini or {})
    sections = _split_sections(_read_lines(Path(path)))
    if not sections:
        raise ValueError(f"{path}: not a .chart file (no [Section] blocks)")

    song = _kv(sections.get("song", []))
    res = _to_int(song.get("Resolution"), _DEFAULT_RESOLUTION) or _DEFAULT_RESOLUTION
    tempo = TempoMap(resolution=res)
    chart = Chart(tempo=tempo, format="chart")
    chart.audio_offset = _to_float(song.get("Offset"), 0.0)
    chart.meta = {k: v for k, v in song.items() if k not in ("Resolution", "Offset")}

    _read_sync(sections.get("synctrack", []), tempo)
    clock = _Clock(tempo)
    for c in tempo.tempos:
        c.time = clock.seconds_at(c.tick)
    for s in tempo.time_signatures:
        s.time = clock.seconds_at(s.tick)

    coda_tick = _read_global_events(sections.get("events", []), chart, clock)
    _read_tracks(sections, chart, clock, coda_tick, ini)
    return chart


def _read_sync(lines: list[str], tempo: TempoMap) -> None:
    """`[SyncTrack]` tempos and time signatures, with ticks only (seconds are filled in after)."""
    for tick, kind, rest in _events(lines)[0]:
        parts = rest.split()
        if kind == "B" and parts and parts[0].isdigit():
            tempo.tempos.append(TempoChange(time=0.0, bpm=int(parts[0]) / 1000, tick=tick))
        elif kind == "TS" and parts and parts[0].isdigit():
            exp = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 2
            tempo.time_signatures.append(
                TimeSignature(time=0.0, numerator=int(parts[0]), denominator=2**exp, tick=tick)
            )


def _read_global_events(lines: list[str], chart: Chart, clock: _Clock) -> int | None:
    """`[Events]` into sections and text events; returns the tick of the first coda."""
    coda_tick = None
    for tick, kind, rest in _events(lines)[0]:
        if kind != "E":
            continue
        text = _unquote(rest)
        m = _SECTION_RE.match(text.strip())
        if m:
            chart.sections.append(Section(start=clock.seconds_at(tick), name=m.group(1), tick=tick))
        else:
            chart.events.append(TextEvent(time=clock.seconds_at(tick), text=text, tick=tick))
            if text.strip().strip("[]").strip().lower() == "coda" and coda_tick is None:
                coda_tick = tick
    chart.sections.sort(key=lambda s: s.tick or 0)
    for cur, nxt in zip(chart.sections, chart.sections[1:], strict=False):
        cur.end = nxt.start
    return coda_tick


def _read_tracks(
    sections: dict[str, list[str]],
    chart: Chart,
    clock: _Clock,
    coda_tick: int | None,
    ini: Mapping[str, object],
) -> None:
    """One `Track` per instrument section that holds anything."""
    parsed: dict[tuple[str, str], tuple[list, int]] = {}
    for name, lines in sections.items():
        m = _TRACK_RE.match(name)
        if m:
            parsed[_PARTS[m.group(2)], _DIFFS[m.group(1)]] = _events(lines)
    drum_type = _drum_type(parsed, ini)
    mix = _mix_events(parsed)
    for part, diff in sorted(parsed, key=lambda k: (k[0], _OUTPUT_ORDER.index(k[1]))):
        events, unparsed = parsed[part, diff]
        track = (
            _drums(diff, events, clock, drum_type, mix, coda_tick, ini)
            if part == "drums"
            else _frets(part, diff, events, clock, ini)
        )
        if track is None:
            continue
        if unparsed:
            track.settings["unparsed_lines"] = track.settings.get("unparsed_lines", 0) + unparsed
        chart.tracks.append(track)


# ── Text parsing ────────────────────────────────────────────────────────────────


def _read_lines(path: Path) -> list[str]:
    """Each line as UTF-8 (BOM tolerant), or latin-1 when it is not valid UTF-8."""
    out = []
    for raw in path.read_bytes().removeprefix(codecs.BOM_UTF8).splitlines():
        try:
            out.append(raw.decode("utf-8"))
        except UnicodeDecodeError:
            out.append(raw.decode("latin-1"))
    return out


def _split_sections(lines: list[str]) -> dict[str, list[str]]:
    """Section name (lower case) -> body lines; the first block of a name wins."""
    out: dict[str, list[str]] = {}
    name: str | None = None
    body: list[str] = []
    depth = False
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if not depth:
            m = _HEADER_RE.match(line)
            if m:
                name, body = m.group(1).strip().lower(), []
            elif line == "{" and name is not None:
                depth = True
            continue
        if line == "}":
            out.setdefault(name, body)  # type: ignore[arg-type]
            name, depth = None, False
        else:
            body.append(line)
    return out


def _kv(lines: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in lines:
        m = _KV_RE.match(line)
        if m:
            out[m.group(1)] = _unquote(m.group(2))
    return out


def _events(lines: list[str]) -> tuple[list[tuple[int, str, str]], int]:
    """(tick, type, rest) per line, stable-sorted by tick, and how many lines could not be read."""
    out, bad = [], 0
    for line in lines:
        m = _LINE_RE.match(line)
        if m:
            out.append((int(m.group(1)), m.group(2).upper(), m.group(3).strip()))
        else:
            bad += 1
    out.sort(key=lambda e: e[0])
    return out, bad


def _unquote(text: str) -> str:
    text = text.strip()
    return text[1:-1] if len(text) >= 2 and text[0] == text[-1] == '"' else text


def _to_int(value: str | None, default: int) -> int:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return default


def _to_float(value: str | None, default: float) -> float:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return default


def _ints(rest: str, count: int) -> list[int] | None:
    parts = rest.split()
    if len(parts) < count or not all(p.lstrip("-").isdigit() for p in parts[:count]):
        return None
    return [int(p) for p in parts[:count]]


def _span(
    kind: SpanKind, tick: int, tick_end: int, clock: _Clock, value: str | None = None
) -> Span:
    return Span(
        kind=kind,
        start=clock.seconds_at(tick),
        end=clock.seconds_at(tick_end),
        value=value,
        tick=tick,
        tick_end=tick_end,
    )


class _Phrases:
    """Specials and solo markers of one track, turned into half-open spans."""

    def __init__(self, clock: _Clock, track: Track, drums: bool, coda_tick: int | None):
        self.clock, self.track, self.drums, self.coda_tick = clock, track, drums, coda_tick
        self._solo: list[int] = []

    def special(self, tick: int, rest: str) -> bool:
        nums = _ints(rest, 2)
        if nums is None:
            return False
        kind_no, length = nums
        end = tick + length
        if kind_no == 2:
            self._add(SpanKind.STAR_POWER, tick, end)
        elif kind_no in _VERSUS:
            self._add(SpanKind.VERSUS, tick, end, _VERSUS[kind_no])
        elif self.drums and kind_no == 64:  # activation lane: the written end is inclusive
            bre = self.coda_tick is not None and tick >= self.coda_tick
            self._add(SpanKind.BIG_ROCK_ENDING if bre else SpanKind.FILL, tick, end + 1)
        elif self.drums and kind_no == 65:
            self._add(SpanKind.ROLL, tick, end)
        elif self.drums and kind_no == 66:
            self._add(SpanKind.SWELL, tick, end)
        else:
            self._add(SpanKind.RAW_NOTE, tick, end, f"S{kind_no}:{length}")
        return True

    def text(self, tick: int, text: str) -> bool:
        """True when the event was a solo marker (consumed)."""
        word = text.strip().lower()
        if word == "solo":
            self._solo.append(tick)
        elif word == "soloend":
            if not self._solo:
                self.track.settings["unparsed_lines"] = (
                    self.track.settings.get("unparsed_lines", 0) + 1
                )
            else:
                self._add(SpanKind.SOLO, self._solo.pop(), tick + 1)  # inclusive end -> half-open
        else:
            return False
        return True

    def finish(self) -> None:
        for tick in self._solo:  # a solo that never ends: zero-length, counted
            self._add(SpanKind.SOLO, tick, tick)
        if self._solo:
            self.track.settings["unterminated_phrases"] = len(self._solo)

    def _add(self, kind: SpanKind, tick: int, end: int, value: str | None = None) -> None:
        self.track.spans.append(_span(kind, tick, end, self.clock, value))


def _by_tick(events: list[tuple[int, str, str]]) -> dict[int, list[tuple[int, int]]]:
    """Tick -> [(note number, length)] for `N` lines (unreadable ones are skipped; see `_notes_bad`)."""
    out: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for tick, kind, rest in events:
        if kind == "N":
            nums = _ints(rest, 2)
            if nums is not None:
                out[tick].append((nums[0], nums[1]))
    return out


def _walk(track: Track, events: list[tuple[int, str, str]], clock: _Clock, phr: _Phrases) -> None:
    """Specials, text events and unreadable `N` lines, shared by guitar and drums."""
    for tick, kind, rest in events:
        if kind == "S":
            if not phr.special(tick, rest):
                track.settings["unparsed_lines"] = track.settings.get("unparsed_lines", 0) + 1
        elif kind == "E":
            text = _unquote(rest)
            if not phr.text(tick, text):
                track.text_events.append(
                    TextEvent(time=clock.seconds_at(tick), text=text, tick=tick)
                )
        elif kind == "N" and _ints(rest, 2) is None:
            track.settings["unparsed_lines"] = track.settings.get("unparsed_lines", 0) + 1
    phr.finish()
    track.spans.sort(key=lambda s: (s.tick, s.kind))


# ── 5-fret ──────────────────────────────────────────────────────────────────────


def _frets(part: str, diff: str, events, clock: _Clock, ini: Mapping[str, object]) -> Track | None:
    track = Track(part=part, difficulty=diff)  # type: ignore[arg-type]
    threshold = _hopo_threshold(clock.resolution or _DEFAULT_RESOLUTION, ini)
    cutoff = _ini_int(ini, "sustain_cutoff_threshold")
    track.settings.update(
        hopo_threshold_ticks=threshold,
        sustain_cutoff_ticks=0 if cutoff is None or cutoff == -1 else cutoff,
    )
    orphans = 0
    prev: tuple[int, frozenset[int]] | None = None
    for tick, items in sorted(_by_tick(events).items()):
        gems = sorted((n, ln) for n, ln in items if n in _FRETS)
        flip = any(n == 5 for n, _ in items)
        tap = any(n == 6 for n, _ in items)
        _add_raw_notes(track, tick, items, (*_FRETS, 5, 6), clock)
        if not gems:
            orphans += flip + tap
            continue
        lanes = frozenset(n for n, _ in gems)
        natural = _natural_hopo(prev, tick, lanes, threshold)
        kind = "tap" if tap else ("hopo" if natural != flip else "strum")
        track.notes += _fret_notes(tick, gems, kind, flip, tap, clock)
        prev = (tick, lanes)
    if orphans:
        track.settings["orphan_modifiers"] = orphans
    _walk(track, events, clock, _Phrases(clock, track, False, None))
    return track if (track.notes or track.spans or track.text_events) else None


def _hopo_threshold(res: int, ini: Mapping[str, object]) -> int:
    return _ini_int(ini, "hopo_frequency") or (
        (1 + res // 2) if _ini_bool(ini, "eighthnote_hopo") else (65 * res) // 192
    )


def _add_raw_notes(
    track: Track, tick: int, items: list[tuple[int, int]], known: tuple[int, ...], clock: _Clock
) -> None:
    """Note numbers with no meaning for this track become `RAW_NOTE` spans."""
    for n, ln in items:
        if n not in known:
            track.spans.append(_span(SpanKind.RAW_NOTE, tick, tick + ln, clock, f"{n}:{ln}"))


def _natural_hopo(
    prev: tuple[int, frozenset[int]] | None, tick: int, lanes: frozenset[int], threshold: int
) -> bool:
    """A single note close after a different one, before any forcing."""
    if prev is None or tick - prev[0] > threshold or len(lanes) != 1:
        return False
    return not (len(prev[1]) == 1 and lanes == prev[1])


def _fret_notes(
    tick: int, gems: list[tuple[int, int]], kind: str, flip: bool, tap: bool, clock: _Clock
) -> list[Note]:
    notes = []
    for lane, ln in gems:
        flags = [
            f
            for f, on in (
                (NoteFlag.OPEN, lane == OPEN),
                (NoteFlag.FORCE_FLIP, flip),
                (NoteFlag.TAP, tap),
            )
            if on
        ]
        notes.append(
            Note(
                onset=clock.seconds_at(tick),
                offset=clock.seconds_at(tick + ln),
                lane=lane,
                kind=kind,  # type: ignore[arg-type]
                flags=tuple(flags),
                tick=tick,
                tick_end=tick + ln,
            )
        )
    return notes


# ── Drums ───────────────────────────────────────────────────────────────────────


def _drum_type(parsed: dict, ini: Mapping[str, object]) -> str:
    """Part-wide, like the `.mid` decoder: ini, then cymbal markers, then a lane-5 gem."""
    notes = [
        n for (part, _), (events, _) in parsed.items() if part == "drums" for n, _ in _flat(events)
    ]
    if _ini_bool(ini, "five_lane_drums"):
        return "five_lane"
    if _ini_bool(ini, "pro_drums") or any(n in _CYMBAL_MARKERS for n in notes):
        return "four_lane_pro"
    return "five_lane" if 5 in notes else "four_lane"


def _flat(events) -> list[tuple[int, int]]:
    return [(n, ln) for items in _by_tick(events).values() for n, ln in items]


def _mix_events(parsed: dict) -> dict[str, list[tuple[int, NoteFlag | None]]]:
    """Disco-flip state changes per difficulty, pooled across the drum sections (as `.mid` does)."""
    diffs = ("easy", "medium", "hard", "expert")
    mix: dict[str, list[tuple[int, NoteFlag | None]]] = {d: [] for d in diffs}
    for (part, _), (events, _) in parsed.items():
        if part != "drums":
            continue
        for tick, kind, rest in events:
            m = _MIX_RE.match(_unquote(rest)) if kind == "E" else None
            if m:
                flag = {"d": NoteFlag.DISCO, "dnoflip": NoteFlag.DISCO_NOFLIP}.get(m.group(3))
                mix[diffs[int(m.group(1))]].append((tick, flag))
    for lst in mix.values():
        lst.sort(key=lambda e: e[0])
    return mix


def _cymbal(lane: int, drum_type: str, marked: bool) -> bool | None:
    if drum_type == "four_lane":
        return None
    if drum_type == "five_lane":
        return lane in (2, 4)
    return lane in (2, 3, 4) and marked  # pro: tom unless a cymbal marker covers it


def _drums(diff, events, clock, drum_type, mix, coda_tick, ini) -> Track | None:
    track = Track(part="drums", difficulty=diff)
    track.settings.update(
        drum_type=drum_type,
        pro_drums=drum_type == "four_lane_pro",
        five_lane_drums=drum_type == "five_lane",
    )
    orphans = 0
    for tick, items in sorted(_by_tick(events).items()):
        gems = sorted(
            (n for n, _ in items if n in _DRUM_GEMS),
            key=lambda n: (0 if n == 32 else n, n != 32),
        )
        markers = {_CYMBAL_MARKERS[n] for n, _ in items if n in _CYMBAL_MARKERS}
        accents = {n - 34 for n, _ in items if 34 <= n <= 39}
        ghosts = {n - 40 for n, _ in items if 40 <= n <= 45}
        lanes = {0 if n == 32 else n for n in gems}
        orphans += len(markers - lanes) + len(accents - lanes) + len(ghosts - lanes)
        _add_raw_notes(track, tick, items, _DRUM_KNOWN, clock)
        for n in gems:  # a 2x kick sorts before the plain kick, as in the .mid decoder
            disco = _state_at(mix[diff], tick)
            track.hits.append(_drum_hit(n, tick, markers, accents, ghosts, disco, drum_type, clock))
    if orphans:
        track.settings["orphan_modifiers"] = orphans
    _walk(track, events, clock, _Phrases(clock, track, True, coda_tick))
    return track if (track.hits or track.spans or track.text_events) else None


def _drum_hit(n, tick, markers, accents, ghosts, disco, drum_type, clock) -> DrumHit:
    lane = 0 if n == 32 else n
    flags = [
        f
        for f, on in (
            (NoteFlag.DOUBLE_KICK, n == 32),
            (NoteFlag.CYMBAL_MARKER, lane in markers),
            (NoteFlag.ACCENT, lane in accents),
            (NoteFlag.GHOST, lane in ghosts),
        )
        if on
    ]
    if disco is not None and lane in (1, 2):
        flags.append(disco)
    return DrumHit(
        time=clock.seconds_at(tick),
        lane=lane,
        cymbal=_cymbal(lane, drum_type, NoteFlag.CYMBAL_MARKER in flags),
        flags=tuple(flags),
        tick=tick,
    )
