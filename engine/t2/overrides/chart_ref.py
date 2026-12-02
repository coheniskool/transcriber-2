"""A Clone Hero song folder as a reference for one part (T15).

`read_chart_part(folder, part)` returns a `Track` with `difficulty="expert"` in **chart time** (seconds from
chart tick 0, as `t2.schema.events` defines for charts). The caller aligns it to the audio
(`t2.overrides.align`) before it is used as an audio-time `analysis.json` part.

Drums reuse T10c's reader (`t2.bench.drum_score.read_chart_drums`: pro-drums cymbal/tom, 2x kick dropped).
5-fret parts (guitar, bass, rhythm, guitar_coop, keys) are read here: Expert gems on lanes GREEN..ORANGE
(.mid notes 96-100, .chart N 0-4) with sustain length; open notes (.chart N 7) become `OPEN`. HOPO/tap
resolution is not done (`Note.kind` stays None), so only onset, lane and length are claimed. Vocals have their own reader below. Pro and GHL
parts are not read (`UnsupportedPart`).

Vocals (R27): `read_chart_vocals(folder)` returns a `Track` with pitched notes 36..84 (pitch in MIDI
numbers; `PITCHLESS` flag for `#`/`^` lyrics and percussion notes 96/97), the lyric events verbatim
(markup kept), and PHRASE spans (.mid notes 105/106, .chart `phrase_start`/`phrase_end`). `.mid` goes through
S2c's `t2.charts.midi_meta`. A `.chart` has no vocal pitches: its notes list is empty and only lyrics and
phrases are read. `read_beat_fn` gives the reference chart's seconds -> beats map for the sustain metrics.

Tempo: the chart's own map (`chartio._TempoMap`, piecewise constant). song.ini `delay` is not applied;
the audio alignment absorbs it, and it is returned in `ChartRef.delay_ms` so a report can compare.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

from t2.bench.drum_score import read_chart_drums
from t2.data.chartio import _EVENT_RE, _SECTION_RE, _TempoMap, parse_song_ini, read_text
from t2.schema.events import (
    OPEN,
    Lyric,
    Note,
    NoteFlag,
    Part,
    Span,
    SpanKind,
    TempoChange,
    TempoMap,
    Track,
)


class UnsupportedPart(ValueError):
    """The part cannot be read from a chart (pro and GHL parts)."""


#: part -> .mid track names (upper case), .chart section suffix
_MID_NAMES: dict[str, tuple[str, ...]] = {
    "guitar": ("PART GUITAR", "T1 GEMS"),
    "guitar_coop": ("PART GUITAR COOP",),
    "bass": ("PART BASS",),
    "rhythm": ("PART RHYTHM",),
    "keys": ("PART KEYS",),
}
_CHART_SUFFIX = {
    "guitar": "Single",
    "guitar_coop": "DoubleGuitar",
    "bass": "DoubleBass",
    "rhythm": "DoubleRhythm",
    "keys": "Keyboard",
}
SUPPORTED: tuple[str, ...] = ("drums", *_MID_NAMES)


@dataclass(slots=True)
class ChartRef:
    """A part read from a chart folder: the track plus what the folder said about itself."""

    track: Track
    folder: Path
    fmt: str  # "mid" or "chart"
    delay_ms: float | None = None  # song.ini `delay`, not applied
    meta: dict[str, str] = field(default_factory=dict)  # name, artist, charter, icon

    @property
    def times(self) -> list[float]:
        t = self.track
        return sorted([h.time for h in t.hits] if t.hits else [n.onset for n in t.notes])


def _chart_file(folder: Path) -> Path:
    for name in ("notes.mid", "notes.chart"):
        if (folder / name).is_file():
            return folder / name
    raise FileNotFoundError(f"no notes.mid or notes.chart in {folder}")


def read_chart_part(folder: Path, part: Part, *, raw_sustains: bool = False) -> ChartRef:
    """Expert `part` of the chart folder (or a notes.mid / notes.chart file) as a chart-time `Track`.

    5-fret open notes are lane `OPEN` (7) with flag `OPEN` in both formats (S2a, R4 section 9): `.chart` N 7,
    and `.mid` Phase Shift sysex or ENHANCED_OPENS. With `raw_sustains` every written length is kept (the bench
    canonicalises sustains itself, R4 section 9); without it a length under a 1/16 note is dropped (override path).
    """
    folder = Path(folder)
    chart = folder if folder.is_file() else _chart_file(folder)
    root = chart.parent
    ini = parse_song_ini(root / "song.ini") if (root / "song.ini").is_file() else {}
    delay = ini.get("delay")
    try:
        delay_ms = float(delay) if delay is not None else None
    except ValueError:
        delay_ms = None
    meta = {k: ini[k] for k in ("name", "artist", "charter", "icon") if k in ini}
    if part == "drums":
        ref = read_chart_drums(chart)
        # Pro information needs song.ini `pro_drums = True` AND the markers (R10 `pro_markers_missing`): a
        # file without either is not pro, and its cymbal flags are cleared so no metric reads them.
        ini_pro = str(ini.get("pro_drums", "")).strip().lower() in ("true", "1")
        has_markers = any(h.cymbal is not None for h in ref.hits)
        hits = ref.hits if (ini_pro and has_markers) else [replace(h, cymbal=None) for h in ref.hits]
        track = Track(
            part="drums",
            hits=hits,
            settings={
                "five_lane_drums": ref.five_lane,
                "pro_drums": ini_pro and has_markers,
                "pro_markers_missing": ini_pro and not has_markers,
            },
        )
        fmt = ref.fmt
    elif part in _MID_NAMES:
        fmt = "mid" if chart.suffix.lower() == ".mid" else "chart"
        if fmt == "mid":
            notes = _read_mid(chart, part, ini, raw_sustains)
        else:
            notes = _read_chart(chart, part, raw_sustains)
        track = Track(part=part, notes=notes)
    else:
        raise UnsupportedPart(f"{part}: a chart reference supports {', '.join(SUPPORTED)}")
    return ChartRef(track=track, folder=root, fmt=fmt, delay_ms=delay_ms, meta=meta)


def _read_mid(path: Path, part: str, ini: dict | None = None, raw: bool = False) -> list[Note]:
    """Expert gems of `part` through S2a's decoder (opens, sysex and ENHANCED_OPENS included)."""
    from t2.charts.midi_notes import read_midi_chart

    chart = read_midi_chart(path, ini)
    ppq = chart.tempo.resolution or 480
    seen: set[tuple[int, int]] = set()
    out: list[Note] = []
    track = next((t for t in chart.tracks if t.part == part and t.difficulty == "expert"), None)
    for n in sorted(track.notes if track else [], key=lambda n: (n.tick or 0, n.lane or 0)):
        key = (n.tick or 0, n.lane if n.lane is not None else -1)
        if key in seen:
            continue
        seen.add(key)
        length = (n.tick_end or 0) - (n.tick or 0)
        sustain = length > 0 if raw else length >= ppq // 4
        out.append(
            Note(
                onset=n.onset,
                offset=n.offset if sustain else n.onset,
                lane=n.lane,
                flags=n.flags,
                tick=n.tick,
                tick_end=n.tick_end if sustain else n.tick,
            )
        )
    return out


def _read_chart(path: Path, part: str, raw: bool = False) -> list[Note]:
    text = read_text(path)
    resolution, bpms, section = 192, [], ""
    gems: list[tuple[int, int, int]] = []
    want = "Expert" + _CHART_SUFFIX[part]
    for line in text.splitlines():
        m = _SECTION_RE.match(line.strip())
        if m:
            section = m.group(1)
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
            if kind == "B" and rest and rest[0].isdigit() and int(rest[0]) > 0:
                bpms.append((tick, int(rest[0]) / 1000.0))
        elif section == want and kind == "N" and len(rest) >= 1 and rest[0].isdigit():
            lane = int(rest[0])
            if lane in (0, 1, 2, 3, 4, 7):
                length = int(rest[1]) if len(rest) > 1 and rest[1].isdigit() else 0
                gems.append((tick, tick + length, OPEN if lane == 7 else lane))
    tm = _TempoMap(resolution, [(t, 60.0 / b) for t, b in bpms] or [(0, 0.5)])
    return _to_notes(gems, tm, resolution, raw)


def _to_notes(
    gems: list[tuple[int, int, int]], tm: _TempoMap, ppq: int, raw: bool = False
) -> list[Note]:
    """Gems -> notes; one note per (tick, lane); a sustain shorter than a 1/16 is treated as none."""
    seen: set[tuple[int, int]] = set()
    notes: list[Note] = []
    for t0, t1, lane in sorted(gems):
        if (t0, lane) in seen:
            continue
        seen.add((t0, lane))
        sustain = t1 > t0 if raw else t1 - t0 >= ppq // 4
        on = tm.at(t0)
        notes.append(
            Note(
                onset=on,
                offset=tm.at(t1) if sustain else on,
                lane=lane,
                flags=(NoteFlag.OPEN,) if lane == OPEN else (),
                tick=t0,
                tick_end=t1 if sustain else t0,
            )
        )
    return notes


# ── vocals (R27) ────────────────────────────────────────────────────────────────


def read_chart_vocals(folder: Path) -> ChartRef:
    """PART VOCALS of a chart folder (or notes.mid / notes.chart file) as a chart-time `Track` (R27).

    Kept apart from `read_chart_part`: the override path aligns instrument parts to audio and does not
    take vocals. Harmonies are not read.
    """
    folder = Path(folder)
    chart = folder if folder.is_file() else _chart_file(folder)
    root = chart.parent
    ini = parse_song_ini(root / "song.ini") if (root / "song.ini").is_file() else {}
    try:
        delay_ms = float(ini["delay"]) if "delay" in ini else None
    except ValueError:
        delay_ms = None
    meta = {k: ini[k] for k in ("name", "artist", "charter", "icon") if k in ini}
    fmt = "mid" if chart.suffix.lower() == ".mid" else "chart"
    track = _read_vocals_mid(chart) if fmt == "mid" else _read_vocals_chart(chart)
    return ChartRef(track=track, folder=root, fmt=fmt, delay_ms=delay_ms, meta=meta)


def _read_vocals_mid(path: Path) -> Track:
    from t2.charts.midi_meta import read_midi_meta

    for tr in read_midi_meta(path).tracks:
        if tr.part == "vocals":
            return tr
    return Track(part="vocals")


def _read_vocals_chart(path: Path) -> Track:
    """Lyrics and phrases from a `.chart` [Events] section (the format carries no vocal pitches)."""
    text = read_text(path)
    resolution, bpms, section = 192, [], ""
    lyrics: list[tuple[int, str]] = []
    phrase: list[tuple[int, str]] = []
    for line in text.splitlines():
        m = _SECTION_RE.match(line.strip())
        if m:
            section = m.group(1)
            continue
        if section == "Song":
            k, _, v = line.partition("=")
            if k.strip().lower() == "resolution" and v.strip().isdigit():
                resolution = int(v.strip())
            continue
        em = _EVENT_RE.match(line)
        if not em:
            continue
        tick, kind, rest = int(em.group(1)), em.group(2), em.group(3)
        if (
            section == "SyncTrack"
            and kind == "B"
            and rest.split()[:1]
            and rest.split()[0].isdigit()
        ):
            if int(rest.split()[0]) > 0:
                bpms.append((tick, int(rest.split()[0]) / 1000.0))
        elif section == "Events" and kind == "E":
            word, _, arg = rest.partition(" ")
            if word == "lyric":
                lyrics.append((tick, arg.strip()))
            elif word in ("phrase_start", "phrase_end"):
                phrase.append((tick, word))
    tm = _TempoMap(resolution, [(t, 60.0 / b) for t, b in bpms] or [(0, 0.5)])
    out = Track(part="vocals")
    out.lyrics = [Lyric(time=tm.at(t), text=x, tick=t) for t, x in sorted(lyrics)]
    start = None
    for tick, word in sorted(phrase, key=lambda p: (p[0], p[1] == "phrase_start")):
        if word == "phrase_start":
            start = tick
        elif start is not None:
            out.spans.append(
                Span(SpanKind.PHRASE, tm.at(start), tm.at(tick), tick=start, tick_end=tick)
            )
            start = None
    return out


def read_beat_fn(path: Path) -> Callable[[float], float]:
    """Chart seconds -> beats (quarter notes) from the chart's own tempo map (piecewise constant)."""
    path = Path(path)
    chart = path if path.is_file() else _chart_file(path)
    if chart.suffix.lower() == ".mid":
        from t2.charts.midi_meta import read_midi_meta

        tm = read_midi_meta(chart).tempo
        ppq = tm.resolution or 480
        return lambda sec: tm.tick_at(max(sec, 0.0)) / ppq
    text = read_text(chart)
    resolution, bpms, section = 192, [], ""
    for line in text.splitlines():
        m = _SECTION_RE.match(line.strip())
        if m:
            section = m.group(1)
            continue
        if section == "Song":
            k, _, v = line.partition("=")
            if k.strip().lower() == "resolution" and v.strip().isdigit():
                resolution = int(v.strip())
            continue
        em = _EVENT_RE.match(line)
        if em and section == "SyncTrack" and em.group(2) == "B":
            rest = em.group(3).split()
            if rest and rest[0].isdigit() and int(rest[0]) > 0:
                bpms.append((int(em.group(1)), int(rest[0]) / 1000.0))
    tm = TempoMap(resolution=resolution)
    tm.tempos = [TempoChange(time=0.0, bpm=b, tick=t) for t, b in sorted(bpms)]
    for c in tm.tempos:
        c.time = tm.seconds_at(c.tick)
    return lambda sec: tm.tick_at(max(sec, 0.0)) / resolution
