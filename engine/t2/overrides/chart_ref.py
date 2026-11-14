"""A Clone Hero song folder as a reference for one part (T15).

`read_chart_part(folder, part)` returns a `Track` with `difficulty="expert"` in **chart time** (seconds from
chart tick 0, as `t2.schema.events` defines for charts). The caller aligns it to the audio
(`t2.overrides.align`) before it is used as an audio-time `analysis.json` part.

Drums reuse T10c's reader (`t2.bench.drum_score.read_chart_drums`: pro-drums cymbal/tom, 2x kick dropped).
5-fret parts (guitar, bass, rhythm, guitar_coop, keys) are read here: Expert gems on lanes GREEN..ORANGE
(.mid notes 96-100, .chart N 0-4) with sustain length; open notes (.chart N 7) become `OPEN`. HOPO/tap
resolution is not done (`Note.kind` stays None), so only onset, lane and length are claimed. Vocals and pro
parts are not read (`UnsupportedPart`).

Tempo: the chart's own map (`chartio._TempoMap`, piecewise constant). song.ini `delay` is not applied;
the audio alignment absorbs it, and it is returned in `ChartRef.delay_ms` so a report can compare.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import mido

from t2.bench.drum_score import read_chart_drums
from t2.data.chartio import _EVENT_RE, _SECTION_RE, _TempoMap, parse_song_ini, read_text
from t2.schema.events import OPEN, Note, Part, Track


class UnsupportedPart(ValueError):
    """The part cannot be read from a chart (vocals, pro and GHL parts)."""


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
_MID_EXPERT = {96: 0, 97: 1, 98: 2, 99: 3, 100: 4}  # note -> lane GREEN..ORANGE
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


def read_chart_part(folder: Path, part: Part) -> ChartRef:
    """Expert `part` of the chart folder (or a notes.mid / notes.chart file) as a chart-time `Track`."""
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
        track = Track(
            part="drums",
            hits=ref.hits,
            settings={"five_lane_drums": ref.five_lane, "pro_drums": any(
                h.cymbal is not None for h in ref.hits
            )},
        )  # fmt: skip
        fmt = ref.fmt
    elif part in _MID_NAMES:
        fmt = "mid" if chart.suffix.lower() == ".mid" else "chart"
        notes = _read_mid(chart, part) if fmt == "mid" else _read_chart(chart, part)
        track = Track(part=part, notes=notes)
    else:
        raise UnsupportedPart(f"{part}: a chart reference supports {', '.join(SUPPORTED)}")
    return ChartRef(track=track, folder=root, fmt=fmt, delay_ms=delay_ms, meta=meta)


def _read_mid(path: Path, part: str) -> list[Note]:
    mf = mido.MidiFile(str(path), clip=True)
    ppq = mf.ticks_per_beat or 480
    tempos: list[tuple[int, float]] = []
    gems: list[tuple[int, int, int]] = []  # (start, end, lane)
    for tr in mf.tracks:
        tick, name = 0, ""
        open_: dict[int, int] = {}
        local: list[tuple[int, int, int]] = []
        for msg in tr:
            tick += msg.time
            if msg.type == "set_tempo":
                tempos.append((tick, msg.tempo / 1e6))
            elif msg.type == "track_name" and not name:
                name = msg.name.strip().upper()
            elif msg.type in ("note_on", "note_off") and msg.note in _MID_EXPERT:
                if msg.type == "note_on" and msg.velocity > 0:
                    open_[msg.note] = tick
                elif msg.note in open_:
                    local.append((open_.pop(msg.note), tick, _MID_EXPERT[msg.note]))
        if name in _MID_NAMES[part]:
            local += [(t0, tick, _MID_EXPERT[n]) for n, t0 in open_.items()]
            gems = local
    tm = _TempoMap(ppq, tempos)
    return _to_notes(gems, tm, ppq)


def _read_chart(path: Path, part: str) -> list[Note]:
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
    return _to_notes(gems, tm, resolution)


def _to_notes(gems: list[tuple[int, int, int]], tm: _TempoMap, ppq: int) -> list[Note]:
    """Gems -> notes; one note per (tick, lane); a sustain shorter than a 1/16 is treated as none."""
    seen: set[tuple[int, int]] = set()
    notes: list[Note] = []
    for t0, t1, lane in sorted(gems):
        if (t0, lane) in seen:
            continue
        seen.add((t0, lane))
        sustain = t1 - t0 >= ppq // 4
        on = tm.at(t0)
        notes.append(
            Note(
                onset=on,
                offset=tm.at(t1) if sustain else on,
                lane=lane,
                tick=t0,
                tick_end=t1 if sustain else t0,
            )
        )
    return notes
