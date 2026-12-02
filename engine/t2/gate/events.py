"""Chart events for the gate: Expert gems after the canon rules of R4 section 9, read from the chart file only.

Canon: drums drop the 2x kick (`.mid` note 95 / `.chart` N 32); gems on the same tick collapse into one
event that carries its lane set and cymbal set; 5-fret gems on one tick collapse into one event whose
sustain end is the latest of its gems. Time is chart seconds from tick 0 (the chart's own tempo map).

The reader is `t2.charts.notes` (it reads both formats with `clip=True`, so Phase Shift sysex bytes do
not crash it, finding 7.2 of R10). It does not import anything from the detectors, separation or STRUM.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from t2.charts.notes import Gem, read_notes
from t2.data.chartio import parse_song_ini

DRUM_LANE_NAMES = {0: "kick", 1: "snare", 2: "yellow", 3: "blue", 4: "green", 5: "orange"}
FRET_KINDS = ("guitar", "bass", "rhythm", "keys")
DRUM = "drums"


class ChartReadError(Exception):
    """The gate's reader cannot read this chart (gate status `untestable read_error`)."""


def kind_of(instrument: str) -> str:
    return "drums" if instrument == DRUM else "fret"


@dataclass
class Events:
    """Collapsed Expert events, sorted by time. All sequences have the same length."""

    t: np.ndarray  # chart seconds
    end: np.ndarray  # sustain end (== t when none)
    beat_s: np.ndarray  # seconds per beat at the event
    lanes: list[frozenset[int]]  # drums: lane numbers; fret: lane numbers, open = 7
    cym: list[frozenset[int]]  # drums: the lanes of the event that are cymbals
    instrument: str = DRUM

    def __len__(self) -> int:
        return len(self.t)

    @property
    def kind(self) -> str:
        return kind_of(self.instrument)

    def take(self, idx) -> Events:
        """Subset by boolean mask or integer index array."""
        idx = np.asarray(idx)
        if idx.dtype == bool:
            idx = np.flatnonzero(idx)
        return Events(
            self.t[idx],
            self.end[idx],
            self.beat_s[idx],
            [self.lanes[i] for i in idx],
            [self.cym[i] for i in idx],
            self.instrument,
        )

    def with_lanes(self, lanes: list[frozenset[int]], cym: list[frozenset[int]]) -> Events:
        return dataclasses.replace(self, lanes=lanes, cym=cym)

    def with_times(self, t: np.ndarray, end: np.ndarray | None = None) -> Events:
        return dataclasses.replace(self, t=t, end=t.copy() if end is None else end)

    def beat_pos(self) -> np.ndarray:
        """Beat position of each event, integrating the local beat length (exact for one tempo)."""
        if not len(self):
            return np.zeros(0)
        dt = np.diff(self.t, prepend=0.0)
        prev_len = np.concatenate([[self.beat_s[0]], self.beat_s[:-1]])
        return np.cumsum(dt / prev_len)


@dataclass
class ChartInfo:
    """Facts about the chart file that the hygiene check needs; none of them depends on the audio."""

    path: Path | None = None
    fmt: str = ""
    five_lane: bool = False
    has_pro_markers: bool = False  # a cymbal marker (.chart N 66-68) or tom marker (.mid 110-112)
    ini_pro_drums: bool = False
    n_double_kick: int = 0
    expert_gems: int = 0
    charter: str = ""
    sections: list[tuple[float, str]] = field(default_factory=list)

    @property
    def pro(self) -> bool:
        return self.ini_pro_drums or self.has_pro_markers


def chart_file(folder: Path) -> Path | None:
    for name in ("notes.mid", "notes.chart"):
        p = Path(folder) / name
        if p.is_file():
            return p
    return None


def _truthy(v: str | None) -> bool:
    return str(v).strip().lower() in ("true", "1", "yes")


def _mid_marker_notes(path: Path) -> set[int]:
    """Tom markers (110-112) present in PART DRUMS of a `.mid`."""
    import mido

    out: set[int] = set()
    mf = mido.MidiFile(str(path), clip=True)
    for tr in mf.tracks:
        name = next((m.name.strip().upper() for m in tr if m.type == "track_name"), "")
        if name != "PART DRUMS":
            continue
        out |= {m.note for m in tr if m.type == "note_on" and 110 <= m.note <= 112}
    return out


def read_events(
    folder: Path, instrument: str, difficulty: str = "X"
) -> tuple[Events, ChartInfo]:
    """Collapsed events of one instrument and difficulty (`X` Expert, `H` Hard for the simplification
    control) plus the chart facts. Raises `ChartReadError` when the file cannot be read."""
    folder = Path(folder)
    path = chart_file(folder)
    if path is None:
        raise ChartReadError("no notes.mid or notes.chart")
    try:
        tracks = read_notes(path)
    except Exception as e:  # noqa: BLE001 - any parser failure is a read_error row
        raise ChartReadError(f"{type(e).__name__}: {e}"[:200]) from e
    ini = parse_song_ini(folder / "song.ini")
    info = ChartInfo(
        path=path,
        fmt=path.suffix.lower().lstrip("."),
        ini_pro_drums=_truthy(ini.get("pro_drums")),
        charter=ini.get("charter", ini.get("frets", "")),
    )
    gems = tracks.get((instrument, difficulty), [])
    if instrument == DRUM:
        every = [g for (inst, _d), gs in tracks.items() if inst == DRUM for g in gs]
        info.five_lane = any(g.lane.startswith("5") for g in every)
        x = tracks.get((DRUM, "X"), [])
        info.expert_gems = len(x)
        info.n_double_kick = sum(1 for g in x if g.lane == "2x")
        if info.fmt == "chart":
            info.has_pro_markers = any(g.lane.endswith("c") for g in every)
        else:
            try:
                info.has_pro_markers = bool(_mid_marker_notes(path))
            except Exception:  # noqa: BLE001
                info.has_pro_markers = any(g.lane.endswith("c") for g in every)
    else:
        info.expert_gems = len(tracks.get((instrument, "X"), []))
    return collapse(gems, instrument), info


def collapse(gems: list[Gem], instrument: str) -> Events:
    groups: dict[float, list[Gem]] = {}
    for g in gems:
        if instrument == DRUM and g.lane == "2x":
            continue
        groups.setdefault(round(g.t, 5), []).append(g)
    ts, ends, beats, lanes, cyms = [], [], [], [], []
    for t in sorted(groups):
        gs = groups[t]
        ls: set[int] = set()
        cs: set[int] = set()
        for g in gs:
            base = g.lane.rstrip("c")
            n = 7 if base == "open" else int(base)
            ls.add(n)
            if g.lane.endswith("c"):
                cs.add(n)
        ts.append(gs[0].t)
        ends.append(max(g.t + g.sus for g in gs))
        beats.append(gs[0].beat_s)
        lanes.append(frozenset(ls))
        cyms.append(frozenset(cs))
    return Events(
        np.asarray(ts, float), np.asarray(ends, float), np.asarray(beats, float), lanes, cyms,
        instrument,
    )


# Drum classes (R10 section 2.5)
def drum_classes(ev: Events) -> dict[str, np.ndarray]:
    """K kick without snare, S snare without kick, C at least one cymbal and no tom, T at least one tom
    and no cymbal (a tom is lane 2-4 that is not marked cymbal)."""
    k, s, c, t = [], [], [], []
    for lanes, cym in zip(ev.lanes, ev.cym, strict=True):
        k.append(0 in lanes and 1 not in lanes)
        s.append(1 in lanes and 0 not in lanes)
        tom = bool((lanes & {2, 3, 4}) - cym)
        c.append(bool(cym) and not tom)
        t.append(tom and not cym)
    return {n: np.asarray(v, bool) for n, v in zip("KSCT", (k, s, c, t), strict=True)}


def load_sections(info: ChartInfo) -> list[tuple[float, str]]:
    """Section starts (chart seconds, name) from the chart's own events; empty when unreadable."""
    if info.path is None:
        return []
    try:
        if info.fmt == "chart":
            from t2.charts.chart_reader import read_chart_file

            ch = read_chart_file(info.path)
        else:
            from t2.charts.midi_meta import read_midi_meta

            ch = read_midi_meta(info.path)
        return [(float(s.start), str(s.name)) for s in ch.sections]
    except Exception:  # noqa: BLE001
        return []
