"""Damaged chart files for R12 (SPEC-chart-gate.md section 6.2): 1 % drift, ~15 % deleted section,
kick-snare swap.

The damage is chosen with R11's mutation machinery on the chart's `Events` (`t2.gate.mutate.drift`,
`delete_section`, `swap_kick_snare`), then written into a copy of the `.mid` so Clone Hero plays it.
Every written file is read back with the gate's own reader and compared with the mutated `Events`
(`verify`), so the chart Aaron plays is the chart the mutation describes. CPU only.

Only `.mid` is supported: the three Tier 1 songs the R9 rule reserves are `.mid` (Neversoft, Harmonix),
and a `.chart` raises `DamageError` rather than guessing.
"""

from __future__ import annotations

from pathlib import Path

import mido
import numpy as np

from t2.data.chartio import _MIDI_TRACK, _TempoMap
from t2.gate.events import Events, read_events
from t2.gate.mutate import SEED, delete_section, drift, swap_kick_snare

DRIFT_RATE = 0.01
DELETE_FRAC = 0.15
KICK_X, SNARE_X = 96, 97  # Expert kick and red, `t2.charts.notes._MIDI_DIFF_BASE[96]`
GEM_LOW, GEM_HIGH = 60, 100  # every difficulty's gems (and the 2x kick at 95); markers sit above


class DamageError(Exception):
    """The chart cannot be damaged as asked (wrong format, no drum track, no section found)."""


def _check_mid(src: Path) -> None:
    if Path(src).suffix.lower() != ".mid":
        raise DamageError(f"only .mid charts can be damaged here, got {Path(src).name}")


def _drum_track_indices(mf: mido.MidiFile) -> list[int]:
    out = []
    for i, tr in enumerate(mf.tracks):
        name = next((m.name.strip().upper() for m in tr if m.type == "track_name"), "")
        if _MIDI_TRACK.get(name) == "drums":
            out.append(i)
    if not out:
        raise DamageError("no PART DRUMS track")
    return out


def _absolute(track: mido.MidiTrack) -> list[tuple[int, mido.Message]]:
    t = 0
    out = []
    for m in track:
        t += m.time
        out.append((t, m))
    return out


def _relative(items: list[tuple[int, mido.Message]]) -> mido.MidiTrack:
    tr = mido.MidiTrack()
    prev = 0
    for t, m in items:
        tr.append(m.copy(time=t - prev))
        prev = t
    return tr


def write_drift(src: Path, dst: Path, rate: float = DRIFT_RATE) -> None:
    """Every tempo multiplied by `1 + rate`, so every time becomes `time * (1 + rate)`."""
    _check_mid(src)
    mf = mido.MidiFile(str(src), clip=True)
    seen = False
    for tr in mf.tracks:
        for m in tr:
            if m.type == "set_tempo":
                m.tempo = round(m.tempo * (1 + rate))
                seen = True
    if not seen:  # a chart with no tempo event runs at 120 BPM
        mf.tracks[0].insert(0, mido.MetaMessage("set_tempo", tempo=round(500000 * (1 + rate))))
    mf.save(str(dst))


def write_swap(src: Path, dst: Path) -> None:
    """Expert kick and snare notes exchanged in the drum track."""
    _check_mid(src)
    mf = mido.MidiFile(str(src), clip=True)
    for i in _drum_track_indices(mf):
        for m in mf.tracks[i]:
            if m.type in ("note_on", "note_off") and m.note in (KICK_X, SNARE_X):
                m.note = SNARE_X if m.note == KICK_X else KICK_X
    mf.save(str(dst))


def write_delete(src: Path, dst: Path, t0: float, t1: float) -> int:
    """Remove every drum gem (all difficulties) whose onset lies in [t0, t1] seconds. Returns how many
    note-ons were removed. A note-off follows its note-on, so a removed note leaves no stray off."""
    _check_mid(src)
    mf = mido.MidiFile(str(src), clip=True)
    ppq = mf.ticks_per_beat or 480
    tempos = sorted(
        (t, m.tempo / 1e6) for tr in mf.tracks for t, m in _absolute(tr) if m.type == "set_tempo"
    )
    tm = _TempoMap(ppq, tempos or [(0, 0.5)])
    removed = 0
    for i in _drum_track_indices(mf):
        keep: list[tuple[int, mido.Message]] = []
        dropped_open: dict[int, int] = {}  # note -> count of removed note-ons awaiting their off
        for t, m in _absolute(mf.tracks[i]):
            if m.type in ("note_on", "note_off") and GEM_LOW <= m.note <= GEM_HIGH:
                is_on = m.type == "note_on" and m.velocity > 0
                if is_on and t0 <= tm.at(t) <= t1:
                    dropped_open[m.note] = dropped_open.get(m.note, 0) + 1
                    removed += 1
                    continue
                if not is_on and dropped_open.get(m.note, 0) > 0:
                    dropped_open[m.note] -= 1
                    continue
            keep.append((t, m))
        mf.tracks[i] = _relative(keep)
    mf.save(str(dst))
    return removed


def removed_range(before: Events, after: Events) -> tuple[float, float]:
    """First and last onset removed by `delete_section` (it removes one contiguous stretch)."""
    gone = ~np.isin(np.round(before.t, 5), np.round(after.t, 5))
    if not gone.any():
        raise DamageError("the mutation removed nothing")
    return float(before.t[gone].min()) - 1e-4, float(before.t[gone].max()) + 1e-4


def make_damaged(src_folder: Path, dst_notes: Path, kind: str, sig=None, floor_db: float = -30.0):
    """Write the damaged `notes.mid` for `kind` and return `(mutated Events, details dict)`.
    `sig` is the drum-stem `Signal` (only the deleted-section kind needs it, to place the gap where the
    stem is playing; the offset is taken as 0, the gap is 15 % of the song so a small offset is immaterial)."""
    src = Path(src_folder) / "notes.mid"
    if not src.is_file():
        raise DamageError(f"no notes.mid in {src_folder}")
    ev, _info = read_events(Path(src_folder), "drums")
    if kind == "drift_1pct":
        write_drift(src, dst_notes, DRIFT_RATE)
        return drift(ev, DRIFT_RATE), {"rate": DRIFT_RATE}
    if kind == "swap_kick_snare":
        write_swap(src, dst_notes)
        return swap_kick_snare(ev), {}
    if kind == "delete_15pct":
        if sig is None:
            raise DamageError("delete_15pct needs the drum stem signal")
        rng = np.random.default_rng(SEED + 7)
        mut = delete_section(ev, sig, 0.0, DELETE_FRAC, rng, {"floor_db": floor_db})
        if mut is None:
            raise DamageError("no stretch of the stem fits a 15 % deleted section")
        t0, t1 = removed_range(ev, mut)
        n = write_delete(src, dst_notes, t0, t1)
        return mut, {"t0": round(t0, 3), "t1": round(t1, 3), "notes_removed": n}
    raise DamageError(f"unknown damage kind {kind!r}")


def verify(expected: Events, written_folder: Path, tol_s: float = 0.002) -> list[str]:
    """Read the written chart back with the gate's reader; return the differences (empty when equal).
    Compared: event count, times (within `tol_s`) and lane sets."""
    got, _ = read_events(Path(written_folder), "drums")
    problems = []
    if len(got) != len(expected):
        return [f"event count {len(got)} != expected {len(expected)}"]
    dt = np.abs(got.t - expected.t)
    if len(dt) and float(dt.max()) > tol_s:
        problems.append(f"max time error {dt.max() * 1000:.2f} ms")
    if got.lanes != expected.lanes:
        n = sum(1 for a, b in zip(got.lanes, expected.lanes, strict=True) if a != b)
        problems.append(f"{n} events with different lanes")
    return problems
