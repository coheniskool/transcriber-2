"""Guitar Pro and MIDI files as a reference for one part (T15).

Libraries (licences checked 2026-11-13):
- Guitar Pro (.gp3/.gp4/.gp5): PyGuitarPro 0.11, **LGPL-3.0-only**. Imported unmodified as a separate pip
  package, so t2's own licence is untouched; it must stay a replaceable package (do not vendor-patch it or
  freeze it into a single binary). .gpx and .gp (GP6/7+) are not supported by it: `UnsupportedTab`.
- MIDI: mido 1.3.3, MIT (already a dependency).

Both give a `Track` in **score time**: seconds from the first tick of the file at the file's own tempo
(Guitar Pro: bar tempos, mixtable tempo changes, repeats and alternate endings unrolled). A score is not a
recording, so the result must be aligned (`t2.overrides.align`); a tab played with a human's rubato or a
different tempo than the recording drifts and the aligner's window spread says so.

Drums (a GP percussion track or MIDI channel 10) map to the CH lanes by General MIDI drum note:
kick 35/36 -> 0, snare 37-40 -> 1, hi-hat 42/44/46 and high toms 48/50 -> 2 (yellow), ride 51/53/59 and mid
toms 45/47 -> 3 (blue), crash 49/52/55/57 and low toms 41/43 -> 4 (green); `cymbal` is True for
hat/ride/crash, False for toms. Anything else is dropped and counted in `TabRef.dropped`.
Pitched parts keep MIDI `pitch` (Guitar Pro: open-string pitch + fret + capo), `lane=None`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import mido

from t2.data.chartio import _TempoMap
from t2.overrides.chart_ref import SUPPORTED, read_chart_part
from t2.schema.events import DrumHit, Note, Part, Track

GM_DRUM_LANE: dict[int, tuple[int, bool | None]] = {
    **{n: (0, None) for n in (35, 36)},
    **{n: (1, None) for n in (37, 38, 39, 40)},
    **{n: (2, True) for n in (42, 44, 46)},
    **{n: (2, False) for n in (48, 50)},
    **{n: (3, True) for n in (51, 53, 59)},
    **{n: (3, False) for n in (45, 47)},
    **{n: (4, True) for n in (49, 52, 55, 57)},
    **{n: (4, False) for n in (41, 43)},
}
GP_EXT = (".gp3", ".gp4", ".gp5")
MIDI_EXT = (".mid", ".midi")


class UnsupportedTab(ValueError):
    """The file type, or a requested track, cannot be read.

    `candidates` lists the tracks a refusal could not choose between (empty when not a track tie), so a
    caller (e.g. an audio-based tiebreak) can act on them without parsing the message."""

    def __init__(self, message: str = "", candidates: list[Candidate] | None = None):
        super().__init__(message)
        self.candidates: list[Candidate] = list(candidates or [])


@dataclass(slots=True)
class TabRef:
    track: Track
    path: Path
    kind: str  # "guitarpro", "midi" or "midi-chart" (a Rock Band layout, read as a chart)
    title: str | None = None
    tempo_bpm: float | None = None
    track_name: str | None = None
    dropped: dict[str, int] = field(default_factory=dict)
    track_index: int | None = None  # which track of the file was read (None for a Rock Band layout)

    @property
    def times(self) -> list[float]:
        t = self.track
        return sorted([h.time for h in t.hits] if t.hits else [n.onset for n in t.notes])


# ── Track choice (R17) ──────────────────────────────────────────────────────────

NAME_HINTS: dict[str, tuple[str, ...]] = {
    "drums": ("drum", "perc", "kit"),
    "guitar": ("guitar", "gtr", "lead"),
    "rhythm": ("rhythm", "rhy"),
    "bass": ("bass",),
    "keys": ("key", "piano", "organ", "synth", "clav", "rhodes", "wurli", "pad"),
}
# General MIDI programs (0-based) that suggest each part.
PROGRAM_HINTS: dict[str, range] = {
    "guitar": range(24, 32),
    "rhythm": range(24, 32),
    "bass": range(32, 40),
    "keys": range(24),
}


# A track whose name says it is another instrument is not that part, even when its program fits
# (a "Mandolin" track on program 24 is not the guitar). Applied before the name/program narrowing.
_PLUCKED_OTHERS = ("mandolin", "banjo", "ukulele", "uke", "sitar", "violin", "fiddle", "voice",
                   "vocal", "bagpipe")  # fmt: skip
NAME_EXCLUDES: dict[str, tuple[str, ...]] = {"guitar": _PLUCKED_OTHERS, "rhythm": _PLUCKED_OTHERS}


@dataclass(slots=True)
class Candidate:
    index: int
    name: str
    program: int | None
    drum: bool
    notes: int

    def describe(self) -> str:
        prog = "" if self.program is None else f", program {self.program}"
        kind = "drums" if self.drum else "pitched"
        return f"[{self.index}] {self.name or '(unnamed)'!r} ({kind}{prog}, {self.notes} notes)"


def _name_matches(part: str, name: str) -> bool:
    n = name.lower()
    if part == "guitar" and any(h in n for h in NAME_HINTS["rhythm"]):
        return (
            False  # "guitar" means the lead/main guitar; a rhythm track belongs to the rhythm part
        )
    return any(h in n for h in NAME_HINTS.get(part, ()))


def _name_excluded(part: str, name: str) -> bool:
    n = name.lower()
    return any(x in n for x in NAME_EXCLUDES.get(part, ()))


def _program_matches(part: str, program: int | None, *, strong: bool = True) -> bool:
    """Does the General MIDI `program` fit `part`? The synth lead/pad range 80-95 counts for keys only
    as weak evidence (`strong=False`): a synth or voice pad alone must not choose the keys track."""
    if program is None:
        return False
    if part == "keys" and 80 <= program <= 95:  # synth lead / pad
        return not strong
    return program in PROGRAM_HINTS.get(part, range(0))


def choose_track(
    cands: list[Candidate], part: str, track: int | str | None, path: Path
) -> Candidate:
    """The one track of `cands` (every track of the file) to read for `part`.

    Explicit `track` (index, or a name matched case-insensitively as a substring; an exact name wins):
    that track, or an error. Otherwise: tracks of the right kind (percussion or pitched, with notes);
    one left -> it; several -> narrow to those whose name fits the part, then to those whose General MIDI
    program fits; still several -> refuse and list them. Never guesses between tracks."""
    if isinstance(track, int | str):
        return _explicit_track(cands, part, track, path)
    pool = [c for c in cands if c.drum == (part == "drums") and c.notes > 0]
    if not pool:
        raise UnsupportedTab(f"no {'drum' if part == 'drums' else 'pitched'} track with notes")
    if len(pool) > 1:
        pool = _narrow(pool, part)
    if len(pool) > 1:
        raise UnsupportedTab(
            f"{len(pool)} tracks in {path.name} could be {part} and neither name nor MIDI program "
            "settles it: "
            + "; ".join(c.describe() for c in pool)
            + f". Pass --track {part}=INDEX|NAME to choose.",
            candidates=pool,
        )
    return pool[0]


def _explicit_track(cands: list[Candidate], part: str, track: int | str, path: Path) -> Candidate:
    """The track the user named, by index or by (part of) its name."""
    if isinstance(track, int):
        by_index = {c.index: c for c in cands}
        if track not in by_index:
            raise UnsupportedTab(f"track {track} out of range (file has {len(cands)} tracks)")
        return by_index[track]
    low = track.lower()
    exact = [c for c in cands if c.name.strip().lower() == low]
    hits = exact or [c for c in cands if low in c.name.lower()]
    if len(hits) == 1:
        return hits[0]
    if not hits:
        raise UnsupportedTab(f"no track named like {track!r}: {[c.name for c in cands]}")
    raise UnsupportedTab(
        f"track name {track!r} matches several tracks in {path.name}: "
        + "; ".join(c.describe() for c in hits)
        + f". Pass --track {part}=INDEX to pick one."
    )


def _narrow(pool: list[Candidate], part: str) -> list[Candidate]:
    """Several tracks of the right kind: drop other instruments, then prefer name, then program."""
    kept = [c for c in pool if not _name_excluded(part, c.name)]
    pool = kept or pool  # never exclude down to nothing
    if len(pool) == 1:
        return pool
    for keep in (
        lambda c: _name_matches(part, c.name),
        lambda c: _program_matches(part, c.program),  # strong program evidence only
    ):
        sub = [c for c in pool if keep(c)]
        if sub:
            pool = sub
        if len(pool) == 1:
            break
    return pool


#: `--track PART=auto-follow`: choose between tied tracks by how well each follows the part's audio.
AUTO_FOLLOW = "auto-follow"


def choose_by_audio(
    cands: list[Candidate], score: Callable[[int], float], margin: float = 0.10
) -> Candidate:
    """The candidate whose audio score (the part's follow kappa) beats the runner-up by at least `margin`.

    `score(track_index)` is called once per candidate. A tie within `margin` is refused, with both scores in
    the message: this never guesses. One candidate is returned as is."""
    if not cands:
        raise UnsupportedTab("no candidate tracks to choose between")
    if len(cands) == 1:
        return cands[0]
    scored = sorted(((float(score(c.index)), c) for c in cands), key=lambda sc: -sc[0])
    (best, top), (second, _) = scored[0], scored[1]
    if best - second < margin:
        raise UnsupportedTab(
            "the audio does not settle which track it is: "
            + "; ".join(f"{c.describe()} kappa {v:.3f}" for v, c in scored)
            + f" (the best must beat the next by {margin:.2f}). Pass --track PART=INDEX|NAME to choose.",
            candidates=cands,
        )
    return top


def read_tab(path: Path, part: Part, track: int | str | None = None) -> TabRef:
    """`part` of a Guitar Pro or MIDI file. `track`: index or (part of a) name. Without it the track is
    chosen by `choose_track` (name, then General MIDI program) and an ambiguous file is refused."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext in GP_EXT:
        return _read_gp(path, part, track)
    if ext in MIDI_EXT:
        return _read_midi(path, part, track)
    raise UnsupportedTab(
        f"{path.name}: only {', '.join(GP_EXT + MIDI_EXT)} are supported "
        "(PyGuitarPro cannot read .gpx or .gp; export to .gp5 or MIDI)"
    )


# ── MIDI ────────────────────────────────────────────────────────────────────────


def _read_midi(path: Path, part: Part, track: int | str | None) -> TabRef:
    mf = mido.MidiFile(str(path), clip=True)
    names = [next((m.name for m in tr if m.type == "track_name"), "").strip() for tr in mf.tracks]
    if any(n.upper() in ("PART DRUMS", "PART GUITAR", "PART BASS", "PART KEYS") for n in names):
        if part not in SUPPORTED:
            raise UnsupportedTab(f"{part}: not in a Rock Band layout MIDI")
        ref = read_chart_part(path, part)  # a CH/RB chart saved as a .mid
        return TabRef(ref.track, path, "midi-chart", ref.meta.get("name"), None, None, {}, None)
    ppq = mf.ticks_per_beat or 480
    tempos = [(t, m.tempo / 1e6) for tr in mf.tracks for t, m in _abs(tr) if m.type == "set_tempo"]
    tm = _TempoMap(ppq, tempos)
    bpm = 60.0 / tempos[0][1] if tempos else 120.0
    idx = _pick_midi_track(mf, names, part, track, path)
    notes = []
    open_: dict[tuple[int, int], tuple[int, int]] = {}
    for t, m in _abs(mf.tracks[idx]):
        if m.type == "note_on" and m.velocity > 0:
            open_[(m.channel, m.note)] = (t, m.velocity)
        elif m.type in ("note_off", "note_on") and (m.channel, m.note) in open_:
            t0, vel = open_.pop((m.channel, m.note))
            notes.append((t0, t, m.channel, m.note, vel))
    ref = _midi_track(notes, tm, part, path, names[idx], bpm)
    ref.track_index = idx
    return ref


def _abs(tr):
    t = 0
    for m in tr:
        t += m.time
        yield t, m


def _pick_midi_track(mf: mido.MidiFile, names: list[str], part: str, track, path: Path) -> int:
    cands = []
    for i, tr in enumerate(mf.tracks):
        on = [m for m in tr if m.type == "note_on" and m.velocity > 0]
        program = next(
            (m.program for m in tr if m.type == "program_change" and m.channel != 9), None
        )
        cands.append(
            Candidate(i, names[i], program, bool(on) and all(m.channel == 9 for m in on), len(on))
        )
    return choose_track(cands, part, track, path).index


def _midi_track(notes, tm: _TempoMap, part: Part, path: Path, name: str, bpm: float) -> TabRef:
    dropped: dict[str, int] = {}
    if part == "drums":
        hits = []
        for t0, _t1, _ch, n, vel in sorted(notes):
            lane = GM_DRUM_LANE.get(n)
            if lane is None:
                dropped[f"gm_{n}"] = dropped.get(f"gm_{n}", 0) + 1
                continue
            hits.append(DrumHit(tm.at(t0), lane[0], velocity=vel, cymbal=lane[1]))
        return TabRef(Track(part="drums", hits=hits), path, "midi", name, bpm, name, dropped)
    out = [
        Note(onset=tm.at(t0), offset=tm.at(t1), pitch=n, velocity=vel)
        for t0, t1, _ch, n, vel in sorted(notes)
    ]
    return TabRef(Track(part=part, notes=out), path, "midi", name, bpm, name, dropped)


# ── Guitar Pro ──────────────────────────────────────────────────────────────────


def _read_gp(path: Path, part: Part, track: int | str | None) -> TabRef:
    import guitarpro as gp

    try:
        song = gp.parse(str(path))
    except Exception as e:
        raise UnsupportedTab(f"{path.name}: cannot parse ({type(e).__name__}: {e})") from e
    tr = _pick_gp_track(song, part, track, path)
    headers = song.measureHeaders
    order = _unroll(headers)
    tempo_events = _gp_tempo_events(song)
    out_notes: list[tuple[float, float, int, int | None]] = []  # onset, offset, value, velocity
    t_sec = 0.0
    pending_tie: dict[int, int] = {}  # string -> index in out_notes
    for mi in order:
        header = headers[mi]
        measure = tr.measures[mi]
        sec = _seconds_in_measure(header, tempo_events, float(song.tempo))
        for beat in sorted(measure.voices[0].beats, key=lambda b: b.start):
            local = beat.start - header.start
            onset = t_sec + sec(local)
            end = t_sec + sec(local + beat.duration.time)
            if beat.status != gp.BeatStatus.normal:
                continue
            for note in beat.notes:
                if note.type in (gp.NoteType.dead, gp.NoteType.rest):
                    continue
                if note.type == gp.NoteType.tie and note.string in pending_tie:
                    k = pending_tie[note.string]
                    o, _off, v, vel = out_notes[k]
                    out_notes[k] = (o, end, v, vel)
                    continue
                out_notes.append((onset, end, _gp_value(tr, note), note.velocity))
                pending_tie[note.string] = len(out_notes) - 1
        t_sec += sec(header.length)
    name = tr.name
    dropped: dict[str, int] = {}
    if part == "drums":
        hits = []
        for on, _off, v, vel in sorted(out_notes):
            lane = GM_DRUM_LANE.get(v)
            if lane is None:
                dropped[f"gm_{v}"] = dropped.get(f"gm_{v}", 0) + 1
                continue
            hits.append(DrumHit(on, lane[0], velocity=vel, cymbal=lane[1]))
        trk = Track(part="drums", hits=hits)
    else:
        trk = Track(
            part=part,
            notes=[
                Note(onset=on, offset=off, pitch=v, velocity=vel)
                for on, off, v, vel in sorted(out_notes)
            ],
        )
    return TabRef(
        trk,
        path,
        "guitarpro",
        song.title or None,
        float(song.tempo),
        name,
        dropped,
        song.tracks.index(tr),
    )


def _gp_tempo_events(song) -> list[tuple[int, float]]:
    """(absolute tick, bpm) of every mix-table tempo change on any track, sorted."""
    ev = {
        (b.start, float(b.effect.mixTableChange.tempo.value))
        for t in song.tracks
        for m in t.measures
        for v in m.voices
        for b in v.beats
        if b.effect.mixTableChange is not None and b.effect.mixTableChange.tempo is not None
    }
    return sorted(ev)


def _seconds_in_measure(header, events: list[tuple[int, float]], initial_bpm: float):
    """`f(local_tick)` -> seconds from the measure's start, integrating the tempo segments inside it."""
    import guitarpro as gp

    bpm = initial_bpm
    for tick, b in events:
        if tick <= header.start:
            bpm = b
    inside = [(t, b) for t, b in events if header.start < t < header.end]

    def seconds(local: int) -> float:
        pts = [(header.start, bpm), *inside]
        total = 0.0
        for i, (t, b) in enumerate(pts):
            stop = pts[i + 1][0] if i + 1 < len(pts) else header.start + local
            stop = min(stop, header.start + local)
            if stop > t:
                total += (stop - t) * 60.0 / (b * gp.Duration.quarterTime)
        return total

    return seconds


def _gp_value(tr, note) -> int:
    """MIDI pitch (pitched tracks) or the GM drum note (percussion tracks)."""
    if tr.isPercussionTrack:
        return int(note.value)
    return int(tr.strings[note.string - 1].value + note.value + (tr.offset or 0))


def _pick_gp_track(song, part: str, track, path: Path):
    cands = []
    for i, t in enumerate(song.tracks):
        n = sum(len(b.notes) for m in t.measures for v in m.voices[:1] for b in v.beats)
        program = None if t.isPercussionTrack else int(t.channel.instrument)
        cands.append(Candidate(i, t.name, program, bool(t.isPercussionTrack), n))
    return song.tracks[choose_track(cands, part, track, path).index]


def _unroll(headers) -> list[int]:
    """Measure indices in play order. `repeatClose` is read as the number of extra plays (1 = twice);
    `repeatAlternative` is a bitmask of the passes a measure is played on (0 = every pass)."""
    order: list[int] = []
    n = len(headers)
    i, start, passes, looping_at = 0, 0, 1, None
    for _ in range(100_000):
        if i >= n:
            break
        h = headers[i]
        if h.isRepeatOpen and looping_at != i:
            start, passes = i, 1
        looping_at = None
        alt = getattr(h, "repeatAlternative", 0)
        if alt and not alt & (1 << (passes - 1)):
            i += 1
            continue
        order.append(i)
        if h.repeatClose > 0 and passes <= h.repeatClose:
            passes += 1
            looping_at, i = start, start
            continue
        i += 1
    return order
