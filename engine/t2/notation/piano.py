"""`analysis.json` -> the piano outputs (T16).

    piano.mid, piano-roll.png, score.musicxml/.pdf, lead-sheet.musicxml/.pdf,
    chords.md, chords.json, lint.json

Reads `parts.keys` notes, `song.chords`, `song.key` and the `song.tempo` map; the lead sheet's melody
is `parts.vocals` when the song is sung (with `song.lyrics` where present), else the keys notes' skyline.
No audio is read and no model runs.

A tier that fails is recorded in the result and the others are still written (v1 AC9). Needs music21
(for score, lead sheet and lint) and MuseScore 4 (PDFs only; the MusicXML is written without it).
"""

import json
import logging
import statistics
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from t2.detect.chords_chordino import ChordSegment
from t2.detect.key import KeyResult
from t2.detect.rhythm import RhythmAnalysis
from t2.schema.analysis import AnalysisFile, Chord, Detected
from t2.schema.events import Note, TempoMap
from t2.util.errors import StageError

logger = logging.getLogger(__name__)

#: A pause between lyric words longer than this starts a new line for placement.
LYRIC_LINE_GAP_S = 1.0
#: Vocal notes must sound for this share of the song to be the lead sheet's melody; an instrumental
#: has a few stray ones.
MIN_VOCAL_SHARE = 0.1
#: Velocity written for a note whose detector gave none.
DEFAULT_VELOCITY = 80


@dataclass
class PianoResult:
    """What was written, what was skipped (tier -> reason) and the score's lint numbers."""

    written: list[Path] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)
    lint: dict[str, float] = field(default_factory=dict)
    dropped_notes: int = 0


def _required[T](detected: Detected[T] | None, name: str) -> T:
    if detected is None or detected.status != "ok" or detected.value is None:
        status = detected.status if detected else "absent"
        raise StageError(
            "piano",
            f"analysis.json has no {name} (status: {status})",
            remedy="run `t2 run` on the song so that field is detected",
        )
    return detected.value


def time_signature(tempo: TempoMap, end: float) -> tuple[int, int]:
    """The meter in force for the most time (v1's chain takes one for the whole song)."""
    sigs = sorted(tempo.time_signatures, key=lambda s: s.time)
    if not sigs:
        return (4, 4)
    held: dict[tuple[int, int], float] = {}
    for sig, until in zip(sigs, [s.time for s in sigs[1:]] + [end], strict=True):
        key = (sig.numerator, sig.denominator)
        held[key] = held.get(key, 0.0) + max(until - sig.time, 0.0)
    return max(held, key=held.__getitem__)


def beat_grid(tempo: TempoMap, first_event: float, numerator: int) -> tuple[np.ndarray, np.ndarray]:
    """`(beats, downbeats)` for the chain, extended back so that beat 0 is a barline.

    v1's chain counts bars from `beats[0]`, and a note before it would get a negative position. So the
    grid is extrapolated back at the first beat interval until it starts at or before `first_event` and
    the first downbeat falls a whole number of bars after its start.
    """
    ordered = sorted(tempo.beats, key=lambda b: b.time)
    if len(ordered) < 2:
        raise StageError("piano", f"tempo map has {len(ordered)} beat(s); at least 2 are needed")
    beats = [b.time for b in ordered]
    step = beats[1] - beats[0]
    first_down = next((i for i, b in enumerate(ordered) if b.downbeat), 0)
    lead = 0
    while beats[0] - lead * step > first_event + 1e-9 or (lead + first_down) % numerator:
        lead += 1
    padded = [beats[0] - i * step for i in range(lead, 0, -1)] + beats
    downbeats = [b.time for b in ordered if b.downbeat]
    return np.array(padded), np.array(downbeats or padded[::numerator])


def chord_segments(chords: list[Chord]) -> list[ChordSegment]:
    """`song.chords` as the chart's and lead sheet's `ChordSegment`s."""
    return [
        ChordSegment(
            start=c.start,
            end=c.end,
            root=c.root,
            quality=c.quality,
            confidence=1.0 if c.confidence is None else c.confidence,
            source="analysis",
        )
        for c in chords
    ]


def write_midi(notes: list[Note], path: Path, tempo: float) -> Path:
    """`piano.mid` from the keys notes (one Acoustic Grand Piano track)."""
    import pretty_midi

    midi = pretty_midi.PrettyMIDI(initial_tempo=float(tempo))
    track = pretty_midi.Instrument(program=0, name="Piano")
    track.notes = [
        pretty_midi.Note(
            velocity=n.velocity or DEFAULT_VELOCITY, pitch=n.pitch, start=n.onset, end=n.offset
        )
        for n in notes
    ]
    midi.instruments.append(track)
    midi.write(str(path))
    return path


def _lyrics(analysis: AnalysisFile):
    from t2.notation.leadsheet import LyricLine, Lyrics

    field_ = analysis.song.lyrics
    if field_.status != "ok" or not field_.value:
        return None
    lines: list[list] = []
    previous_end = None
    for word in sorted(field_.value, key=lambda w: w.time):
        if previous_end is None or word.time - previous_end > LYRIC_LINE_GAP_S:
            lines.append([])
        lines[-1].append(word)
        previous_end = word.end if word.end is not None else word.time
    return Lyrics(
        lines=[LyricLine(time=g[0].time, text=" ".join(w.text for w in g)) for g in lines]
    )


def _melody_source(analysis: AnalysisFile, keys: list[Note]) -> tuple[str, list[Note]]:
    vocals = analysis.parts.get("vocals")
    if vocals is not None and vocals.status == "ok" and vocals.value:
        sung = [n for n in vocals.value.notes if n.pitch is not None]
        sounding = sum(n.offset - n.onset for n in sung)
        if sung and sounding >= MIN_VOCAL_SHARE * analysis.source.duration:
            return "vocals", sung
    return "keys", keys


def render_piano(
    analysis: AnalysisFile, out_dir: Path, *, simplify: int = 2, title: str | None = None
) -> PianoResult:
    """Write every piano output for one song into `out_dir`.

    Raises:
        StageError: If `parts.keys` has no notes or `song.tempo` / `song.key` are missing.
    """
    keys_track = _required(analysis.parts.get("keys"), "parts.keys")
    keys = [n for n in keys_track.notes if n.pitch is not None and n.offset > n.onset]
    if not keys:
        raise StageError("piano", "parts.keys has no notes")
    tempo_map = _required(analysis.song.tempo, "song.tempo")
    key_value = _required(analysis.song.key, "song.key")
    key = KeyResult(
        tonic=key_value.tonic,
        mode=key_value.mode,
        confidence=analysis.song.key.confidence or 0.0,
    )

    duration = analysis.source.duration
    title = title or analysis.source.title or "Piano"
    meter = time_signature(tempo_map, duration)
    chords_field = analysis.song.chords
    chords = chord_segments(chords_field.value or []) if chords_field.status == "ok" else []
    first = min([0.0] + [n.onset for n in keys] + [c.start for c in chords])
    beats, downbeats = beat_grid(tempo_map, first, meter[0])
    bpm = 60.0 / statistics.median(np.diff(beats).tolist())

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = PianoResult()

    def attempt(tier: str, fn) -> None:
        try:
            result.written.extend(fn())
        except (StageError, ImportError) as e:
            logger.warning("%s failed: %s", tier, e)
            result.skipped[tier] = str(e)

    def chart_tier():
        from t2.notation.chart import write_chord_outputs

        if not chords:
            raise StageError("chords", "analysis.json has no chords")
        rhythm = RhythmAnalysis(
            beats=beats,
            downbeats=downbeats,
            tempo=bpm,
            time_signature=meter,
            confidence=analysis.song.tempo.confidence or 0.0,
            source=analysis.song.tempo.by.detector,
        )
        write_chord_outputs(
            chords, downbeats, duration, out_dir, title=title, key=key, rhythm=rhythm
        )
        return [out_dir / "chords.md", out_dir / "chords.json"]

    midi_path = out_dir / "piano.mid"
    attempt("midi", lambda: [write_midi(keys, midi_path, bpm)])

    def roll_tier():
        from t2.notation.roll import render_piano_roll

        return [render_piano_roll(midi_path, downbeats, out_dir / "piano-roll.png")]

    def score_tier():
        from t2.notation.score import build_score

        built = build_score(
            midi_path,
            beats,
            key,
            out_dir,
            simplify=simplify,
            time_signature=meter,
            downbeats=downbeats,
        )
        result.dropped_notes = built.dropped_notes
        return [built.musicxml_path, built.pdf_path]

    def lead_tier():
        from t2.notation.leadsheet import build_leadsheet
        from t2.notation.melody import extract_melody_skyline

        source, notes = _melody_source(analysis, keys)
        logger.info("lead sheet melody from parts.%s", source)
        melody = extract_melody_skyline([_Spanned(n.pitch, n.onset, n.offset) for n in notes]).notes
        return list(
            build_leadsheet(
                melody,
                chords,
                beats,
                key,
                out_dir,
                time_signature=meter,
                simplify=simplify,
                title=title,
                lyrics=_lyrics(analysis) if source == "vocals" else None,
            )
        )

    def lint_tier():
        from t2.notation.lint import lint_score

        result.lint = lint_score(out_dir / "score.musicxml").as_dict()
        path = out_dir / "lint.json"
        path.write_text(json.dumps(result.lint, indent=2), encoding="utf-8")
        return [path]

    attempt("chords", chart_tier)
    attempt("roll", roll_tier)
    attempt("score", score_tier)
    attempt("lead", lead_tier)
    # The score's MusicXML is on disk even when only its PDF failed, so it can still be linted.
    if (out_dir / "score.musicxml").exists():
        attempt("lint", lint_tier)
    return result


@dataclass(frozen=True)
class _Spanned:
    """A note with the `.start`/`.end` names v1's melody code reads."""

    pitch: int
    start: float
    end: float
