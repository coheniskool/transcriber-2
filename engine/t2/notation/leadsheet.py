# Copied from piano-transcriber v1 (C:/Users/aaron/Projects/piano-transcriber @ 53bfcc8, src/piano_transcriber/notation/leadsheet.py).
# Changes: import paths (piano_transcriber -> t2). LyricLine/Lyrics moved in from v1 online/lrclib.py;
# voices renumbered from 1 after makeNotation (v1 lead sheets rendered blank in MuseScore without it).
"""Lead sheet construction (T21, AC4) and lyric placement (T25).

A melody staff with chord symbols above it, built in music21 (ADR-004) and
rendered to PDF through MuseScore.

Three things here are less obvious than they look:

**Chord symbol spelling is a correctness issue, not cosmetics.** music21's
`ChordSymbol` wants `B-` for B-flat, not `Bb`. Feeding it our Chordino-style
`Bb` is not a clean failure — `Bb` and `Bbmaj7` raise, but `Bb7` *silently
parses as B major 7* (B, D#, F#, A), a semitone off and in the wrong key.
Verified against the real chord chart, where 4 of 19 distinct symbols raise
and others misparse. So every root is converted before it reaches music21,
and only the root: a `b` inside a suffix like `m7b5` means "flat five" and
must survive untouched.

**Everything is positioned in beat space, never seconds.** Offsets come from
T15's beat-space mapping and are snapped to the `--simplify` grid there, so
each offset and duration is an exact multiple of a binary fraction. Handing
music21 a duration of 0.333 from float drift would make it engrave a
triplet that nobody played (AC7).

**Lyrics distribute one word per note, not one line per note.** LRCLIB
gives line-level sync (T25's "line-to-bar mapping"), not per-syllable
timing, so a whole line can't just be dropped under its first note — a
piano player reading standard notation expects words strung under the
melody roughly where they're sung. Each line's words are handed out to
melody notes starting at that line's grid position, one word per note,
until either the words or the next line's start is reached. Verified
against `music21.note.Note.lyric`: a trailing hyphen is read back as a
syllable-continuation marker rather than literal text, so this only ever
assigns whole words, never syllable fragments.
"""

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from t2.notation.musicxml import _renumber_voices
from t2.notation.quantize import (
    SUBDIVISIONS_PER_BEAT,
    _clean_beats,
    to_beat_space,
)
from t2.notation.render import render
from t2.notation.spelling import _as_music21_key, spell_pitches
from t2.util.errors import StageError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LyricLine:
    """One time-synced lyric line (v1 `online.lrclib.LyricLine`)."""

    time: float
    text: str


@dataclass(frozen=True)
class Lyrics:
    """What `build_leadsheet` places (v1 `online.lrclib.Lyrics`); unsynced lyrics are not placed."""

    lines: list[LyricLine]
    plain: str = ""
    synced: bool = True


def music21_root(root: str) -> str:
    """Convert a chord root to music21's accidental spelling.

    Only the root is touched: a `b` in a *suffix* (`m7b5`) means a flattened
    fifth, and rewriting it would change the chord.

    Args:
        root: A root such as "Bb", "C#", or "F".

    Returns:
        The music21 spelling, e.g. "B-", "C#", "F".
    """
    if not root:
        return root
    return root[0] + root[1:].replace("b", "-")


def chord_figure(segment) -> str:
    """The music21 `ChordSymbol` figure for a `ChordSegment`."""
    from t2.detect.chords_chordino import _QUALITY_SUFFIX

    suffix = _QUALITY_SUFFIX.get(segment.quality, segment.quality)
    return f"{music21_root(segment.root)}{suffix}"


def _grid_positions(times, beats: np.ndarray, step: float) -> np.ndarray:
    """Beat-space positions snapped to the grid.

    Snapping here (rather than converting back to seconds and re-deriving)
    keeps every offset an exact multiple of `step`, which is what stops
    music21 inventing tuplets from floating-point drift.
    """
    positions = to_beat_space(np.asarray(times, dtype=float), beats)
    return np.round(positions / step) * step


def _distribute_lyrics(
    note_positions: np.ndarray, lines, beats: np.ndarray, step: float
) -> dict[int, str]:
    """Map melody-note index to a lyric word, one word per note.

    Each line's words are assigned to melody notes starting at that line's
    grid position, advancing one note per word, and stop at whichever comes
    first: the words running out, or the next line's start position — so
    a slow line never bleeds its words into the next line's notes.

    Args:
        note_positions: Grid positions of the melody notes, chronological.
        lines: `LyricLine`s (unsorted; sorted here by `.time`).
        beats: Beat times in seconds, for `.time` -> grid conversion.
        step: Grid step size.

    Returns:
        `{note_index: word}`.
    """
    if not lines:
        return {}

    line_positions = _grid_positions([line.time for line in lines], beats, step)
    order = np.argsort(line_positions, kind="stable")
    sorted_lines = [lines[i] for i in order]
    sorted_positions = line_positions[order]

    word_map: dict[int, str] = {}
    note_index = 0
    note_count = len(note_positions)
    for i, (line, start_position) in enumerate(zip(sorted_lines, sorted_positions, strict=True)):
        next_start = sorted_positions[i + 1] if i + 1 < len(sorted_positions) else np.inf
        while note_index < note_count and note_positions[note_index] < start_position:
            note_index += 1
        for word in line.text.split():
            if note_index >= note_count or note_positions[note_index] >= next_start:
                break
            word_map[note_index] = word
            note_index += 1

    return word_map


def build_leadsheet(
    melody,
    chords,
    beats,
    key,
    output_dir: Path,
    *,
    time_signature: tuple[int, int] = (4, 4),
    simplify: int = 2,
    title: str | None = None,
    lyrics=None,
) -> tuple[Path, Path]:
    """Build `lead-sheet.musicxml` and `lead-sheet.pdf`.

    Args:
        melody: `MelodyNote`s from T20 (objects with `.start`, `.end`,
            `.pitch`).
        chords: `ChordSegment`s from T9/T10.
        beats: Beat times in seconds, from rhythm detection.
        key: A `KeyResult` (or anything `spell_pitches` accepts).
        output_dir: Destination folder.
        time_signature: `(numerator, denominator)` from rhythm detection.
        simplify: Grid resolution — 1 (16th), 2 (8th), or 3 (quarter).
        title: Optional score title.
        lyrics: An `online.lrclib.Lyrics` with `synced=True`, if T25's
            lookup found time-synced lyrics. Unsynced or absent lyrics are
            silently not placed — there's no per-line timing to place them
            with (AC4: lyrics "where available").

    Returns:
        `(musicxml_path, pdf_path)`.

    Raises:
        StageError: If the melody is empty, `simplify` is unknown, or
            rendering fails.
    """
    from music21 import clef, harmony, metadata, meter, note, stream
    from music21 import key as m21key

    melody = list(melody)
    if not melody:
        raise StageError(
            "leadsheet",
            "No melody notes to write",
            remedy="Check T20's melody extraction produced notes",
        )
    if simplify not in SUBDIVISIONS_PER_BEAT:
        raise StageError(
            "leadsheet",
            f"Unknown --simplify level {simplify!r}",
            remedy=f"Use one of: {', '.join(map(str, sorted(SUBDIVISIONS_PER_BEAT)))}",
        )

    beats = _clean_beats(np.asarray(beats, dtype=float))
    step = 1.0 / SUBDIVISIONS_PER_BEAT[simplify]
    resolved_key = _as_music21_key(key)

    part = stream.Part()
    part.insert(0, clef.TrebleClef())
    part.insert(0, meter.TimeSignature(f"{time_signature[0]}/{time_signature[1]}"))
    part.insert(0, m21key.KeySignature(resolved_key.sharps))

    starts = _grid_positions([n.start for n in melody], beats, step)
    ends = _grid_positions([n.end for n in melody], beats, step)
    spelled = spell_pitches([n.pitch for n in melody], resolved_key)

    word_map: dict[int, str] = {}
    if lyrics is not None and lyrics.synced and lyrics.lines:
        word_map = _distribute_lyrics(starts, lyrics.lines, beats, step)

    written = 0
    for index, (offset, end, pitch) in enumerate(zip(starts, ends, spelled, strict=True)):
        # Nothing shorter than one grid step survives (AC7).
        length = max(float(end - offset), step)
        melody_note = note.Note(pitch.name_with_octave)
        melody_note.quarterLength = length
        if index in word_map:
            melody_note.lyric = word_map[index]
        part.insert(float(offset), melody_note)
        written += 1

    for segment, offset in zip(
        chords, _grid_positions([c.start for c in chords], beats, step), strict=True
    ):
        figure = chord_figure(segment)
        try:
            part.insert(float(offset), harmony.ChordSymbol(figure))
        except Exception as e:  # noqa: BLE001
            # A single unparseable symbol should cost that symbol, not the
            # whole lead sheet.
            logger.warning("Skipping unparseable chord symbol %r: %s", figure, e)

    score = stream.Score()
    if title:
        score.insert(0, metadata.Metadata(title=title))
    score.insert(0, part)

    try:
        score.makeNotation(inPlace=True)
    except Exception as e:
        raise StageError("leadsheet", "music21 could not lay out the lead sheet") from e
    # makeNotation numbers voices from 0 and MuseScore draws no note carrying voice 0, so two melody
    # notes rounding onto each other blanked the staff in the PDF.
    for laid_out in score.parts:
        _renumber_voices(laid_out)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    musicxml_path = output_dir / "lead-sheet.musicxml"
    score.write("musicxml", fp=str(musicxml_path))

    pdf_path = output_dir / "lead-sheet.pdf"
    render(musicxml_path, pdf_path)

    logger.info("Lead sheet: %d melody notes, %d chord symbols", written, len(list(chords)))
    return musicxml_path, pdf_path
