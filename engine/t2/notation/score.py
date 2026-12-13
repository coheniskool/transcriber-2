# Copied from piano-transcriber v1 (C:/Users/aaron/Projects/piano-transcriber @ 53bfcc8, src/piano_transcriber/notation/score.py).
# Changes: import paths (piano_transcriber -> t2). Only the `direct` score path (roundtrip, `--score-path`, `tempo` removed).
"""Score assembly and engraving (v1 T19/T37): the direct path only.

Quantized notes go straight into music21 as one `PartStaff` per hand
(`t2.notation.musicxml`), and MuseScore is invoked only to render the PDF. v1's
MuseScore MIDI-import "roundtrip" path is not carried over (v1 ADR-006 default).
"""

import logging
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

from t2.notation.hands import DEFAULT_MAX_SPAN, assign_hands
from t2.notation.musicxml import (
    DEFAULT_TIME_SIGNATURE,
    build_grand_staff,
    write_grand_staff,
)
from t2.notation.quantize import (
    ALLOWED_SUBDIVISIONS,
    _clean_beats,
    quantize_notes,
    to_beat_space,
)
from t2.notation.render import render
from t2.util.errors import StageError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ScoreResult:
    """What `build_score` produced, and how.

    Iterable as `(musicxml_path, pdf_path)` so the two-value unpacking the
    v2 callers used keeps working.
    """

    musicxml_path: Path
    pdf_path: Path
    score_path: str
    #: Notes quantization could not keep (T41). Should be 0 -- the duration
    #: clamp makes the drop path unreachable -- so a non-zero value here is
    #: worth investigating rather than ignoring.
    dropped_notes: int = 0

    def __iter__(self):
        return iter((self.musicxml_path, self.pdf_path))


@dataclass(frozen=True)
class _BeatNote:
    """A note positioned in beats rather than seconds, for the direct path."""

    pitch: int
    start: float
    end: float
    velocity: int


def _notes_in_beat_space(
    midi, beats, *, simplify: int, downbeats=None, stats=None
) -> list[_BeatNote]:
    """Quantize `midi`'s notes and return them positioned in beats.

    The direct path never writes a MIDI file, so seconds stop being the
    working unit the moment quantization is done: a beat *is* a quarter
    note in the engraved score, which makes beat positions and
    quarter-length offsets the same number and removes the tempo round trip
    the MIDI hop needed.
    """
    cleaned = _clean_beats(np.asarray(beats, dtype=float))
    source = [
        n for instrument in midi.instruments if not instrument.is_drum for n in instrument.notes
    ]
    quantized = quantize_notes(source, cleaned, simplify=simplify, downbeats=downbeats, stats=stats)
    if not quantized:
        return []

    starts = to_beat_space(np.array([n.start for n in quantized]), cleaned)
    ends = to_beat_space(np.array([n.end for n in quantized]), cleaned)
    return [
        _BeatNote(pitch=int(n.pitch), start=float(s), end=float(e), velocity=int(n.velocity))
        for n, s, e in zip(quantized, starts, ends, strict=True)
    ]


def _build_direct(
    midi,
    beats,
    key,
    output_dir: Path,
    *,
    simplify: int,
    max_span: int,
    time_signature: tuple[int, int],
    downbeats=None,
    stats=None,
) -> tuple[Path, Path]:
    """ADR-006: assemble MusicXML natively, then render it to PDF."""
    notes = _notes_in_beat_space(midi, beats, simplify=simplify, downbeats=downbeats, stats=stats)
    if not notes:
        raise StageError("score", "Quantization left no notes to engrave")

    # Onsets are already snapped, so simultaneous notes share an exact
    # start; the seconds-based tolerance would only blur that.
    hands = assign_hands(notes, max_span=max_span, onset_tolerance=0.0)

    # The same floor `quantize_notes` clamped to, from the same table. The
    # clamp holds in beat space, but the value round-trips through seconds on
    # the way here and is re-snapped, so the floor has to be restated or AC7
    # is enforced in one place and undone in the other.
    min_duration = Fraction(1, max(ALLOWED_SUBDIVISIONS[simplify]))
    score = build_grand_staff(
        hands.right,
        hands.left,
        key=key,
        time_signature=time_signature,
        min_duration=min_duration,
    )

    output_dir = Path(output_dir)
    musicxml_path = write_grand_staff(score, output_dir / "score.musicxml")
    pdf_path = render(musicxml_path, output_dir / "score.pdf")
    return musicxml_path, pdf_path


def build_score(
    midi_path: Path,
    beats,
    key,
    output_dir: Path,
    *,
    simplify: int = 2,
    max_span: int = DEFAULT_MAX_SPAN,
    time_signature: tuple[int, int] = DEFAULT_TIME_SIGNATURE,
    downbeats=None,
) -> ScoreResult:
    """Assemble `score.musicxml` and `score.pdf` from a piano transcription.

    Args:
        midi_path: `piano.mid`.
        beats: Beat times in seconds.
        key: A `KeyResult` (or anything `spell_pitches` accepts). Chooses the key signature.
        output_dir: Destination folder.
        simplify: Quantizer level (1, 2 or 3).
        max_span: Widest interval one hand is assumed to reach.
        time_signature: `(beats, beat_type)`, for barlines.
        downbeats: Downbeat times, the quantizer's reset points.

    Raises:
        StageError: If MuseScore isn't installed, the MIDI has no notes, or a stage fails.
            `score.musicxml` is already on disk when only the PDF render fails.
    """
    import pretty_midi

    midi = pretty_midi.PrettyMIDI(str(midi_path))
    if not any(n for i in midi.instruments for n in i.notes):
        raise StageError("score", f"No notes in {midi_path}")

    stats: dict = {}
    musicxml_path, pdf_path = _build_direct(
        midi,
        beats,
        key,
        output_dir,
        simplify=simplify,
        max_span=max_span,
        time_signature=time_signature,
        downbeats=downbeats,
        stats=stats,
    )
    return ScoreResult(musicxml_path, pdf_path, "direct", stats.get("dropped_notes", 0))
