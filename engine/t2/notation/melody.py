# Copied from piano-transcriber v1 (C:/Users/aaron/Projects/piano-transcriber @ 53bfcc8, src/piano_transcriber/analysis/melody.py).
# Changes: skyline extraction only (pyin and `extract_melody` removed).
"""Skyline melody (v1 T20): the highest sounding note at each moment.

v1 preferred pyin on the vocal stem; here the caller passes `parts.vocals` notes when
there are any (else the keys notes), so no audio is read.
"""

import itertools
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)

#: Shorter than this and it's jitter, not a note.
DEFAULT_MIN_DURATION = 0.08
#: Same-pitch runs separated by less than this are one note with a dropout.
DEFAULT_MERGE_GAP = 0.06


@dataclass(frozen=True)
class MelodyNote:
    """One melody note."""

    start: float
    end: float
    pitch: int
    confidence: float

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(frozen=True)
class MelodyResult:
    """An extracted melody line and where it came from."""

    notes: list[MelodyNote]
    source: str  # "pyin" | "skyline"
    confidence: float
    #: What `confidence` is a measure *of*. The two sources are not on one
    #: scale and pretending otherwise would be worse than saying so (D14):
    #:
    #: * `"pyin-voicing"` -- pyin's own voiced probability. An estimator's
    #:   belief that a pitch is present, comparable across tracks.
    #: * `"skyline-structure"` -- how cleanly a top voice stands out of the
    #:   texture it was taken from. A structural read of notes already
    #:   trusted, so it says "this is plausibly the melody", not "this pitch
    #:   is correct".
    #:
    #: Compare either against itself over time; do not compare one against
    #: the other.
    confidence_basis: str = "skyline-structure"


#: Semitones of clearance above the next-highest sounding note at which the
#: top voice reads as a genuinely separate line. A major third: below that,
#: the "melody" may just be the top of a chord.
_ISOLATION_SEMITONES = 4.0

#: Polyphony at which the density term reaches half. Three concurrent notes
#: is an ordinary accompaniment; the term falls off gently rather than
#: punishing every harmonised passage.
_DENSITY_HALFLIFE = 3.0

#: Floor on the density term, so a well-isolated melody over a thick texture
#: is still credited for being well isolated.
_DENSITY_FLOOR = 0.5


def _skyline_confidence(notes, start: float, end: float, pitch: int) -> float:
    """How cleanly `pitch` stands out as the top voice over `[start, end)`.

    A skyline is a structural read of notes already trusted, so this is not a
    claim that the pitch is *correct* -- it is a claim that the top voice is
    plausibly a melody rather than the top of a chord. It used to be
    hardcoded to 1.0, which is the same saturation failure as D5: a
    confidence that is always 1.0 is not a confidence (D14).

    Two signals, both read off the surrounding texture:

    * **Isolation** -- semitones between this note and the next-highest
      sounding note. A major third of clearance reads as a separate line; a
      semitone means the "melody" may be the top of a cluster. A moment with
      nothing else sounding is fully isolated.
    * **Density** -- how many notes sound at once. A monophonic line is a
      melody by construction; a seven-note chord's top note is much weaker
      evidence. The term floors at `_DENSITY_FLOOR` so a well-isolated line
      over a thick accompaniment still gets credit for the isolation.

    Both are sampled per texture segment and averaged by duration, so a brief
    ambiguous moment inside a long clear phrase does not dominate it.

    The third signal D14 names, how often the top voice changes, is left
    implicit: a skyline that flips constantly produces short segments, most
    of which the `min_duration` filter removes before this is ever consulted.

    Args:
        notes: All notes of the source texture.
        start: Melody note start, in seconds.
        end: Melody note end, in seconds.
        pitch: The melody note's MIDI pitch.

    Returns:
        Confidence in [0, 1].
    """
    boundaries = sorted(
        {start, end} | {t for n in notes for t in (n.start, n.end) if start < t < end}
    )
    weighted, total = 0.0, 0.0
    for segment_start, segment_end in itertools.pairwise(boundaries):
        span = segment_end - segment_start
        if span <= 0:
            continue
        midpoint = (segment_start + segment_end) / 2.0
        sounding = [n.pitch for n in notes if n.start <= midpoint < n.end]
        if not sounding:
            continue

        below = [p for p in sounding if p < pitch]
        gap = (pitch - max(below)) if below else None
        isolation = 1.0 if gap is None else min(1.0, gap / _ISOLATION_SEMITONES)

        polyphony = len(sounding)
        density = _DENSITY_HALFLIFE / (_DENSITY_HALFLIFE + (polyphony - 1))
        density = _DENSITY_FLOOR + (1.0 - _DENSITY_FLOOR) * density

        weighted += isolation * density * span
        total += span

    return float(weighted / total) if total > 0 else 0.0


def extract_melody_skyline(
    notes,
    *,
    min_duration: float = DEFAULT_MIN_DURATION,
    merge_gap: float = DEFAULT_MERGE_GAP,
) -> MelodyResult:
    """Take the highest sounding note at each moment as the melody.

    Args:
        notes: Objects with `.pitch`, `.start`, `.end` (`pretty_midi.Note`).
        min_duration: Notes shorter than this are dropped.
        merge_gap: Same-pitch notes closer than this are merged.

    Returns:
        A monophonic `MelodyResult` with `source="skyline"`.
    """
    notes = [n for n in notes if n.end > n.start]
    if not notes:
        return MelodyResult(
            notes=[],
            source="skyline",
            confidence=0.0,
            confidence_basis="skyline-structure",
        )

    # Every onset/offset is a point where the top voice can change.
    boundaries = sorted({t for n in notes for t in (n.start, n.end)})
    segments: list[tuple[float, float, int]] = []
    for start, end in itertools.pairwise(boundaries):
        if end <= start:
            continue
        midpoint = (start + end) / 2.0
        sounding = [n.pitch for n in notes if n.start <= midpoint < n.end]
        if sounding:
            segments.append((start, end, int(max(sounding))))

    merged: list[tuple[float, float, int]] = []
    for start, end, pitch in segments:
        if merged and merged[-1][2] == pitch and start - merged[-1][1] <= merge_gap:
            merged[-1] = (merged[-1][0], end, pitch)
        else:
            merged.append((start, end, pitch))

    melody = [
        MelodyNote(
            start=start,
            end=end,
            pitch=pitch,
            confidence=_skyline_confidence(notes, start, end, pitch),
        )
        for start, end, pitch in merged
        if end - start >= min_duration
    ]
    # Duration-weighted: a long, cleanly isolated phrase should count for
    # more than a passing note snatched off the top of one chord.
    total = sum(n.duration for n in melody)
    confidence = float(sum(n.confidence * n.duration for n in melody) / total) if total > 0 else 0.0
    logger.info("skyline melody: %d notes, mean confidence %.2f", len(melody), confidence)
    return MelodyResult(
        notes=melody,
        source="skyline",
        confidence=confidence,
        confidence_basis="skyline-structure",
    )
