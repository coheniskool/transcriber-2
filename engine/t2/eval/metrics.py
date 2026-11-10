# Copied from piano-transcriber v1 (C:/Users/aaron/Projects/piano-transcriber @ bc9f954, src/piano_transcriber/eval/metrics.py).
# Changes: none
"""Accuracy metrics for the regression harness (T27).

Two numbers the acceptance criteria name directly:

- **AC2** — chord-root accuracy. Scored by *time*, not by segment count, so
  a wrong chord held for a whole bar costs more than a wrong one lasting a
  beat. Counting segments instead would let a recognizer look good by
  getting many short chords right and the structural ones wrong.
- **AC10** — barline placement, the share of reference downbeats with an
  estimated downbeat within one beat.

Roots are compared as **pitch classes**, never as strings: B-flat and
A-sharp are the same chord, and this project has already been bitten once
by a key detector that legitimately emits "A#" where a musician writes
"B-". A string comparison would score a correct answer as wrong.
"""

import numpy as np

#: Semitone offsets for the seven natural note letters.
_NATURAL_PITCH_CLASSES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def pitch_class(root: str) -> int | None:
    """The 0-11 pitch class of a chord root, or None if unparseable.

    Accepts both accidental conventions this codebase mixes: Chordino-style
    "Bb" and music21-style "B-" both give 10.
    """
    if not root:
        return None
    letter = root[0].upper()
    if letter not in _NATURAL_PITCH_CLASSES:
        return None

    value = _NATURAL_PITCH_CLASSES[letter]
    for char in root[1:]:
        if char == "#":
            value += 1
        elif char in ("b", "-"):
            value -= 1
        else:
            break
    return value % 12


def _root_at(segments, time: float) -> int | None:
    """Pitch class sounding at `time`, or None if nothing covers it."""
    for segment in segments:
        if segment.start <= time < segment.end:
            return pitch_class(segment.root)
    return None


def chord_root_accuracy(reference, estimated, *, resolution: float = 0.01) -> float:
    """Fraction of reference chord *time* whose root is estimated correctly.

    **This is recall over the annotated span, not precision.** Only times
    the reference labels are scored: an estimate covering ground the
    reference leaves unlabelled is neither rewarded nor punished, and
    estimates outside the reference's span cost nothing at all. That is
    deliberate — it matches MIREX weighted chord symbol recall, which is
    what AC2's "chord-root accuracy" conventionally means — but it does
    mean over-segmentation is invisible here. `note_count_ratio` is what
    catches output being denser than the source.

    Args:
        reference: Ground-truth segments with `.start`, `.end`, `.root`.
        estimated: Estimated segments, same shape.
        resolution: Sampling interval in seconds.

    Returns:
        0.0-1.0. Returns 0.0 when the reference covers no time at all,
        since nothing was gotten right; an empty *estimate* against a real
        reference likewise scores 0.0 rather than being skipped.
    """
    reference = list(reference)
    if not reference:
        return 0.0

    start = min(segment.start for segment in reference)
    end = max(segment.end for segment in reference)
    if end <= start:
        return 0.0

    estimated = list(estimated)
    times = np.arange(start, end, resolution)
    scored = 0
    total = 0
    for time in times:
        expected = _root_at(reference, time)
        if expected is None:
            continue  # reference says "no chord here"; don't score it
        total += 1
        if _root_at(estimated, time) == expected:
            scored += 1

    return scored / total if total else 0.0


def downbeat_accuracy(reference, estimated, *, tolerance: float) -> float:
    """Fraction of reference downbeats matched within `tolerance` (AC10).

    Each estimated downbeat can only claim one reference downbeat, so a
    burst of spurious downbeats cannot inflate the score by matching the
    same bar repeatedly.

    Args:
        reference: Ground-truth downbeat times, in seconds.
        estimated: Estimated downbeat times, in seconds.
        tolerance: Match window in seconds — AC10 means one beat.

    Returns:
        0.0-1.0, or 0.0 when there are no reference downbeats.
    """
    reference = np.sort(np.asarray(reference, dtype=float).ravel())
    estimated = np.sort(np.asarray(estimated, dtype=float).ravel())
    if reference.size == 0:
        return 0.0
    if estimated.size == 0:
        return 0.0

    unclaimed = np.ones(estimated.size, dtype=bool)
    matched = 0
    for target in reference:
        distances = np.abs(estimated - target)
        distances[~unclaimed] = np.inf
        nearest = int(np.argmin(distances))
        if distances[nearest] <= tolerance:
            unclaimed[nearest] = False
            matched += 1

    return matched / reference.size


def sounding_pitch_count(score) -> int:
    """Total sounding pitches in an engraved score.

    Counts a chord as its number of pitches, not as one object: music21's
    `Note` class excludes `Chord`, so counting `Note`s alone silently
    undercounts any real piano writing.

    Args:
        score: A parsed `music21.stream.Score`.

    Returns:
        Number of sounding pitches, tied continuations included — see
        `note_count_ratio` for why that matters.
    """
    from music21 import chord as m21chord
    from music21 import note as m21note

    notes = list(score.recurse().getElementsByClass(m21note.Note))
    chords = list(score.recurse().getElementsByClass(m21chord.Chord))
    return len(notes) + sum(len(c.pitches) for c in chords)


def note_count_ratio(expected: int, engraved: int) -> float:
    """Engraved sounding pitches per note actually played.

    The measure the over-notation complaint needs, and only possible
    against synthetic material: we know exactly how many notes were
    rendered, which no real recording can tell us.

    A ratio near 1.0 means notation reproduced what was played. Above 1.0
    means it invented events — the readable causes being ties across
    barlines and fragmentation from a mis-set grid; the unreadable cause
    being a bug. Below 1.0 means notes were dropped.

    Args:
        expected: Notes actually rendered into the audio.
        engraved: Sounding pitches in the resulting score.

    Returns:
        `engraved / expected`, or 0.0 when nothing was expected.
    """
    return engraved / expected if expected else 0.0


def bar_count(score) -> int:
    """Measures in a score's first staff.

    Read from one staff rather than summed across all of them: a grand
    staff repeats the same bars per staff, so summing would double it.
    """
    parts = list(score.parts)
    if not parts:
        return 0
    return len(list(parts[0].getElementsByClass("Measure")))
