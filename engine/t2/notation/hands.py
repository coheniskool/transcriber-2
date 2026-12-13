# Copied from piano-transcriber v1 (C:/Users/aaron/Projects/piano-transcriber @ 53bfcc8, src/piano_transcriber/notation/hands.py).
# Changes: import paths (piano_transcriber -> t2).
"""Two-track hand assignment (T17).

Splitting at a fixed middle C is the obvious approach and it ruins scores:
a left-hand line that walks up past C4 jumps to the treble staff mid-phrase,
and a right hand reaching below C4 for an inner voice does the same in
reverse. The result is a score that is technically correct and unreadable.

Instead the split point *moves*. For each group of notes that start
together, the split is chosen to balance three things:

- **Continuity** — stay near where the split has been, so the hands don't
  swap staves for one chord and swap back.
- **Voicing** — prefer to cut at a wide pitch gap, which is usually the
  real gap between an accompaniment figure and a melody.
- **Playability** — penalise giving either hand a span it cannot reach.

The split then drifts toward wherever the music actually put the boundary,
so a passage that climbs carries the boundary with it.
"""

import logging
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)

#: Widest interval one hand is assumed to reach, in semitones.
DEFAULT_MAX_SPAN = 14
#: Where the boundary starts, absent evidence: middle C.
DEFAULT_SPLIT = 60.0
#: How far the split point may wander, so one freak chord can't strand it.
SPLIT_BOUNDS = (43.0, 79.0)
#: Fraction of the way the split moves toward each group's boundary.
DEFAULT_SMOOTHING = 0.3
#: Cost per semitone by which a hand overruns `max_span`.
_SPAN_PENALTY = 4.0
#: Reward per semitone of pitch gap at the chosen cut, counted only above
#: `_MEANINGFUL_GAP`.
_GAP_REWARD = 1.5
#: Gaps at or below this are ordinary voicing intervals *within* one hand —
#: a triad has 3-4 semitone gaps — so they earn nothing. Rewarding every gap
#: makes the split chase the widest interval inside a chord and hand a
#: single note to the other hand for no reason.
_MEANINGFUL_GAP = 6.0
#: Onsets within this many seconds count as simultaneous.
_ONSET_TOLERANCE = 0.02


@dataclass(frozen=True)
class HandAssignment:
    """Notes divided between the two hands."""

    right: list
    left: list


def _group_by_onset(notes, tolerance: float) -> list[list]:
    """Group notes whose onsets coincide within `tolerance`."""
    groups: list[list] = []
    for note in sorted(notes, key=lambda n: (n.start, n.pitch)):
        if groups and note.start - groups[-1][0].start <= tolerance:
            groups[-1].append(note)
        else:
            groups.append([note])
    return groups


def _span(pitches) -> float:
    return (max(pitches) - min(pitches)) if pitches else 0.0


def _best_split_index(pitches: list[int], split: float, max_span: int) -> tuple[int, float]:
    """Choose where to cut a pitch-sorted chord, and the boundary it implies.

    Returns:
        `(index, boundary)` — notes before `index` go to the left hand.
    """
    best_index, best_boundary, best_cost = 0, pitches[0] - 0.5, float("inf")

    for index in range(len(pitches) + 1):
        left, right = pitches[:index], pitches[index:]

        if index == 0:
            boundary, gap = pitches[0] - 0.5, 0.0
        elif index == len(pitches):
            boundary, gap = pitches[-1] + 0.5, 0.0
        else:
            boundary = (pitches[index - 1] + pitches[index]) / 2.0
            gap = float(pitches[index] - pitches[index - 1])

        cost = abs(boundary - split) - _GAP_REWARD * max(0.0, gap - _MEANINGFUL_GAP)
        cost += _SPAN_PENALTY * max(0.0, _span(left) - max_span)
        cost += _SPAN_PENALTY * max(0.0, _span(right) - max_span)

        if cost < best_cost:
            best_index, best_boundary, best_cost = index, boundary, cost

    return best_index, best_boundary


def assign_hands(
    notes,
    *,
    initial_split: float = DEFAULT_SPLIT,
    max_span: int = DEFAULT_MAX_SPAN,
    smoothing: float = DEFAULT_SMOOTHING,
    onset_tolerance: float = _ONSET_TOLERANCE,
) -> HandAssignment:
    """Split notes between right and left hand.

    Args:
        notes: Objects with `.pitch` and `.start` (`pretty_midi.Note` fits).
        initial_split: Starting boundary pitch, before any evidence.
        max_span: Widest interval one hand is assumed to reach, in semitones.
        smoothing: How far the split moves toward each group's boundary,
            0 (never moves) to 1 (jumps to the latest boundary).
        onset_tolerance: Onsets within this many seconds are simultaneous.

    Returns:
        A `HandAssignment`; each list is in chronological order.
    """
    notes = list(notes)
    if not notes:
        return HandAssignment(right=[], left=[])

    split = float(initial_split)
    right: list = []
    left: list = []

    for group in _group_by_onset(notes, onset_tolerance):
        ordered = sorted(group, key=lambda n: n.pitch)
        pitches = [int(n.pitch) for n in ordered]

        index, boundary = _best_split_index(pitches, split, max_span)
        left.extend(ordered[:index])
        right.extend(ordered[index:])

        split = (1.0 - smoothing) * split + smoothing * boundary
        split = float(np.clip(split, *SPLIT_BOUNDS))

    right.sort(key=lambda n: (n.start, n.pitch))
    left.sort(key=lambda n: (n.start, n.pitch))
    return HandAssignment(right=right, left=left)


def split_into_tracks(midi, *, tempo: float | None = None, **kwargs):
    """Return a copy of `midi` as two tracks: right hand, then left.

    Only the `--score-path=roundtrip` path uses this (D16, ADR-006). The
    default `direct` path hands `assign_hands`' output straight to
    `notation/musicxml.py`, so the grand staff is built in music21 and no
    MIDI is written at all.

    On the roundtrip path, track order decides which staff each hand ends
    up on — but *not* because MuseScore reads a two-track MIDI as a grand
    staff. It does not: verified directly against its own output, two
    same-instrument tracks import as two independent single-staff pianos,
    which `score.py::_as_grand_staff` then re-houses into one braced
    staff group. An earlier version of this docstring claimed the opposite
    and would have made that re-housing step look redundant.

    Args:
        midi: A `pretty_midi.PrettyMIDI`.
        tempo: Tempo to stamp on the output, in BPM. Pass the *detected*
            tempo: a transcription model writes no tempo of its own, so
            `pretty_midi` reports its 120 BPM default, and inheriting that
            silently lays the barlines out on the wrong grid.
        **kwargs: Passed through to `assign_hands`.

    Returns:
        A new `PrettyMIDI` with exactly two instruments. The input is left
        untouched.
    """
    import pretty_midi

    notes = [n for inst in midi.instruments if not inst.is_drum for n in inst.notes]
    hands = assign_hands(notes, **kwargs)

    split = pretty_midi.PrettyMIDI(initial_tempo=float(tempo) if tempo else _initial_tempo(midi))
    for name, assigned in (("Right hand", hands.right), ("Left hand", hands.left)):
        track = pretty_midi.Instrument(program=0, name=name)
        track.notes = [
            pretty_midi.Note(velocity=n.velocity, pitch=n.pitch, start=n.start, end=n.end)
            for n in assigned
        ]
        split.instruments.append(track)
    return split


def _initial_tempo(midi) -> float:
    """The source's opening tempo, defaulting to 120 if it has none."""
    try:
        _times, tempi = midi.get_tempo_changes()
        if len(tempi):
            return float(tempi[0])
    except Exception:  # noqa: BLE001, S110  # pragma: no cover - pretty_midi edge cases
        pass
    return 120.0
