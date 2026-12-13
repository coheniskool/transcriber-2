# Copied from piano-transcriber v1 (C:/Users/aaron/Projects/piano-transcriber @ 53bfcc8, src/piano_transcriber/notation/quantize.py).
# Changes: import paths (piano_transcriber -> t2).
"""Downbeat-relative grid snapping (T15).

Quantizing against a grid measured in *seconds* only works if the tempo
never moves. Real performances drift, so a fixed-seconds grid slowly slides
out of phase with the music and smears notes across beats — the single
biggest source of unreadable notation.

So everything here happens in **beat space**: note times are mapped onto the
detected beat grid (beat 0.0, 1.0, 2.0 ... at the times `beat-this` found),
snapped to a subdivision of a beat, and mapped back to seconds. A tempo
change stretches the grid with the music rather than against it. Downbeats
are members of the beat array, so they land on integers and barlines stay
aligned by construction (AC10).

The grid is **twelve equidistant sub-beats** (D8). Twelve is 2^2 x 3, so
straight and triplet values share one grid and a triplet needs no separate
detection stage -- it is simply a position the grid already has. `--simplify`
then chooses which of those twelve positions are admissible, and the duration
clamp is applied as its own pass afterwards.

Admitting triplets at all is in tension with AC7's "no spurious tuplets": a
grid that can express a triplet can also invent one. The reconciliation is a
bias, not a ban -- see `TRIPLET_BIAS`. A genuine triplet still wins; a note
merely leaning that way does not.

Onsets are snapped **relative to the downbeat that contains them** when a
downbeat track is supplied, so positions are measure-relative by construction
and rounding error cannot accumulate across a long track. Without one, the
reset point is beat 0 of the track (D9).
"""

import logging
from dataclasses import dataclass

import numpy as np

from t2.util.errors import StageError

logger = logging.getLogger(__name__)

#: `--simplify` level to *binary* grid subdivisions per beat. With a
#: quarter-note beat these are the 16th, 8th, and quarter grids the SPEC
#: advertises. Retained because the lead sheet still snaps on a binary-only
#: grid: a chord symbol landing on a triplet position is unreadable, and
#: chord changes do not need triplet resolution.
SUBDIVISIONS_PER_BEAT = {1: 4, 2: 2, 3: 1}

#: Sub-beats the piano-score grid is built from. 12 = 2^2 x 3, the smallest
#: count holding both binary and triplet divisions of a beat, down to the
#: 32nd-note triplet (D8).
GRID_SUBDIVISIONS = 12

#: `--simplify` level to the subdivisions-per-beat admitted at that level.
#: Each level admits its binary value *and* the triplet of the same nominal
#: value, so raising `--simplify` coarsens both families together rather
#: than trading one for the other.
#:
#:   1 (faithful): 16th (4) + triplet 16th (6)
#:   2 (balanced): 8th  (2) + triplet 8th  (3)
#:   3 (aggressive): quarter (1) only -- nothing to triplet against
ALLOWED_SUBDIVISIONS = {1: (4, 6), 2: (2, 3), 3: (1,)}

#: How much closer, in beats, a triplet-only position must be than the
#: nearest binary one before it wins.
#:
#: This is the AC7/AC18 reconciliation. Without it the 12-grid invents
#: triplets: every note in the widest part of the gap between two binary
#: positions lands on a triplet, because a triplet position is simply nearer.
#: Half a grid step (1/24 beat) shifts the binary/triplet boundary at
#: `--simplify=2` from 0.417 to 0.396 beats -- enough to stop a note that is
#: merely late for an eighth from being notated as a triplet, and far too
#: small to disturb a real triplet, which sits 1/6 of a beat from the nearest
#: binary position and so still wins by a wide margin.
TRIPLET_BIAS = 1.0 / (2 * GRID_SUBDIVISIONS)


@dataclass(frozen=True)
class QuantizedNote:
    """A note snapped to the grid. Mirrors `pretty_midi.Note`'s fields."""

    pitch: int
    start: float
    end: float
    velocity: int


def _clean_beats(beats: np.ndarray) -> np.ndarray:
    """Strictly increasing beat times, which `np.interp` requires."""
    beats = np.asarray(beats, dtype=float).ravel()
    beats = beats[np.isfinite(beats)]
    beats = np.unique(beats)  # sorts and drops duplicates
    if beats.size < 2:
        raise StageError(
            "quantize",
            f"Need at least 2 beats to build a grid, got {beats.size}",
            remedy="Check rhythm detection produced a beat track",
        )
    return beats


def to_beat_space(times: np.ndarray, beats: np.ndarray) -> np.ndarray:
    """Map times in seconds onto continuous beat positions.

    Beat `i` sits at `beats[i]`, so a time exactly on the third beat maps to
    2.0 and one halfway to the next maps to 2.5. Times outside the beat
    track are extrapolated at the edge tempo rather than clamped — clamping
    would pile every early note onto beat 0.

    Args:
        times: Times in seconds.
        beats: Strictly increasing beat times in seconds.

    Returns:
        Continuous beat positions, same shape as `times`.
    """
    times = np.asarray(times, dtype=float)
    index = np.arange(beats.size, dtype=float)
    positions = np.interp(times, beats, index)

    lead = beats[1] - beats[0]
    tail = beats[-1] - beats[-2]
    before = times < beats[0]
    after = times > beats[-1]
    positions[before] = (times[before] - beats[0]) / lead
    positions[after] = (beats.size - 1) + (times[after] - beats[-1]) / tail
    return positions


def from_beat_space(positions: np.ndarray, beats: np.ndarray) -> np.ndarray:
    """Inverse of `to_beat_space`: beat positions back to seconds."""
    positions = np.asarray(positions, dtype=float)
    index = np.arange(beats.size, dtype=float)
    times = np.interp(positions, index, beats)

    lead = beats[1] - beats[0]
    tail = beats[-1] - beats[-2]
    before = positions < 0.0
    after = positions > beats.size - 1
    times[before] = beats[0] + positions[before] * lead
    times[after] = beats[-1] + (positions[after] - (beats.size - 1)) * tail
    return times


def _resolve_same_pitch_overlaps(
    notes: list[QuantizedNote],
    *,
    min_duration: float = 0.0,
) -> tuple[list[QuantizedNote], int]:
    """Make same-pitch notes non-overlapping without losing any of them.

    Two notes of the same pitch overlapping is nonsense to an engraver, and
    rounding creates it easily: a note ending just before the next one starts
    can round up past it.

    The old resolution truncated where it could and silently **dropped** the
    note when truncation left nothing -- at `debug`, so a run could lose notes
    and say nothing (T41). Both halves are fixed:

    * A note the next one has entirely swallowed is **merged** into it: the
      later note's onset moves back to cover the earlier one. Nothing audible
      disappears, and the engraver still sees one note per pitch per span.
      Merging is right rather than merely convenient here -- two snapped
      onsets that collapsed onto each other were one attack in the
      performance, and the grid is what fused them.
    * A drop is now only possible for input that was already degenerate
      (a note with `end <= start` before any snapping). Those are counted and
      returned, so the caller can surface the number instead of hiding it.

    Args:
        notes: Snapped notes, any order.

    Returns:
        `(resolved, dropped)` -- notes in chronological order, and how many
        were genuinely lost.
    """
    dropped = 0
    by_pitch: dict[int, list[QuantizedNote]] = {}
    for note in notes:
        if note.end <= note.start:
            # Degenerate before we touched it; there is nothing to keep.
            dropped += 1
            logger.warning("Dropping zero-length note pitch=%d at %.3fs", note.pitch, note.start)
            continue
        by_pitch.setdefault(note.pitch, []).append(note)

    resolved: list[QuantizedNote] = []
    for pitch, group in by_pitch.items():
        group.sort(key=lambda n: (n.start, n.end))
        run: list[QuantizedNote] = []
        for note in group:
            if run and note.start <= run[-1].start:
                # Same onset after snapping: one attack, so fuse the spans.
                previous = run.pop()
                run.append(
                    QuantizedNote(
                        pitch,
                        previous.start,
                        max(previous.end, note.end),
                        max(previous.velocity, note.velocity),
                    )
                )
                continue
            if run and run[-1].end > note.start:
                previous = run.pop()
                if note.start - previous.start < min_duration - 1e-9:
                    # Truncating here would leave a note shorter than the grid
                    # can notate. That is how notes below the `--simplify`
                    # floor reached real engraved output despite the clamp two
                    # steps earlier (AC7): step 2 lengthens a short note, and
                    # this step used to shorten it again with no floor of its
                    # own. Merge instead -- two attacks closer together than
                    # the grid can express *are* one note at this resolution.
                    run.append(
                        QuantizedNote(
                            pitch,
                            previous.start,
                            max(previous.end, note.end),
                            max(previous.velocity, note.velocity),
                        )
                    )
                    continue
                # Overlap without a shared onset: shorten the earlier note so
                # the later one keeps its own attack.
                run.append(QuantizedNote(pitch, previous.start, note.start, previous.velocity))
            run.append(note)
        resolved.extend(run)

    return sorted(resolved, key=lambda n: (n.start, n.pitch)), dropped


def _grid(simplify: int) -> tuple[np.ndarray, np.ndarray]:
    """The admissible within-beat offsets, and which of them are binary.

    Returns offsets in beats over `[0, 1]` inclusive -- the closing 1.0 is
    the next beat's downbeat, so a note sitting just before a beat line snaps
    forward onto it instead of back to the last subdivision.

    Args:
        simplify: `--simplify` level.

    Returns:
        `(offsets, is_binary)`, both sorted by offset.
    """
    counts = ALLOWED_SUBDIVISIONS[simplify]
    binary: dict[int, bool] = {}
    for count in counts:
        step = GRID_SUBDIVISIONS // count
        # A power of two divides the beat in half repeatedly; anything else
        # (3, 6) is a triplet family.
        is_binary = count & (count - 1) == 0
        for k in range(count):
            index = k * step
            binary[index] = binary.get(index, False) or is_binary

    indices = sorted(binary)
    offsets = np.array([i / GRID_SUBDIVISIONS for i in indices] + [1.0])
    is_binary = np.array([binary[i] for i in indices] + [True])
    return offsets, is_binary


def _snap_within_beat(positions: np.ndarray, simplify: int) -> np.ndarray:
    """Snap beat-space `positions` to the admissible grid, biased to binary.

    The grid repeats every beat, so only the fractional part is snapped and
    the whole-beat part is added back untouched.
    """
    offsets, is_binary = _grid(simplify)
    base = np.floor(positions)
    frac = positions - base

    distance = np.abs(frac[:, None] - offsets[None, :])
    # TRIPLET_BIAS is a penalty, not a veto: a real triplet still wins.
    distance = distance + np.where(is_binary, 0.0, TRIPLET_BIAS)[None, :]
    return base + offsets[np.argmin(distance, axis=1)]


def _reset_points(positions: np.ndarray, downbeats: np.ndarray | None) -> np.ndarray:
    """The downbeat position each note is measured from (D9).

    Snapping relative to the containing downbeat is what makes onsets
    measure-relative by construction. With an evenly-spaced beat track the
    result matches whole-track snapping exactly, because the grid repeats
    every beat and downbeats land on integers -- but it stops being
    equivalent as soon as the beat track is uneven, which is the case this
    guards.
    """
    if downbeats is None or downbeats.size == 0:
        return np.zeros_like(positions)
    anchors = np.sort(downbeats)
    # searchsorted gives the first anchor *after* each note; step back one.
    index = np.clip(np.searchsorted(anchors, positions, side="right") - 1, 0, None)
    return anchors[index]


def quantize_notes(
    notes,
    beats: np.ndarray,
    *,
    simplify: int = 2,
    downbeats: np.ndarray | None = None,
    stats: dict | None = None,
) -> list[QuantizedNote]:
    """Snap notes to a downbeat-relative twelve-sub-beat grid.

    Three passes, deliberately separate (D8):

    1. **Snap onsets and offsets** to the admissible grid for `simplify`,
       measured from the containing downbeat. Straight and triplet positions
       are both candidates; `TRIPLET_BIAS` keeps a near-binary note binary.
    2. **Clamp durations** to the shortest note value the level admits. The
       source rule imposes no minimum, so this is ours, and it is its own
       pass rather than folded into the snap -- a note is first placed
       correctly, then lengthened if it came out too short to notate.
    3. **Resolve same-pitch overlaps**, which step 2 can create.

    Args:
        notes: Objects with `.pitch`, `.start`, `.end`, `.velocity`
            (`pretty_midi.Note` satisfies this).
        beats: Beat times in seconds, from rhythm detection.
        simplify: 1 (16th + triplet 16th), 2 (8th + triplet 8th), or
            3 (quarter).
        downbeats: Downbeat times in seconds. Onsets are made relative to
            these before snapping. Omitting them measures from beat 0 of the
            track instead, which is equivalent on an even beat track.
        stats: Optional dict; `"dropped_notes"` is added to it, so a caller
            can report note loss instead of it vanishing into a log line
            (T41).

    Returns:
        Quantized notes in chronological order. Every note is at least the
        level's shortest admissible value long (AC7), and no two notes of
        the same pitch overlap.

    Raises:
        StageError: If `simplify` is unknown or there are too few beats.
    """
    if simplify not in ALLOWED_SUBDIVISIONS:
        raise StageError(
            "quantize",
            f"Unknown --simplify level {simplify!r}",
            remedy=f"Use one of: {', '.join(map(str, sorted(ALLOWED_SUBDIVISIONS)))}",
        )

    notes = list(notes)
    if stats is not None:
        stats.setdefault("dropped_notes", 0)
    if not notes:
        return []

    beats = _clean_beats(beats)
    # The shortest value this level can notate: the triplet member is finer
    # than the binary one, so it sets the floor.
    min_duration = 1.0 / max(ALLOWED_SUBDIVISIONS[simplify])

    starts = to_beat_space(np.array([n.start for n in notes]), beats)
    ends = to_beat_space(np.array([n.end for n in notes]), beats)

    # --- 1. snap, measured from the containing downbeat --------------------
    origin = _reset_points(
        starts,
        None if downbeats is None else to_beat_space(np.asarray(downbeats, dtype=float), beats),
    )
    grid_starts = origin + _snap_within_beat(starts - origin, simplify)
    grid_ends = origin + _snap_within_beat(ends - origin, simplify)

    # --- 2. duration clamp, as its own pass (AC7) --------------------------
    too_short = grid_ends < grid_starts + min_duration
    grid_ends = np.where(too_short, grid_starts + min_duration, grid_ends)

    # --- 3. same-pitch overlaps, resolved in beat space --------------------
    #
    # Deliberately before the conversion back to seconds. The floor is a
    # number of *beats*, so it can only be enforced where beats are the unit.
    # Converting it to seconds first needs a seconds-per-beat, and any single
    # value is wrong somewhere on a track whose tempo moves: using the median
    # left three notes at 0.1667 beats, because their local beat was twice
    # the median and 0.3867 seconds therefore cleared a floor of 0.3866 while
    # being half the beats it should have been (AC7).
    in_beats = [
        QuantizedNote(
            pitch=int(note.pitch),
            start=float(start),
            end=float(end),
            velocity=int(note.velocity),
        )
        for note, start, end in zip(notes, grid_starts, grid_ends, strict=True)
    ]
    resolved, dropped = _resolve_same_pitch_overlaps(in_beats, min_duration=min_duration)
    if stats is not None:
        stats["dropped_notes"] = stats.get("dropped_notes", 0) + dropped

    starts_back = from_beat_space(np.array([n.start for n in resolved]), beats)
    ends_back = from_beat_space(np.array([n.end for n in resolved]), beats)
    return [
        QuantizedNote(
            pitch=note.pitch,
            start=float(start),
            end=float(end),
            velocity=note.velocity,
        )
        for note, start, end in zip(resolved, starts_back, ends_back, strict=True)
    ]


def rebase_to_steady_tempo(notes, beats: np.ndarray, *, tempo: float) -> list[QuantizedNote]:
    """Re-time notes from performance seconds onto a metronomic grid.

    A score is a notational artifact, not a recording: barlines belong on a
    steady grid even when the performance drifts. Writing performance times
    into a MIDI and hoping the reader's tempo map lines up does not work —
    the file carries a single tempo, so any drift shows up as notes sliding
    off the beat, and the bar count comes out wrong.

    Mapping each time through beat space and back out at a constant
    seconds-per-beat removes the drift by construction: beat N lands exactly
    N quarters in, so a downbeat is always on a barline.

    Args:
        notes: Objects with `.pitch`, `.start`, `.end`, `.velocity` — most
            usefully the output of `quantize_notes`.
        beats: Beat times in seconds, from rhythm detection.
        tempo: Beats per minute for the rebased output.

    Returns:
        Notes re-timed onto a steady `tempo` grid, chronologically.

    Raises:
        StageError: If `tempo` isn't positive or there are too few beats.
    """
    if tempo <= 0:
        raise StageError(
            "quantize",
            f"Tempo must be positive, got {tempo!r}",
            remedy="Pass the detected tempo from rhythm analysis",
        )

    notes = list(notes)
    if not notes:
        return []

    beats = _clean_beats(beats)
    seconds_per_beat = 60.0 / tempo

    starts = to_beat_space(np.array([n.start for n in notes]), beats) * seconds_per_beat
    ends = to_beat_space(np.array([n.end for n in notes]), beats) * seconds_per_beat

    return sorted(
        (
            QuantizedNote(
                pitch=int(note.pitch),
                start=float(start),
                end=float(max(end, start + 1e-6)),
                velocity=int(note.velocity),
            )
            for note, start, end in zip(notes, starts, ends, strict=True)
        ),
        key=lambda n: (n.start, n.pitch),
    )


def quantize_midi(midi, beats: np.ndarray, *, simplify: int = 2, stats: dict | None = None):
    """Return a copy of `midi` with every non-drum note snapped to the grid.

    Args:
        midi: A `pretty_midi.PrettyMIDI`.
        beats: Beat times in seconds.
        simplify: 1 (16th grid), 2 (8th), or 3 (quarter).

    Returns:
        A new `PrettyMIDI`; the input is left untouched.
    """
    import copy

    import pretty_midi

    quantized = copy.deepcopy(midi)
    for instrument in quantized.instruments:
        if instrument.is_drum or not instrument.notes:
            continue
        instrument.notes = [
            pretty_midi.Note(velocity=n.velocity, pitch=n.pitch, start=n.start, end=n.end)
            for n in quantize_notes(instrument.notes, beats, simplify=simplify, stats=stats)
        ]
    return quantized
