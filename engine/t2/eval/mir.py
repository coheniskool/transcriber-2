# Copied from piano-transcriber v1 (C:/Users/aaron/Projects/piano-transcriber @ bc9f954, src/piano_transcriber/eval/mir.py).
# Changes: NO_CHORD_LABEL ("N") inlined from v1 analysis/chords_chordino.py (not ported yet).
"""Deck 1: signal metrics via `mir_eval` (T50, D11, D12).

Answers "did we hear the right things at the right times". Deliberately a
thin wrapper: the point of using `mir_eval` rather than the hand-rolled
equivalents in `metrics.py` is that its numbers are comparable to published
work, and every place this module deviates from the library's defaults is a
place that comparability could quietly break.

Four such places, each of which produces numbers that look perfectly fine and
mean something different from what a reader assumes:

1. **Notes are scored twice**, with and without `offset_ratio`. Offsets are
   substantially harder than onsets -- the published gap is 97.3% onset F1
   against 83.3% note-value accuracy -- so a single note-F1 figure hides
   which half is failing.
2. **Beats are trimmed** with `trim_beats(min_beat_time=5.0)`. Trackers need
   a few seconds to lock on, and every published beat number discards that
   lead-in. Omitting the trim inflates nothing and deflates everything, and
   the result is not comparable to any paper.
3. **Downbeats use a tempo-relative window**, not `mir_eval`'s. AC10 asks for
   +/-1 beat; `beat.f_measure` uses a fixed +/-70 ms, which at 60 BPM is 7% of
   a beat and at 200 BPM is 23%. The two are not the same question, so the
   AC10 check is computed here.
4. **CMLt and AMLt are both reported.** AMLt accepts double, half and
   offbeat readings; CMLt does not. The *pair* diagnoses a half-tempo error,
   which a single continuity number cannot.

Chords follow MIREX: weighted by segment duration, not by segment count, so
one long correct chord outweighs several short wrong ones exactly as much as
it should. Key is scored by `weighted_score`, not exact match -- a
relative-major confusion draws the right key signature on the staff and is
nearly harmless to a learner (D12).
"""

from dataclasses import dataclass, field

import numpy as np

#: Seconds discarded from the start of both beat tracks before scoring.
#: `mir_eval`'s own default, restated because omitting it is the single
#: easiest way to produce beat numbers nobody can compare against.
BEAT_TRIM_SECONDS = 5.0

#: Onset window for note scoring, in seconds. `mir_eval`'s default.
ONSET_TOLERANCE = 0.05

#: Offset window as a fraction of reference duration. `mir_eval`'s default.
OFFSET_RATIO = 0.2


@dataclass(frozen=True)
class NoteScores:
    """Note-level scores, reported both ways (see the module docstring)."""

    #: Onset + pitch only. The easier, and usually much higher, number.
    onset_f1: float
    onset_precision: float
    onset_recall: float
    #: Onset + pitch + offset. The number that reflects note *values*.
    full_f1: float
    full_precision: float
    full_recall: float
    matched: int
    reference_count: int
    estimated_count: int


@dataclass(frozen=True)
class ChordScores:
    """MIREX-style weighted chord scores, at three levels of strictness."""

    #: Root-only weighted chord symbol recall. **This is the number AC2 is
    #: scored on** -- the chart is for playing from, and a wrong quality on
    #: the right root is a far smaller error than a wrong root.
    root_wcsr: float
    majmin_wcsr: float
    sevenths_wcsr: float
    #: Segmentation. Over-segmentation is chord spam; under is smearing.
    over_segmentation: float
    under_segmentation: float
    reference_seconds: float


@dataclass(frozen=True)
class BeatScores:
    """Beat and downbeat scores, trimmed and tempo-aware."""

    f_measure: float
    #: Correct Metrical Level, continuity required. Rejects half/double tempo.
    cmlt: float
    #: Allowed Metrical Level, continuity required. Accepts them.
    amlt: float
    #: AC10's +/-1-beat downbeat check, which mir_eval cannot express.
    downbeat_within_one_beat: float
    trimmed_seconds: float = BEAT_TRIM_SECONDS


@dataclass(frozen=True)
class KeyScore:
    """Key scored by relationship, not by string equality (D12)."""

    weighted: float
    exact: float
    reference: str
    estimated: str


@dataclass(frozen=True)
class MeterScore:
    """Time signature scored in halves, because the halves fail differently.

    A single correct/incorrect figure hides which part is broken. Measured
    over 170 Tier A fixtures, the numerator rule is right on 63.9% of the
    meters it can express while the denominator is hardcoded to 4 and is
    simply wrong for 36.5% of the corpus. Those are different defects with
    different fixes, and a combined 40.6% describes neither.
    """

    exact: float
    numerator: float
    denominator: float
    #: True when the reference meter is one the inference could express at
    #: all. A denominator it has no candidate for is a missing capability,
    #: not a wrong answer, and tuning against a metric that mixes the two
    #: optimises the wrong half.
    reachable: bool
    reference: tuple[int, int]
    estimated: tuple[int, int]


@dataclass(frozen=True)
class SignalScores:
    """Everything deck 1 measures for one fixture."""

    notes: NoteScores | None = None
    chords: ChordScores | None = None
    beats: BeatScores | None = None
    key: KeyScore | None = None
    meter: MeterScore | None = None
    #: Anything that could not be scored, and why. A fixture missing chord
    #: annotations is not a failure; silently reporting 0.0 would be.
    skipped: dict[str, str] = field(default_factory=dict)


def score_notes(reference, estimated) -> NoteScores:
    """Score notes with and without offsets (T50 criterion 1).

    Args:
        reference: Objects with `.pitch`, `.start`, `.end` (MIDI, seconds).
        estimated: Same shape.

    Returns:
        `NoteScores`. An empty side yields zeros rather than raising -- a
        stage that produced nothing is a result, not an error.
    """
    from mir_eval import transcription

    ref_intervals, ref_pitches = _note_arrays(reference)
    est_intervals, est_pitches = _note_arrays(estimated)
    if len(ref_pitches) == 0 or len(est_pitches) == 0:
        return NoteScores(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, len(ref_pitches), len(est_pitches))

    onset_p, onset_r, onset_f, _ = transcription.precision_recall_f1_overlap(
        ref_intervals,
        ref_pitches,
        est_intervals,
        est_pitches,
        onset_tolerance=ONSET_TOLERANCE,
        # None, not 0.0: `offset_ratio=None` is how mir_eval is told to
        # ignore offsets entirely. Passing 0.0 would demand exact offsets.
        offset_ratio=None,
    )
    full_p, full_r, full_f, _overlap = transcription.precision_recall_f1_overlap(
        ref_intervals,
        ref_pitches,
        est_intervals,
        est_pitches,
        onset_tolerance=ONSET_TOLERANCE,
        offset_ratio=OFFSET_RATIO,
    )
    matched = round(full_r * len(ref_pitches))
    return NoteScores(
        onset_f1=float(onset_f),
        onset_precision=float(onset_p),
        onset_recall=float(onset_r),
        full_f1=float(full_f),
        full_precision=float(full_p),
        full_recall=float(full_r),
        matched=matched,
        reference_count=len(ref_pitches),
        estimated_count=len(est_pitches),
    )


def _note_arrays(notes) -> tuple[np.ndarray, np.ndarray]:
    """`(intervals, hz)` in the shape mir_eval wants."""
    from mir_eval.util import midi_to_hz

    items = [n for n in notes if n.end > n.start]
    if not items:
        return np.zeros((0, 2)), np.zeros(0)
    intervals = np.array([[float(n.start), float(n.end)] for n in items])
    pitches = midi_to_hz(np.array([float(n.pitch) for n in items]))
    return intervals, pitches


def score_chords(reference, estimated) -> ChordScores:
    """MIREX-weighted chord scores at three strictness levels.

    Weighted by segment *duration*, which is what "weighted chord symbol
    recall" means and what every published number does. Counting segments
    instead lets a flurry of short wrong chords outweigh a long correct one.

    Args:
        reference: `(intervals, labels)` or objects with `.start`, `.end`
            and `.symbol`.
        estimated: Same shape.

    Returns:
        `ChordScores`. Root WCSR is the figure AC2 is judged on.
    """
    from mir_eval import chord as mir_chord
    from mir_eval import util

    ref_intervals, ref_labels = _chord_arrays(reference)
    est_intervals, est_labels = _chord_arrays(estimated)
    if len(ref_labels) == 0 or len(est_labels) == 0:
        return ChordScores(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    # Both sides must cover the same span before they can be compared, and
    # the gaps have to become explicit no-chords rather than vanishing.
    est_intervals, est_labels = util.adjust_intervals(
        est_intervals,
        est_labels,
        ref_intervals.min(),
        ref_intervals.max(),
        mir_chord.NO_CHORD,
        mir_chord.NO_CHORD,
    )
    intervals, ref_aligned, est_aligned = util.merge_labeled_intervals(
        ref_intervals, ref_labels, est_intervals, est_labels
    )
    durations = util.intervals_to_durations(intervals)

    def weighted(comparator):
        return float(mir_chord.weighted_accuracy(comparator(ref_aligned, est_aligned), durations))

    return ChordScores(
        root_wcsr=weighted(mir_chord.root),
        majmin_wcsr=weighted(mir_chord.majmin),
        sevenths_wcsr=weighted(mir_chord.sevenths),
        over_segmentation=float(mir_chord.overseg(ref_intervals, est_intervals)),
        under_segmentation=float(mir_chord.underseg(ref_intervals, est_intervals)),
        reference_seconds=float(durations.sum()),
    )


def _chord_arrays(chords) -> tuple[np.ndarray, list[str]]:
    """`(intervals, labels)` in Harte notation, as mir_eval expects."""
    if isinstance(chords, tuple) and len(chords) == 2:
        intervals, labels = chords
        return np.asarray(intervals, dtype=float), list(labels)
    items = [c for c in chords if c.end > c.start]
    if not items:
        return np.zeros((0, 2)), []
    intervals = np.array([[float(c.start), float(c.end)] for c in items])
    return intervals, [_harte(c) for c in items]


def _harte(segment) -> str:
    """This project's `ChordSegment` as a Harte label.

    `mir_eval` speaks Harte ("C:maj", "N"), and its parser is strict: a bare
    "Cmaj" or a flat written "Bb" rather than "Bb" in the root position will
    not parse. Getting this wrong scores a correct chord as wrong.
    """
    NO_CHORD_LABEL = "N"  # v1 analysis/chords_chordino.py; inlined (chords not ported yet)

    symbol = getattr(segment, "symbol", None)
    root = getattr(segment, "root", None)
    quality = getattr(segment, "quality", None)
    if root in (None, NO_CHORD_LABEL) or symbol == NO_CHORD_LABEL:
        return "N"
    return f"{root}:{quality or 'maj'}"


def score_beats(
    reference,
    estimated,
    *,
    tempo: float | None = None,
    reference_downbeats=None,
    estimated_downbeats=None,
) -> BeatScores:
    """Beat scores, trimmed, with CMLt and AMLt both reported.

    Args:
        reference: Reference beat times in seconds.
        estimated: Estimated beat times in seconds.
        tempo: BPM, for AC10's +/-1-beat downbeat window. Without it the
            downbeat check is skipped rather than guessed.
        reference_downbeats: Reference downbeat times.
        estimated_downbeats: Estimated downbeat times.

    Returns:
        `BeatScores`.
    """
    from mir_eval import beat as mir_beat

    ref = mir_beat.trim_beats(np.asarray(reference, dtype=float), BEAT_TRIM_SECONDS)
    est = mir_beat.trim_beats(np.asarray(estimated, dtype=float), BEAT_TRIM_SECONDS)
    if len(ref) < 2 or len(est) < 2:
        return BeatScores(0.0, 0.0, 0.0, 0.0)

    f = float(mir_beat.f_measure(ref, est))
    # continuity returns (CMLc, CMLt, AMLc, AMLt); the "t" pair allows the
    # track to be scored in segments, which is the comparable convention.
    _cmlc, cmlt, _amlc, amlt = mir_beat.continuity(ref, est)

    downbeat = 0.0
    if tempo and reference_downbeats is not None and estimated_downbeats is not None:
        downbeat = downbeat_accuracy_within_one_beat(
            reference_downbeats, estimated_downbeats, tempo=tempo
        )
    return BeatScores(
        f_measure=f,
        cmlt=float(cmlt),
        amlt=float(amlt),
        downbeat_within_one_beat=downbeat,
    )


def downbeat_accuracy_within_one_beat(reference, estimated, *, tempo: float) -> float:
    """AC10's downbeat check: within **one beat**, not within 70 ms.

    `mir_eval.beat.f_measure` uses a fixed +/-70 ms window. That is a
    reasonable tolerance for beat tracking and the wrong question for AC10,
    which asks whether barlines land on the right beat: 70 ms is 7% of a beat
    at 60 BPM and 23% at 200 BPM, so the same window means something
    different at every tempo. This uses `60/tempo` instead.

    Args:
        reference: Reference downbeat times in seconds.
        estimated: Estimated downbeat times in seconds.
        tempo: BPM. Must be positive.

    Returns:
        Fraction of reference downbeats with an estimate within one beat.
    """
    ref = np.asarray(reference, dtype=float).ravel()
    est = np.asarray(estimated, dtype=float).ravel()
    if ref.size == 0 or est.size == 0 or tempo <= 0:
        return 0.0
    window = 60.0 / tempo
    nearest = np.abs(ref[:, None] - est[None, :]).min(axis=1)
    return float((nearest < window).mean())


def score_key(reference: str, estimated: str) -> KeyScore:
    """Key by relationship, not string equality (D12).

    `mir_eval.key.weighted_score` gives partial credit where a musician
    would. Measured against the installed version rather than assumed: a
    fifth away scores 0.5, a relative major/minor confusion 0.3.
    Exact match is reported alongside so the difference stays visible, but
    the weighted figure is the one to compare -- a relative-major error draws
    the correct key signature and barely affects a learner.
    """
    from mir_eval import key as mir_key

    ref = _mir_key_name(reference)
    est = _mir_key_name(estimated)
    try:
        weighted = float(mir_key.weighted_score(ref, est))
    except ValueError:
        # An unparseable key is a reportable result, not a crash.
        return KeyScore(0.0, 0.0, ref, est)
    return KeyScore(weighted=weighted, exact=float(ref == est), reference=ref, estimated=est)


#: Numerators `infer_time_signature` can produce, and the single
#: denominator it is hardcoded to. Duplicated from `analysis.rhythm` on
#: purpose: this module scores that one and must not silently start
#: agreeing with it if it changes. A mismatch is a signal, not a bug.
EXPRESSIBLE_NUMERATORS = (2, 3, 4, 6)
EXPRESSIBLE_DENOMINATOR = 4


def score_meter(reference, estimated) -> MeterScore | None:
    """Compare an inferred time signature with a reference one.

    Args:
        reference: `(numerator, denominator)`, or None when the reference
            declares no meter.
        estimated: `(numerator, denominator)`, or None when none was
            inferred.

    Returns:
        `MeterScore`, or **None** when either side is missing. None means
        "not measured" and the caller must skip rather than score zero -- a
        reference that never claimed a meter is not evidence of a wrong
        answer (AC27).
    """
    if reference is None or estimated is None:
        return None
    try:
        ref = (int(reference[0]), int(reference[1]))
        est = (int(estimated[0]), int(estimated[1]))
    except (TypeError, ValueError, IndexError):
        return None
    if ref[1] <= 0 or est[1] <= 0:
        return None

    return MeterScore(
        exact=float(ref == est),
        numerator=float(ref[0] == est[0]),
        denominator=float(ref[1] == est[1]),
        reachable=ref[0] in EXPRESSIBLE_NUMERATORS and ref[1] == EXPRESSIBLE_DENOMINATOR,
        reference=ref,
        estimated=est,
    )


def _mir_key_name(name: str) -> str:
    """This project's key naming as mir_eval's ("E- major" -> "Eb major")."""
    if not name:
        return "C major"
    text = str(name).strip()
    if " " not in text:
        # music21 style: uppercase tonic is major, lowercase is minor.
        tonic, mode = text, ("major" if text[0].isupper() else "minor")
    else:
        tonic, mode = text.split(None, 1)
    tonic = tonic[0].upper() + tonic[1:].replace("-", "b")
    return f"{tonic} {mode.lower()}"
