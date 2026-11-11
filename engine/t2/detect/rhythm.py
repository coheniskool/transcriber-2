# Copied from piano-transcriber v1 (C:/Users/aaron/Projects/piano-transcriber @ bc9f954, src/piano_transcriber/analysis/rhythm.py).
# Changes: import paths (piano_transcriber.analysis -> t2.detect, util.errors -> t2.util.errors). Lint: noqa BLE001 on two deliberate broad excepts.
"""Beat, downbeat, and time-signature detection.

`beat-this` is the primary tracker; `librosa.beat` is a no-model fallback
used when `beat-this` is unavailable or fails.
"""

import collections
import itertools
import logging
from dataclasses import dataclass, field

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RhythmAnalysis:
    """Detected beat grid for a track."""

    beats: np.ndarray
    downbeats: np.ndarray
    tempo: float
    time_signature: tuple[int, int]
    confidence: float
    source: str  # "beat-this" | "librosa"
    #: The model's own sigmoid at each picked beat peak, aligned 1:1 with
    #: `beats` (D13). Empty on the librosa fallback, which has no such
    #: quantity -- check `confidence_is_proxy` before reading either.
    beat_confidences: np.ndarray = field(default_factory=lambda: np.array([]))
    #: Likewise for `downbeats`.
    downbeat_confidences: np.ndarray = field(default_factory=lambda: np.array([]))
    #: True when `confidence` is the old interval-regularity stand-in rather
    #: than the model's own opinion. The proxy scores confidently-tracked
    #: rubato low and confidently-wrong metronomic tracking high, so a reader
    #: needs to know which of the two they have.
    confidence_is_proxy: bool = False
    #: Where `time_signature` came from: "override" when the caller supplied
    #: one, otherwise "inferred". Meter is correct on 40.6% of the reference
    #: set, so a reader needs to know whether they are looking at their own
    #: answer or the tool's.
    time_signature_source: str = "inferred"
    #: What the inference had to go on, in plain numbers: the beats-per-bar
    #: histogram, the winning numerator's support, and the runner-up.
    #: Reported unconditionally rather than only when the tool is unsure --
    #: no usable uncertainty signal exists (the support share was measured
    #: and does not separate correct from incorrect inferences), so
    #: disclosure is what can honestly be offered instead.
    meter_evidence: dict = field(default_factory=dict)


#: Numerators considered when reading a meter off the downbeat spacing.
COMMON_NUMERATORS = (2, 3, 4, 6)
#: Share of bars a candidate numerator must account for to be believed.
#:
#: Retuning this is a dead end and the measurement is on file: over 200
#: random 50/50 splits of 108 fixtures, tuning it on one half and testing on
#: the other gives 65.9% +- 5.5% against 63.9% for the current value,
#: winning in 57.5% of splits. On a 13-fixture sample the same sweep looked
#: like it doubled accuracy. Leave it alone; `_DOUBLING_SUPPORT` is where
#: the gain actually is.
_NUMERATOR_SUPPORT = 0.2

#: How much support a *doubled* candidate needs, **relative to the candidate
#: it would replace**, to be preferred over it.
#:
#: This is the same argument the module has always made -- a downbeat
#: tracker inserts mid-bar downbeats far more often than it misses real
#: ones, so observed gaps are halved and the true bar length sits above the
#: modal one -- but expressed in the form that works. An *absolute*
#: threshold cannot express it: the doubled gap is rare in absolute terms
#: precisely because most of its bars got halved. Haydn's true gap of 4 has
#: 14.4% support, Mozart's 15.1%, Glinka's 11.6%; all three fall under a 20%
#: bar and lose to the halved value. Measured against the *base* candidate
#: instead, they clear easily.
#:
#: 0.15 is the median choice over 200 held-out splits (IQR 0.075-0.175).
#: Grouping accuracy 63.9% -> 68.1% +- 3.6%, better in 88.7% of splits.
_DOUBLING_SUPPORT = 0.15


#: Compound-metre detection (T75, T78, T79). Off by default -- see
#: `detect_rhythm`'s `detect_compound` argument for why.
#:
#: Onsets in compound metre cluster at 1/3 and 2/3 of the beat; in simple
#: metre at 1/2. The ratio of the two separates them: measured over 170
#: fixtures it averages 13.9 for compound against 1.4 for simple, and as a
#: classifier on production inputs it scores 80.8% against a 77.7%
#: always-simple baseline, winning 74% of 200 held-out splits.
#:
#: 2.5 is deliberately conservative, and the reason is the whole design.
#: Judged on *net* engraved correctness rather than classifier accuracy:
#:
#:     ratio > 1.5   fires on 68 of 168   fixes 18, breaks 22   net -4
#:     ratio > 2.0   fires on 44          fixes 14, breaks  8   net +6
#:     ratio > 2.5   fires on 28          fixes 10, breaks  3   net +7
#:     ratio > 3.0   fires on 18          fixes  4, breaks  3   net +1
#:
#: The aggressive setting is a net *loss* while still being an
#: above-baseline classifier. Accuracy alone would not have shown that.
COMPOUND_RATIO_THRESHOLD = 2.5

#: How close an onset must sit to a subdivision point to count, as a
#: fraction of the beat. 0.06 is about 30 ms at 120 BPM: wide enough for
#: human timing, narrow enough that 1/2 and 1/3 (0.167 apart) stay distinct.
SUBDIVISION_PHASE_TOLERANCE = 0.06

#: Fewest in-beat onsets before the ratio means anything. Below this the
#: metre is left alone rather than decided on a handful of notes.
MINIMUM_SUBDIVISION_ONSETS = 200


def infer_time_signature(beats: np.ndarray, downbeats: np.ndarray) -> tuple[int, int]:
    """Infer a time signature from the beat count between consecutive downbeats.

    The median looks like the obvious estimator and is biased low, because
    a downbeat tracker's errors are lopsided: it readily marks a strong
    mid-bar backbeat as a downbeat (an *insertion*, which halves an
    observed gap) and much more rarely misses one entirely (a deletion,
    which doubles it). Insertions can only ever shorten the gaps we see, so
    the true bar length sits at the *top* of the well-supported gaps rather
    than in the middle.

    Observed on a real 4/4 track: gaps of 2 beats outnumbered gaps of 4 by
    98 to 46, so the median said 2/4 and produced twice as many barlines as
    the music has. Reading the largest well-supported gap instead gives 4,
    and the implied bar count then matches total beats / 4.

    Candidates are limited to `COMMON_NUMERATORS`, which keeps a run of
    missed downbeats from being read as one enormous bar.

    **This returns a *grouping*, named as though it were a numerator, and
    the two are not the same thing.** ASAP annotates the felt beat: all 22
    of its 6/8 pieces carry two beats per bar, all 7 of its 12/8 pieces
    four. So a 6/8 piece correctly measured here comes back as 2/4 -- right
    about the grouping, wrong about the note value. Measured over 170
    fixtures, grouping is correct on 68.1% while the full time signature is
    correct on far less, and the gap is almost entirely note-value naming.
    See `docs/limitations.md` and `scripts/meter_subdivision.py`.

    **Limitation.** This works because *some* bars survive unsubdivided and
    supply the evidence. If a tracker halves every single bar, no gap of
    the true length remains and the correction cannot fire — 2/4 and a
    fully-subdivided 4/4 are then indistinguishable from downbeat spacing
    alone, and this reports the subdivided meter. Deciding between them
    needs a different signal (harmonic rhythm, say), not a better estimator
    over these gaps.

    Returns:
        `(numerator, 4)`. Falls back to (4, 4) without enough data.
    """
    return infer_time_signature_with_evidence(beats, downbeats)[0]


def infer_time_signature_with_evidence(
    beats: np.ndarray, downbeats: np.ndarray
) -> tuple[tuple[int, int], dict]:
    """`infer_time_signature`, plus what it had to go on.

    The evidence is reported to the user on every track (T74). Meter is
    correct on 40.6% of the reference set and no uncertainty signal exists
    to decide when to warn -- the winning numerator's support share was
    measured against correctness over 170 fixtures and does not separate
    the two at any threshold. Showing the working unconditionally is what
    can honestly be offered in place of a warning: a reader who sees "2/4,
    from downbeats every 2.0 beats, 60% support" can judge it themselves.

    Returns:
        `((numerator, denominator), evidence)`. The evidence dict is
        JSON-serialisable and safe to put straight into `analysis.json`.
    """
    if len(downbeats) < 2 or len(beats) == 0:
        return (4, 4), {"basis": "default", "reason": "too few downbeats to measure"}

    beats_per_bar = []
    for start, end in itertools.pairwise(downbeats):
        count = int(np.sum((beats >= start - 1e-6) & (beats < end - 1e-6)))
        if count > 0:
            beats_per_bar.append(count)

    if not beats_per_bar:
        return (4, 4), {"basis": "default", "reason": "no bars with any beats in them"}

    counts = collections.Counter(beats_per_bar)
    total = len(beats_per_bar)
    histogram = {int(k): int(v) for k, v in sorted(counts.items())}
    ranked = sorted(COMMON_NUMERATORS, key=lambda n: -counts.get(n, 0))
    evidence = {
        "bars_measured": total,
        "beats_per_bar_histogram": histogram,
        "runner_up": int(ranked[1]) if len(ranked) > 1 else None,
        "runner_up_support": round(counts.get(ranked[1], 0) / total, 4)
        if len(ranked) > 1
        else None,
        "support_threshold": _NUMERATOR_SUPPORT,
    }

    threshold = _NUMERATOR_SUPPORT * total
    supported = [n for n in COMMON_NUMERATORS if counts.get(n, 0) >= threshold]
    if supported:
        numerator = max(supported)
        basis = "supported_gap"
        # A bar twice (or three times) this long, with meaningful support
        # relative to this one, is the more likely true bar: insertions can
        # only shorten observed gaps. See `_DOUBLING_SUPPORT`.
        for multiple in (2, 3):
            candidate = numerator * multiple
            if candidate in COMMON_NUMERATORS and counts.get(
                candidate, 0
            ) >= _DOUBLING_SUPPORT * max(counts.get(numerator, 0), 1):
                evidence["halved_candidate"] = int(numerator)
                evidence["halved_candidate_support"] = round(counts.get(numerator, 0) / total, 4)
                numerator = candidate
                basis = "doubled_gap"
                break
        evidence.update(
            basis=basis,
            numerator=numerator,
            support=round(counts.get(numerator, 0) / total, 4),
            candidates_over_threshold=[int(n) for n in sorted(supported)],
        )
        return (numerator, 4), evidence

    numerator = max(2, min(round(float(np.median(beats_per_bar))), 12))
    evidence.update(
        basis="median_fallback",
        numerator=numerator,
        support=round(counts.get(numerator, 0) / total, 4),
        reason="no candidate cleared the support threshold",
    )
    return (numerator, 4), evidence


def subdivision_ratio(beats: np.ndarray, onsets: np.ndarray) -> float | None:
    """Triple-point occupancy divided by duple-point occupancy.

    The evidence for compound metre. `scripts/meter_subdivision.py` imports
    this rather than keeping its own copy, so the research figures and the
    shipped behaviour cannot drift apart.

    Args:
        beats: Beat times in seconds.
        onsets: Onset times in seconds.

    Returns:
        The ratio, or **None** when there is too little evidence to judge.
    """
    beats = np.asarray(beats, dtype=float)
    onsets = np.asarray(onsets, dtype=float)
    if len(beats) < 8 or len(onsets) == 0:
        return None

    index = np.searchsorted(beats, onsets, side="right") - 1
    inside = (index >= 0) & (index < len(beats) - 1)
    index, onsets = index[inside], onsets[inside]
    if len(index) == 0:
        return None
    span = beats[index + 1] - beats[index]
    usable = span > 1e-3
    if usable.sum() < MINIMUM_SUBDIVISION_ONSETS:
        return None

    phase = (onsets[usable] - beats[index[usable]]) / span[usable]
    duple = float(np.mean(np.abs(phase - 0.5) < SUBDIVISION_PHASE_TOLERANCE))
    triple = float(
        np.mean(
            (np.abs(phase - 1 / 3) < SUBDIVISION_PHASE_TOLERANCE)
            | (np.abs(phase - 2 / 3) < SUBDIVISION_PHASE_TOLERANCE)
        )
    )
    return triple / max(duple, 1e-6)


def as_compound(time_signature: tuple[int, int]) -> tuple[int, int] | None:
    """A grouping re-expressed as the compound metre with the same felt beat.

    Two beats per bar in compound time is 6/8, three is 9/8, four is 12/8 --
    the numerator triples and the denominator halves, because each beat now
    divides into three eighths instead of two quarters.

    Returns:
        The compound equivalent, or **None** for a grouping with no standard
        compound spelling. Inventing one would be worse than declining.
    """
    numerator, denominator = time_signature
    if denominator != 4 or numerator not in (2, 3, 4):
        return None
    return (numerator * 3, 8)


def _tempo_from_beats(beats: np.ndarray) -> float:
    """Median-interval tempo estimate, in BPM. 0.0 when too few beats."""
    if len(beats) < 2:
        return 0.0
    intervals = np.diff(beats)
    intervals = intervals[intervals > 0]
    if len(intervals) == 0:
        return 0.0
    return float(60.0 / np.median(intervals))


def _confidence_from_beats(beats: np.ndarray) -> float:
    """Interval-regularity **proxy**, for the fallback path only (D13).

    One minus the coefficient of variation of the beat intervals. This is not
    a confidence and never was: it scores a confidently-tracked rubato passage
    as unreliable, and a confidently *wrong* metronomic reading as excellent.
    It survives only because `librosa.beat` exposes nothing better, and every
    result carrying it is marked `confidence_is_proxy`.
    """
    if len(beats) < 3:
        return 0.0
    intervals = np.diff(beats)
    intervals = intervals[intervals > 0]
    if len(intervals) < 2:
        return 0.0
    cv = float(np.std(intervals) / np.mean(intervals))
    return max(0.0, min(1.0, 1.0 - cv))


#: Frame rate of beat-this's framewise predictions.
_BEAT_THIS_FPS = 50


def _pick_peaks(logits, fps: int = _BEAT_THIS_FPS) -> tuple[np.ndarray, np.ndarray]:
    """The model's own "minimal" peak-picking, keeping the peak heights (D13).

    Reimplemented here only because the library's postprocessor throws the
    heights away -- it returns times and nothing else, so the sigmoid at each
    picked peak, which *is* the per-beat confidence, is computed and
    discarded. The rule is reproduced exactly, and a test asserts the frame
    positions against `beat_this`'s own `deduplicate_peaks`:

    1. A frame is a peak if it is the maximum within +/-3 frames
       (`max_pool1d(kernel=7, stride=1, padding=3)`).
    2. Keep peaks whose logit is above 0, i.e. probability above 0.5.
    3. Merge runs of adjacent kept frames into their mean position.

    Args:
        logits: 1-D framewise logits from `Audio2Frames`.
        fps: Frames per second of those predictions.

    Returns:
        `(times, confidences)` -- peak times in seconds, and the sigmoid at
        each peak. A merged run reports its strongest frame, since that is
        the peak the run represents.
    """
    import torch

    # `Audio2Frames` returns tensors on whatever device the model ran on, and
    # numpy cannot see CUDA memory. Detach and move to host first: passing a
    # CUDA tensor to np.asarray raises "can't convert cuda:0 device type
    # tensor to numpy", which took out the whole rhythm stage on any GPU run.
    # Every unit test here hands in a numpy array, so nothing caught it.
    if isinstance(logits, torch.Tensor):
        logits = logits.detach().to("cpu", torch.float32).numpy()

    values = torch.as_tensor(np.asarray(logits, dtype=np.float32)).flatten()
    if values.numel() == 0:
        return np.array([]), np.array([])

    pooled = torch.nn.functional.max_pool1d(values[None, None, :], 7, 1, 3)[0, 0]
    keep = (values == pooled) & (values > 0)
    frames = torch.nonzero(keep).flatten().cpu().numpy()
    if frames.size == 0:
        return np.array([]), np.array([])

    raw = values.cpu().numpy()
    times, confidences = [], []
    run_start = 0
    for index in range(1, len(frames) + 1):
        # Close the run when the next frame is not adjacent to this one.
        if index == len(frames) or frames[index] - frames[index - 1] > 1:
            group = frames[run_start:index]
            times.append(float(np.mean(group)) / fps)
            confidences.append(float(1.0 / (1.0 + np.exp(-raw[group].max()))))
            run_start = index

    return np.array(times), np.array(confidences)


def _detect_beat_this(
    audio: np.ndarray, sr: int, device: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run beat-this and keep the framewise logits' peak heights (D13).

    `Audio2Beats` returns times only, so the model's per-beat confidence --
    already computed, and pushed toward sharp peaks by its shift-tolerant
    loss -- was being thrown away. `Audio2Frames` is the same model and the
    same compute; it just stops before postprocessing.

    Raises on any failure (missing checkpoint, etc.).
    """
    from beat_this.inference import Audio2Frames

    predictor = Audio2Frames(device=device)
    beat_logits, downbeat_logits = predictor(audio, sr)

    beats, beat_confidences = _pick_peaks(beat_logits)
    downbeats, downbeat_confidences = _pick_peaks(downbeat_logits)

    # The model snaps each downbeat onto its nearest beat, then drops any
    # that collided. Confidences follow their downbeat through both steps.
    if beats.size and downbeats.size:
        snapped = np.array([beats[np.argmin(np.abs(beats - d))] for d in downbeats])
        _, first = np.unique(snapped, return_index=True)
        order = np.sort(first)
        downbeats = snapped[order]
        downbeat_confidences = downbeat_confidences[order]

    return beats, downbeats, beat_confidences, downbeat_confidences


def _detect_librosa_fallback(audio: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """No-model fallback: librosa beat tracking. Has no downbeat model, so
    downbeats are approximated by assuming 4/4 and taking every 4th beat."""
    import librosa

    _tempo, beat_frames = librosa.beat.beat_track(y=audio, sr=sr, units="time")
    beats = np.asarray(beat_frames, dtype=float)
    downbeats = beats[::4]
    return beats, downbeats


def _apply_compound_detection(
    audio: np.ndarray,
    sr: int,
    beats: np.ndarray,
    inferred: tuple[int, int],
    evidence: dict,
) -> tuple[int, int]:
    """Re-spell a grouping as compound metre when the evidence is strong.

    Conservative by design, and the guards are the design. Each one covers a
    case where the measured effect on *engraved correctness* was zero or
    negative, so declining beats guessing:

    * a grouping with no standard compound spelling is left alone
    * too few onsets to measure is no verdict, not a coin toss
    * a ratio at or below the threshold leaves the simple reading in place

    The threshold matters more than the classifier's accuracy does. Judged as
    a net over 168 fixtures, `ratio > 1.5` fires on 68 and nets **-4** while
    `ratio > 2.5` fires on 28 and nets **+7** -- the aggressive setting is a
    net loss while still scoring above the always-simple baseline.

    Evidence is recorded whichever way it goes, so a reader can see that
    compound metre was considered and what was measured.
    """
    compound = as_compound(inferred)
    if compound is None:
        return inferred

    try:
        import librosa

        onsets = librosa.onset.onset_detect(y=audio, sr=sr, units="time", backtrack=True)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Onset detection failed; leaving the metre simple: %s", exc)
        return inferred

    ratio = subdivision_ratio(beats, onsets)
    if ratio is None:
        evidence["subdivision"] = "too few onsets inside beats to measure"
        return inferred

    evidence["subdivision_ratio"] = round(float(ratio), 3)
    evidence["subdivision_threshold"] = COMPOUND_RATIO_THRESHOLD
    if ratio <= COMPOUND_RATIO_THRESHOLD:
        evidence["subdivision"] = "simple"
        return inferred

    evidence["subdivision"] = "compound"
    evidence["simple_spelling"] = list(inferred)
    return compound


def detect_rhythm(
    audio: np.ndarray,
    sr: int,
    *,
    device: str = "cpu",
    time_signature: tuple[int, int] | None = None,
    detect_compound: bool = False,
) -> RhythmAnalysis:
    """Detect beats, downbeats, tempo, and time signature.

    Args:
        audio: Mono float32 audio.
        sr: Sample rate of `audio`.
        device: torch device to run beat-this on.
        time_signature: Caller-supplied meter, used verbatim. The user knows
            what they are transcribing and the tool is right 40.6% of the
            time, so this is **never** second-guessed or blended with the
            inference (ADR-015). The inference still runs, and its evidence
            is still reported, so an override can be compared against what
            the tool would have said.
        detect_compound: Try to tell 6/8 from 2/4 by measuring where onsets
            fall inside the beat. **Off by default, and the default is the
            recommendation.** Measured over 170 fixtures it is worth
            +2.7% +/- 3.4% on exact-metre accuracy -- it fixes about 6 tracks
            in 84 and breaks about 4. Both halves of that are real, and which
            one matters depends on the material, so it is offered rather than
            imposed. When on it fires only on strong evidence; see
            `_apply_compound_detection`.

    Returns:
        A RhythmAnalysis. `source` is "beat-this" normally, or "librosa" if
        beat-this failed and the fallback was used.
    """
    try:
        beats, downbeats, beat_conf, downbeat_conf = _detect_beat_this(audio, sr, device)
        source = "beat-this"
        is_proxy = False
        # The track-level number is the mean of the model's own per-beat
        # opinions, so it now moves for the right reason: a passage the model
        # is unsure about drags it down, and steady-but-wrong tracking no
        # longer props it up (D13).
        confidence = float(np.mean(beat_conf)) if beat_conf.size else 0.0
    except Exception as e:  # noqa: BLE001
        logger.warning("beat-this unavailable (%s); falling back to librosa.beat", e)
        beats, downbeats = _detect_librosa_fallback(audio, sr)
        source = "librosa"
        is_proxy = True
        confidence = _confidence_from_beats(beats)
        # librosa exposes no per-beat quantity. Rather than fabricate one,
        # every beat carries the same proxy value and the flag says so.
        beat_conf = np.full(len(beats), confidence, dtype=float)
        downbeat_conf = np.full(len(downbeats), confidence, dtype=float)

    inferred, evidence = infer_time_signature_with_evidence(beats, downbeats)

    if detect_compound and time_signature is None:
        inferred = _apply_compound_detection(audio, sr, beats, inferred, evidence)

    if time_signature is None:
        meter, meter_source = inferred, "inferred"
    else:
        meter, meter_source = tuple(time_signature), "override"
        # Kept so a user can see what they overrode; the override still wins.
        evidence["would_have_inferred"] = list(inferred)

    return RhythmAnalysis(
        beats=beats,
        downbeats=downbeats,
        tempo=_tempo_from_beats(beats),
        time_signature=meter,
        confidence=confidence,
        source=source,
        beat_confidences=beat_conf,
        downbeat_confidences=downbeat_conf,
        confidence_is_proxy=is_proxy,
        time_signature_source=meter_source,
        meter_evidence=evidence,
    )
