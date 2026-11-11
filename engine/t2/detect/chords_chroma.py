# Copied from piano-transcriber v1 (C:/Users/aaron/Projects/piano-transcriber @ bc9f954, src/piano_transcriber/analysis/chords_chroma.py).
# Changes: import paths (piano_transcriber.analysis -> t2.detect, util.errors -> t2.util.errors).
"""Fallback chord recognizer: librosa chroma → template matching → Viterbi.

This is the no-plugin path. It runs alongside Chordino as a cross-check (see
`chords.py`) and becomes the sole recognizer when the Vamp plugin is absent.

The recognizer has three tunable parts, and each is a judgment call that
directly moves chord accuracy:

* **Templates** — binary pitch-class masks, one per (root, quality). Cosine
  similarity against a binary mask already penalises *missing* template notes,
  so a plain C triad scores 1.00 against `maj` and 0.87 against `maj7`; no
  extra machinery is needed to stop 4-note templates from swallowing triads.
* **Quality priors** — a small multiplicative preference for common chords,
  breaking near-ties toward the reading a musician would write down. Kept
  gentle (≤8%) so it never overrides a genuine 7th, whose own template wins
  by a much larger margin.
* **Self-transition bias** — the Viterbi prior that a frame holds the previous
  chord. This is what stops per-beat flicker on a sustained chord, and it is
  the single most audible knob here.
"""

import itertools
import logging
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from t2.detect.chords_chordino import QUALITY_INTERVALS, ChordSegment
from t2.util.errors import StageError

logger = logging.getLogger(__name__)

PITCH_CLASSES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

_ENHARMONIC = {
    "Db": "C#",
    "Eb": "D#",
    "Gb": "F#",
    "Ab": "G#",
    "Bb": "A#",
    "Cb": "B",
    "Fb": "E",
    "E#": "F",
    "B#": "C",
}

NO_CHORD_QUALITY = "N"

# Semitone offsets from the root, per quality.
_TEMPLATE_INTERVALS = {
    "maj": (0, 4, 7),
    "min": (0, 3, 7),
    "dom7": (0, 4, 7, 10),
    "min7": (0, 3, 7, 10),
    "maj7": (0, 4, 7, 11),
    "sus4": (0, 5, 7),
    "sus2": (0, 2, 7),
    "maj6": (0, 4, 7, 9),
    "min6": (0, 3, 7, 9),
    "dim": (0, 3, 6),
    "aug": (0, 4, 8),
    "hdim7": (0, 3, 6, 10),
    "dim7": (0, 3, 6, 9),
}

# Multiplicative preference applied to each quality's similarity. Triads and
# the three common sevenths are unpenalised; the rarer colourings pay a few
# percent so they only win when the chroma genuinely supports them.
_QUALITY_PRIOR = {
    "maj": 1.00,
    "min": 1.00,
    "dom7": 0.97,
    "min7": 0.97,
    "maj7": 0.96,
    "sus4": 0.94,
    "sus2": 0.94,
    "maj6": 0.93,
    "min6": 0.93,
    "dim": 0.93,
    "hdim7": 0.92,
    "dim7": 0.92,
    "aug": 0.92,
}

# The no-chord state: a flat template, which only wins on flat (silent or
# noise-like) chroma. A real triad scores 0.50 against it, far below the 1.00
# it scores against its own template. Held below 1.0 so N stays a last resort
# — a bogus chord over silence is bad, but N over real music is worse.
_NO_CHORD_PRIOR = 0.80

# Holding the previous chord is worth log(p / (1-p)) ≈ 2.2 nats; roughly two
# frames of clear contrary evidence are needed to justify a change.
_DEFAULT_SELF_TRANSITION = 0.9
_DEFAULT_HOP_LENGTH = 512

# Similarity margin over the runner-up at which confidence saturates at 1.0.
# Mirrors the margin-based confidence in `key.py`.
_CONFIDENCE_SCALE = 0.15

_EPS = 1e-12


def pitch_class(root: str) -> int:
    """Map a root name to a pitch class 0-11, resolving enharmonic spellings.

    Args:
        root: A note name such as "C", "F#", or "Bb".

    Returns:
        The pitch class, 0 = C.

    Raises:
        ValueError: If `root` isn't a recognizable note name.
    """
    normalized = _ENHARMONIC.get(root, root)
    try:
        return PITCH_CLASSES.index(normalized)
    except ValueError as e:
        raise ValueError(f"Unrecognized root name: {root!r}") from e


def pitch_class_set(root: str, quality: str) -> frozenset[int]:
    """The pitch classes a `(root, quality)` chord label names.

    Args:
        root: A note name such as "C", "F#", or "Bb".
        quality: An internal quality name from `QUALITY_INTERVALS`. An
            unknown quality falls back to a major triad rather than raising,
            so a new Chordino suffix degrades to "some triad on this root"
            instead of breaking the ensemble.

    Returns:
        Pitch classes 0-11.

    Raises:
        ValueError: If `root` isn't a recognizable note name.
    """
    base = pitch_class(root)
    intervals = QUALITY_INTERVALS.get(quality, QUALITY_INTERVALS["maj"])
    return frozenset((base + i) % 12 for i in intervals)


def build_templates() -> tuple[np.ndarray, list[tuple[str, str]]]:
    """Build the chord template bank.

    Returns:
        `(templates, labels)` where `templates` is `(n_states, 12)` of
        L2-normalized pitch-class masks and `labels[i]` is the
        `(root, quality)` of row `i`. The final row is the no-chord state,
        labelled `("N", "N")`.
    """
    templates = []
    labels: list[tuple[str, str]] = []

    for quality, intervals in _TEMPLATE_INTERVALS.items():
        for root_pc in range(12):
            mask = np.zeros(12)
            for interval in intervals:
                mask[(root_pc + interval) % 12] = 1.0
            templates.append(mask / np.linalg.norm(mask))
            labels.append((PITCH_CLASSES[root_pc], quality))

    flat = np.ones(12)
    templates.append(flat / np.linalg.norm(flat))
    labels.append((NO_CHORD_QUALITY, NO_CHORD_QUALITY))

    return np.array(templates), labels


def score_templates(
    chroma: np.ndarray, templates: np.ndarray, labels: Sequence[tuple[str, str]]
) -> np.ndarray:
    """Score every frame of `chroma` against every template.

    Args:
        chroma: `(12, n_frames)` pitch-class energy, bin 0 = C.
        templates: `(n_states, 12)` L2-normalized templates.
        labels: Template labels, used to look up each state's quality prior.

    Returns:
        `(n_states, n_frames)` prior-weighted cosine similarities in [0, 1].
    """
    norms = np.linalg.norm(chroma, axis=0)
    normalized = chroma / np.maximum(norms, _EPS)
    similarity = templates @ normalized

    priors = np.array(
        [
            _NO_CHORD_PRIOR if quality == NO_CHORD_QUALITY else _QUALITY_PRIOR[quality]
            for _root, quality in labels
        ]
    )
    scored = similarity * priors[:, None]

    # A silent frame has no meaningful direction; force it to the no-chord state
    # rather than letting numerical noise pick a chord.
    silent = norms <= _EPS
    if silent.any():
        scored[:, silent] = 0.0
        scored[-1, silent] = _NO_CHORD_PRIOR

    return np.clip(scored, 0.0, 1.0)


def viterbi_decode(scores: np.ndarray, *, self_transition: float) -> np.ndarray:
    """Decode the most likely state sequence, biased toward holding a chord.

    Args:
        scores: `(n_states, n_frames)` non-negative emission scores.
        self_transition: Probability in (0, 1) that a frame keeps the previous
            state. The remainder is spread uniformly over the other states.

    Returns:
        The `(n_frames,)` array of decoded state indices.

    Raises:
        ValueError: If `self_transition` isn't in (0, 1).
    """
    if not 0.0 < self_transition < 1.0:
        raise ValueError(f"self_transition must be in (0, 1), got {self_transition}")

    n_states, n_frames = scores.shape
    if n_frames == 0:
        return np.zeros(0, dtype=int)

    log_emission = np.log(scores + _EPS)
    # Deliberately unnormalized: spreading (1 - self_transition) over the other
    # states would make the switch penalty grow with the size of the template
    # bank, so adding a quality would silently smooth chord changes away. Here
    # the penalty is log(p / (1-p)) nats regardless of state count, which is
    # what makes `self_transition` a stable tuning knob. Viterbi's argmax is
    # unaffected by the missing normalizing constant.
    log_stay = np.log(self_transition)
    log_switch = np.log(1.0 - self_transition)

    delta = log_emission[:, 0]
    backpointers = np.zeros((n_states, n_frames), dtype=int)

    for frame in range(1, n_frames):
        # Switching costs the same from any predecessor, so the best switch
        # source is simply the best previous state — no full N-by-N scan needed.
        best_prev = int(np.argmax(delta))
        switch_score = delta[best_prev] + log_switch
        stay_score = delta + log_stay

        take_stay = stay_score > switch_score
        backpointers[:, frame] = np.where(take_stay, np.arange(n_states), best_prev)
        delta = np.where(take_stay, stay_score, switch_score) + log_emission[:, frame]

    path = np.zeros(n_frames, dtype=int)
    path[-1] = int(np.argmax(delta))
    for frame in range(n_frames - 1, 0, -1):
        path[frame - 1] = backpointers[path[frame], frame]
    return path


def _confidence(scores: np.ndarray, state: int, start: int, stop: int) -> float:
    """Mean margin of `state` over its best rival across frames [start, stop)."""
    window = scores[:, start:stop]
    chosen = window[state]
    rivals = np.delete(window, state, axis=0).max(axis=0)
    margin = float(np.mean(chosen - rivals))
    return max(0.0, min(1.0, margin / _CONFIDENCE_SCALE))


@dataclass(frozen=True)
class ChromaEvidence:
    """The chroma recognizer's per-span scores, *before* Viterbi decoding.

    Why this exists: measured on eight real full-band mixes, the decoded
    label sequence collapses -- the Viterbi self-transition plus the
    no-chord prior hold one state for the whole track, so on one track the
    recognizer emitted 2 segments where Chordino emitted 90, and covered
    only 4% of another. Comparing two *decoded* label sequences therefore
    compares against a constant, which is the mechanism behind D5's
    saturated flag.

    The scores underneath are not degenerate. Keeping them lets the ensemble
    ask "how well does this recognizer's evidence support the label the
    other one chose?" instead of "did the two decoders emit the same
    string?" (ADR-007).
    """

    #: `(n_states, n_spans)` prior-weighted cosine similarities in [0, 1].
    scores: np.ndarray
    #: `(start, end)` seconds for each column of `scores`.
    spans: tuple[tuple[float, float], ...]
    #: `(root, quality)` for each row of `scores`; the last is the no-chord state.
    labels: tuple[tuple[str, str], ...]


def build_evidence(chroma: np.ndarray, spans: Sequence[tuple[float, float]]) -> ChromaEvidence:
    """Score hand-built or measured chroma against the template bank.

    Args:
        chroma: `(12, n_frames)` pitch-class energy, bin 0 = C.
        spans: `(start, end)` seconds for each frame, same length as
            `chroma`'s frame axis.

    Returns:
        A `ChromaEvidence`.

    Raises:
        ValueError: If `chroma` isn't 12-row or `spans` doesn't match it.
    """
    chroma = np.asarray(chroma, dtype=float)
    if chroma.ndim != 2 or chroma.shape[0] != 12:
        raise ValueError(f"chroma must be (12, n_frames), got {chroma.shape}")
    if len(spans) != chroma.shape[1]:
        raise ValueError(f"got {len(spans)} spans for {chroma.shape[1]} chroma frames")

    templates, labels = build_templates()
    scores = score_templates(chroma, templates, labels)
    return ChromaEvidence(
        scores=scores,
        spans=tuple((float(s), float(e)) for s, e in spans),
        labels=tuple(labels),
    )


def decode_evidence(
    evidence: ChromaEvidence, *, self_transition: float = _DEFAULT_SELF_TRANSITION
) -> list[ChordSegment]:
    """Viterbi-decode scored chroma into merged chord segments.

    Args:
        evidence: Scored chroma from `build_evidence` or `chroma_evidence`.
        self_transition: Viterbi bias toward holding the previous chord.

    Returns:
        Chronological ChordSegments with `source="chroma"`. Runs of the same
        chord are merged; no-chord runs are dropped rather than emitted.
    """
    scores = evidence.scores
    spans = evidence.spans
    labels = evidence.labels
    if scores.shape[1] == 0:
        return []

    path = viterbi_decode(scores, self_transition=self_transition)

    segments = []
    run_start = 0
    for i in range(1, len(path) + 1):
        if i < len(path) and path[i] == path[run_start]:
            continue

        state = int(path[run_start])
        root, quality = labels[state]
        if quality != NO_CHORD_QUALITY:
            segments.append(
                ChordSegment(
                    start=spans[run_start][0],
                    end=spans[i - 1][1],
                    root=root,
                    quality=quality,
                    confidence=_confidence(scores, state, run_start, i),
                    source="chroma",
                )
            )
        run_start = i

    return segments


def decode_chroma(
    chroma: np.ndarray,
    spans: Sequence[tuple[float, float]],
    *,
    self_transition: float = _DEFAULT_SELF_TRANSITION,
) -> list[ChordSegment]:
    """Turn frame-wise chroma into merged chord segments.

    Split out from `detect_chords_chroma` so the recognizer's decision logic
    is testable on hand-built chroma, with no audio or librosa involved.

    Args:
        chroma: `(12, n_frames)` pitch-class energy, bin 0 = C.
        spans: `(start, end)` seconds for each frame, same length as
            `chroma`'s frame axis.
        self_transition: Viterbi bias toward holding the previous chord.

    Returns:
        Chronological ChordSegments with `source="chroma"`.

    Raises:
        ValueError: If `chroma` isn't 12-row or `spans` doesn't match it.
    """
    return decode_evidence(build_evidence(chroma, spans), self_transition=self_transition)


def _spans_from_beats(beats: np.ndarray, duration: float) -> list[tuple[float, float]]:
    """Beat times → consecutive spans covering all of [0, duration]."""
    usable = np.asarray(sorted(b for b in beats if 0.0 <= b < duration), dtype=float)
    if len(usable) == 0:
        return [(0.0, duration)]
    # Cover the pickup before the first beat too, so the recognizer's output
    # spans the whole track and lines up with Chordino's in the ensemble.
    if usable[0] > 0.0:
        usable = np.concatenate([[0.0], usable])
    edges = np.concatenate([usable, [duration]])
    return [(float(s), float(e)) for s, e in itertools.pairwise(edges) if e > s]


def _aggregate_to_spans(
    chroma: np.ndarray, frame_times: np.ndarray, spans: Sequence[tuple[float, float]]
) -> np.ndarray:
    """Median-aggregate frame chroma into one column per span.

    Aggregating explicitly (rather than via `librosa.util.sync`) keeps the
    span-to-column mapping exactly the one `decode_chroma` is handed back.
    """
    aggregated = np.zeros((chroma.shape[0], len(spans)))
    for i, (start, end) in enumerate(spans):
        mask = (frame_times >= start) & (frame_times < end)
        if mask.any():
            aggregated[:, i] = np.median(chroma[:, mask], axis=1)
        else:
            # Span shorter than the hop; take the nearest single frame.
            aggregated[:, i] = chroma[:, int(np.argmin(np.abs(frame_times - start)))]
    return aggregated


def chroma_evidence(
    audio: np.ndarray,
    sr: int,
    *,
    beats: np.ndarray | None = None,
    hop_length: int = _DEFAULT_HOP_LENGTH,
) -> ChromaEvidence:
    """Score `audio`'s chroma against the template bank, without decoding.

    The expensive half of `detect_chords_chroma` — the CQT — happens here, so
    a caller that wants both the labels and the evidence behind them
    (`chords.detect_chords`) pays for it once.

    Args:
        audio: Mono float32 audio.
        sr: Sample rate of `audio`.
        beats: Beat times in seconds (from `rhythm.detect_rhythm`). When given,
            chroma is aggregated per beat, which both denoises the features and
            puts chord boundaries on the beat grid. Without it, raw analysis
            frames are used.
        hop_length: CQT hop, in samples.

    Returns:
        A `ChromaEvidence`.

    Raises:
        StageError: If the audio is too short to analyse, or librosa produced
            no chroma frames.
    """
    import librosa

    audio = np.asarray(audio, dtype=np.float32)
    duration = len(audio) / sr
    if duration <= 0:
        raise StageError("chords_chroma", "empty audio")

    chroma = librosa.feature.chroma_cqt(y=audio, sr=sr, hop_length=hop_length)
    if chroma.shape[1] == 0:
        raise StageError(
            "chords_chroma",
            "audio too short to produce chroma frames",
            remedy="Provide at least a few seconds of audio, or lower --hop-length",
        )

    frame_times = librosa.frames_to_time(np.arange(chroma.shape[1]), sr=sr, hop_length=hop_length)

    if beats is not None and len(beats) > 0:
        spans = _spans_from_beats(np.asarray(beats, dtype=float), duration)
        frames = _aggregate_to_spans(chroma, frame_times, spans)
    else:
        frame_duration = hop_length / sr
        spans = [(float(t), float(min(t + frame_duration, duration))) for t in frame_times]
        frames = chroma

    return build_evidence(frames, spans)


def detect_chords_chroma(
    audio: np.ndarray,
    sr: int,
    *,
    beats: np.ndarray | None = None,
    hop_length: int = _DEFAULT_HOP_LENGTH,
    self_transition: float = _DEFAULT_SELF_TRANSITION,
) -> list[ChordSegment]:
    """Detect chords from chroma alone — the no-plugin fallback recognizer.

    Args:
        audio: Mono float32 audio.
        sr: Sample rate of `audio`.
        beats: Beat times in seconds (from `rhythm.detect_rhythm`).
        hop_length: CQT hop, in samples.
        self_transition: Viterbi bias toward holding the previous chord.

    Returns:
        Chronological ChordSegments with `source="chroma"`.

    Raises:
        StageError: If the audio is too short to analyse, or librosa produced
            no chroma frames.
    """
    evidence = chroma_evidence(audio, sr, beats=beats, hop_length=hop_length)
    return decode_evidence(evidence, self_transition=self_transition)
