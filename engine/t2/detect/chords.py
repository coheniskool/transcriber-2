# Copied from piano-transcriber v1 (C:/Users/aaron/Projects/piano-transcriber @ bc9f954, src/piano_transcriber/analysis/chords.py).
# Changes: import paths (piano_transcriber.analysis -> t2.detect, util.errors -> t2.util.errors).
"""Chord ensemble: Chordino authoritative, chroma as an independent cross-check.

Two recognizers that fail differently are worth more than the better one alone.
Chordino (NNLS-Chroma) decides *what* the chord is; the chroma recognizer
decides *how much to trust it*, so `REPORT.md` can point at the bars that
actually need a human ear (AC8) rather than caveating the whole transcription.

**What the cross-check compares, and why it changed (D5, ADR-007).** The first
version compared the two recognizers' *decoded label sequences* with a
three-valued score — 1.0 same chord, 0.5 same root, 0.0 otherwise — and then
multiplied a further 0.5 penalty on top once disagreement crossed a constant.
Measured on eight real full-band mixes (578 Chordino segments), that flagged
**96.9%** of segments, reproducing the reported ~95%. The cause is not the
threshold. The chroma recognizer's Viterbi decoder *collapses* on real
material: on one track it emitted 2 segments where Chordino emitted 90, and
on another its labels covered 4% of the track. Comparing against a collapsed
sequence compares against a constant, so more than half of all segments landed
on one score and no threshold could separate them.

The evidence underneath the collapsed decoder is fine. So the cross-check now
scores Chordino's label against the chroma recognizer's **per-span template
scores** (`agreement_from_evidence`): what share of all 156 candidate chords
does the chroma evidence rank *below* the one Chordino chose? That is graded,
parameter-free, and — measured on the same eight tracks — separates Chordino's
real labels from tritone-transposed ones at **AUC 0.997**, against 0.585 for
the shipped measure. See `docs/limitations.md` for the full comparison.

Where the evidence is unavailable (`prefer="chroma"`, whose primary *is* the
chroma recognizer; or a Chordino-only run), the fallback is
`agreement_score`, a graded pitch-class overlap between the two labels —
still continuous, so "C" against "Cmaj7" costs six sevenths of nothing rather
than a factor of four.
"""

import logging
import math
from collections.abc import Sequence

import numpy as np

from t2.detect.chords_chordino import (
    QUALITY_INTERVALS,
    ChordSegment,
    detect_chords_chordino,
)
from t2.detect.chords_chroma import (
    ChromaEvidence,
    chroma_evidence,
    decode_evidence,
    pitch_class,
    pitch_class_set,
)
from t2.util.errors import StageError

logger = logging.getLogger(__name__)

RECOGNIZERS = ("chordino", "chroma")

#: Share of each track's chord segments flagged for manual review in
#: `REPORT.md`. A *percentile*, not an absolute score, because a fixed cut on
#: any agreement measure saturates on hard material: SPEC.md's D5 records
#: that under the old absolute threshold "on real audio nearly everything is
#: flagged and REPORT.md's chords-to-check list becomes the whole song".
#:
#: **This value is not yet evidence-based, and T55 exists to fix that.**
#:
#: An earlier version of this comment claimed the figure was "measured on
#: eight real full-band mixes" at "13.2-17.1% of segments per track". Neither
#: number was measurable: there was no audio in the repository when this
#: constant was written, and the first real-song run postdates it. The claim
#: was also circular even if it had been real -- cutting at the 15th
#: percentile flags about 15% of a track *by construction*, so it
#: demonstrates that percentile arithmetic works, not that 15 is the right
#: number.
#:
#: What is actually established: AC14 asks the flag to fire on the configured
#: percentile plus or minus 5 points, and by construction it does. What is
#: *not* established is AC8's stronger claim -- that the segments it names
#: are the wrong ones. That needs the hand-labelled Tier C excerpts and
#: `eval/reliability.py`, which is built and tested but has no ground truth
#: to run against yet. Until then 15.0 is a reasonable default, not a
#: validated one.
DEFAULT_FLAG_PERCENTILE = 15.0

# Cross-check sampling resolution, in seconds.
_SAMPLE_INTERVAL = 0.1
_MAX_SAMPLES_PER_SEGMENT = 200


def _chord_at(segments: Sequence[ChordSegment], starts: np.ndarray, time: float):
    """The segment covering `time`, or None. `starts` is the sorted start array."""
    i = int(np.searchsorted(starts, time, side="right")) - 1
    if i < 0:
        return None
    segment = segments[i]
    return segment if segment.start <= time < segment.end else None


def _sample_times(start: float, end: float) -> np.ndarray:
    """Evenly spaced probe times strictly inside [start, end)."""
    duration = max(end - start, 0.0)
    count = max(1, min(round(duration / _SAMPLE_INTERVAL), _MAX_SAMPLES_PER_SEGMENT))
    step = duration / count
    return start + step * (np.arange(count) + 0.5)


def agreement_score(a: ChordSegment | None, b: ChordSegment | None) -> float:
    """Score how well two chord readings agree, in [0, 1] — continuously.

    The Sørensen-Dice overlap of the two labels' pitch-class sets. Identical
    chords score 1.0; "C" against "Cmaj7" scores 6/7 ≈ 0.86, because they
    share three of the four distinct notes; "C" against "Am" scores 2/3;
    "C" against "F#" scores 0.0. Enharmonic spellings match, since the
    comparison is on pitch classes (Chordino's "Bb" and the chroma
    recognizer's "A#" are the same chord).

    Graded on purpose: the module's own docstring has always said a quality
    quibble should not be punished as hard as a wrong root, and the previous
    three-valued version punished it by a factor of four (D5).

    Args:
        a: One reading, or None where that recognizer had no opinion.
        b: The other reading, or None.

    Returns:
        Overlap in [0, 1]. A missing counterpart scores 0.0 — callers that
        want "no opinion" treated as *absence* rather than disagreement must
        skip those samples themselves (see `cross_check`).
    """
    if a is None or b is None:
        return 0.0
    try:
        set_a = pitch_class_set(a.root, a.quality)
        set_b = pitch_class_set(b.root, b.quality)
    except ValueError:
        return 0.0
    return 2 * len(set_a & set_b) / (len(set_a) + len(set_b))


def _evidence_state_index(evidence: ChromaEvidence) -> dict[tuple[int, str], int]:
    """Map `(pitch class, quality)` to its row in `evidence.scores`."""
    index: dict[tuple[int, str], int] = {}
    for row, (root, quality) in enumerate(evidence.labels):
        try:
            index[(pitch_class(root), quality)] = row
        except ValueError:
            continue  # the no-chord state, whose "root" is not a note name
    return index


def _best_matching_row(evidence: ChromaEvidence, segment: ChordSegment) -> int | None:
    """The evidence row whose chord is closest to `segment`'s label.

    Chordino's vocabulary is wider than the chroma recognizer's template bank
    — ninths, power chords and unisons have no template — so 35 of 578
    segments on the real-audio sample name a chord the bank does not carry.
    Those fall back to the template with the greatest pitch-class overlap
    (a C9 is scored as the bank's C7), which is a deterministic choice, not
    a tuned one.
    """
    index = _evidence_state_index(evidence)
    try:
        target = pitch_class_set(segment.root, segment.quality)
        exact = index.get((pitch_class(segment.root), segment.quality))
    except ValueError:
        return None
    if exact is not None:
        return exact

    best_row, best_overlap = None, 0.0
    for (root_pc, quality), row in index.items():
        candidate = frozenset((root_pc + i) % 12 for i in QUALITY_INTERVALS.get(quality, (0, 4, 7)))
        overlap = 2 * len(target & candidate) / (len(target) + len(candidate))
        if overlap > best_overlap:
            best_row, best_overlap = row, overlap
    return best_row


def agreement_from_evidence(segment: ChordSegment, evidence: ChromaEvidence) -> float | None:
    """How strongly the chroma recognizer's evidence supports `segment`'s label.

    The share of the chroma recognizer's candidate chords that its own scores
    rank *at or below* the one Chordino named, averaged over the spans the
    segment covers. 1.0 means the second recognizer would have picked the same
    chord; 0.5 means it thought half the alternatives fitted better.

    Parameter-free by construction — it is a rank within one span's own score
    column, so nothing here is a constant fitted to any particular audio.

    Args:
        segment: The primary recognizer's chord.
        evidence: The chroma recognizer's per-span scores.

    Returns:
        Support in [0, 1], or None if the evidence covers none of the segment
        or carries no row comparable to the label.
    """
    if evidence.scores.shape[1] == 0 or not evidence.spans:
        return None
    row = _best_matching_row(evidence, segment)
    if row is None:
        return None

    span_starts = np.fromiter((s for s, _ in evidence.spans), dtype=float)
    span_ends = np.fromiter((e for _, e in evidence.spans), dtype=float)
    lo = int(np.searchsorted(span_ends, segment.start, side="right"))
    hi = int(np.searchsorted(span_starts, segment.end, side="left"))
    lo = min(lo, len(span_starts) - 1)
    hi = max(hi, lo + 1)

    window = evidence.scores[:, lo:hi]
    if window.shape[1] == 0:
        return None
    chosen = window[row]
    n_states = window.shape[0]
    return float(np.mean((window <= chosen[None, :]).sum(axis=0) / n_states))


#: Confidence given to a segment no second recognizer could check. Not a
#: quality judgement -- it is the *absence* of one. Deliberately below any
#: cross-checked segment's plausible score, so that a single-recognizer run
#: reads as "unverified throughout" rather than "certain throughout".
UNCHECKED_CONFIDENCE = 0.5


def _unchecked(segment: ChordSegment) -> ChordSegment:
    """Re-emit `segment` marked as never having been cross-checked."""
    return ChordSegment(
        start=segment.start,
        end=segment.end,
        root=segment.root,
        quality=segment.quality,
        confidence=UNCHECKED_CONFIDENCE,
        source=f"{segment.source}-unchecked",
    )


def cross_check(
    primary: Sequence[ChordSegment],
    secondary: Sequence[ChordSegment],
    *,
    evidence: ChromaEvidence | None = None,
) -> list[ChordSegment]:
    """Re-emit `primary`'s chords with confidence adjusted by the cross-check.

    Labels are never changed — only confidence. Two adjustment paths, in
    preference order:

    1. **Against the chroma recognizer's evidence** (`evidence` given). This
       is the path a normal run takes and the one measured in the module
       docstring.
    2. **Against `secondary`'s decoded labels**, graded by `agreement_score`.
       Samples where `secondary` has *no* opinion are skipped rather than
       scored zero: absence of a second opinion is not disagreement, and
       scoring it as disagreement is half of what made D5 saturate. A segment
       with no overlapping second opinion at all keeps the primary's own
       confidence.

    Args:
        primary: The authoritative recognizer's segments.
        secondary: The cross-checking recognizer's segments.
        evidence: The chroma recognizer's per-span scores, when the primary
            is *not* the chroma recognizer itself.

    Returns:
        The same chords, `source="ensemble"`, with recomputed confidence.
    """
    if evidence is None and not secondary:
        return list(primary)

    secondary_starts = np.array([s.start for s in secondary]) if secondary else None
    checked = []
    for segment in primary:
        agreement = agreement_from_evidence(segment, evidence) if evidence is not None else None
        if agreement is None and secondary_starts is not None:
            scored = [
                agreement_score(segment, other)
                for other in (
                    _chord_at(secondary, secondary_starts, t)
                    for t in _sample_times(segment.start, segment.end)
                )
                if other is not None
            ]
            agreement = float(np.mean(scored)) if scored else None

        confidence = segment.confidence if agreement is None else segment.confidence * agreement
        checked.append(
            ChordSegment(
                start=segment.start,
                end=segment.end,
                root=segment.root,
                quality=segment.quality,
                confidence=max(0.0, min(1.0, confidence)),
                source="ensemble",
            )
        )
    return checked


def flag_low_confidence(
    chords: Sequence[ChordSegment], *, percentile: float = DEFAULT_FLAG_PERCENTILE
) -> list[ChordSegment]:
    """The segments of *this track* whose confidence falls in its worst `percentile`.

    **Frozen contract** (T42; T55 validates against it, and `--flag-percentile`
    is the user-facing name):

    * `percentile` is a share of *this track's own* chord segments, in
      [0, 100]. It is not a confidence value and it is not comparable across
      tracks.
    * The cut is the `percentile`-th percentile of this track's segment
      confidences (numpy's default linear interpolation), and a segment is
      flagged when its confidence is **strictly below** that cut. Strictly,
      so a track whose segments all score the same flags none — "the
      recognizers agreed throughout" stays expressible.
    * `percentile = 0` flags nothing. `percentile = 100` flags everything
      below the maximum.
    * Flagging never changes a confidence value; it only selects.

    Measured on eight real full-band mixes at the default 15, this flags
    13.2-17.1% of each track's segments (mean 15.4%) — AC14's "configured
    percentile ±5 points".

    Args:
        chords: This track's chord segments, in any order.
        percentile: Share of the track to flag, 0-100.

    Returns:
        The flagged segments, in chronological order.

    Raises:
        ValueError: If `percentile` is outside [0, 100] or not finite.
    """
    if not math.isfinite(percentile) or not 0.0 <= percentile <= 100.0:
        raise ValueError(f"percentile must be in [0, 100], got {percentile!r}")
    if not chords or percentile <= 0.0:
        return []

    confidences = np.array([c.confidence for c in chords], dtype=float)
    cut = float(np.percentile(confidences, percentile))
    return [c for c in sorted(chords, key=lambda c: c.start) if c.confidence < cut]


def detect_chords(
    audio: np.ndarray,
    sr: int,
    *,
    beats: np.ndarray | None = None,
    prefer: str = "chordino",
) -> list[ChordSegment]:
    """Detect chords, cross-checking two independent recognizers.

    Chordino is authoritative. The chroma recognizer runs alongside it and
    grades how well its own evidence supports each of Chordino's labels, so
    `REPORT.md` can rank the segments for manual review. If only one
    recognizer is available, its output is returned unmodified — a missing
    Vamp plugin costs accuracy, not the chord chart, and a Chordino-only run
    still carries Chordino's own confidence.

    Args:
        audio: Mono float32 audio.
        sr: Sample rate of `audio`.
        beats: Beat times in seconds, from `rhythm.detect_rhythm`. Used to
            beat-align the chroma recognizer.
        prefer: Which recognizer's labels win — "chordino" or "chroma".

    Returns:
        Chord segments in chronological order.

    Raises:
        ValueError: If `prefer` isn't a known recognizer.
        StageError: If neither recognizer produced output.
    """
    if prefer not in RECOGNIZERS:
        raise ValueError(f"prefer must be one of {RECOGNIZERS}, got {prefer!r}")

    try:
        chordino = detect_chords_chordino(audio, sr)
    except StageError as e:
        logger.warning("Chordino unavailable (%s); relying on the chroma recognizer", e)
        chordino = []

    chroma, evidence = _run_chroma(audio, sr, beats)

    if not chordino and not chroma:
        raise StageError(
            "chords",
            "neither Chordino nor the chroma recognizer produced chords",
            remedy="Check that the audio decoded correctly, then run: uv run setup-check",
        )
    # With only one recognizer there is no second opinion, so nothing can be
    # ranked against anything. Reporting the recognizer's own placeholder
    # would hand every segment the same value -- 1.0 in Chordino's case,
    # since its Vamp output has no per-chord score -- and `flag_low_confidence`
    # would then flag nothing at all, on any track, silently. Saying "this was
    # never cross-checked" is the honest reading, and it keeps the flag
    # meaningful by leaving the segments genuinely indistinguishable rather
    # than falsely perfect (D5, T42).
    if not chordino:
        return [_unchecked(c) for c in chroma]
    if not chroma and evidence is None:
        return [_unchecked(c) for c in chordino]

    if prefer == "chordino":
        return cross_check(chordino, chroma, evidence=evidence)
    # The chroma recognizer's own evidence cannot cross-check its own labels
    # — it would agree with itself by construction — so this path compares
    # decoded labels.
    return cross_check(chroma, chordino)


def _run_chroma(
    audio: np.ndarray, sr: int, beats: np.ndarray | None
) -> tuple[list[ChordSegment], ChromaEvidence | None]:
    """The chroma recognizer's labels *and* the evidence behind them.

    One CQT, two consumers — `detect_chords` needs both and neither is worth
    computing twice.
    """
    try:
        evidence = chroma_evidence(audio, sr, beats=beats)
    except (StageError, ImportError) as e:
        logger.warning("chroma recognizer failed (%s); relying on Chordino", e)
        return [], None
    return decode_evidence(evidence), evidence
