# Copied from piano-transcriber v1 (C:/Users/aaron/Projects/piano-transcriber @ bc9f954, src/piano_transcriber/analysis/tuning.py).
# Changes: import paths (piano_transcriber.analysis -> t2.detect, util.errors -> t2.util.errors).
"""Global tuning-offset estimation (T68, D25).

Nothing in the pipeline used to ask whether the source was in tune. A
pitch-shifted upload, or an instrument away from A440, produces a *uniformly*
wrong key, chord set and MIDI -- and because the error is uniform, the result
is internally consistent.

That is what makes it worth a stage of its own rather than a footnote.
ADR-007's confidence machinery grades agreement between independent readings,
and a transposed transcription agrees with itself perfectly: every recognizer
is wrong in the same direction by the same amount. Percentile thresholding
would rate an entirely wrong transcription highly and flag nothing. So the
offset has to be measured directly; no amount of cross-checking will surface
it.

Chordino's sibling `nnls-chroma:tuning` plugin already estimates the reference
frequency and was simply never called.
"""

from dataclasses import dataclass

import numpy as np

from t2.util.errors import StageError

#: Vamp plugin and output that estimate the reference frequency.
TUNING_PLUGIN = "nnls-chroma:tuning"
TUNING_OUTPUT = "tuning"

#: Concert pitch. Offsets are reported relative to this.
REFERENCE_HZ = 440.0

#: Offset beyond which the estimate is worth telling the user about, in cents.
#: Below roughly this, ordinary recording and encoding variation dominates and
#: the semitone rounding downstream is unaffected.
REPORT_THRESHOLD_CENTS = 20.0

#: Where the offset stops being imprecision and starts being transposition.
#:
#: The musical boundary is half a semitone -- 50 cents -- past which the
#: source sits closer to the *next* semitone than its own. The threshold is
#: set below that on purpose: measured against synthesized tones, the plugin
#: reports a true +/-50 cents as +/-49.6 to +/-49.8, so a strict `>= 50.0`
#: would let exactly the case AC22 names slip through on a fraction of a cent
#: of estimator error. 45 leaves room for that error without reaching down
#: into offsets that are merely sloppy.
SEVERE_THRESHOLD_CENTS = 45.0

#: Floor for the confidence multiplier, so a badly detuned track still reports
#: *something* rather than collapsing to zero and looking like a failed stage.
_MIN_CONFIDENCE_FACTOR = 0.25


@dataclass(frozen=True)
class TuningEstimate:
    """The source's tuning, relative to A440."""

    #: Estimated reference frequency in Hz, i.e. where this source puts A4.
    reference_hz: float
    #: Signed offset from A440 in cents. Positive means sharp.
    cents: float
    #: How it was measured, recorded in `analysis.json` so a reader knows
    #: what produced the number rather than having to trust it blind.
    method: str

    @property
    def is_reportable(self) -> bool:
        """Large enough to be worth stating in `REPORT.md`."""
        return abs(self.cents) >= REPORT_THRESHOLD_CENTS

    @property
    def is_severe(self) -> bool:
        """At or past half a semitone: the transcription may be transposed."""
        return abs(self.cents) >= SEVERE_THRESHOLD_CENTS

    @property
    def confidence_factor(self) -> float:
        """Multiplier for pitch-derived stage confidence (key, chords).

        1.0 while the offset is negligible, falling linearly to
        `_MIN_CONFIDENCE_FACTOR` at half a semitone and staying there. The
        point is not to model accuracy loss precisely -- it is to stop a
        self-consistent, uniformly transposed reading from scoring as
        confidently as a correct one, which is exactly what D25 says
        ADR-007's agreement measures cannot catch on their own.
        """
        magnitude = abs(self.cents)
        if magnitude <= REPORT_THRESHOLD_CENTS:
            return 1.0
        if magnitude >= SEVERE_THRESHOLD_CENTS:
            return _MIN_CONFIDENCE_FACTOR
        span = SEVERE_THRESHOLD_CENTS - REPORT_THRESHOLD_CENTS
        travelled = (magnitude - REPORT_THRESHOLD_CENTS) / span
        return 1.0 - travelled * (1.0 - _MIN_CONFIDENCE_FACTOR)


def cents_from_hz(reference_hz: float) -> float:
    """Signed cents between `reference_hz` and A440.

    Args:
        reference_hz: An estimated reference frequency, in Hz.

    Returns:
        Offset in cents; positive is sharp. 0.0 for a non-positive input,
        which is not a frequency and carries no offset to report.
    """
    if not np.isfinite(reference_hz) or reference_hz <= 0:
        return 0.0
    return float(1200.0 * np.log2(reference_hz / REFERENCE_HZ))


def estimate_tuning(audio: np.ndarray, sr: int) -> TuningEstimate:
    """Estimate the source's reference frequency with `nnls-chroma:tuning`.

    Args:
        audio: Mono float32 audio.
        sr: Sample rate of `audio`.

    Returns:
        A `TuningEstimate`. A source already at concert pitch reports ~0
        cents, which is the common case and costs nothing downstream.

    Raises:
        StageError: If the vamp module or the tuning plugin is unavailable,
            or it returns nothing usable.
    """
    try:
        import vamp
    except ImportError as e:
        raise StageError(
            "tuning",
            "vamp module not importable",
            remedy="Build the patched vamp wheel: uv run python scripts/build_vamp_wheel.py",
        ) from e

    try:
        collected = vamp.collect(audio, sr, TUNING_PLUGIN, output=TUNING_OUTPUT)
    except Exception as e:
        raise StageError(
            "tuning",
            "the nnls-chroma tuning plugin failed or is not installed",
            remedy="Install the Vamp Plugin Pack 2.0: "
            "https://github.com/vamp-plugins/vamp-plugin-pack/releases",
        ) from e

    features = collected.get("list") or []
    values = [f["values"][0] for f in features if len(f.get("values", [])) > 0]
    if not values:
        raise StageError(
            "tuning",
            "the tuning plugin returned no estimate",
            remedy="Check the audio decoded to non-silent samples",
        )

    reference_hz = float(np.median(values))
    return TuningEstimate(
        reference_hz=reference_hz,
        cents=cents_from_hz(reference_hz),
        method=f"{TUNING_PLUGIN}:{TUNING_OUTPUT}",
    )
