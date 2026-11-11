# Copied from piano-transcriber v1 (C:/Users/aaron/Projects/piano-transcriber @ bc9f954, src/piano_transcriber/analysis/key.py).
# Changes: import paths (piano_transcriber.analysis -> t2.detect, util.errors -> t2.util.errors).
"""Key detection by correlating chroma against tonal hierarchy profiles."""

from dataclasses import dataclass

import numpy as np

PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Temperley-Kostka-Payne tonal hierarchy profiles, indexed from the tonic
# (bin 0 = C). Values taken verbatim from music21's
# `music21.analysis.discrete.TemperleyKostkaPayne` (a dependency this project
# already has), rather than re-typed from a paper -- transcription is the only
# way a constant-array change like this can go wrong.
#
# Swapped from Krumhansl-Kessler for D12. Comparative work reports the
# strongest results from Temperley's profiles, and finds that "the
# Krumhansl-Kessler profiles identified incorrect keys regardless of the number
# of notes analyzed" in their test case. These come from Temperley's Bayesian
# model fitted to the Kostka-Payne corpus.
#
# Absolute scale differs from K-K (0-1 here, 1-7 there) and does not matter:
# `np.corrcoef` is scale-invariant, so only the shape of each profile counts.
_MAJOR_PROFILE = np.array(
    [0.748, 0.060, 0.488, 0.082, 0.670, 0.460, 0.096, 0.715, 0.104, 0.366, 0.057, 0.400]
)
_MINOR_PROFILE = np.array(
    [0.712, 0.084, 0.474, 0.618, 0.049, 0.460, 0.105, 0.747, 0.404, 0.067, 0.133, 0.330]
)

_CONFIDENCE_SCALE = 0.3  # correlation margin above which confidence saturates at 1.0


@dataclass(frozen=True)
class KeyResult:
    """Detected key, ready for `music21.key.Key(result.name)`."""

    tonic: str
    mode: str  # "major" | "minor"
    confidence: float

    @property
    def name(self) -> str:
        """music21-style key name: uppercase tonic for major, lowercase for minor."""
        return self.tonic if self.mode == "major" else self.tonic.lower()


def detect_key_from_chroma(chroma: np.ndarray) -> KeyResult:
    """Key estimate from a 12-bin chroma vector, by profile correlation.

    Correlates the chroma against all 24 major/minor profile rotations and
    picks the best match. Confidence is derived from the correlation margin
    over the runner-up — an ambiguous input (e.g. a relative major/minor
    pair, which share every pitch class) scores a small margin and thus low
    confidence.

    Args:
        chroma: Length-12 pitch-class energy vector (bin 0 = C).

    Returns:
        The best-matching KeyResult. A chroma carrying no key information --
        silence, or a flat/chromatic spectrum -- returns C major at
        confidence 0.0 rather than an arbitrary key at high confidence.
    """
    chroma = np.asarray(chroma, dtype=float)

    # A chroma with no variance -- silence, or a perfectly flat spectrum --
    # correlates with nothing: `np.corrcoef` divides by a zero standard
    # deviation and returns NaN for all 24 candidates. NaN then sorts
    # arbitrarily and the margin arithmetic produced a *maximum* confidence
    # for the one input that carries no key information at all. Say so
    # instead.
    if not np.isfinite(chroma).all() or np.ptp(chroma) == 0:
        return KeyResult(tonic="C", mode="major", confidence=0.0)

    candidates = []
    for mode, profile in (("major", _MAJOR_PROFILE), ("minor", _MINOR_PROFILE)):
        for shift in range(12):
            rotated = np.roll(profile, shift)
            corr = float(np.corrcoef(chroma, rotated)[0, 1])
            if not np.isfinite(corr):
                corr = -1.0
            candidates.append((corr, PITCH_NAMES[shift], mode))

    candidates.sort(key=lambda c: c[0], reverse=True)
    best_corr, best_tonic, best_mode = candidates[0]
    runner_up_corr = candidates[1][0]

    margin = best_corr - runner_up_corr
    confidence = max(0.0, min(1.0, margin / _CONFIDENCE_SCALE))

    return KeyResult(tonic=best_tonic, mode=best_mode, confidence=confidence)


def detect_key(audio: np.ndarray, sr: int) -> KeyResult:
    """Detect the key of `audio` via global chroma and profile correlation.

    Args:
        audio: Mono float32 audio.
        sr: Sample rate of `audio`.

    Returns:
        A KeyResult.
    """
    import librosa

    chroma = librosa.feature.chroma_cqt(y=audio, sr=sr)
    global_chroma = chroma.mean(axis=1)
    return detect_key_from_chroma(global_chroma)
