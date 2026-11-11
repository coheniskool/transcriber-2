# Copied from piano-transcriber v1 (C:/Users/aaron/Projects/piano-transcriber @ bc9f954, tests/unit/test_key.py).
# Changes: import paths (piano_transcriber.analysis -> t2.detect, util.errors -> t2.util.errors).
"""Tests for key detection by profile correlation (T8, T45)."""

import numpy as np
import pytest

from t2.detect import key

_MAJOR_SCALE_STEPS = [0, 2, 4, 5, 7, 9, 11, 12]  # semitones from tonic, up to the octave
_MINOR_SCALE_STEPS = [0, 2, 3, 5, 7, 8, 10, 12]  # natural minor


def _sine(freq: float, duration: float, sr: int, amp: float = 0.5) -> np.ndarray:
    t = np.arange(int(duration * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _synth_diatonic_scale(tonic_pc: int, mode: str, sr: int = 22050) -> np.ndarray:
    """Play a diatonic scale up and back to the tonic — no copyrighted audio.

    The tonic is held longer at both ends to reinforce tonality, matching how
    a real melody tends to emphasize its tonic.
    """
    steps = _MAJOR_SCALE_STEPS if mode == "major" else _MINOR_SCALE_STEPS
    base_freq = 261.63 * (2 ** (tonic_pc / 12))  # relative to C4
    segments = [_sine(base_freq, 0.6, sr)]
    for step in steps[1:]:
        segments.append(_sine(base_freq * (2 ** (step / 12)), 0.3, sr))
    segments.append(_sine(base_freq, 0.6, sr))
    return np.concatenate(segments)


class TestDetectKeyFromChroma:
    @pytest.mark.parametrize("shift", range(12))
    def test_major_profile_rotations_detect_correct_tonic(self, shift):
        chroma = np.roll(key._MAJOR_PROFILE, shift)
        result = key.detect_key_from_chroma(chroma)
        assert result.tonic == key.PITCH_NAMES[shift]
        assert result.mode == "major"

    @pytest.mark.parametrize("shift", range(12))
    def test_minor_profile_rotations_detect_correct_tonic(self, shift):
        chroma = np.roll(key._MINOR_PROFILE, shift)
        result = key.detect_key_from_chroma(chroma)
        assert result.tonic == key.PITCH_NAMES[shift]
        assert result.mode == "minor"

    def test_confidence_is_lower_for_ambiguous_relative_major_minor_input(self):
        clean = key.detect_key_from_chroma(key._MAJOR_PROFILE.copy())
        # Blend C major with its relative minor (A minor, shift=9) — a classic
        # ambiguous case since the two share every pitch class.
        ambiguous_chroma = (key._MAJOR_PROFILE + np.roll(key._MINOR_PROFILE, 9)) / 2
        ambiguous = key.detect_key_from_chroma(ambiguous_chroma)

        assert ambiguous.confidence < clean.confidence

    def test_result_name_constructs_a_valid_music21_key(self):
        from music21 import key as m21key

        major = key.detect_key_from_chroma(np.roll(key._MAJOR_PROFILE, 6))
        minor = key.detect_key_from_chroma(np.roll(key._MINOR_PROFILE, 1))

        assert major.name == "F#"
        assert minor.name == "c#"
        m21key.Key(major.name)
        m21key.Key(minor.name)


class TestDetectKey:
    """Exercises the real audio -> chroma -> key pipeline on synthetic scales."""

    @pytest.mark.parametrize(
        "tonic_pc,tonic_name,mode",
        [
            (0, "C", "major"),
            (9, "A", "minor"),
            (7, "G", "major"),
            (4, "E", "minor"),
            (2, "D", "major"),
            (11, "B", "minor"),
        ],
    )
    def test_detects_key_of_synthetic_scale(self, tonic_pc, tonic_name, mode):
        audio = _synth_diatonic_scale(tonic_pc, mode)

        result = key.detect_key(audio, 22050)

        assert result.tonic == tonic_name
        assert result.mode == mode


class TestTemperleyProfiles:
    """T45 / D12. Krumhansl-Kessler swapped for Temperley-Kostka-Payne."""

    def test_profiles_match_music21s_published_table(self):
        """Sourced from a dependency rather than re-typed from the paper.

        Transcription is the only way a constant-array change can go wrong,
        so this asserts the arrays against the same table they came from.
        """
        from music21.analysis import discrete

        published = discrete.TemperleyKostkaPayne()

        assert list(key._MAJOR_PROFILE) == pytest.approx(list(published.getWeights("major")))
        assert list(key._MINOR_PROFILE) == pytest.approx(list(published.getWeights("minor")))

    def test_the_krumhansl_profiles_are_gone(self):
        from music21.analysis import discrete

        old = discrete.KrumhanslKessler()

        assert list(key._MAJOR_PROFILE) != pytest.approx(list(old.getWeights("major")))

    def test_relative_major_minor_is_separated_better_than_before(self):
        """The documented reason for the swap.

        A flat C-major scale is the textbook C-major / A-minor ambiguity:
        the two keys share every pitch class, so only the profile shapes can
        tell them apart. Temperley resolves it with a materially larger
        margin than Krumhansl-Kessler managed.
        """
        import numpy as np
        from music21.analysis import discrete

        scale = np.array([1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1], dtype=float)

        temperley = key.detect_key_from_chroma(scale)

        original_major = key._MAJOR_PROFILE
        original_minor = key._MINOR_PROFILE
        try:
            old = discrete.KrumhanslKessler()
            key._MAJOR_PROFILE = np.array(old.getWeights("major"))
            key._MINOR_PROFILE = np.array(old.getWeights("minor"))
            krumhansl = key.detect_key_from_chroma(scale)
        finally:
            key._MAJOR_PROFILE = original_major
            key._MINOR_PROFILE = original_minor

        assert temperley.name == "C"
        assert krumhansl.name == "C"
        assert temperley.confidence > krumhansl.confidence


class TestKeylessInputIsNotConfident:
    """A chroma with no variance correlates with nothing: numpy divides by a
    zero standard deviation and every candidate comes back NaN. NaN sorts
    arbitrarily, so the margin arithmetic reported *maximum* confidence for
    the one input carrying no key information at all."""

    def test_a_flat_chromatic_spectrum_scores_zero_confidence(self):
        import numpy as np

        result = key.detect_key_from_chroma(np.ones(12))

        assert result.confidence == 0.0

    def test_silence_scores_zero_confidence(self):
        import numpy as np

        result = key.detect_key_from_chroma(np.zeros(12))

        assert result.confidence == 0.0

    def test_a_keyless_input_still_returns_a_usable_key_object(self):
        """Downstream code builds a music21 Key from this, so it has to be a
        real key name even when the confidence is nil (AC9)."""
        import numpy as np
        from music21 import key as m21key

        result = key.detect_key_from_chroma(np.ones(12))

        assert m21key.Key(result.name).tonic.name == "C"

    def test_a_nan_in_the_chroma_does_not_produce_a_confident_answer(self):
        import numpy as np

        chroma = np.array([3, 0, 1, 0, 2, 1, 0, np.nan, 0, 1, 0, 0.5])

        assert key.detect_key_from_chroma(chroma).confidence == 0.0

    def test_real_material_is_unaffected_by_the_guard(self):
        import numpy as np

        weighted = np.array([3, 0, 1, 0, 2, 1, 0, 2.5, 0, 1, 0, 0.5])

        result = key.detect_key_from_chroma(weighted)

        assert result.name == "C"
        assert result.confidence > 0.5
