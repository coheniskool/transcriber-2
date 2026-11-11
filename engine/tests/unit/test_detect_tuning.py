# Copied from piano-transcriber v1 (C:/Users/aaron/Projects/piano-transcriber @ bc9f954, tests/unit/test_tuning.py).
# Changes: import paths (piano_transcriber.analysis -> t2.detect, util.errors -> t2.util.errors).
"""Tests for global tuning-offset estimation (T68, D25).

Synthetic audio is the right instrument here, and unusually so for this
project: the transform under test is a deterministic pitch shift and the
property under test is *detection of that shift*, not musical judgement. The
usual objection to synthetic fixtures -- that thresholds tuned on sine waves
do not survive real music -- does not apply to "is this source 50 cents flat".
"""

import importlib.util

import numpy as np
import pytest

from t2.detect.tuning import (
    REFERENCE_HZ,
    REPORT_THRESHOLD_CENTS,
    SEVERE_THRESHOLD_CENTS,
    TuningEstimate,
    cents_from_hz,
    estimate_tuning,
)
from t2.util.errors import StageError

SR = 44100

requires_vamp = pytest.mark.skipif(
    importlib.util.find_spec("vampyhost") is None,
    reason="vamp/nnls-chroma not installed; run scripts/build_vamp_wheel.py (D22)",
)


def detuned_tone(cents: float, duration: float = 3.0) -> np.ndarray:
    """A harmonic tone whose A4 sits `cents` away from concert pitch."""
    frequency = REFERENCE_HZ * (2 ** (cents / 1200.0))
    t = np.arange(int(SR * duration)) / SR
    tone = sum(0.3 * np.sin(2 * np.pi * frequency * h * t) for h in (1, 2, 3))
    return tone.astype(np.float32)


class TestCentsFromHz:
    def test_concert_pitch_is_zero(self):
        assert cents_from_hz(440.0) == pytest.approx(0.0)

    def test_an_octave_up_is_twelve_hundred_cents(self):
        assert cents_from_hz(880.0) == pytest.approx(1200.0)

    def test_a_semitone_up_is_a_hundred_cents(self):
        assert cents_from_hz(440.0 * 2 ** (1 / 12)) == pytest.approx(100.0)

    def test_sharp_is_positive_and_flat_is_negative(self):
        assert cents_from_hz(450.0) > 0
        assert cents_from_hz(430.0) < 0

    @pytest.mark.parametrize("bad", [0.0, -440.0, float("nan"), float("inf")])
    def test_a_non_frequency_carries_no_offset(self, bad):
        """Rather than raising or producing a NaN that would poison the
        confidence arithmetic downstream."""
        assert cents_from_hz(bad) == 0.0


class TestThresholds:
    def test_a_negligible_offset_costs_nothing(self):
        estimate = TuningEstimate(reference_hz=440.5, cents=2.0, method="x")

        assert not estimate.is_reportable
        assert not estimate.is_severe
        assert estimate.confidence_factor == 1.0

    def test_confidence_falls_as_the_offset_grows(self):
        factors = [
            TuningEstimate(440.0, cents, "x").confidence_factor for cents in (0, 15, 25, 35, 45, 60)
        ]

        assert factors == sorted(factors, reverse=True)
        assert factors[0] == 1.0
        assert factors[-1] < 0.5

    def test_the_penalty_floors_rather_than_reaching_zero(self):
        """A badly detuned track should still report a number; zero would
        read as a failed stage rather than an untrustworthy one."""
        extreme = TuningEstimate(440.0, 600.0, "x").confidence_factor

        assert 0.0 < extreme <= 0.3

    def test_sign_does_not_change_severity(self):
        sharp = TuningEstimate(440.0, 47.0, "x")
        flat = TuningEstimate(440.0, -47.0, "x")

        assert sharp.is_severe == flat.is_severe
        assert sharp.confidence_factor == pytest.approx(flat.confidence_factor)

    def test_the_severe_threshold_sits_below_a_half_semitone(self):
        """Deliberate. The musical boundary is 50 cents, but the estimator
        reports a true +/-50 as +/-49.6 to +/-49.8, so a threshold at exactly
        50 would miss the case AC22 names on a fraction of a cent of error.
        """
        assert REPORT_THRESHOLD_CENTS < SEVERE_THRESHOLD_CENTS < 50.0


@requires_vamp
@pytest.mark.environment  # runs the installed nnls-chroma plugin (T70)
class TestEstimationAgainstDetunedAudio:
    """AC22: a +/-50-cent detuned input is flagged, not silently transposed."""

    @pytest.mark.parametrize("cents", [-50.0, 50.0])
    def test_a_half_semitone_detune_is_flagged_as_severe(self, cents):
        estimate = estimate_tuning(detuned_tone(cents), SR)

        assert estimate.is_reportable
        assert estimate.is_severe, f"measured {estimate.cents:.2f}c, missed AC22"
        assert estimate.confidence_factor < 0.5

    def test_concert_pitch_is_not_flagged(self):
        """The common case has to stay silent, or the flag is noise."""
        estimate = estimate_tuning(detuned_tone(0.0), SR)

        assert abs(estimate.cents) < REPORT_THRESHOLD_CENTS
        assert not estimate.is_reportable
        assert estimate.confidence_factor == 1.0

    @pytest.mark.parametrize("cents", [-50.0, -30.0, 0.0, 30.0, 50.0])
    def test_the_measured_offset_tracks_the_applied_shift(self, cents):
        estimate = estimate_tuning(detuned_tone(cents), SR)

        assert estimate.cents == pytest.approx(cents, abs=6.0)

    def test_the_sign_matches_the_direction_of_the_shift(self):
        assert estimate_tuning(detuned_tone(40.0), SR).cents > 0
        assert estimate_tuning(detuned_tone(-40.0), SR).cents < 0

    def test_the_method_is_recorded(self):
        """analysis.json should not ask a reader to trust a bare number."""
        estimate = estimate_tuning(detuned_tone(0.0), SR)

        assert "nnls-chroma" in estimate.method
        assert estimate.reference_hz > 0


class TestFailureIsSurvivable:
    def test_a_missing_vamp_module_raises_stage_error(self, monkeypatch):
        """So the pipeline can carry on without an offset rather than dying
        (AC9). Reported as absent, never as 'in tune'."""
        import sys

        monkeypatch.setitem(sys.modules, "vamp", None)
        monkeypatch.setattr(
            "builtins.__import__",
            _raising_import(sys.modules.get("builtins").__import__),
        )

        with pytest.raises(StageError):
            estimate_tuning(np.zeros(SR, dtype=np.float32), SR)


def _raising_import(real):
    def guard(name, *args, **kwargs):
        if name == "vamp":
            raise ImportError("no vamp")
        return real(name, *args, **kwargs)

    return guard
