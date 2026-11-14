"""T15 aligner: a known shift is recovered from synthetic drum-like audio; bad references are refused."""

import numpy as np
import pytest

from t2.overrides import align

SR = align.SR


def bursts(times, dur, seed=0):
    """Noise bursts with a fast decay at `times` (a stand-in for drum attacks)."""
    rng = np.random.default_rng(seed)
    y = np.zeros(int((dur + 0.5) * SR))
    n = int(0.12 * SR)
    k = np.arange(n) / SR
    for t in times:
        i = round(t * SR)
        y[i : i + n] += (rng.standard_normal(n) * np.exp(-k / 0.03))[: len(y) - i]
    return y.astype(np.float32)


@pytest.fixture(scope="module")
def pattern():
    rng = np.random.default_rng(7)
    return np.cumsum(rng.uniform(0.18, 0.55, 160))  # irregular, so no beat aliases


@pytest.mark.parametrize("shift", [0.137, -0.082, 0.0])
def test_known_shift_recovered(pattern, shift):
    audio = bursts(pattern + shift + 0.3, pattern[-1] + 1)  # chart time = audio time - shift - 0.3
    res = align.estimate_offset(pattern, audio, max_lag_s=1.0)
    assert res.ok, res.reason
    assert res.offset_s == pytest.approx(shift + 0.3, abs=0.005)
    assert res.method_gap_s < 0.01
    assert res.match_rate > 0.95
    assert align.aligned_within(res)
    assert res.window_spread_s is not None and res.window_spread_s < 0.01


def test_jittered_reference_still_within_20ms(pattern):
    rng = np.random.default_rng(3)
    audio = bursts(pattern + 0.2, pattern[-1] + 1)
    jittered = pattern + rng.normal(0, 0.008, len(pattern))  # a charter's timing noise
    res = align.estimate_offset(jittered, audio, max_lag_s=1.0)
    assert res.ok and abs(res.offset_s - 0.2) < 0.01
    assert align.aligned_within(res)


def test_unrelated_reference_is_refused(pattern):
    rng = np.random.default_rng(99)
    other = np.cumsum(rng.uniform(0.18, 0.55, 160))
    audio = bursts(pattern, pattern[-1] + 1)
    res = align.estimate_offset(other, audio, max_lag_s=1.0)
    assert not res.ok
    assert "correlation" in res.reason or "audio onset" in res.reason


def test_tempo_drift_is_visible_in_the_windows(pattern):
    """A reference 2% slower than the audio matches at the start and is 100+ ms off at the end."""
    audio = bursts(pattern, pattern[-1] + 1)
    drifting = pattern * 1.02
    res = align.estimate_offset(drifting, audio, max_lag_s=1.0)
    assert res.window_spread_s is None or res.window_spread_s > 0.02 or not res.ok
    assert not align.aligned_within(res)


def test_too_few_hits(pattern):
    res = align.estimate_offset(pattern[:5], bursts(pattern, pattern[-1] + 1))
    assert not res.ok and "reference hits" in res.reason


def test_needs_audio():
    with pytest.raises(ValueError):
        align.estimate_offset([0.1] * 20)


def test_apply_offset():
    assert align.apply_offset([0.0, 1.0], 0.25) == [0.25, 1.25]


def test_result_dict_is_json_ready(pattern):
    import json

    res = align.estimate_offset(pattern, bursts(pattern, pattern[-1] + 1), max_lag_s=0.5)
    json.dumps(res.to_dict())
