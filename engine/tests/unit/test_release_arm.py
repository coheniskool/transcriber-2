"""R14 release arm: the length/alignment verdict and the envelope cross-check on synthetic audio."""

import numpy as np
import pytest
import soundfile as sf

from t2.bench import release_arm as ra
from t2.bench.offsets import OffsetRecord

SR = 22050


def bursts(times, dur, seed=0):
    rng = np.random.default_rng(seed)
    y = np.zeros(int((dur + 0.5) * SR), dtype=np.float32)
    n = int(0.12 * SR)
    k = np.arange(n) / SR
    for t in times:
        i = round(t * SR)
        y[i : i + n] += (rng.standard_normal(n) * np.exp(-k / 0.03))[: len(y) - i].astype(
            np.float32
        )
    return y / np.abs(y).max() * 0.8


@pytest.fixture(scope="module")
def pattern():
    rng = np.random.default_rng(7)
    return np.cumsum(rng.uniform(0.18, 0.55, 400))


def test_envelope_check_recovers_a_known_lag_and_flags_drift(pattern, tmp_path):
    chart = tmp_path / "chart.wav"
    sf.write(chart, bursts(pattern, pattern[-1] + 2), SR)
    shifted = tmp_path / "shifted.wav"
    sf.write(shifted, bursts(pattern + 3.0, pattern[-1] + 6, seed=1), SR)
    wf = ra.waveform_check(shifted, [chart], chart_drum_offset_s=0.01, aligner_offset_s=3.01)
    assert wf.global_lag_s == pytest.approx(3.0, abs=0.01)
    assert wf.spread_s < 0.02
    assert wf.prediction_error_s < 0.02
    stretched = tmp_path / "stretched.wav"  # 0.3% slower: a different edit or master speed
    sf.write(stretched, bursts(pattern * 1.003 + 3.0, pattern[-1] + 6, seed=1), SR)
    wf2 = ra.waveform_check(stretched, [chart])
    assert wf2.spread_s > 0.02


def _rec(**kw):
    base = {"a": 0.1, "source": "release_mix", "flags": [], "window_spread_s": 0.008}
    base.update(kw)
    return OffsetRecord(**base)


def _wf(**kw):
    base = {
        "spread_s": 0.004,
        "min_corr": 0.5,
        "prediction_error_s": 0.006,
        "predicted_offset_s": 0.1,
        "aligner_offset_s": 0.1,
    }
    base.update(kw)
    return ra.WaveformCheck(**base)


def test_decide_passes_a_clean_row():
    ok, why = ra.decide(length_diff_s=2.0, offset=_rec(), waveform=_wf())
    assert ok and not why


@pytest.mark.parametrize(
    ("kw", "needle"),
    [
        ({"length_diff_s": -60.0}, "length"),
        ({"offset": _rec(a=None, reasons=["no peak"])}, "aligner"),
        ({"offset": _rec(window_spread_s=0.03)}, "drift"),
        ({"waveform": _wf(spread_s=0.15)}, "lag varies"),
        ({"waveform": _wf(prediction_error_s=0.05)}, "predicts"),
        ({"waveform": _wf(min_corr=0.05)}, "weak correlation"),
    ],
)
def test_decide_names_each_failure(kw, needle):
    args = {"length_diff_s": 1.0, "offset": _rec(), "waveform": _wf()}
    args.update(kw)
    ok, why = ra.decide(**args)
    assert not ok
    assert any(needle in r for r in why)


def test_strict_length_for_the_named_cut():
    ok, why = ra.decide(length_diff_s=8.0, offset=_rec(), waveform=_wf(), strict_length=True)
    assert not ok and "length" in why[0]
    ok, _ = ra.decide(length_diff_s=8.0, offset=_rec(), waveform=_wf())
    assert ok
