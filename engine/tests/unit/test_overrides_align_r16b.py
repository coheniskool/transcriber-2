"""R16b aligner fixes: ambiguous peaks, drift on sparse parts, tempo-mismatch hint (findings of R16)."""

import numpy as np
import pytest

from t2.overrides import align

SR = align.SR


def bursts(times, dur, seed=0):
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
    return np.cumsum(rng.uniform(0.18, 0.55, 160))


def periodic(period, n):
    """A strictly periodic part (an ostinato): a shift by `period` matches as well as the truth."""
    return np.arange(n) * period


def test_periodic_part_tie_at_the_smallest_offset_is_accepted():
    ref = periodic(0.25, 120)
    audio = bursts(ref + 0.01, ref[-1] + 1)
    res = align.estimate_offset(ref, audio, max_lag_s=1.0)
    assert res.peak_ratio < 1.05  # the premise: a tie
    assert res.ok, res.reason
    assert abs(res.offset_s - 0.01) < 0.005


def test_periodic_part_tie_with_a_rival_nearer_zero_is_refused_as_ambiguous():
    ref = periodic(0.25, 120)
    audio = bursts(ref + 0.26, ref[-1] + 1)  # indistinguishable from +0.01
    res = align.estimate_offset(ref, audio, max_lag_s=1.0)
    assert not res.ok
    assert "ambiguous between beat multiples" in res.reason
    assert "no clear correlation peak" not in res.reason


def test_sparse_part_drift_is_tested(pattern):
    sparse = pattern[:60]  # under 96 hits: used to skip the drift check
    audio = bursts(sparse, sparse[-1] + 1)
    res = align.estimate_offset(sparse * 1.004, audio, max_lag_s=1.0)  # ~0.1 s over the part
    assert res.drift_tested
    assert not align.aligned_within(res)


def test_sparse_part_without_drift_passes(pattern):
    sparse = pattern[:60]
    audio = bursts(sparse + 0.1, sparse[-1] + 1)
    res = align.estimate_offset(sparse, audio, max_lag_s=1.0)
    assert res.ok and res.drift_tested and res.window_spread_s is not None
    assert align.aligned_within(res)


def _result(**kw):
    base = {
        "offset_s": 0.0, "xcorr_offset_s": 0.0, "method_gap_s": 0.0, "ncc": 0.9,
        "peak_ratio": 2.0, "n_ref": 150, "n_matched": 150, "match_rate": 1.0,
        "residual_median_s": 0.002, "residual_p90_s": 0.004, "n_audio_onsets": 150, "ok": True,
    }  # fmt: skip
    base.update(kw)
    return align.AlignResult(**base)


def test_sparse_parts_use_half_the_spread_tolerance():
    """Track00015 guitar x1.002: 50 hits, spread 13.5 ms. Dense parts keep the 20 ms tolerance."""
    assert not align.aligned_within(_result(n_ref=50, window_spread_s=0.0135))
    assert align.aligned_within(_result(n_ref=150, window_spread_s=0.0135))
    assert align.aligned_within(_result(n_ref=50, window_spread_s=0.001))


def test_sixteen_hits_compare_first_and_last_quarter(pattern):
    sparse = pattern[:16]
    audio = bursts(sparse + 0.1, sparse[-1] + 1)
    res = align.estimate_offset(sparse, audio, max_lag_s=1.0)
    assert res.drift_tested and res.window_spread_s is not None


def test_below_sixteen_hits_flags_untested_drift(pattern):
    sparse = pattern[:12]
    audio = bursts(sparse + 0.1, sparse[-1] + 1)
    res = align.estimate_offset(sparse, audio, max_lag_s=1.0)
    assert not res.drift_tested
    assert "too few hits to test drift" in res.drift_note
    assert not align.aligned_within(res)


def test_tempo_mismatch_hint_when_ncc_is_near_zero_on_a_long_part(pattern):
    audio = bursts(pattern, pattern[-1] + 1)
    res = align.estimate_offset(pattern * 1.05, audio, max_lag_s=1.0)
    assert not res.ok
    assert "tab and recording differ in tempo" in res.reason


# ── R18b-fix item 4: grey-zone accept rule ──────────────────────────────────────


def _grey(monkeypatch, ncc, ratio, pattern, shift=0.1):
    """A clean, well-aligned part whose xcorr statistics are forced into the grey zone."""
    orig = align.xcorr_offset_ex

    def fake(ref, env, lag):
        xc, _, _, closer = orig(ref, env, lag)
        return xc, ncc, ratio, closer

    monkeypatch.setattr(align, "xcorr_offset_ex", fake)
    ref = pattern[:150]
    audio = bursts(ref + shift, ref[-1] + 1)
    return align.estimate_offset(ref, audio, max_lag_s=1.0)


def test_grey_zone_with_every_check_tight_is_accepted_as_corroborated(monkeypatch, pattern):
    res = _grey(monkeypatch, 0.22, 1.5, pattern)
    assert res.ok and res.accepted_by == "corroborated" and res.reason == ""


def test_normal_acceptance_is_labelled_ncc(pattern):
    ref = pattern[:150]
    res = align.estimate_offset(ref, bursts(ref + 0.1, ref[-1] + 1), max_lag_s=1.0)
    assert res.ok and res.accepted_by == "ncc"


def test_grey_zone_below_the_floor_stays_refused(monkeypatch, pattern):
    res = _grey(monkeypatch, 0.18, 1.5, pattern)
    assert not res.ok and res.accepted_by == ""


def test_grey_zone_with_a_weak_peak_ratio_stays_refused(monkeypatch, pattern):
    """The Track00019 signature: grey ncc but no clear peak."""
    res = _grey(monkeypatch, 0.22, 1.08, pattern)
    assert not res.ok and res.accepted_by == ""


@pytest.mark.parametrize(
    "field", ["method_gap_s", "window_spread_s", "residual_median_s", "match_rate"]
)
def test_grey_zone_needs_each_independent_check(field):
    good = {"peak_ratio": 1.2, "match_rate": 0.99, "method_gap_s": 0.001,
            "window_spread_s": 0.004, "residual_median_s": 0.005}  # fmt: skip
    assert align._corroborated(_result(**good))
    bad = {"method_gap_s": 0.006, "window_spread_s": 0.011, "residual_median_s": 0.013,
           "match_rate": 0.94}  # fmt: skip
    assert not align._corroborated(_result(**{**good, field: bad[field]}))
    assert not align._corroborated(_result(**{**good, "window_spread_s": None}))
