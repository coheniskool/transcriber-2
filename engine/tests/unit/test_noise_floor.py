"""R25 noise floor / MDE / regression-rule logic (no GPU, no detector)."""

import math

import numpy as np
import pytest

from t2.bench import eval_stats as st
from t2.bench import noise_floor as nf

SONGS = [f"s{i}" for i in range(8)]


def _reps(noise_sd: float, k: int = 5, seed: int = 1, base: float = 0.8) -> list[dict]:
    rng = np.random.default_rng(seed)
    song_base = {s: base + 0.02 * i for i, s in enumerate(SONGS)}
    return [
        {
            "drums": {
                "onset_f1_50": {s: v + rng.normal(0, noise_sd) for s, v in song_base.items()},
                "median_abs_ms": {s: 20 + rng.normal(0, noise_sd * 100) for s in SONGS},
            }
        }
        for _ in range(k)
    ]


def test_zero_noise_has_zero_floor_and_mde():
    c = nf.cell([{s: 0.9 for s in SONGS}] * 5, point=0.01)
    assert c["F"] == 0.0
    assert c["MDE"] == 0.0
    assert c["T"] == 0.01


def test_known_values():
    c = nf.cell([{"a": 0.0, "b": 0.0}, {"a": 1.0, "b": 1.0}], point=0.01)
    assert c["F"] == pytest.approx(math.sqrt(0.5))  # SD of [0, 1], ddof 1
    assert c["paired_sd"] == 0.0  # both songs shift together
    c = nf.cell([{"a": 0.0, "b": 0.0}, {"a": 1.0, "b": -1.0}], point=0.01)
    assert c["paired_sd"] == pytest.approx(math.sqrt(2))  # differences -1 and 1
    assert c["MDE"] == pytest.approx(2.8 * math.sqrt(2) / math.sqrt(2))


def test_threshold_is_larger_of_two_f_and_point():
    big = nf.cell([r["drums"]["onset_f1_50"] for r in _reps(0.05)], point=0.001)
    assert big["T"] == pytest.approx(2 * big["F"])
    tiny = nf.cell([r["drums"]["onset_f1_50"] for r in _reps(1e-6)], point=0.01)
    assert tiny["T"] == 0.01


def test_only_songs_in_every_repeat_count():
    c = nf.cell([{"a": 1, "b": 2}, {"a": 1}, {"a": 1, "b": 9}], point=0.01)
    assert c["n_songs"] == 1


def test_degraded_run_is_a_regression_and_unchanged_is_not():
    reps = _reps(0.004)
    checks = nf.rule_check(reps, nf.aggregate(reps))
    assert {c["metric"] for c in checks} == {"onset_f1_50", "median_abs_ms"}
    for c in checks:
        assert c["degraded_is_regression"], c
        assert c["unchanged_false_regressions"] == 0, c


def test_degrade_direction():
    assert nf.degrade({"a": 20.0}, 5.0, higher_is_better=False)["a"] == 25.0
    assert nf.degrade({"a": 0.02}, 0.05, higher_is_better=True)["a"] == 0.0


def test_small_mixed_direction_change_is_not_a_regression():
    base = {s: 0.8 for s in SONGS}
    new = {s: 0.8 - (0.012 if i % 2 else -0.004) for i, s in enumerate(SONGS)}
    assert st.verdict(new, base, noise_f=0.003, point=0.01)["verdict"] != "regression"


def test_baseline_is_per_song_mean():
    reps = [{"drums": {"onset_f1_50": {"a": 0.5}}}, {"drums": {"onset_f1_50": {"a": 0.7}}}]
    assert nf.baseline_from(reps)["drums"]["onset_f1_50"]["a"] == pytest.approx(0.6)


def test_aggregate_orders_drums_then_guitar():
    r = {"guitar": {"onset_f1_50": {"a": 1.0, "b": 1.0}}, "drums": {"onset_f1_50": {"a": 1.0, "b": 1.0}}}
    assert list(nf.aggregate([r, r])) == ["drums", "guitar"]
