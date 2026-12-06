"""R18b follow/dtw.py: banded subsequence DTW and the joint warp, on synthetic warps (CPU, no files).

Features are a drum-like three-row onset layout so the tests do not depend on features.py: the cost is
injected through `cost_fn`, and `Layer`/`FollowSettings` are stood in for by duck-typed objects."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from t2.overrides.follow.dtw import Warp, joint_warp, subsequence_dtw

S = SimpleNamespace(sr=22050, hop=512, coarse=4, band_s=0.35)
FPS = S.sr / S.hop
FRAME_S = 1.0 / FPS


@dataclass
class FakeLayer:
    part: str
    tab: np.ndarray
    audio: np.ndarray
    audio_silent: np.ndarray


def cost_fn(tf, af, _silent, _part):
    return np.abs(tf[:, :, None] - af[:, None, :]).mean(axis=0)


def render(times: np.ndarray, bands: np.ndarray, n: int) -> np.ndarray:
    f = np.zeros((3, n))
    for t, b in zip(times, bands, strict=True):
        i = round(t * FPS)
        if 0 <= i < n:
            f[b, i] = 1.0
    return np.stack([np.convolve(r, [0.5, 1.0, 0.5], "same") for r in f])


def make_events(dur: float, seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = np.cumsum(rng.uniform(0.12, 0.45, size=int(dur / 0.25)))
    t = t[t < dur]
    return t, rng.integers(0, 3, size=len(t))


def run(score_t, bands, truth, audio_dur, extra=None, tab_dur=None):
    """Tab rendered at score times, audio rendered at truth(score_t) (+ decoy events `extra`)."""
    tab_dur = tab_dur or score_t.max() + 1.0
    nt, na = int(tab_dur * FPS), int(audio_dur * FPS)
    tab = render(score_t, bands, nt)
    at, ab = truth(score_t), bands
    if extra is not None:
        at, ab = np.r_[extra[0], at], np.r_[extra[1], ab]
    audio = render(at, ab, na)
    lay = FakeLayer("drums", tab, audio, np.zeros(na, dtype=bool))
    return joint_warp([lay], S, cost_fn=cost_fn)


def err_frames(warp: Warp, score_t: np.ndarray, truth) -> np.ndarray:
    return np.abs(warp(score_t) - truth(score_t)) / FRAME_S


def test_identity_path_on_equal_sequences():
    t, b = make_events(30.0)
    w = run(t, b, lambda x: x, 31.0, tab_dur=31.0)
    upto = w.tab_s <= t.max()  # the path ends early in the trailing silence (open end)
    assert np.abs(w.audio_s - w.tab_s)[upto].max() <= 1.5 * FRAME_S
    assert w.transposition == 0


@pytest.mark.parametrize("stretch", [0.7, 1.4])
def test_constant_stretch_recovered(stretch):
    t, b = make_events(40.0)
    truth = lambda x: 2.0 + stretch * x
    w = run(t, b, truth, truth(t.max()) + 2.0)
    e = err_frames(w, t, truth)
    assert np.median(e) <= 1.0
    assert np.percentile(e, 95) <= 2.0


def test_sinusoidal_rubato_recovered():
    t, b = make_events(60.0)
    # tempo ratio swings 1 +- 0.25 with a 20 s period
    amp = 0.25 * 20.0 / (2 * np.pi)
    truth = lambda x: 1.5 + x + amp * np.sin(2 * np.pi * x / 20.0)
    w = run(t, b, truth, 66.0)
    e = err_frames(w, t, truth)
    assert np.median(e) <= 1.0
    assert np.percentile(e, 95) <= 2.0


def test_no_global_tempo_fit():
    """Two halves at very different tempos: a global linear fit misses by seconds, the warp does not."""
    t, b = make_events(60.0)
    truth = lambda x: np.where(x < 30.0, 0.7 * x, 21.0 + 1.4 * (x - 30.0))
    w = run(t, b, truth, 70.0)
    lin = np.polyval(np.polyfit(t, truth(t), 1), t)
    assert np.abs(lin - truth(t)).max() > 2.0  # a global fit cannot represent this
    e = err_frames(w, t, truth)
    assert np.percentile(e, 90) <= 2.0
    assert np.median(e) <= 1.0


def test_fermata_recovered():
    t, b = make_events(40.0)
    # a 1.5 s tab rest (no events) that is held 1.2 s longer in the recording: local ratio 1.8
    gap = (t > 18.0) & (t < 19.5)
    t, b = t[~gap], b[~gap]
    truth = lambda x: 1.0 + x + 1.2 * (x >= 19.5)
    w = run(t, b, truth, 45.0)
    e = err_frames(w, t, truth)
    assert np.median(e) <= 1.0
    assert np.percentile(e, 95) <= 3.0
    after = t > 21.0  # settled again
    assert e[after].max() <= 2.0


def test_tab_embedded_in_longer_audio_open_ends():
    t, b = make_events(30.0)
    rng = np.random.default_rng(11)
    pre_t, post_t = rng.uniform(0.0, 9.0, 25), rng.uniform(47.0, 55.0, 25)
    decoys = (np.r_[pre_t, post_t], rng.integers(0, 3, 50))
    truth = lambda x: 10.0 + x
    w = run(t, b, truth, 58.0, extra=decoys)
    e = err_frames(w, t, truth)
    assert np.median(e) <= 1.0
    assert np.percentile(e, 95) <= 2.0
    assert w.audio_s[0] > 8.0  # did not start at the audio's first frame


def test_local_ratio_limits():
    """Audio 3x slower than the tab: the path cannot follow, and the ratio never leaves [0.5, 2]."""
    t, b = make_events(30.0)
    w = run(t, b, lambda x: 3.0 * x, 100.0)
    ratios = w.local_ratio(window_s=4.0)
    assert ratios.max() <= 2.0 + 0.02
    assert ratios.min() >= 0.5 - 0.01  # frame quantisation of the window edges

    t, b = make_events(60.0)
    w = run(t, b, lambda x: 0.4 * x, 40.0)
    ratios = w.local_ratio(window_s=4.0)
    assert ratios.min() >= 0.5 - 0.01  # frame quantisation of the window edges
    assert ratios.max() <= 2.0 + 0.02


def test_dtw_cost_demanding_ratio_3_is_pinned_at_2():
    cost = np.ones((60, 200))
    cost[np.arange(60), 3 * np.arange(60)] = 0.0
    path = subsequence_dtw(cost)
    assert np.diff(path[:, 1]).max() <= 2
    assert (path[-1, 1] - path[0, 1]) / (len(path) - 1) <= 2.0


def test_path_steps_bounded_in_dtw():
    rng = np.random.default_rng(0)
    path = subsequence_dtw(rng.random((60, 140)))
    assert (np.diff(path[:, 0]) == 1).all()  # one entry per row
    for k in (2, 3, 5, 8):
        d_col = path[k:, 1] - path[:-k, 1]
        assert (d_col >= (k - 1) / 2 - 1e-9).all()
        assert (d_col <= 2 * k + 1e-9).all()


def test_subsequence_dtw_embedded_exactly():
    cost = np.ones((20, 80))
    cost[np.arange(20), 30 + np.arange(20)] = 0.0
    path = subsequence_dtw(cost)
    assert path[0, 1] == 30 and path[-1, 1] == 49


def test_subsequence_dtw_banded_matches_full():
    rng = np.random.default_rng(5)
    full = rng.random((40, 60))
    full[np.arange(40), 10 + np.arange(40)] = -1.0
    lo = np.clip(np.arange(40) + 10 - 5, 0, 60 - 11)
    band = np.stack([full[i, lo[i] : lo[i] + 11] for i in range(40)])
    assert (subsequence_dtw(band, lo) == subsequence_dtw(full)).all()


def test_dtw_raises_when_tab_longer_than_twice_the_audio():
    with pytest.raises(ValueError):
        subsequence_dtw(np.zeros((50, 10)))


def test_deterministic():
    t, b = make_events(30.0)
    truth = lambda x: 1.0 + 0.9 * x + 0.5 * np.sin(x / 3.0)
    w1 = run(t, b, truth, 36.0)
    w2 = run(t, b, truth, 36.0)
    assert np.array_equal(w1.tab_s, w2.tab_s)
    assert np.array_equal(w1.audio_s, w2.audio_s)


def test_joint_warp_uses_other_layer_when_one_is_silent():
    """A part whose audio is silent for the first half still gets placed from the informative layer."""
    t, b = make_events(40.0)
    t2, b2 = make_events(40.0, seed=9)
    truth = lambda x: 2.0 + 0.8 * x + 1.0 * np.sin(x / 4.0)
    nt, na = int(41.0 * FPS), int(48.0 * FPS)
    tab_a, aud_a = render(t, b, nt), render(truth(t), b, na)
    tab_b = render(t2, b2, nt)
    aud_b = render(truth(t2), b2, na)
    aud_b[:, : na // 2] = 0.0  # first half of the stem is silent
    layers = [
        FakeLayer("drums", tab_a, aud_a, np.zeros(na, bool)),
        FakeLayer("drums", tab_b, aud_b, np.zeros(na, bool)),
    ]
    w = joint_warp(layers, S, cost_fn=cost_fn)
    first = t < 12.0
    e = err_frames(w, t[first], truth)
    assert np.median(e) <= 1.0
    assert np.percentile(e, 95) <= 3.0


def test_warp_call_and_local_ratio():
    w = Warp(tab_s=np.array([0.0, 10.0, 20.0]), audio_s=np.array([1.0, 21.0, 31.0]))
    assert w(np.array([5.0, 15.0]))[0] == pytest.approx(11.0)
    assert w(np.array([15.0]))[0] == pytest.approx(26.0)
    r = w.local_ratio(window_s=10.0)
    assert r[0] == pytest.approx(2.0) and r[-1] == pytest.approx(1.0)
