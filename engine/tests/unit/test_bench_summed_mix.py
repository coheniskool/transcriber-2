"""R5: bench mixes come from `t2.bench.summed_mix` and must start at sample 0 of every stem."""

import shutil

import numpy as np
import pytest
import soundfile as sf

from t2.bench.summed_mix import build_summed_mix

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
SR = 44100


def _stem(path, positions, amp):
    y = np.zeros(SR * 3, dtype=np.float32)
    for p in positions:
        y[p : p + 3] = amp
    sf.write(path, y, SR, subtype="FLOAT")


def _clicks(y):
    return [int(i) for i in np.flatnonzero(np.abs(y) > 0.05)]


@pytest.mark.parametrize("n", [1, 3])
def test_click_train_lands_within_one_sample(tmp_path, n):
    pos = [[1000, 40000], [22050, 90001], [70003, 120000]][:n]
    files = []
    for i, p in enumerate(pos):
        f = tmp_path / f"s{i}.wav"
        _stem(f, p, 0.2)
        files.append(f)
    out = tmp_path / "mix.wav"
    build_summed_mix(files, out)
    y, sr = sf.read(out)
    assert sr == SR
    y = y.mean(axis=1) if y.ndim == 2 else y
    got = _clicks(y)
    for p in (q for ps in pos for q in ps):
        assert min(abs(g - p) for g in got) <= 1, p


def test_clock_control_passes_for_built_mix_and_fails_for_delayed(tmp_path):
    from t2.bench.summed_mix import check_mix_clock

    rng = np.random.default_rng(1)
    files = []
    for i in range(2):
        y = np.zeros(SR * 5, dtype=np.float32)
        for p in rng.integers(1000, SR * 4, 40):
            y[p : p + 200] = rng.normal(0, 0.1, 200)
        f = tmp_path / f"s{i}.wav"
        sf.write(f, y, SR, subtype="FLOAT")
        files.append(f)
    good = build_summed_mix(files, tmp_path / "good.wav")
    assert check_mix_clock(good, files) == {"mix": str(good), "lag_samples": 0, "valid": True}
    bad = build_summed_mix(files, tmp_path / "bad.wav", limiter=False)
    y, _ = sf.read(bad)
    sf.write(tmp_path / "late.wav", np.pad(y, ((220, 0), (0, 0))), SR)  # 5 ms late, as the old alimiter
    r = check_mix_clock(tmp_path / "late.wav", files)
    assert r["lag_samples"] == 220 and not r["valid"]
