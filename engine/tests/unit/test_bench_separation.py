"""Unit tests for `t2 bench separation`: metrics, sanity checks, target mapping, sampling, report.

No GPU and no real audio: separation is replaced by a fake that writes known estimates.
"""

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from t2.bench import metrics
from t2.bench import separation as bs
from t2.cli import main

SR = 44100


def _tone(seconds=3.0, f=220.0, amp=0.3, ch=2):
    t = np.arange(int(seconds * SR)) / SR
    return np.repeat((amp * np.sin(2 * np.pi * f * t))[None], ch, axis=0).astype(np.float32)


# ---------------------------------------------------------------- metrics


def test_sdr_known_answers():
    ref = _tone()
    assert metrics.sdr(ref, ref) > 100
    assert metrics.sdr(ref, np.zeros_like(ref)) == pytest.approx(0.0, abs=1e-6)
    assert metrics.sdr(ref, 0.5 * ref) == pytest.approx(10 * np.log10(1 / 0.25), abs=1e-6)
    noise = np.random.default_rng(1).standard_normal(ref.shape)
    noise *= np.sqrt(np.sum(ref.astype(np.float64) ** 2) / np.sum(noise**2) / 10.0)
    assert metrics.sdr(ref, ref + noise) == pytest.approx(10.0, abs=1e-6)


def test_sdr_pads_and_broadcasts_mono():
    ref = _tone(ch=1)
    est = np.repeat(ref, 2, axis=0)[:, :-100]  # stereo estimate, a bit short
    assert metrics.sdr(ref, est) > 30


def test_frames_median_skips_silent_frames():
    ref = _tone(4.0)
    ref[:, : 2 * SR] = 0  # first two seconds silent
    est = ref.copy()
    est[:, 2 * SR :] *= 0.5  # 6.02 dB in every audible frame
    assert metrics.sdr_frames_median(ref, est, SR) == pytest.approx(6.0206, abs=1e-3)
    assert metrics.sdr_frames_median(np.zeros((2, 3 * SR)), est[:, : 3 * SR], SR) is None


def test_score_marks_silent_reference():
    s = metrics.score(np.zeros((2, SR)), _tone(1.0), SR)
    assert s["sdr"] is None and s["skipped"] == "silent reference"


def test_sanity_checks_pass_on_real_like_audio_and_fail_when_broken(monkeypatch):
    refs = {"a": _tone(), "b": _tone(f=330.0), "silent": np.zeros((2, SR))}
    checks = metrics.sanity_checks(refs, SR)
    assert checks and all(c["ok"] for c in checks)
    assert not any(c["name"].startswith("silent") for c in checks)
    # a metric that is off by a constant must be caught
    real = metrics.sdr
    monkeypatch.setattr(metrics, "sdr", lambda r, e, eps=metrics.EPS: real(r, e, eps) - 1.0)
    assert not all(c["ok"] for c in metrics.sanity_checks(refs, SR))


# ---------------------------------------------------------------- mapping and sampling


def test_target_groups_four_and_six_stem():
    four = bs.target_groups(("drums", "bass", "other", "vocals"))
    assert four["other"] == ("other", ("guitar", "piano", "rest"))
    assert four[bs.PIANO_FROM_OTHER] == ("other", ("piano",))
    six = bs.target_groups(("drums", "bass", "other", "vocals", "guitar", "piano"))
    assert six["other"] == ("other", ("rest",))
    assert six["piano"] == ("piano", ("piano",)) and bs.PIANO_FROM_OTHER not in six
    assert bs.target_groups(("vocals",)) == {"vocals": ("vocals", ("vocals",))}


def _subset(n_keys=10, n_plain=40):
    songs = []
    for i in range(n_keys + n_plain):
        stems = ["bass", "drums", "guitar", "vocals"] + (["keys"] if i < n_keys else [])
        songs.append({"id": f"Songs/s{i:03d}", "tier": 1 + i % 3, "stems": stems})
    return songs


def test_stratified_sample_is_deterministic_and_balanced():
    songs = _subset()
    a = bs.stratified_sample(songs, 12, 0.4, seed=7)
    b = bs.stratified_sample(list(reversed(songs)), 12, 0.4, seed=7)
    assert [s["id"] for s in a] == [s["id"] for s in b]
    assert len(a) == 12 and len({s["id"] for s in a}) == 12
    assert sum("keys" in s["stems"] for s in a) == round(12 * 0.4)
    assert {s["tier"] for s in a} == {1, 2, 3}
    assert bs.stratified_sample(songs, 100, 0.4, 7) == songs


def test_stratified_sample_caps_keys_share():
    a = bs.stratified_sample(_subset(n_keys=2), 10, 0.5, seed=1)
    assert sum("keys" in s["stems"] for s in a) == 2 and len(a) == 10


# ---------------------------------------------------------------- end to end with a fake separator


def _fake_ch_song(tmp_path: Path) -> Path:
    """A CH-style folder: own stems as WAV (the real library uses Opus; ffmpeg reads both)."""
    folder = tmp_path / "lib" / "Artist - Song"
    folder.mkdir(parents=True)
    parts = {"drums": 110.0, "bass": 55.0, "guitar": 330.0, "keys": 440.0, "vocals": 660.0,
             "song": 880.0, "crowd": 990.0, "preview": 1210.0}  # fmt: skip
    for name, f in parts.items():
        sf.write(str(folder / f"{name}.wav"), _tone(3.0, f, 0.1).T, SR)
    subset = [{"id": "Songs/Artist - Song", "path": str(folder), "artist": "Artist",
               "title": "Song", "tier": 1,
               "stems": ["bass", "crowd", "drums", "guitar", "keys", "preview", "song", "vocals"],
               "duration_s": 3.0}]  # fmt: skip
    p = tmp_path / "subset.json"
    p.write_text(json.dumps(subset), encoding="utf-8")
    return p


def _install_fake_separator(monkeypatch, tmp_path):
    """separate_file stand-in: drums perfect, every other stem = half the mix."""
    from t2.separate import runner
    from t2.separate.registry import get_spec

    calls = []

    def fake(mix_path, model, overrides, out, device):
        calls.append(model)
        mix, _ = sf.read(str(mix_path), dtype="float32", always_2d=True)
        folder = tmp_path / "stems" / model
        folder.mkdir(parents=True, exist_ok=True)
        drums = _tone(3.0, 110.0, 0.1)
        for s in get_spec(model).stems:
            data = drums if s == "drums" else 0.5 * mix.T
            sf.write(str(folder / f"{s}.wav"), data.T, SR, subtype="FLOAT")
        return {"folder": str(folder), "stems": list(get_spec(model).stems), "runtime_s": 1.0,
                "peak_vram_mb": 900.0, "audio_seconds": 3.0, "device": "cuda",
                "fallback": None, "cache_hit": False, "settings": {}}  # fmt: skip

    monkeypatch.setattr(runner, "separate_file", fake)
    return calls


@pytest.mark.skipif(not __import__("shutil").which("ffmpeg"), reason="needs ffmpeg")
def test_cli_end_to_end_with_fake_separator_and_resume(tmp_path, monkeypatch, capsys):
    subset = _fake_ch_song(tmp_path)
    calls = _install_fake_separator(monkeypatch, tmp_path)
    out = tmp_path / "out"
    argv = ["bench", "separation", "--datasets", "ch", "--ch-subset", str(subset),
            "--models", "htdemucs", "htdemucs_6s", "--out", str(out), "--tag", "t"]  # fmt: skip
    assert main(argv) == 0
    res = json.loads((out / "results-t.json").read_text(encoding="utf-8"))
    m = res["summary"]["ch"]["metrics"]
    assert m["htdemucs"]["drums"]["sdr"]["median"] > 60  # perfect estimate
    assert m["htdemucs_6s"]["piano"]["sdr"]["n"] == 1
    assert bs.PIANO_FROM_OTHER in m["htdemucs"] and bs.PIANO_FROM_OTHER not in m["htdemucs_6s"]
    assert m["mix"]["drums"]["sdr"]["median"] < 0  # the mix is a poor drums estimate
    assert res["meta"]["sanity"]["ch"]["ok"]
    assert res["summary"]["ch"]["runtime"]["htdemucs"]["peak_vram_mb_max"] == 900.0
    assert (out / "results-t.md").read_text(encoding="utf-8").count("| drums |") == 3
    sdri = m["htdemucs"]["drums"]["sdri"]["median"]
    assert sdri == pytest.approx(
        m["htdemucs"]["drums"]["sdr"]["median"] - m["mix"]["drums"]["sdr"]["median"], abs=0.02
    )
    # the mix excludes crowd and preview: drums+bass+guitar+keys+vocals+song only
    mix, _ = sf.read(str(next((out / "mixes").glob("*.wav"))), always_2d=True)
    expect = sum(_tone(3.0, f, 0.1) for f in (110.0, 55.0, 330.0, 440.0, 660.0, 880.0))
    assert np.allclose(mix.T, expect, atol=1e-3)
    # second run: everything cached, no separation call
    assert calls == ["htdemucs", "htdemucs_6s"]
    assert main(argv) == 0
    assert calls == ["htdemucs", "htdemucs_6s"]


@pytest.mark.skipif(not __import__("shutil").which("ffmpeg"), reason="needs ffmpeg")
def test_bench_refuses_to_report_when_sanity_fails(tmp_path, monkeypatch):
    subset = _fake_ch_song(tmp_path)
    _install_fake_separator(monkeypatch, tmp_path)
    monkeypatch.setattr(metrics, "sanity_checks",
                        lambda refs, sr, seed=0: [{"name": "x", "value": 1.0, "expected": "0",
                                                   "ok": False}])  # fmt: skip
    out = tmp_path / "out"
    argv = ["bench", "separation", "--datasets", "ch", "--ch-subset", str(subset),
            "--models", "htdemucs", "--out", str(out), "--tag", "t"]  # fmt: skip
    assert main(argv) == 1
    assert not (out / "results-t.json").exists() and not (out / "results-t.md").exists()


def test_slakh_vocal_model_not_applicable():
    song = bs.BenchSong("slakh", "Track1", None, {"categories": {"drums": [], "piano": []}})
    assert not bs.applicable(song, "melband_roformer")
    assert bs.applicable(song, "htdemucs_6s")
