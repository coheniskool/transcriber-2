"""R1 input guard: lone backing track, summed folder, silent stem, drum envelope screen."""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from t2.bench import drum_score
from t2.ingest import InputError, guard, resolve_input

SR = 44100


def write(path: Path, amp: float, seed: int = 0, seconds: float = 3.0) -> None:
    rng = np.random.default_rng(seed)
    data = (rng.standard_normal((int(SR * seconds), 2)) * amp).astype("float32")
    sf.write(str(path), data, SR)


def ch_folder(root: Path, files: dict[str, float]) -> Path:
    folder = root / "Artist - Title"
    folder.mkdir()
    for i, (name, amp) in enumerate(files.items()):
        write(folder / name, amp, seed=i + 1)
    return folder


FULL = {"song.wav": 0.1, "drums_1.wav": 0.1, "drums_2.wav": 0.1, "guitar.wav": 0.1}


def test_lone_backing_is_refused(tmp_path):
    folder = ch_folder(tmp_path, FULL)
    with pytest.raises(InputError) as e:
        resolve_input(folder / "song.wav", tmp_path / "out")
    assert "lone backing" in e.value.message
    assert "drums_1.wav" in e.value.message
    assert str(folder) in e.value.remedy


def test_lone_file_without_stems_is_fine(tmp_path):
    folder = ch_folder(tmp_path, {"song.wav": 0.1, "crowd.wav": 0.1})
    assert resolve_input(folder / "song.wav", tmp_path / "out").kind == "file"


def test_a_stem_or_full_mix_file_is_not_a_backing_track(tmp_path):
    folder = ch_folder(tmp_path, {**FULL, "mix.wav": 0.1})
    assert guard.lone_backing(folder / "drums_1.wav") == []
    assert guard.lone_backing(folder / "mix.wav") == []


def test_lone_backing_summed_includes_every_drum_and_skips_crowd_preview(tmp_path):
    folder = ch_folder(tmp_path, {**FULL, "crowd.wav": 0.5, "preview.wav": 0.5})
    res = resolve_input(folder / "song.wav", tmp_path / "out", on_lone="sum")
    assert res.kind == "stems"
    assert [p.name for p in res.supplied["drums"].files] == ["drums_1.wav", "drums_2.wav"]
    mix, _ = sf.read(str(res.audio), always_2d=True)
    expect = sum(sf.read(str(folder / n), always_2d=True)[0] for n in FULL)
    assert np.allclose(mix[: len(expect)], expect, atol=1e-5)  # crowd and preview left out


def test_silent_drum_stem_is_refused(tmp_path):
    folder = ch_folder(tmp_path, {"song.wav": 0.1, "drums_1.wav": 0.0, "guitar.wav": 0.1})
    with pytest.raises(InputError, match="silent"):
        guard.require_instrument(folder, "drums")
    assert guard.require_instrument(folder, "guitar")


def test_one_audible_drum_file_is_enough(tmp_path):
    folder = ch_folder(tmp_path, {"drums_1.wav": 0.0, "drums_2.wav": 0.1, "guitar.wav": 0.1})
    assert [p.name for p in guard.require_instrument(folder, "drums")] == ["drums_2.wav"]


def test_missing_instrument_is_refused_unless_a_full_mix_exists(tmp_path):
    folder = ch_folder(tmp_path, {"song.wav": 0.1, "guitar.wav": 0.1})
    with pytest.raises(InputError, match="no drums stem"):
        guard.require_instrument(folder, "drums")
    (folder / "mix.wav").write_bytes(b"")
    write(folder / "mix.wav", 0.1)
    assert guard.require_instrument(folder, "drums") == [folder / "mix.wav"]


def test_drum_envelope_screen(tmp_path):
    loud, quiet = tmp_path / "loud.wav", tmp_path / "quiet.wav"
    write(loud, 0.1)  # white noise: resampling to 22.05 kHz halves the power
    write(quiet, 0.005)
    a, b = guard.drum_envelope(loud), guard.drum_envelope(quiet)
    assert a["in_envelope"] and a["drum_rms"] == pytest.approx(0.1 / 2**0.5 / 2**0.5, rel=0.1)
    assert not b["in_envelope"] and b["drum_rms"] < guard.ENVELOPE_RMS
    assert a["envelope_rms"] == 0.018


def test_drum_bench_refuses_a_lone_backing_prediction(tmp_path):
    folder = ch_folder(tmp_path, FULL)

    class Src:
        kind, uri = "file", str(folder / "song.wav")

    class AF:
        source = Src()

    from t2.schema import io

    orig = io.load
    io.load = lambda p: AF()
    try:
        with pytest.raises(InputError):
            drum_score.check_input(tmp_path / "analysis.json")
    finally:
        io.load = orig
