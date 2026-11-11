"""Unit tests for the separation registry, cache keys and CLI wiring (no GPU, no audio)."""

import json

import pytest

from t2.cli import main
from t2.separate import cache
from t2.separate.registry import REGISTRY, get_spec

HASH = "ab" * 32


def test_registry_has_the_four_models():
    assert set(REGISTRY) == {"htdemucs", "htdemucs_ft", "htdemucs_6s", "melband_roformer"}
    assert get_spec("htdemucs_6s").stems[-2:] == ("guitar", "piano")
    assert get_spec("melband_roformer").stems == ("vocals",)


def test_unknown_model_lists_choices():
    with pytest.raises(ValueError, match="htdemucs"):
        get_spec("nope")


def test_settings_defaults_and_overrides():
    spec = get_spec("htdemucs")
    assert spec.resolve_settings() == {"shifts": 1, "overlap": 0.25}
    assert spec.resolve_settings({"shifts": 2, "overlap": None}) == {"shifts": 2, "overlap": 0.25}
    with pytest.raises(ValueError, match="no setting"):
        get_spec("melband_roformer").resolve_settings({"shifts": 2})


def test_cache_dir_layout_and_key(tmp_path):
    spec = get_spec("htdemucs")
    default = cache.stems_dir(HASH, spec, spec.resolve_settings(), tmp_path)
    assert default == tmp_path / HASH / "stems" / "htdemucs"
    shifted = cache.stems_dir(HASH, spec, spec.resolve_settings({"shifts": 2}), tmp_path)
    assert shifted != default and shifted.name == "htdemucs--shifts2"
    other_model = cache.stems_dir(HASH, get_spec("htdemucs_ft"), spec.resolve_settings(), tmp_path)
    assert other_model != default
    other_audio = cache.stems_dir("cd" * 32, spec, spec.resolve_settings(), tmp_path)
    assert other_audio != default


def test_audio_hash_is_content_based(tmp_path):
    a, b, c = tmp_path / "a.bin", tmp_path / "b.bin", tmp_path / "c.bin"
    a.write_bytes(b"same")
    b.write_bytes(b"same")
    c.write_bytes(b"different")
    assert cache.audio_sha256(a) == cache.audio_sha256(b) != cache.audio_sha256(c)


def test_lookup_requires_complete_matching_entry(tmp_path):
    spec = get_spec("htdemucs")
    settings = spec.resolve_settings()
    folder = tmp_path / "entry"
    folder.mkdir()
    assert cache.lookup(folder, spec, settings) is None  # no manifest
    (folder / "vocals.wav").write_bytes(b"x")
    manifest = {"model": "htdemucs", "settings": settings, "stems": ["vocals"]}
    cache.write_manifest(folder, manifest)
    assert cache.lookup(folder, spec, settings) == manifest
    assert cache.lookup(folder, spec, {**settings, "shifts": 3}) is None  # settings differ
    (folder / "vocals.wav").unlink()
    assert cache.lookup(folder, spec, settings) is None  # stem missing
    (folder / cache.MANIFEST).write_text("{broken", encoding="utf-8")
    assert cache.lookup(folder, spec, settings) is None  # corrupt manifest


def test_cli_cache_hit_needs_no_model(tmp_path, monkeypatch, capsys):
    """A pre-populated cache entry is returned without touching torch or a GPU."""
    monkeypatch.setenv("T2_DATA", str(tmp_path / "data"))
    audio = tmp_path / "song.ogg"
    audio.write_bytes(b"fake audio bytes")
    spec = get_spec("melband_roformer")
    settings = spec.resolve_settings()
    folder = cache.stems_dir(cache.audio_sha256(audio), spec, settings)
    folder.mkdir(parents=True)
    (folder / "vocals.wav").write_bytes(b"x")
    cache.write_manifest(folder, {"model": spec.name, "settings": settings, "stems": ["vocals"]})
    out = tmp_path / "out"

    code = main(["separate", str(audio), "--model", "melband_roformer", "--out", str(out)])

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert code == 0
    assert lines[-1]["type"] == "done" and lines[-1]["cache_hit"] is True
    assert (out / "vocals.wav").read_bytes() == b"x"


def test_cli_missing_audio_is_an_error_line(tmp_path, capsys):
    code = main(["separate", str(tmp_path / "missing.ogg"), "--model", "htdemucs"])
    assert code == 1
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["type"] == "error"


def test_cli_rejects_demucs_settings_on_roformer(tmp_path, capsys):
    audio = tmp_path / "a.ogg"
    audio.write_bytes(b"x")
    assert main(["separate", str(audio), "--model", "melband_roformer", "--shifts", "2"]) == 1
    assert "do not apply" in capsys.readouterr().out


def test_cuda_oom_falls_back_to_cpu_and_is_recorded(tmp_path, monkeypatch):
    import numpy as np
    import soundfile as sf

    from t2.separate import runner

    monkeypatch.setenv("T2_DATA", str(tmp_path / "data"))
    audio = tmp_path / "tone.wav"
    sf.write(str(audio), np.zeros((44100, 2), dtype="float32"), 44100)
    calls = []

    def fake(spec, settings, audio_arr, device):
        calls.append(device)
        if device == "cuda":
            raise RuntimeError("CUDA out of memory. Tried to allocate 2 GiB")
        return {"vocals": audio_arr}, None

    monkeypatch.setattr(runner, "_separate_on_device", fake)
    result = runner.separate_file(audio, "melband_roformer", device="cuda")

    assert calls == ["cuda", "cpu"]
    assert result["device"] == "cpu" and "out of memory" in result["fallback"]
    assert (tmp_path / "data" / "songs").exists()


def test_refresh_recomputes_despite_a_cache_hit(tmp_path, monkeypatch):
    """`t2 run --force separate.X` reaches here as `refresh=True`: the shared stems cache under
    `T2_DATA/songs` must not satisfy it (T8 finding: a forced stage used to hit that cache)."""
    import numpy as np
    import soundfile as sf

    from t2.separate import runner

    monkeypatch.setenv("T2_DATA", str(tmp_path / "data"))
    audio = tmp_path / "tone.wav"
    sf.write(str(audio), np.zeros((44100, 2), dtype="float32"), 44100)
    calls = []

    def fake(spec, settings, audio_arr, device):
        calls.append(device)
        return {"vocals": audio_arr}, None

    monkeypatch.setattr(runner, "_separate_on_device", fake)
    first = runner.separate_file(audio, "melband_roformer", device="cpu", announce=False)
    again = runner.separate_file(audio, "melband_roformer", device="cpu", announce=False)
    forced = runner.separate_file(
        audio, "melband_roformer", device="cpu", announce=False, refresh=True
    )

    assert (first["cache_hit"], again["cache_hit"], forced["cache_hit"]) == (False, True, False)
    assert len(calls) == 2
    assert forced["folder"] == first["folder"]
