"""Unit tests for `t2 run` (T8d): skeleton shape, cache reuse, failure isolation (F2.1, AC6, AC7)."""

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from t2 import cli, pipeline
from t2.jobs import Stage
from t2.separate.registry import get_spec

STEMS = ("drums", "bass", "guitar", "keys", "vocals")
SONG_FIELDS = ("tuning", "tempo", "key", "chords", "sections", "lyrics")
PARTS = ("drums", "guitar", "bass", "keys", "vocals")


class FakeSeparation:
    """Stands in for `runner.separate_file`: writes tiny stems, counts calls, can fail a model."""

    def __init__(self, root: Path, fail: tuple[str, ...] = ()) -> None:
        self.root = root
        self.fail = fail
        self.calls: list[str] = []
        self.refresh: list[tuple[str, bool]] = []

    def __call__(
        self,
        audio_path,
        model,
        overrides=None,
        out=None,
        device="auto",
        announce=True,
        refresh=False,
    ):
        assert announce is False
        self.calls.append(model)
        self.refresh.append((model, refresh))
        if model in self.fail:
            raise RuntimeError("CUDA out of memory (fake)")
        spec = get_spec(model)
        folder = self.root / model
        folder.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(len(model))
        for stem in spec.stems:
            data = (rng.standard_normal((44100, 2)) * 0.1).astype("float32")
            sf.write(str(folder / f"{stem}.flac"), data, 44100, subtype="PCM_24", format="FLAC")
        return {
            "model": model,
            "settings": spec.resolve_settings(),
            "stems": list(spec.stems),
            "device": "cuda",
            "peak_vram_mb": 1000.0 + len(model),
            "runtime_s": 0.1,
            "folder": str(folder),
            "cache_hit": False,
        }


def fake_song_stages() -> list[Stage]:
    """Canned song-detector stages (T9's real ones are tested in test_detect_song.py)."""
    out = {
        "detect.tuning": {"cents": 3.0, "reference_hz": 440.8, "method": "fake"},
        "detect.key": {"tonic": "A", "mode": "minor", "confidence": 0.5},
        "detect.rhythm": {"beats": [{"time": 0.5, "downbeat": True, "confidence": 0.9}]},
        "detect.chords": {
            "recognizer": "chroma",
            "chords": [{"start": 0.0, "end": 1.0, "root": "A", "quality": "min", "confidence": 1}],
        },
    }
    deps = {"detect.chords": ("ingest", "detect.rhythm")}
    return [
        Stage(n, "1", lambda _c, _i, o=o: o, deps=deps.get(n, ("ingest",))) for n, o in out.items()
    ]


@pytest.fixture(autouse=True)
def _fake_song_detectors(monkeypatch):
    monkeypatch.setattr(pipeline.song_detect, "song_stages", fake_song_stages)


@pytest.fixture
def song(tmp_path: Path) -> Path:
    p = tmp_path / "in" / "song.wav"
    p.parent.mkdir()
    rng = np.random.default_rng(1)
    sf.write(str(p), (rng.standard_normal((44100 * 2, 2)) * 0.1).astype("float32"), 44100)
    return p


def run(song, out, monkeypatch, fake, force=()):
    monkeypatch.setattr(pipeline.runner, "separate_file", fake)
    return pipeline.run_song(song, out, force)


def lines(capsys) -> list[dict]:
    return [json.loads(x) for x in capsys.readouterr().out.splitlines() if x.strip()]


def test_skeleton_shape(song, tmp_path, monkeypatch, capsys):
    out = tmp_path / "out"
    assert run(song, out, monkeypatch, FakeSeparation(tmp_path / "sep")) == 0
    d = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    assert set(d) == {"schema_version", "source", "song", "stems", "parts", "review", "run"}
    assert d["source"]["kind"] == "file" and d["source"]["audio_path"] == "source.wav"
    assert (out / "source.wav").is_file()
    assert set(d["song"]) == set(SONG_FIELDS)
    for name in SONG_FIELDS:
        f = d["song"][name]
        assert f["by"]["detector"]
        if name in ("tuning", "key", "chords"):  # filled by T9's stages
            assert f["status"] == "ok" and f["value"] is not None
        else:
            assert f["status"] == "pending" and f["value"] is None
    assert d["song"]["key"]["by"]["detector"] == "v1.key"
    assert d["song"]["key"]["value"] == {"tonic": "A", "mode": "minor"}
    assert set(d["parts"]) == set(PARTS)
    for name, f in d["parts"].items():
        assert f["status"] == "pending" and f["value"] is None
        assert f["by"]["inputs"] == [f"stems.{'keys' if name == 'keys' else name}"]
    assert list(d["stems"]) == list(STEMS)
    for name, f in d["stems"].items():
        assert f["status"] == "ok"
        v = f["value"]
        assert v["path"] == f"stems/{name}.flac" and "\\" not in v["path"]
        assert (out / v["path"]).is_file()
        assert v["rms_median"] > 0 and v["sha256"] and v["duration"] == 1.0
        assert f["by"]["detector"] == f"separation.{v['model']}"
    assert d["stems"]["keys"]["value"]["model"] == "htdemucs"
    assert d["stems"]["keys"]["value"]["model_stem"] == "other"
    assert d["review"] == []
    stages = [s["stage"] for s in d["run"]["stages"]]
    assert stages == pipeline.all_stage_names()
    assert d["run"]["device"] == "cuda" and d["run"]["peak_vram_mb"] > 0
    assert d["run"]["engine_version"] and d["run"]["created_at"]


def test_protocol_lines(song, tmp_path, monkeypatch, capsys):
    run(song, tmp_path / "out", monkeypatch, FakeSeparation(tmp_path / "sep"))
    msgs = lines(capsys)  # every line parsed as JSON
    assert [m["name"] for m in msgs if m["type"] == "stem"] == list(STEMS)
    dones = [m for m in msgs if m["type"] == "done"]
    assert len(dones) == 1 and msgs[-1] is dones[0]
    assert dones[0]["command"] == "run" and dones[0]["status"] == "complete"
    assert dones[0]["analysis"].endswith("analysis.json")


def test_second_run_all_cache_hits(song, tmp_path, monkeypatch, capsys):
    out = tmp_path / "out"
    fake = FakeSeparation(tmp_path / "sep")
    run(song, out, monkeypatch, fake)
    n = len(fake.calls)
    assert n == 4  # only separation is counted; the song stages are fakes
    run(song, out, monkeypatch, fake)
    assert len(fake.calls) == n
    d = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    assert all(s["hit"] for s in d["run"]["stages"])
    assert d["run"]["peak_vram_mb"] > 0
    assert all((out / f["value"]["path"]).is_file() for f in d["stems"].values())


def test_force_separation_stage_bypasses_the_stems_cache(song, tmp_path, monkeypatch, capsys):
    """`--force separate.X` re-separates (refresh=True) instead of reusing `T2_DATA/songs`;
    `--force ingest` re-runs the separation stages but lets them reuse that cache."""
    out = tmp_path / "out"
    fake = FakeSeparation(tmp_path / "sep")
    run(song, out, monkeypatch, fake)
    fake.refresh.clear()
    run(song, out, monkeypatch, fake, force=("separate.htdemucs_ft",))
    assert fake.refresh == [("htdemucs_ft", True)]
    fake.refresh.clear()
    run(song, out, monkeypatch, fake, force=("ingest",))
    assert sorted(fake.refresh) == sorted((m, False) for m in pipeline.STEM_PLAN)


def test_cache_hit_restores_deleted_stems(song, tmp_path, monkeypatch, capsys):
    out = tmp_path / "out"
    fake = FakeSeparation(tmp_path / "sep")
    run(song, out, monkeypatch, fake)
    (out / "stems" / "drums.flac").unlink()
    run(song, out, monkeypatch, fake)
    assert (out / "stems" / "drums.flac").is_file() and len(fake.calls) == 4


def test_cache_entry_with_deleted_stem_reruns_that_stage(song, tmp_path, monkeypatch, capsys):
    out = tmp_path / "out"
    fake = FakeSeparation(tmp_path / "sep")
    run(song, out, monkeypatch, fake)
    (entry_file,) = (out / ".cache" / "separate.htdemucs_ft").rglob("drums.flac")
    entry_file.unlink()
    assert run(song, out, monkeypatch, fake) == 0
    assert fake.calls[4:] == ["htdemucs_ft"]
    d = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    assert all(f["status"] == "ok" for f in d["stems"].values())


def test_one_model_failing_leaves_others_ok(song, tmp_path, monkeypatch, capsys):
    out = tmp_path / "out"
    assert run(song, out, monkeypatch, FakeSeparation(tmp_path / "sep", ("htdemucs_6s",))) == 0
    d = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    g = d["stems"]["guitar"]
    assert g["status"] == "failed" and g["value"] is None and "out of memory" in g["error"]
    assert g["remedy"]
    assert {n for n, f in d["stems"].items() if f["status"] == "ok"} == set(STEMS) - {"guitar"}
    assert not (out / "stems" / "guitar.flac").exists()
    by_stage = {s["stage"]: s for s in d["run"]["stages"]}
    assert by_stage["separate.htdemucs_6s"]["status"] == "failed"
    done = [m for m in lines(capsys) if m["type"] == "done"][-1]
    assert done["status"] == "partial" and done["failed_stems"] == ["guitar"]


def test_missing_file_is_an_error_line(tmp_path, capsys):
    assert pipeline.run_song(tmp_path / "nope.wav", tmp_path / "out") == 1
    assert lines(capsys)[-1]["type"] == "error"


def test_unknown_force_stage(song, tmp_path, monkeypatch, capsys):
    assert run(song, tmp_path / "out", monkeypatch, FakeSeparation(tmp_path), ("bogus",)) == 1
    assert lines(capsys)[-1]["type"] == "error"


def test_cli_run_subcommand(song, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(pipeline.runner, "separate_file", FakeSeparation(tmp_path / "sep"))
    out = tmp_path / "o"
    assert cli.main(["run", str(song), "--out", str(out)]) == 0
    assert (out / "analysis.json").is_file()
    assert lines(capsys)[-1]["type"] == "done"
