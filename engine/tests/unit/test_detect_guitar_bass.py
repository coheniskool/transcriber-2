"""Unit tests for `detect.strum_tempo`, `detect.guitar` and `detect.bass` (T11): fake adapters, no GPU."""

import json
from pathlib import Path

import pytest
from test_run_pipeline import FakeSeparation, run, song  # noqa: F401

from t2 import pipeline
from t2.detect import guitar_bass, strum_tempo
from t2.schema import io
from t2.schema.events import Note
from t2.transcribe.note_types import NoteResult

REAL_LOAD_ADAPTER = guitar_bass.load_adapter  # before conftest's autouse fake replaces it

NOTES = [
    Note(0.5, 0.5, lane=0),
    Note(1.0, 1.75, lane=2, kind="hopo", pitch=45),
    Note(1.0, 1.0, lane=4),
]


class FakeAdapter:
    def __init__(self, part: str, fail: Exception | None = None):
        self.part = part
        self.calls: list[dict] = []
        self.fail = fail

    def __call__(self, stem: Path, *, tempo_bpm, backend, device):
        assert stem.is_file() and stem.name.startswith(self.part)
        self.calls.append({"tempo_bpm": tempo_bpm, "backend": backend, "device": device})
        if self.fail:
            raise self.fail
        return NoteResult(
            list(NOTES),
            "cuda",
            700.0,
            0.3,
            warnings=["w"],
            dropped={"velocity": 3},
            settings={"x": 1},
        )


def fake_tempo(mix):
    return {
        "tempo_bpm": 133.0,
        "phase_offset_ms": 21.0,
        "tempo_events": [(0.0, 133.0), (30.5, 140.0)],
        "source": "fake",
    }


def wire(monkeypatch, guitar=None, bass=None):
    ads = {"guitar": guitar or FakeAdapter("guitar"), "bass": bass or FakeAdapter("bass")}
    monkeypatch.setattr(guitar_bass, "load_adapter", lambda part: ads[part])
    monkeypatch.setattr(strum_tempo, "compute_tempo", fake_tempo)
    return ads


def analysis(out):
    return json.loads((out / "analysis.json").read_text(encoding="utf-8"))


def test_guitar_and_bass_filled_and_valid(song, tmp_path, monkeypatch, capsys):  # noqa: F811
    ads = wire(monkeypatch)
    out = tmp_path / "out"
    assert run(song, out, monkeypatch, FakeSeparation(tmp_path / "sep")) == 0
    d = analysis(out)
    assert io.validate(d) == []
    for part in ("guitar", "bass"):
        f = d["parts"][part]
        assert f["status"] == "ok" and f["by"]["detector"] == f"strum.{part}"
        assert f["by"]["inputs"] == [f"stems.{part}"]
        assert f["by"]["settings"]["backend"] == "hybrid"
        assert f["by"]["settings"]["dropped"] == {"velocity": 3}
        assert f["by"]["settings"]["adapter"] == {"x": 1}
        notes = f["value"]["notes"]
        assert [n["lane"] for n in notes] == [0, 2, 4]
        assert notes[1]["kind"] == "hopo" and notes[1]["offset"] == 1.75
        assert ads[part].calls == [{"tempo_bpm": 133.0, "backend": "hybrid", "device": "auto"}]
    assert pipeline.all_stage_names()[-5:] == [
        "detect.drums",
        "detect.guitar",
        "detect.bass",
        "detect.vocals",
        "detect.keys",
    ]


def test_stems_come_from_the_adr007_models(song, tmp_path, monkeypatch, capsys):  # noqa: F811
    assert guitar_bass.PARTS["guitar"][2] == "separate.htdemucs_6s"
    assert guitar_bass.PARTS["bass"][2] == "separate.htdemucs_ft"
    stages = {s.name: s for s in pipeline.build_stages()}
    assert stages["detect.guitar"].deps == ("separate.htdemucs_6s", "detect.strum_tempo")
    assert stages["detect.bass"].deps == ("separate.htdemucs_ft", "detect.strum_tempo")
    assert stages["detect.drums"].deps == ("separate.htdemucs_ft", "detect.strum_tempo")
    assert stages["detect.strum_tempo"].deps == ("ingest",)


def test_tempo_stage_outputs(song, tmp_path, monkeypatch, capsys):  # noqa: F811
    wire(monkeypatch)
    out = tmp_path / "out"
    run(song, out, monkeypatch, FakeSeparation(tmp_path / "sep"))
    (entry,) = (out / ".cache" / "detect.strum_tempo").glob("*/manifest.json")
    o = json.loads(entry.read_text(encoding="utf-8"))["outputs"]
    assert set(o) == {"tempo_bpm", "phase_offset_ms", "tempo_events", "source"}
    assert o["tempo_events"] == [[0.0, 133.0], [30.5, 140.0]] and o["source"] == "fake"


def test_second_run_is_cached_and_tempo_computed_once(song, tmp_path, monkeypatch, capsys):  # noqa: F811
    ads = wire(monkeypatch)
    n = []
    monkeypatch.setattr(strum_tempo, "compute_tempo", lambda mix: n.append(1) or fake_tempo(mix))
    out = tmp_path / "out"
    fake = FakeSeparation(tmp_path / "sep")
    run(song, out, monkeypatch, fake)
    run(song, out, monkeypatch, fake)
    assert len(n) == 1
    assert len(ads["guitar"].calls) == 1 and len(ads["bass"].calls) == 1


def test_backend_is_a_setting_and_changes_the_cache_key(monkeypatch):
    monkeypatch.setenv("STRUM_GUITAR_BACKEND", "rule")
    monkeypatch.delenv("STRUM_BASS_BACKEND", raising=False)
    g = guitar_bass.part_stage("guitar")
    b = guitar_bass.part_stage("bass")
    assert g.settings["backend"] == "rule" and b.settings["backend"] == "hybrid"
    assert guitar_bass.part_stage("guitar", backend="hybrid").settings != g.settings


def test_backend_reaches_the_adapter(song, tmp_path, monkeypatch, capsys):  # noqa: F811
    monkeypatch.setenv("STRUM_BASS_BACKEND", "basicpitch")
    ads = wire(monkeypatch)
    run(song, tmp_path / "out", monkeypatch, FakeSeparation(tmp_path / "sep"))
    assert ads["bass"].calls[0]["backend"] == "basicpitch"
    assert ads["guitar"].calls[0]["backend"] == "hybrid"


def test_guitar_failure_is_isolated(song, tmp_path, monkeypatch, capsys):  # noqa: F811
    wire(monkeypatch, guitar=FakeAdapter("guitar", fail=RuntimeError("boom")))
    out = tmp_path / "out"
    assert run(song, out, monkeypatch, FakeSeparation(tmp_path / "sep")) == 0
    d = analysis(out)
    assert io.validate(d) == []
    g = d["parts"]["guitar"]
    assert g["status"] == "failed" and "boom" in g["error"] and g["remedy"]
    assert d["parts"]["bass"]["status"] == "ok" and d["parts"]["drums"]["status"] == "ok"
    assert all(s["status"] == "ok" for s in d["stems"].values())


def test_adapter_remedy_is_kept(song, tmp_path, monkeypatch, capsys):  # noqa: F811
    from t2.transcribe.strum_guitar import NoteTranscriptionError

    err = NoteTranscriptionError("checkpoints missing", remedy="run `t2 models fetch`")
    wire(monkeypatch, bass=FakeAdapter("bass", fail=err))
    out = tmp_path / "out"
    run(song, out, monkeypatch, FakeSeparation(tmp_path / "sep"))
    assert analysis(out)["parts"]["bass"]["remedy"] == "run `t2 models fetch`"


@pytest.mark.parametrize(("part", "model"), [("guitar", "htdemucs_6s"), ("bass", "htdemucs_ft")])
def test_skipped_when_its_separation_fails(part, model, song, tmp_path, monkeypatch, capsys):  # noqa: F811
    wire(monkeypatch)
    out = tmp_path / "out"
    run(song, out, monkeypatch, FakeSeparation(tmp_path / "sep", fail=(model,)))
    f = analysis(out)["parts"][part]
    assert f["status"] == "skipped" and f["value"] is None


def test_missing_adapter_module_remedy(monkeypatch):
    from t2.util.errors import StageError

    monkeypatch.setattr(guitar_bass, "ADAPTER_MODULE", "t2.transcribe._no_such_adapter")
    with pytest.raises(StageError) as e:
        REAL_LOAD_ADAPTER("guitar")
    assert "T11" in e.value.remedy
