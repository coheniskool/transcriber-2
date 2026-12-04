"""Unit tests for the `detect.drums` stage (T10b): fake adapter, no GPU."""

import json
from pathlib import Path

import pytest
from test_run_pipeline import FakeSeparation, lines, run, song  # noqa: F401

from t2 import pipeline
from t2.detect import drums as drums_mod
from t2.detect import strum_tempo
from t2.schema import io
from t2.schema.events import DrumHit, NoteFlag
from t2.transcribe.drum_types import DrumResult

REAL_LOAD_ADAPTER = drums_mod.load_adapter  # before conftest's autouse fake replaces it

HITS = [
    DrumHit(0.5, 0, 100, 0.9),
    DrumHit(1.0, 1, 90, 0.8, flags=(NoteFlag.ACCENT,)),
    DrumHit(1.5, 2, None, None, cymbal=True),
]


class FakeAdapter:
    def __init__(self, fail: Exception | None = None):
        self.calls: list[dict] = []
        self.fail = fail

    def __call__(self, stem: Path, *, tempo_bpm, phase_offset_ms, device):
        assert stem.is_file() and stem.name.startswith("drums")
        self.calls.append(
            {"tempo_bpm": tempo_bpm, "phase_offset_ms": phase_offset_ms, "device": device}
        )
        if self.fail:
            raise self.fail
        return DrumResult(list(HITS), "cuda", 2500.0, 0.2)


def test_stage_version_and_strum_time_in_record():
    assert drums_mod.STAGE_VERSION == "5"
    hits = [DrumHit(0.49, 0, confidence=0.9), DrumHit(1.0, 1)]
    out = drums_mod.hits_with_strum_time(hits, [0.5, 1.0])
    assert [d["time"] for d in out] == [0.49, 1.0]
    assert [d["strum_time"] for d in out] == [0.5, 1.0]
    assert drums_mod.hits_with_strum_time(hits, []) == [drums_mod.hit_to_dict(h) for h in hits]


def test_old_v4_hits_still_load_and_strum_time_is_not_a_drumhit_field():
    old = {"time": 0.5, "lane": 0, "flags": []}
    assert drums_mod.hit_from_dict(old).time == 0.5
    h = drums_mod.hit_from_dict({**old, "time": 0.49, "strum_time": 0.5})
    assert h.time == 0.49 and not hasattr(h, "strum_time")


def test_drums_field_exposes_stats_and_loads_v4_record():
    from t2.jobs import StageRecord

    base = {
        "tempo_bpm": 120.0,
        "phase_offset_ms": 0.0,
        "tempo_source": "x",
        "hits": [{"time": 0.5, "lane": 0, "flags": []}],
    }
    rec = StageRecord(stage="detect.drums", key="k", status="ok", outputs=base)
    assert drums_mod.drums_field(rec).value.hits[0].time == 0.5
    stats = {"hits": 1, "rule_added": 0, "rule_added_share": 0.0}
    rec5 = StageRecord(
        stage="detect.drums", key="k", status="ok", outputs={**base, "drum_stats": stats}
    )
    assert drums_mod.drums_field(rec5).by.settings["drum_stats"] == stats


def fake_tempo(mix):
    return {"tempo_bpm": 120.0, "phase_offset_ms": 12.5, "tempo_events": [], "source": "fake"}


def wire(monkeypatch, adapter):
    monkeypatch.setattr(drums_mod, "load_adapter", lambda: adapter)
    monkeypatch.setattr(strum_tempo, "compute_tempo", fake_tempo)


def analysis(out):
    return json.loads((out / "analysis.json").read_text(encoding="utf-8"))


def test_drums_filled_and_valid(song, tmp_path, monkeypatch, capsys):  # noqa: F811
    ad = FakeAdapter()
    wire(monkeypatch, ad)
    out = tmp_path / "out"
    assert run(song, out, monkeypatch, FakeSeparation(tmp_path / "sep")) == 0
    d = analysis(out)
    assert io.validate(d) == []
    f = d["parts"]["drums"]
    assert f["status"] == "ok" and f["by"]["detector"] == "strum.drums"
    assert f["by"]["settings"]["tempo_source"] == "fake"
    assert len(f["value"]["hits"]) == 3
    assert f["value"]["hits"][1]["flags"] == ["accent"]
    assert ad.calls == [{"tempo_bpm": 120.0, "phase_offset_ms": 12.5, "device": "auto"}]
    assert d["run"]["peak_vram_mb"] >= 2500.0
    assert "detect.drums" in pipeline.all_stage_names()
    assert f["value"]["hits"][2]["cymbal"] is True


def test_second_run_is_cached(song, tmp_path, monkeypatch, capsys):  # noqa: F811
    ad = FakeAdapter()
    wire(monkeypatch, ad)
    out = tmp_path / "out"
    fake = FakeSeparation(tmp_path / "sep")
    run(song, out, monkeypatch, fake)
    run(song, out, monkeypatch, fake)
    assert len(ad.calls) == 1
    assert analysis(out)["parts"]["drums"]["status"] == "ok"


def test_adapter_failure_isolated(song, tmp_path, monkeypatch, capsys):  # noqa: F811
    wire(monkeypatch, FakeAdapter(fail=RuntimeError("boom")))
    out = tmp_path / "out"
    assert run(song, out, monkeypatch, FakeSeparation(tmp_path / "sep")) == 0
    d = analysis(out)
    assert io.validate(d) == []
    f = d["parts"]["drums"]
    assert f["status"] == "failed" and "boom" in f["error"] and f["remedy"]
    assert all(s["status"] == "ok" for s in d["stems"].values())
    assert {s["stage"]: s["status"] for s in d["run"]["stages"]}["detect.drums"] == "failed"


def test_tempo_stage_failure_skips_drums_and_keeps_stems(song, tmp_path, monkeypatch, capsys):  # noqa: F811
    # detect.strum_tempo fails -> the stages that need it are skipped, the stems stay ok (AC7).
    def no_tempo(mix):
        raise NotImplementedError("no tempo")

    monkeypatch.setattr(strum_tempo, "compute_tempo", no_tempo)
    monkeypatch.setattr(drums_mod, "load_adapter", lambda: FakeAdapter())
    out = tmp_path / "out"
    assert run(song, out, monkeypatch, FakeSeparation(tmp_path / "sep")) == 0
    d = analysis(out)
    assert d["parts"]["drums"]["status"] == "skipped"
    stages = {s["stage"]: s for s in d["run"]["stages"]}
    assert (
        stages["detect.strum_tempo"]["status"] == "failed"
        and stages["detect.strum_tempo"]["remedy"]
    )
    assert all(s["status"] == "ok" for s in d["stems"].values())


def test_injected_tempo_replaces_the_stage_output(tmp_path):
    from t2.jobs import StageContext

    dep = tmp_path / "dep"
    dep.mkdir()
    (dep / "drums.flac").write_bytes(b"x")
    ad = FakeAdapter()
    stage = drums_mod.drums_stage(adapter=ad, tempo=lambda stem, mix: (99.0, 1.0, "injected"))
    ctx = StageContext(tmp_path / "a.wav", "h", tmp_path, dep_dirs={drums_mod.UPSTREAM: dep})
    out = stage.run(ctx, {drums_mod.UPSTREAM: {"stems": {"drums": {"file": "drums.flac"}}}})
    assert out["tempo_bpm"] == 99.0 and out["tempo_source"] == "injected"
    assert strum_tempo.STAGE_NAME in stage.deps


def test_missing_adapter_module_remedy(monkeypatch):
    monkeypatch.setattr(drums_mod, "ADAPTER_MODULE", "t2.transcribe._no_such_adapter")
    from t2.util.errors import StageError

    with pytest.raises(StageError) as e:
        REAL_LOAD_ADAPTER()
    assert e.value.remedy == "STRUM drum adapter not installed (T10a)"


def test_drums_skipped_when_separation_fails(song, tmp_path, monkeypatch, capsys):  # noqa: F811
    wire(monkeypatch, FakeAdapter())
    out = tmp_path / "out"
    run(song, out, monkeypatch, FakeSeparation(tmp_path / "sep", fail=("htdemucs_ft",)))
    f = analysis(out)["parts"]["drums"]
    assert f["status"] == "skipped" and f["value"] is None
