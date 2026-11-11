"""Unit tests for the T9 song-level stages: fields filled, failures isolated (F2.2, AC7)."""

import numpy as np
import pytest
import soundfile as sf

from t2 import pipeline
from t2.detect import song as sd
from t2.detect.rhythm import RhythmAnalysis
from t2.jobs import Stage, run_stages
from t2.schema import io
from t2.util.errors import StageError

REAL_SONG_STAGES = sd.song_stages  # before conftest's autouse fake replaces it

SR = 22050
# C major, F major, G major, C major: 2 s each
PROGRESSION = [(60, 64, 67), (65, 69, 72), (67, 71, 74), (60, 64, 67)]


def _chord_audio() -> np.ndarray:
    t = np.arange(SR * 2) / SR
    parts = []
    for notes in PROGRESSION:
        y = sum(np.sin(2 * np.pi * 440 * 2 ** ((n - 69) / 12) * t) for n in notes)
        parts.append(y / len(notes))
    return (0.5 * np.concatenate(parts)).astype(np.float32)


@pytest.fixture
def wav(tmp_path):
    p = tmp_path / "chords.wav"
    sf.write(str(p), _chord_audio(), SR)
    return p


def fake_rhythm(audio, sr, **_kw):
    beats = np.arange(0.0, len(audio) / sr, 0.5)
    return RhythmAnalysis(
        beats=beats,
        downbeats=beats[::4],
        tempo=120.0,
        time_signature=(4, 4),
        confidence=0.9,
        source="beat-this",
        beat_confidences=np.full(len(beats), 0.8),
        downbeat_confidences=np.full(len(beats[::4]), 0.7),
    )


def fake_tuning(_a, _sr):
    from t2.detect.tuning import TuningEstimate

    return TuningEstimate(reference_hz=441.0, cents=3.9, method="fake")


@pytest.fixture
def patched(monkeypatch):
    monkeypatch.setattr(sd.rhythm, "detect_rhythm", fake_rhythm)
    monkeypatch.setattr(sd.tuning, "estimate_tuning", fake_tuning)
    monkeypatch.setattr(sd, "_cuda_available", lambda: False)


def ingest() -> Stage:
    return Stage("ingest", "1", lambda _c, _i: {})


def run(wav, tmp_path):
    return run_stages([ingest(), *REAL_SONG_STAGES()], wav, tmp_path / "c", emit_done=False)


def test_stages_fill_tuning_key_chords_and_rhythm(wav, tmp_path, patched, capsys):
    rec = run(wav, tmp_path)
    assert [r.status for r in rec.stages] == ["ok"] * 5
    assert rec.get("detect.tuning").outputs["cents"] == 3.9
    k = rec.get("detect.key").outputs
    assert (k["tonic"], k["mode"]) == ("C", "major")
    chords = rec.get("detect.chords").outputs["chords"]
    assert chords[0]["root"] == "C" and chords[0]["quality"] == "maj"
    assert {c["root"] for c in chords} >= {"C", "F", "G"}
    rh = rec.get("detect.rhythm").outputs
    assert rh["bpm"] > 0 and rh["n_beats"] == len(rh["beats"]) and rh["n_downbeats"] > 0
    assert rh["beats"][0]["downbeat"] is True
    beats = sd.beats_from_outputs(rh)
    assert beats[0].downbeat and beats[1].time == pytest.approx(0.5)


def test_second_run_is_all_cache_hits(wav, tmp_path, patched, capsys):
    run(wav, tmp_path)
    assert all(r.hit for r in run(wav, tmp_path).stages)


def test_failing_detector_is_recorded_and_others_finish(
    wav, tmp_path, patched, monkeypatch, capsys
):
    def boom(_a, _sr):
        raise StageError("tuning", "vamp module not importable", remedy="install vamp")

    monkeypatch.setattr(sd.tuning, "estimate_tuning", boom)
    rec = run(wav, tmp_path)
    by = {r.stage: r for r in rec.stages}
    assert by["detect.tuning"].status == "failed"
    assert "vamp" in by["detect.tuning"].error and by["detect.tuning"].remedy == "install vamp"
    assert all(by[n].status == "ok" for n in ("detect.key", "detect.rhythm", "detect.chords"))


def test_unexpected_exception_becomes_a_failed_stage_with_remedy(
    wav, tmp_path, patched, monkeypatch, capsys
):
    monkeypatch.setattr(sd.key, "detect_key", lambda *_a: 1 / 0)
    rec = run(wav, tmp_path)
    key = rec.get("detect.key")
    assert key.status == "failed" and "ZeroDivisionError" in key.error and key.remedy
    assert rec.get("detect.chords").status == "ok"


def test_rhythm_failure_skips_chords_only(wav, tmp_path, patched, monkeypatch, capsys):
    def boom(*_a, **_k):
        raise RuntimeError("checkpoint missing")

    monkeypatch.setattr(sd.rhythm, "detect_rhythm", boom)
    rec = run(wav, tmp_path)
    by = {r.stage: r.status for r in rec.stages}
    assert by == {
        "ingest": "ok",
        "detect.tuning": "ok",
        "detect.key": "ok",
        "detect.rhythm": "failed",
        "detect.chords": "skipped",
    }


def test_assembled_file_validates_with_ok_and_failed_fields(wav, tmp_path, patched, monkeypatch):
    monkeypatch.setattr(sd.key, "detect_key", lambda *_a: 1 / 0)
    rec = run(wav, tmp_path)
    ing = {"audio_sha256": rec.audio_hash, "duration": 8.0, "sample_rate": SR, "channels": 1}
    ing["ext"] = ".wav"
    af = pipeline.assemble("x.wav", rec, ing, seconds=1.0, source_path="source.wav")
    s = af.song
    assert s.tuning.status == "ok" and s.tuning.value.cents == 3.9
    assert s.key.status == "failed" and s.key.value is None and s.key.remedy
    assert s.chords.status == "ok" and s.chords.value[0].root == "C"
    assert s.tempo.status == "pending" and s.tempo.by.detector == "strum.tempo"
    assert io.validate(io.to_dict(af)) == []


def test_quality_names_follow_the_schema_vocabulary(wav, tmp_path, patched):
    qualities = {c["quality"] for c in run(wav, tmp_path).get("detect.chords").outputs["chords"]}
    assert "dom7" not in qualities and "N" not in qualities
