"""Unit tests for `detect.keys` and the keys adapter's mapping (T12): fakes only, no model."""

import json
from pathlib import Path

import pytest
from test_run_pipeline import FakeSeparation, run, song  # noqa: F401

from t2.detect import keys as keys_detect
from t2.schema import io
from t2.schema.events import Note
from t2.transcribe import keys as keys_adapter
from t2.transcribe.note_types import NoteResult
from t2.util.errors import StageError

REAL_LOAD_ADAPTER = keys_detect.load_adapter  # before conftest's autouse fake replaces it

NOTES = [Note(0.5, 1.0, pitch=40, lane=0), Note(1.0, 2.0, pitch=72, lane=4, velocity=90)]


class FakeKeys:
    def __init__(self, detected=True, fail: Exception | None = None):
        self.detected = detected
        self.fail = fail
        self.calls: list[dict] = []

    def __call__(self, stem: Path, *, backend, guitar_stem, device):
        assert stem.is_file() and stem.name.startswith("keys")
        assert guitar_stem is not None and guitar_stem.name.startswith("guitar")
        self.calls.append({"backend": backend, "device": device})
        if self.fail:
            raise self.fail
        return NoteResult(
            list(NOTES),
            "cuda",
            900.0,
            0.4,
            warnings=["w"],
            settings={"presence": {"detected": self.detected, "confidence": 0.9}, "x": 1},
        )


def wire(monkeypatch, fake=None):
    ad = fake or FakeKeys()
    monkeypatch.setattr(keys_detect, "load_adapter", lambda: ad)
    return ad


def analysis(out):
    return json.loads((out / "analysis.json").read_text(encoding="utf-8"))


def go(song, tmp_path, monkeypatch):  # noqa: F811
    out = tmp_path / "out"
    assert run(song, out, monkeypatch, FakeSeparation(tmp_path / "sep")) == 0
    d = analysis(out)
    assert io.validate(d) == []
    return d


def test_keys_filled_and_valid(song, tmp_path, monkeypatch, capsys):  # noqa: F811
    ad = wire(monkeypatch)
    d = go(song, tmp_path, monkeypatch)
    k = d["parts"]["keys"]
    assert k["status"] == "ok" and k["by"]["detector"] == "v1.piano"
    assert k["by"]["inputs"] == ["stems.keys"]
    assert (
        k["by"]["settings"]["backend"] == "v1" and k["by"]["settings"]["keyboard_detected"] is True
    )
    assert [n["pitch"] for n in k["value"]["notes"]] == [40, 72]
    assert [n["lane"] for n in k["value"]["notes"]] == [0, 4]
    assert ad.calls == [{"backend": "v1", "device": "auto"}]
    assert not [r for r in d["review"] if r["target"] == "parts.keys"]


def test_no_keyboard_default_gate_keeps_notes_and_flags_the_song(
    song,  # noqa: F811
    tmp_path,
    monkeypatch,
    capsys,
):
    wire(monkeypatch, FakeKeys(detected=False))
    d = go(song, tmp_path, monkeypatch)
    k = d["parts"]["keys"]
    assert k["status"] == "ok" and len(k["value"]["notes"]) == 2
    assert "gated_out" not in k["by"]["settings"]
    (span,) = [r for r in d["review"] if r["target"] == "parts.keys"]
    assert span["flags"] == ["low_confidence"] and span["start"] == 0.0 and span["end"] > 0
    assert "kept (gate off)" in span["message"]


def test_strum_gate_withholds_notes(song, tmp_path, monkeypatch, capsys):  # noqa: F811
    monkeypatch.setenv("T2_KEYS_GATE", "strum")
    wire(monkeypatch, FakeKeys(detected=False))
    d = go(song, tmp_path, monkeypatch)
    k = d["parts"]["keys"]
    assert k["status"] == "ok" and k["value"]["notes"] == []
    assert "2 notes withheld" in k["by"]["settings"]["gated_out"]
    (span,) = [r for r in d["review"] if r["target"] == "parts.keys"]
    assert "withheld by the gate" in span["message"]


def test_undecided_presence_is_not_gated(song, tmp_path, monkeypatch, capsys):  # noqa: F811
    monkeypatch.setenv("T2_KEYS_GATE", "strum")
    wire(monkeypatch, FakeKeys(detected=None))  # the presence check itself failed
    d = go(song, tmp_path, monkeypatch)
    assert len(d["parts"]["keys"]["value"]["notes"]) == 2


def test_backend_and_gate_are_settings(monkeypatch):
    monkeypatch.setenv("T2_KEYS_BACKEND", "strum")
    s = keys_detect.keys_stage()
    assert s.settings["backend"] == "strum" and s.settings["detector"] == "strum.keys"
    assert keys_detect.keys_stage(backend="v1").settings != s.settings
    assert keys_detect.keys_stage(gate="strum").settings["gate"] == "strum"
    monkeypatch.setenv("T2_KEYS_GATE", "nonsense")
    assert keys_detect.current_gate() == "off"


def test_backend_reaches_the_adapter(song, tmp_path, monkeypatch, capsys):  # noqa: F811
    monkeypatch.setenv("T2_KEYS_BACKEND", "strum")
    ad = wire(monkeypatch)
    d = go(song, tmp_path, monkeypatch)
    assert ad.calls[0]["backend"] == "strum"
    assert d["parts"]["keys"]["by"]["detector"] == "strum.keys"


def test_keys_failure_is_isolated(song, tmp_path, monkeypatch, capsys):  # noqa: F811
    wire(monkeypatch, FakeKeys(fail=RuntimeError("piano boom")))
    d = go(song, tmp_path, monkeypatch)
    k = d["parts"]["keys"]
    assert k["status"] == "failed" and "piano boom" in k["error"] and k["remedy"]
    assert d["parts"]["vocals"]["status"] == "ok" and d["parts"]["guitar"]["status"] == "ok"
    assert not [r for r in d["review"] if r["target"] == "parts.keys"]


def test_skipped_when_keys_separation_fails(song, tmp_path, monkeypatch, capsys):  # noqa: F811
    wire(monkeypatch)
    out = tmp_path / "out"
    run(song, out, monkeypatch, FakeSeparation(tmp_path / "sep", fail=("htdemucs",)))
    assert analysis(out)["parts"]["keys"]["status"] == "skipped"


def test_missing_adapter_module_remedy(monkeypatch):
    monkeypatch.setattr(keys_detect, "ADAPTER_MODULE", "t2.transcribe._no_such_adapter")
    with pytest.raises(StageError) as e:
        REAL_LOAD_ADAPTER()
    assert "T12" in e.value.remedy


# -- adapter mapping -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("pitch", "lane"),
    [
        (21, 0),
        (47, 0),
        (48, 1),
        (53, 1),
        (54, 2),
        (59, 2),
        (60, 3),
        (65, 3),
        (66, 4),
        (108, 4),
        (120, 4),
    ],
)
def test_lane_of_follows_strums_ranges(pitch, lane):
    assert keys_adapter.lane_of(pitch) == lane


def test_notes_from_midi(tmp_path):
    import pretty_midi

    pm = pretty_midi.PrettyMIDI()
    piano = pretty_midi.Instrument(program=0)
    drums = pretty_midi.Instrument(program=0, is_drum=True)
    piano.notes += [pretty_midi.Note(100, 64, 2.0, 2.5), pretty_midi.Note(127, 50, 1.0, 1.4)]
    drums.notes += [pretty_midi.Note(100, 36, 0.0, 0.1)]
    piano.control_changes.append(pretty_midi.ControlChange(64, 127, 0.0))
    pm.instruments += [piano, drums]
    path = tmp_path / "k.mid"
    pm.write(str(path))
    notes = keys_adapter.notes_from_midi(path)
    assert [(n.pitch, n.lane, n.velocity) for n in notes] == [(50, 1, 127), (64, 3, 100)]
    assert notes[0].onset == pytest.approx(1.0, abs=0.01) and notes[0].offset > notes[0].onset
    assert all(n.confidence is None for n in notes)


def test_unknown_backend_is_refused(tmp_path):
    from t2.transcribe.strum_guitar import NoteTranscriptionError

    stem = tmp_path / "keys.flac"
    stem.write_bytes(b"x")
    with pytest.raises(NoteTranscriptionError) as e:
        keys_adapter.transcribe_keys(stem, backend="nope")
    assert "nope" in str(e.value) and e.value.remedy
