# Copied from piano-transcriber v1 (C:/Users/aaron/Projects/piano-transcriber @ bc9f954, tests/unit/test_piano.py).
# Changes: import paths
"""Tests for piano transcription to MIDI (T12). The Bytedance model is
mocked throughout — it needs a ~165MB checkpoint download on first real use,
which stays out of the fast unit tier; see test_piano_transcription.py for
the real, slow integration test."""

import sys
import types
from pathlib import Path

import numpy as np
import pretty_midi
import pytest

from t2.transcribe.piano_v1 import (
    MODEL_SAMPLE_RATE,
    TRANSCRIBERS,
    transcribe_piano,
)
from t2.util.errors import StageError


def _write_fake_midi(path: Path, *, with_pedal: bool) -> None:
    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=0)
    instrument.notes.append(pretty_midi.Note(velocity=80, pitch=60, start=0.0, end=1.0))
    if with_pedal:
        instrument.control_changes.append(pretty_midi.ControlChange(number=64, value=127, time=0.0))
        instrument.control_changes.append(pretty_midi.ControlChange(number=64, value=0, time=1.0))
    midi.instruments.append(instrument)
    midi.write(str(path))


class _FakeTranscriber:
    def __init__(self, device=None):
        self.device = device

    def transcribe(self, audio, midi_path):
        _write_fake_midi(Path(midi_path), with_pedal=True)


def patch_model(monkeypatch, transcriber_cls=_FakeTranscriber):
    monkeypatch.setitem(
        sys.modules,
        "piano_transcription_inference",
        types.SimpleNamespace(PianoTranscription=transcriber_cls),
    )


class TestTranscribePiano:
    def test_writes_a_valid_loadable_midi(self, tmp_path, monkeypatch):
        patch_model(monkeypatch)
        dest = tmp_path / "piano.mid"

        result = transcribe_piano(np.zeros(16000, dtype=np.float32), MODEL_SAMPLE_RATE, dest)

        assert result == dest
        loaded = pretty_midi.PrettyMIDI(str(dest))
        assert loaded.instruments[0].notes

    def test_resamples_when_input_rate_differs_from_the_model(self, tmp_path, monkeypatch):
        received = {}

        class RecordingTranscriber(_FakeTranscriber):
            def transcribe(self, audio, midi_path):
                received["length"] = len(audio)
                super().transcribe(audio, midi_path)

        patch_model(monkeypatch, RecordingTranscriber)

        transcribe_piano(np.zeros(44100, dtype=np.float32), 44100, tmp_path / "p.mid")

        assert abs(received["length"] - MODEL_SAMPLE_RATE) < 100

    def test_matching_sample_rate_is_not_resampled(self, tmp_path, monkeypatch):
        received = {}

        class RecordingTranscriber(_FakeTranscriber):
            def transcribe(self, audio, midi_path):
                received["length"] = len(audio)
                super().transcribe(audio, midi_path)

        patch_model(monkeypatch, RecordingTranscriber)

        transcribe_piano(np.zeros(20000, dtype=np.float32), MODEL_SAMPLE_RATE, tmp_path / "p.mid")

        assert received["length"] == 20000

    def test_keep_pedal_false_strips_sustain_control_changes(self, tmp_path, monkeypatch):
        patch_model(monkeypatch)
        dest = tmp_path / "piano.mid"

        transcribe_piano(
            np.zeros(16000, dtype=np.float32), MODEL_SAMPLE_RATE, dest, keep_pedal=False
        )

        loaded = pretty_midi.PrettyMIDI(str(dest))
        assert all(cc.number != 64 for inst in loaded.instruments for cc in inst.control_changes)
        assert loaded.instruments[0].notes  # notes survive pedal stripping

    def test_keep_pedal_true_retains_sustain_control_changes(self, tmp_path, monkeypatch):
        patch_model(monkeypatch)
        dest = tmp_path / "piano.mid"

        transcribe_piano(
            np.zeros(16000, dtype=np.float32), MODEL_SAMPLE_RATE, dest, keep_pedal=True
        )

        loaded = pretty_midi.PrettyMIDI(str(dest))
        assert any(cc.number == 64 for inst in loaded.instruments for cc in inst.control_changes)

    def test_creates_missing_parent_directories(self, tmp_path, monkeypatch):
        patch_model(monkeypatch)
        dest = tmp_path / "nested" / "piano.mid"

        transcribe_piano(np.zeros(16000, dtype=np.float32), MODEL_SAMPLE_RATE, dest)

        assert dest.exists()

    def test_transcription_failure_raises_stage_error(self, tmp_path, monkeypatch):
        class FailingTranscriber:
            def __init__(self, device=None):
                pass

            def transcribe(self, audio, midi_path):
                raise RuntimeError("checkpoint missing")

        patch_model(monkeypatch, FailingTranscriber)

        with pytest.raises(StageError):
            transcribe_piano(
                np.zeros(16000, dtype=np.float32), MODEL_SAMPLE_RATE, tmp_path / "p.mid"
            )

    def test_missing_dependency_raises_stage_error(self, monkeypatch, tmp_path):
        monkeypatch.setitem(sys.modules, "piano_transcription_inference", None)

        with pytest.raises(StageError):
            transcribe_piano(
                np.zeros(16000, dtype=np.float32), MODEL_SAMPLE_RATE, tmp_path / "p.mid"
            )


class TestChoosingATranscriber:
    """`--transcriber` selects the model (ADR-010). Transkun stays a trial:
    it is an extra, not a default, and the default must not move without
    harness evidence on this project's own engraved output."""

    def test_the_default_is_still_bytedance(self, tmp_path, monkeypatch):
        """A trial that quietly becomes the default is not a trial."""
        seen = {}

        class RecordingTranscriber(_FakeTranscriber):
            def transcribe(self, audio, midi_path):
                seen["ran"] = True
                _write_fake_midi(Path(midi_path), with_pedal=True)

        patch_model(monkeypatch, RecordingTranscriber)

        transcribe_piano(
            np.zeros(16000, dtype=np.float32), MODEL_SAMPLE_RATE, tmp_path / "piano.mid"
        )

        assert seen.get("ran"), "the ByteDance backend should run without --transcriber"

    def test_an_unknown_transcriber_is_rejected_by_name(self, tmp_path, monkeypatch):
        """Before any model loads, so the error is about the flag rather than
        about a 56 MB checkpoint."""
        patch_model(monkeypatch)

        with pytest.raises(StageError) as excinfo:
            transcribe_piano(
                np.zeros(16000, dtype=np.float32),
                MODEL_SAMPLE_RATE,
                tmp_path / "piano.mid",
                transcriber="whisper",
            )

        assert "whisper" in str(excinfo.value)

    def test_both_names_in_transcribers_are_accepted(self):
        assert TRANSCRIBERS == ("bytedance", "transkun")

    def test_transkun_missing_names_the_extra_that_installs_it(self, tmp_path, monkeypatch):
        """The remedy has to be actionable: `uv sync` alone does not install
        an extra, and the base install deliberately does not carry it."""
        import builtins

        real_import = builtins.__import__

        def refuse_transkun(name, *args, **kwargs):
            if name.startswith("transkun"):
                raise ImportError("no transkun here")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", refuse_transkun)

        with pytest.raises(StageError) as excinfo:
            transcribe_piano(
                np.zeros(16000, dtype=np.float32),
                MODEL_SAMPLE_RATE,
                tmp_path / "piano.mid",
                transcriber="transkun",
            )

        assert "--extra transkun" in str(excinfo.value)
