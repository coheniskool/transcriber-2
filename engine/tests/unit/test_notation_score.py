# Copied from piano-transcriber v1 (C:/Users/aaron/Projects/piano-transcriber @ 53bfcc8, tests/unit/test_score.py).
# Changes: import paths (piano_transcriber -> t2). Roundtrip-path tests dropped with that path.
"""Tests for score assembly (v1 T19): the direct path. `render` (MuseScore) is stubbed."""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pretty_midi
import pytest

from t2.notation import score as score_module
from t2.notation.score import build_score
from t2.util.errors import StageError


def _make_piano_midi(tmp_path: Path, notes=None) -> Path:
    if notes is None:
        notes = [(60, 0.0, 1.0), (64, 1.0, 2.0), (48, 0.0, 2.0)]
    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=0)
    for pitch, start, end in notes:
        instrument.notes.append(pretty_midi.Note(velocity=80, pitch=pitch, start=start, end=end))
    midi.instruments.append(instrument)
    path = tmp_path / "piano.mid"
    midi.write(str(path))
    return path


BEATS = np.array([0.0, 1.0, 2.0, 3.0, 4.0])


class TestBuildScoreDirect:
    """ADR-006's default path: no MIDI hop, MuseScore renders only."""

    def _render_to_pdf_only(self, calls):
        def stub(source, dest, **kwargs):
            calls.append((Path(source).suffix, Path(dest).suffix))
            Path(dest).parent.mkdir(parents=True, exist_ok=True)
            Path(dest).write_bytes(b"fake pdf")
            return Path(dest)

        return stub

    def test_writes_a_real_grand_staff_musicxml(self, tmp_path, monkeypatch):
        calls = []
        monkeypatch.setattr(score_module, "render", self._render_to_pdf_only(calls))
        midi_path = _make_piano_midi(tmp_path)

        result = build_score(midi_path, BEATS, key="C", output_dir=tmp_path / "out")

        assert result.score_path == "direct"
        assert result.musicxml_path.exists()
        root = ET.parse(str(result.musicxml_path)).getroot()
        assert len(root.findall("part")) == 1
        assert {e.text for e in root.findall(".//staff")} == {"1", "2"}

    def test_musescore_is_only_asked_to_render(self, tmp_path, monkeypatch):
        """ADR-006: `mscore -o score.pdf score.musicxml`, and nothing else.
        A second call, or a `.mid` source, means the importer is back."""
        calls = []
        monkeypatch.setattr(score_module, "render", self._render_to_pdf_only(calls))
        midi_path = _make_piano_midi(tmp_path)

        build_score(midi_path, BEATS, key="C", output_dir=tmp_path / "out")

        assert calls == [(".musicxml", ".pdf")]

    def test_no_intermediate_midi_is_written(self, tmp_path, monkeypatch):
        calls = []
        monkeypatch.setattr(score_module, "render", self._render_to_pdf_only(calls))
        midi_path = _make_piano_midi(tmp_path)

        build_score(midi_path, BEATS, key="C", output_dir=tmp_path / "out")

        assert not (tmp_path / "out" / ".cache" / "score-hands.mid").exists()

    def test_unpacks_as_a_pair_for_v2_callers(self, tmp_path, monkeypatch):
        calls = []
        monkeypatch.setattr(score_module, "render", self._render_to_pdf_only(calls))
        midi_path = _make_piano_midi(tmp_path)

        musicxml_path, pdf_path = build_score(
            midi_path, BEATS, key="C", output_dir=tmp_path / "out"
        )

        assert musicxml_path == tmp_path / "out" / "score.musicxml"
        assert pdf_path == tmp_path / "out" / "score.pdf"

    def test_raises_on_a_silent_midi(self, tmp_path):
        empty_midi = _make_piano_midi(tmp_path, notes=[])

        with pytest.raises(StageError, match="No notes"):
            build_score(empty_midi, BEATS, key="C", output_dir=tmp_path / "out")
