"""T16: `analysis.json` -> the piano outputs. MuseScore (`render`) is stubbed."""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from t2.notation import leadsheet, piano, score
from t2.notation.melody import MelodyNote
from t2.schema.analysis import (
    AnalysisFile,
    Chord,
    Detected,
    Key,
    Provenance,
    RunInfo,
    SongAnalysis,
    Source,
)
from t2.schema.events import Beat, Note, TempoMap, TimeSignature, Track
from t2.util.errors import StageError


def _ok(value):
    return Detected(by=Provenance(detector="test"), status="ok", value=value)


def _pending():
    return Detected(by=Provenance(detector="test"))


def _analysis(notes: list[Note]) -> AnalysisFile:
    # 120 bpm, 4/4; the first beat is a pickup, so the first downbeat is beat 1.
    beats = [Beat(time=0.25 + 0.5 * i, downbeat=i % 4 == 1) for i in range(16)]
    tempo = TempoMap(beats=beats, time_signatures=[TimeSignature(0.0, 4, 4)])
    return AnalysisFile(
        source=Source(
            kind="file", uri="x.wav", audio_sha256="0" * 64, duration=8.5, sample_rate=44100,
            channels=2, title="Test",
        ),
        song=SongAnalysis(
            tuning=_pending(),
            tempo=_ok(tempo),
            key=_ok(Key(tonic="C", mode="major")),
            chords=_ok([Chord(start=0.0, end=4.0, root="C", quality="maj")]),
            sections=_pending(),
            lyrics=_pending(),
        ),
        run=RunInfo(engine_version="0", created_at="2026-01-01T00:00:00+00:00", device="cpu",
                    seconds=0.0),
        parts={"keys": _ok(Track(part="keys", notes=notes))},
    )  # fmt: skip


def _notes() -> list[Note]:
    return [
        Note(onset=0.75 + 0.5 * i, offset=1.2 + 0.5 * i, pitch=60 + i, velocity=None)
        for i in range(8)
    ] + [Note(onset=0.75, offset=2.75, pitch=40)]


def _stub_render(source, dest, **kwargs):
    Path(dest).write_bytes(b"pdf")
    return Path(dest)


def test_writes_every_piano_output(tmp_path, monkeypatch):
    monkeypatch.setattr(score, "render", _stub_render)
    monkeypatch.setattr(leadsheet, "render", _stub_render)

    result = piano.render_piano(_analysis(_notes()), tmp_path)

    assert result.skipped == {}
    assert {p.name for p in result.written} == {
        "piano.mid", "piano-roll.png", "score.musicxml", "score.pdf", "lead-sheet.musicxml",
        "lead-sheet.pdf", "chords.md", "chords.json", "lint.json",
    }  # fmt: skip
    assert all((tmp_path / p.name).stat().st_size > 0 for p in result.written)
    assert result.lint["staff_parts"] == 1
    assert result.lint["spurious_tuplets"] == 0


def test_missing_musescore_keeps_the_musicxml_and_lint(tmp_path, monkeypatch):
    monkeypatch.setattr("t2.notation.render.find_musescore", lambda: None)

    result = piano.render_piano(_analysis(_notes()), tmp_path)

    assert set(result.skipped) == {"score", "lead"}
    assert (tmp_path / "score.musicxml").exists()
    assert result.lint


def test_beat_grid_starts_on_a_barline():
    tempo = _analysis([]).song.tempo.value

    beats, downbeats = piano.beat_grid(tempo, 0.0, 4)

    first_down = int(np.flatnonzero(np.isclose(beats, downbeats[0]))[0])
    assert beats[0] <= 0.0
    assert first_down % 4 == 0
    assert np.allclose(np.diff(beats), 0.5)


def test_meter_is_the_one_held_longest():
    tempo = TempoMap(time_signatures=[TimeSignature(0.0, 2, 4), TimeSignature(1.0, 3, 4)])

    assert piano.time_signature(tempo, 10.0) == (3, 4)


def test_stray_vocal_notes_do_not_take_over_the_melody():
    analysis = _analysis(_notes())
    stray = [Note(onset=1.0, offset=1.2, pitch=67)]
    analysis.parts["vocals"] = _ok(Track(part="vocals", notes=stray))

    assert piano._melody_source(analysis, _notes())[0] == "keys"


def test_overlapping_lead_sheet_notes_stay_in_voices_musescore_draws(tmp_path, monkeypatch):
    monkeypatch.setattr(leadsheet, "render", _stub_render)
    melody = [MelodyNote(0.0, 2.0, 72, 1.0), MelodyNote(0.5, 1.0, 74, 1.0)]

    path, _ = leadsheet.build_leadsheet(melody, [], np.arange(0.0, 8.0, 0.5), "C", tmp_path)

    voices = {n.findtext("voice") for n in ET.parse(path).getroot().iter("note")}
    assert voices
    assert "0" not in voices


@pytest.mark.parametrize("missing", ["keys", "tempo"])
def test_a_missing_field_is_an_error(tmp_path, missing):
    analysis = _analysis(_notes())
    if missing == "keys":
        del analysis.parts["keys"]
    else:
        analysis.song.tempo = _pending()

    with pytest.raises(StageError, match=missing):
        piano.render_piano(analysis, tmp_path)
