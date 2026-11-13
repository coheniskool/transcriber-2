"""Shared unit-test fixtures.

Every unit test that calls `t2 run` gets fake detector stages, so no unit test loads STRUM, beat-this or
any model (they are slow, hold the shared GPU lock, and print to stdout). A test that checks a detector
stage overrides these with its own `monkeypatch.setattr` (the later patch wins).
"""

from types import SimpleNamespace

import pytest

from t2.jobs import Stage
from t2.schema.events import Section


@pytest.fixture(autouse=True)
def fake_drums(monkeypatch):
    """T10b/T11/T12: the STRUM stages (`detect.strum_tempo`, `detect.drums`, `detect.guitar`,
    `detect.bass`, `detect.vocals`, `detect.keys`, `detect.sections`) run in every `t2 run`; give them a fake tempo and empty-handed adapters."""
    from t2.detect import drums, guitar_bass, strum_tempo, tempo_map
    from t2.transcribe.drum_types import DrumResult
    from t2.transcribe.note_types import NoteResult

    fake_tempo = {"tempo_bpm": 120.0, "phase_offset_ms": 0.0, "tempo_events": [], "source": "fake"}
    monkeypatch.setattr(strum_tempo, "compute_tempo", lambda mix: fake_tempo)
    monkeypatch.setattr(
        tempo_map,
        "load_sections_adapter",
        lambda: (
            lambda mix, **kw: SimpleNamespace(
                sections=[Section(0.0, "Intro", 1.0)], seconds=0.0, warnings=[], settings={}
            )
        ),
    )
    monkeypatch.setattr(
        drums, "load_adapter", lambda: lambda stem, **kw: DrumResult([], "cpu", None, 0.0)
    )
    monkeypatch.setattr(
        guitar_bass,
        "load_adapter",
        lambda part: lambda stem, **kw: NoteResult([], "cpu", None, 0.0),
    )
    # T12: vocals and keys. The LRCLIB call is replaced too, so no unit test can reach the network.
    from t2.detect import keys as keys_detect
    from t2.detect import vocals as vocals_detect
    from t2.online import lrclib
    from t2.transcribe.vocal_types import VocalResult

    monkeypatch.setattr(lrclib, "http_fetch", lambda url, headers, timeout: None)
    monkeypatch.setattr(
        vocals_detect, "load_adapter", lambda: lambda stem, **kw: VocalResult(device_used="cpu")
    )
    monkeypatch.setattr(
        keys_detect,
        "load_adapter",
        lambda: (
            lambda stem, **kw: NoteResult(
                [], "cpu", None, 0.0, settings={"presence": {"detected": True}}
            )
        ),
    )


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
    """T9: the four song stages run in every `t2 run`; replace them with canned outputs."""
    from t2 import pipeline

    monkeypatch.setattr(pipeline.song_detect, "song_stages", fake_song_stages)
