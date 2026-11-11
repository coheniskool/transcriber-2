"""Shared unit-test fixtures.

Every unit test that calls `t2 run` gets fake detector stages, so no unit test loads STRUM, beat-this or
any model (they are slow, hold the shared GPU lock, and print to stdout). A test that checks a detector
stage overrides these with its own `monkeypatch.setattr` (the later patch wins).
"""

import pytest

from t2.jobs import Stage


@pytest.fixture(autouse=True)
def fake_drums(monkeypatch):
    """T10b: `detect.drums` runs in every `t2 run`; give it an empty-handed fake adapter."""
    from t2.detect import drums
    from t2.transcribe.drum_types import DrumResult

    monkeypatch.setattr(drums, "drum_tempo", lambda stem, mix: (120.0, 0.0, "fake"))
    monkeypatch.setattr(
        drums, "load_adapter", lambda: lambda stem, **kw: DrumResult([], "cpu", None, 0.0)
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
