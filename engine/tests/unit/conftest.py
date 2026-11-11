"""Shared unit-test fixtures.

Every unit test that calls `t2 run` gets fake detector stages, so no unit test loads STRUM, beat-this or
any model (they are slow, hold the shared GPU lock, and print to stdout). A test that checks a detector
stage overrides these with its own `monkeypatch.setattr` (the later patch wins).
"""

import pytest


@pytest.fixture(autouse=True)
def fake_drums(monkeypatch):
    """T10b: `detect.drums` runs in every `t2 run`; give it an empty-handed fake adapter."""
    from t2.detect import drums
    from t2.transcribe.drum_types import DrumResult

    monkeypatch.setattr(drums, "drum_tempo", lambda stem, mix: (120.0, 0.0, "fake"))
    monkeypatch.setattr(
        drums, "load_adapter", lambda: lambda stem, **kw: DrumResult([], "cpu", None, 0.0)
    )
