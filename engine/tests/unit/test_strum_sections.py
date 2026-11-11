"""T13b: STRUM sections adapter mapping and failure handling (no STRUM run, no audio decode)."""

from types import SimpleNamespace

import pytest

from t2.transcribe import strum_sections as ss


def _s(name, a, b):
    return SimpleNamespace(name=name, start_time=a, end_time=b)


def _wav(tmp_path):
    f = tmp_path / "a.wav"
    f.write_bytes(b"x")
    return f


def test_maps_contiguous_sections_and_keeps_labels():
    out, dropped = ss.map_sections([_s("Intro", 0, 10), _s("Verse", 10, 40), _s("Verse 2", 40, 70)], 70.4)
    assert dropped == {}
    assert [(x.name, x.start, x.end) for x in out] == [
        ("Intro", 0.0, 10.0),
        ("Verse", 10.0, 40.0),
        ("Verse 2", 40.0, 70.4),
    ]
    assert all(x.confidence is None and x.tick is None for x in out)


def test_empty_sections_are_dropped_and_gap_closed():
    out, dropped = ss.map_sections([_s("Intro", 0, 8), _s("Verse", 8, 8), _s("Chorus", 8, 30)], None)
    assert dropped == {"empty": 1}
    assert [(x.name, x.start, x.end) for x in out] == [("Intro", 0.0, 8.0), ("Chorus", 8.0, 30.0)]


def test_unsorted_input_is_sorted():
    out, _ = ss.map_sections([_s("B", 20, 30), _s("A", 0, 20)], 30)
    assert [x.name for x in out] == ["A", "B"]


def test_missing_file_raises_with_remedy(tmp_path):
    with pytest.raises(ss.SectionDetectionError) as e:
        ss.detect_sections(tmp_path / "nope.opus", tempo_bpm=120)
    assert e.value.remedy


def test_bad_tempo_raises(tmp_path):
    with pytest.raises(ss.SectionDetectionError):
        ss.detect_sections(_wav(tmp_path), tempo_bpm=0)


def test_detect_uses_enhancer_and_reports(tmp_path, monkeypatch):
    seen = {}

    class Fake:
        def detect_song_sections(self, path):
            seen["path"] = path
            return [_s("Intro", 0, 12), _s("Verse", 12, 60)]

    def load(bpm):
        seen["bpm"] = bpm
        return Fake()

    monkeypatch.setattr(ss, "_load_enhancer", load)
    r = ss.detect_sections(_wav(tmp_path), tempo_bpm=128.0, phase_offset_ms=33.0)
    assert seen["bpm"] == 128.0
    assert [x.name for x in r.sections] == ["Intro", "Verse"]
    assert r.sections[-1].end == 60.0  # fake file has no readable duration: STRUM's end is kept
    assert r.device_used == "cpu" and r.peak_vram_mb is None
    assert r.settings["phase_used"] is False and r.settings["phase_offset_ms"] == 33.0


def test_strum_exception_becomes_typed_error(tmp_path, monkeypatch):
    class Boom:
        def detect_song_sections(self, path):
            raise ValueError("decode failed")

    monkeypatch.setattr(ss, "_load_enhancer", lambda bpm: Boom())
    with pytest.raises(ss.SectionDetectionError, match="decode failed"):
        ss.detect_sections(_wav(tmp_path), tempo_bpm=120)


def test_empty_result_is_an_error(tmp_path, monkeypatch):
    class Empty:
        def detect_song_sections(self, path):
            return []

    monkeypatch.setattr(ss, "_load_enhancer", lambda bpm: Empty())
    with pytest.raises(ss.SectionDetectionError):
        ss.detect_sections(_wav(tmp_path), tempo_bpm=120)
