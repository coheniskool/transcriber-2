"""Unit tests for `detect.vocals`, the LRCLIB lookup and the vocal mapping (T12): fakes only, no model, no network."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_run_pipeline import FakeSeparation, run, song  # noqa: F401

from t2 import pipeline
from t2.detect import vocals as vocals_detect
from t2.online import lrclib
from t2.schema import io
from t2.schema.events import Lyric, Note, NoteFlag, Span, SpanKind
from t2.transcribe import strum_vocals
from t2.transcribe.vocal_types import VocalResult
from t2.util.errors import StageError

REAL_LOAD_ADAPTER = vocals_detect.load_adapter  # before conftest's autouse fake replaces it


def analysis(out):
    return json.loads((out / "analysis.json").read_text(encoding="utf-8"))


# -- LRCLIB ----------------------------------------------------------------------------------------

LRC = "[00:01.50] hello there\n[00:04.00]\n[01:02.25] second line\nnot a lyric line"


def test_parse_synced():
    lines = lrclib.parse_synced(LRC)
    assert [(line.time, line.text) for line in lines] == [
        (1.5, "hello there"),
        (4.0, ""),
        (62.25, "second line"),
    ]


def test_lookup_found_sends_only_metadata():
    seen = []

    def fetch(url, headers, timeout):
        seen.append((url, headers))
        return {
            "syncedLyrics": LRC,
            "plainLyrics": "hello there\nsecond line",
            "instrumental": False,
        }

    lk = lrclib.lookup_lyrics("The Band", "A Song", 231.6, fetch=fetch)
    assert lk.found and lk.synced and len(lk.lines) == 3 and lk.plain.startswith("hello")
    url = seen[0][0]
    assert url.startswith(lrclib.ENDPOINT) and "artist_name=The+Band" in url
    assert "track_name=A+Song" in url and "duration=232" in url
    assert url.count("=") == 3  # artist, title, duration; nothing else in the request


def test_lookup_plain_only_and_synced_only():
    plain = lrclib.lookup_lyrics("a", "t", None, fetch=lambda *a: {"plainLyrics": "words here"})
    assert plain.found and not plain.synced
    synced = lrclib.lookup_lyrics("a", "t", None, fetch=lambda *a: {"syncedLyrics": LRC})
    assert synced.found and synced.plain.startswith("hello there")


@pytest.mark.parametrize(
    ("payload", "status"),
    [
        (None, "not_found"),
        ({"instrumental": True}, "instrumental"),
        ({"plainLyrics": " "}, "not_found"),
    ],
)
def test_lookup_empty_results(payload, status):
    lk = lrclib.lookup_lyrics("a", "t", 100, fetch=lambda *a: payload)
    assert lk.status == status and not lk.found


def test_lookup_error_never_raises():
    def boom(*a):
        raise TimeoutError("slow")

    lk = lrclib.lookup_lyrics("a", "t", 100, fetch=boom)
    assert lk.status == "error" and "TimeoutError" in lk.detail


@pytest.mark.parametrize(("artist", "title"), [(None, "t"), ("a", None), ("", "t"), ("  ", " ")])
def test_lookup_skipped_without_metadata_makes_no_call(artist, title):
    def never(*a):
        raise AssertionError("network call made")

    lk = lrclib.lookup_lyrics(artist, title, 100, fetch=never)
    assert lk.status == "skipped"


# -- mapping ---------------------------------------------------------------------------------------


def vnote(start, end, pitch, lyric, **kw):
    return SimpleNamespace(
        start_time=start,
        end_time=end,
        midi_pitch=pitch,
        lyric=lyric,
        is_pitchless=kw.get("pitchless", False),
        connects_to_next=kw.get("connects", False),
    )


def test_map_phrases():
    phrases = [
        SimpleNamespace(
            start_time=1.0,
            end_time=3.0,
            notes=[
                vnote(1.0, 1.4, 60, "I'm-", connects=True),
                vnote(1.4, 1.8, 62, "+"),
                vnote(2.0, 2.5, 60, "no", pitchless=True),
                vnote(2.6, 3.0, 99, "go"),  # out of range -> clamped
            ],
        ),
        SimpleNamespace(start_time=9.0, end_time=9.0, notes=[]),  # empty phrase: no span
    ]
    dropped: dict[str, int] = {}
    notes, lyrics, spans = strum_vocals.map_phrases(phrases, dropped)
    assert [n.pitch for n in notes] == [60, 62, 60, 84]
    assert notes[1].flags == (NoteFlag.SLIDE,)
    assert notes[2].flags == (NoteFlag.PITCHLESS,)
    assert [(lyr.time, lyr.text) for lyr in lyrics] == [
        (1.0, "I'm-"),
        (1.4, "+"),
        (2.0, "no"),
        (2.6, "go"),
    ]
    assert lyrics[0].end == 1.4
    assert spans == [Span(SpanKind.PHRASE, 1.0, 3.0)]
    assert dropped == {"connects_to_next": 1}


def test_syllable_chars_lost_counts_what_strums_split_drops():
    words = [Lyric(0.0, "admission", 0.5), Lyric(1.0, "I'm", 1.2), Lyric(2.0, "no", 2.3)]
    syl = [
        Lyric(0.0, "ad-", 0.2),
        Lyric(0.2, "mis-", 0.5),
        Lyric(1.0, "I'm", 1.2),
        Lyric(2.0, "no", 2.3),
    ]
    assert strum_vocals.syllable_chars_lost(words, syl) == 4  # 'sion'
    assert strum_vocals.syllable_chars_lost(words[1:], syl[2:]) == 0
    assert strum_vocals.syllable_chars_lost([], syl) == 0  # never negative


# -- stage -----------------------------------------------------------------------------------------


class FakeVocals:
    def __init__(self, fail: Exception | None = None, harmony=True):
        self.calls: list[dict] = []
        self.fail = fail
        self.harmony = harmony

    def __call__(self, stem: Path, *, lyrics_text, device):
        assert stem.is_file() and stem.name.startswith("vocals")
        self.calls.append({"lyrics_text": lyrics_text, "device": device})
        if self.fail:
            raise self.fail
        notes = [Note(1.0, 1.5, pitch=60), Note(2.0, 2.4, pitch=60, flags=(NoteFlag.PITCHLESS,))]
        lyrics = [Lyric(1.0, "hel-", 1.5), Lyric(2.0, "lo", 2.4)]
        words = [Lyric(1.0, "hello", 2.4)]
        spans = [Span(SpanKind.PHRASE, 1.0, 2.4)]
        return VocalResult(
            notes=notes,
            lyrics=lyrics,
            words=words,
            phrases=spans,
            harmony_notes=[Note(1.0, 1.5, pitch=64)] if self.harmony else [],
            harmony_lyrics=lyrics if self.harmony else [],
            harmony_phrases=spans if self.harmony else [],
            lyrics_source="lrclib" if lyrics_text else "whisper",
            whisper_words=2,
            device_used="cuda",
            peak_vram_mb=1500.0,
            seconds=0.2,
            warnings=["w"],
            dropped={"connects_to_next": 1},
            settings={"whisper_model": "medium"},
        )


def wire(monkeypatch, adapter=None, lookup_payload=None, tags=None):
    ad = adapter or FakeVocals()
    monkeypatch.setattr(vocals_detect, "load_adapter", lambda: ad)
    seen = []

    def fetch(url, headers, timeout):
        seen.append(url)
        return lookup_payload

    monkeypatch.setattr(lrclib, "http_fetch", fetch)
    if tags is not None:
        monkeypatch.setattr(pipeline, "_tags", lambda path: tags)
    return ad, seen


TAGS = {"title": "A Song", "artist": "The Band", "album": None}


def test_vocals_lyrics_and_harmony_valid_with_lrclib(song, tmp_path, monkeypatch, capsys):  # noqa: F811
    ad, seen = wire(monkeypatch, lookup_payload={"plainLyrics": "hello world"}, tags=TAGS)
    out = tmp_path / "out"
    assert run(song, out, monkeypatch, FakeSeparation(tmp_path / "sep")) == 0
    d = analysis(out)
    assert io.validate(d) == []
    assert len(seen) == 1 and "artist_name=The+Band" in seen[0] and "duration=2" in seen[0]
    assert ad.calls == [{"lyrics_text": "hello world", "device": "auto"}]
    v = d["parts"]["vocals"]
    assert v["status"] == "ok" and v["by"]["detector"] == "strum.vocals"
    assert v["by"]["inputs"] == ["stems.vocals"]
    assert v["by"]["settings"]["lyrics_source"] == "lrclib"
    assert v["by"]["settings"]["lrclib"]["status"] == "found"
    t = v["value"]
    assert [n["pitch"] for n in t["notes"]] == [60, 60]
    assert t["notes"][1]["flags"] == ["pitchless"]
    assert [x["text"] for x in t["lyrics"]] == ["hel-", "lo"]
    assert t["spans"][0]["kind"] == "phrase"
    assert d["parts"]["harm1"]["status"] == "ok"
    assert d["parts"]["harm1"]["by"]["detector"] == "strum.vocals.harmony"
    lyr = d["song"]["lyrics"]
    assert lyr["status"] == "ok" and lyr["by"]["detector"] == "lrclib"
    assert [w["text"] for w in lyr["value"]] == ["hello"]


def test_whisper_words_when_lrclib_misses(song, tmp_path, monkeypatch, capsys):  # noqa: F811
    ad, seen = wire(monkeypatch, lookup_payload=None, tags=TAGS)
    out = tmp_path / "out"
    run(song, out, monkeypatch, FakeSeparation(tmp_path / "sep"))
    d = analysis(out)
    assert ad.calls[0]["lyrics_text"] is None and len(seen) == 1
    assert d["parts"]["vocals"]["by"]["settings"]["lrclib"]["status"] == "not_found"
    assert d["song"]["lyrics"]["by"]["detector"] == "strum.vocals"
    assert d["song"]["lyrics"]["status"] == "ok"


def test_no_network_call_without_artist_and_title(song, tmp_path, monkeypatch, capsys):  # noqa: F811
    ad, seen = wire(monkeypatch, lookup_payload={"plainLyrics": "x"})  # song fixture has no tags
    out = tmp_path / "out"
    run(song, out, monkeypatch, FakeSeparation(tmp_path / "sep"))
    assert seen == []
    assert ad.calls[0]["lyrics_text"] is None
    assert analysis(out)["parts"]["vocals"]["by"]["settings"]["lrclib"]["status"] == "skipped"


def test_input_metadata_overrides_tags_and_keys_the_cache(song, tmp_path, monkeypatch, capsys):  # noqa: F811
    wire(monkeypatch)
    meta = {"title": "Chart Title", "artist": "Chart Artist", "album": "x"}
    assert vocals_detect.vocals_stage(meta=meta).settings["artist"] == "Chart Artist"
    assert "album" not in vocals_detect.vocals_stage(meta=meta).settings
    assert vocals_detect.vocals_stage().settings != vocals_detect.vocals_stage(meta=meta).settings
    names = {s.name: s for s in pipeline.build_stages(meta)}
    assert names["detect.vocals"].settings["title"] == "Chart Title"


def test_no_harmony_leaves_harm1_absent(song, tmp_path, monkeypatch, capsys):  # noqa: F811
    wire(monkeypatch, adapter=FakeVocals(harmony=False))
    out = tmp_path / "out"
    run(song, out, monkeypatch, FakeSeparation(tmp_path / "sep"))
    d = analysis(out)
    assert "harm1" not in d["parts"] and io.validate(d) == []


def test_vocals_failure_is_isolated(song, tmp_path, monkeypatch, capsys):  # noqa: F811
    wire(monkeypatch, adapter=FakeVocals(fail=RuntimeError("whisper boom")))
    out = tmp_path / "out"
    assert run(song, out, monkeypatch, FakeSeparation(tmp_path / "sep")) == 0
    d = analysis(out)
    assert io.validate(d) == []
    v = d["parts"]["vocals"]
    assert v["status"] == "failed" and "whisper boom" in v["error"] and v["remedy"]
    assert d["song"]["lyrics"]["status"] == "failed"
    assert d["parts"]["drums"]["status"] == "ok" and d["parts"]["keys"]["status"] == "ok"
    assert all(s["status"] == "ok" for s in d["stems"].values())


def test_adapter_remedy_is_kept(song, tmp_path, monkeypatch, capsys):  # noqa: F811
    from t2.transcribe.strum_guitar import NoteTranscriptionError

    err = NoteTranscriptionError("no vocals", remedy="re-run separation")
    wire(monkeypatch, adapter=FakeVocals(fail=err))
    out = tmp_path / "out"
    run(song, out, monkeypatch, FakeSeparation(tmp_path / "sep"))
    assert analysis(out)["parts"]["vocals"]["remedy"] == "re-run separation"


def test_skipped_when_vocal_separation_fails(song, tmp_path, monkeypatch, capsys):  # noqa: F811
    wire(monkeypatch)
    out = tmp_path / "out"
    run(song, out, monkeypatch, FakeSeparation(tmp_path / "sep", fail=("melband_roformer",)))
    d = analysis(out)
    assert d["parts"]["vocals"]["status"] == "skipped"
    assert d["song"]["lyrics"]["status"] == "skipped"
    assert d["parts"]["keys"]["status"] == "ok"


def test_missing_adapter_module_remedy(monkeypatch):
    monkeypatch.setattr(vocals_detect, "ADAPTER_MODULE", "t2.transcribe._no_such_adapter")
    with pytest.raises(StageError) as e:
        REAL_LOAD_ADAPTER()
    assert "T12" in e.value.remedy
