"""T17d: bass, drums, keys and vocals builders. Synthetic analyses only."""

from pathlib import Path

from test_charts_builder_guitar import analysis, beat, n

from t2.charts.builder import build_chart, check_published
from t2.charts.drums import DrumsBuilder
from t2.charts.guitar import bass_builder, keys_builder
from t2.charts.midi_notes import read_midi_chart
from t2.charts.midi_write import write_midi_chart
from t2.charts.vocals import VocalsBuilder
from t2.schema.analysis import AnalysisFile, Detected, Provenance
from t2.schema.events import (
    GREEN,
    OPEN,
    ORANGE,
    RED,
    DrumHit,
    Lyric,
    Note,
    NoteFlag,
    Span,
    SpanKind,
    Track,
)


def with_part(part: str, **events) -> AnalysisFile:
    af = analysis([])
    af.parts = {
        part: Detected(by=Provenance(detector="x"), status="ok", value=Track(part=part, **events))
    }
    return af


def round_trip(chart, tmp_path: Path, part: str, difficulty: str | None):
    write_midi_chart(chart, tmp_path / "notes.mid")
    return read_midi_chart(tmp_path / "notes.mid").track(part, difficulty)


def test_bass_is_the_guitar_policy_on_bass_notes(tmp_path: Path) -> None:
    chart, (r,) = build_chart(with_part("bass", notes=[n(4, 1), n(5, 2)]), [bass_builder()])
    assert [x.lane for x in r.track.notes] == [1, 2]
    assert all(f.detector == "t17a.bass" for f in r.flags)
    assert len(round_trip(chart, tmp_path, "bass", "expert").notes) == 2


def test_keys_keep_green_orange_chord_and_write_no_open() -> None:
    notes = [n(4, GREEN), n(4, RED), n(4, ORANGE), n(5, OPEN)]
    _, (r,) = build_chart(with_part("keys", notes=notes), [keys_builder()])
    assert [x.lane for x in r.track.notes] == [GREEN, RED, ORANGE, GREEN]


def test_keys_sustained_chord_leaves_an_eighth() -> None:
    notes = [n(4, 0, 4.0), n(4, 1, 4.0), n(8, 2)]
    _, (r,) = build_chart(with_part("keys", notes=notes), [keys_builder()])
    end = r.track.notes[0].tick_end
    assert r.track.notes[-1].tick - end >= 240


def test_drums_pro_markers_two_hands_and_round_trip(tmp_path: Path) -> None:
    hits = [
        DrumHit(beat(4), 0, confidence=0.9),
        DrumHit(beat(4), 1, confidence=0.9),
        DrumHit(beat(4), 2, confidence=0.8, cymbal=True),
        DrumHit(beat(4), 4, confidence=0.2, cymbal=True),  # third hand gem
        DrumHit(beat(5), 3, confidence=0.9, cymbal=False),  # tom
    ]
    chart, (r,) = build_chart(with_part("drums", hits=hits), [DrumsBuilder()])
    assert r.log["hand_gem_dropped"] == 1
    got = [(h.lane, h.cymbal) for h in r.track.hits]
    assert got == [(0, False), (1, False), (2, True), (3, False)]
    back = round_trip(chart, tmp_path, "drums", "expert")
    assert [(h.lane, h.cymbal) for h in back.hits] == got
    assert not [x for x in check_published(chart) if x.severity == "error" and x.failures]


def test_drums_thirty_seconds_are_not_merged() -> None:
    hits = [DrumHit(beat(4), 1), DrumHit(beat(4.125), 1)]
    _, (r,) = build_chart(with_part("drums", hits=hits), [DrumsBuilder()])
    assert [h.tick % 480 for h in r.track.hits] == [0, 60]


def test_vocals_lyrics_and_phrases_round_trip(tmp_path: Path) -> None:
    notes = [
        Note(beat(4), beat(5), pitch=60),
        Note(beat(5), beat(5.5), pitch=96),  # folded; touches the note before
        Note(beat(20), beat(20.25), pitch=62, flags=(NoteFlag.PITCHLESS,)),
    ]
    lyrics = [Lyric(notes[0].onset, "hel-"), Lyric(notes[1].onset, "+")]
    lyrics.append(Lyric(notes[2].onset, "yo"))
    spans = [
        Span(SpanKind.PHRASE, notes[0].onset, notes[1].offset),
        Span(SpanKind.PHRASE, notes[2].onset, notes[2].offset),
    ]
    af = with_part("vocals", notes=notes, lyrics=lyrics, spans=spans)
    chart, (r,) = build_chart(af, [VocalsBuilder()])
    t = r.track
    assert t.notes[0].tick_end < t.notes[1].tick
    assert t.notes[1].pitch == 72 and NoteFlag.SLIDE in t.notes[1].flags
    assert [x.text for x in t.lyrics] == ["hel-", "+", "yo#"]
    assert [s.tick_end - s.tick >= 480 for s in t.spans] == [True, True]
    back = round_trip(chart, tmp_path, "vocals", None)
    assert [(x.tick, x.tick_end, x.pitch, x.flags) for x in back.notes] == [
        (x.tick, x.tick_end, x.pitch, x.flags) for x in t.notes
    ]
    assert [x.text for x in back.lyrics] == ["hel-", "+", "yo#"]
    assert [(s.tick, s.tick_end) for s in back.spans] == [(s.tick, s.tick_end) for s in t.spans]


def test_published_check_uses_the_answered_severities() -> None:
    chart, _ = build_chart(with_part("bass", notes=[n(4, 1), n(5, 2)]), [bass_builder()])
    assert any(r.rule.startswith("mined.") for r in check_published(chart))
