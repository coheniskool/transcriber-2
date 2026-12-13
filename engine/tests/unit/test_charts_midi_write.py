"""T17b: `write_midi_chart` round trips through S2, and encodes charts that state only resolved values."""

import mido
import pytest

from t2.charts.midi_notes import read_midi_chart
from t2.charts.midi_write import write_midi_chart
from t2.schema import (
    Chart,
    DrumHit,
    Lyric,
    Note,
    NoteFlag,
    Section,
    Span,
    SpanKind,
    TempoChange,
    TempoMap,
    TextEvent,
    TimeSignature,
    Track,
)
from t2.schema.events import OPEN

RES = 480  # 120 BPM -> 480 ticks = 0.5 s


def t(tick):
    return tick / 960


def note(tick, lane=0, length=0, **kw):
    return Note(t(tick), t(tick + length), lane=lane, tick=tick, tick_end=tick + length, **kw)


def hit(tick, lane, **kw):
    return DrumHit(t(tick), lane, tick=tick, **kw)


def span(kind, tick, end, value=None):
    return Span(kind, t(tick), t(end), value=value, tick=tick, tick_end=end)


def chart(*tracks, **kw):
    tempo = TempoMap(
        tempos=[TempoChange(0.0, 120.0, tick=0)],
        time_signatures=[TimeSignature(0.0, 4, 4, tick=0)],
        resolution=RES,
    )
    return Chart(tempo=tempo, tracks=list(tracks), **kw)


def roundtrip(c, tmp_path, ini=None, name="notes.mid"):
    write_midi_chart(c, tmp_path / name)
    return read_midi_chart(tmp_path / name, ini)


def assert_stable(c, tmp_path, ini=None):
    """parse(write(c)) is a fixed point: writing it again and parsing gives equal events."""
    first = roundtrip(c, tmp_path, ini, "a.mid")
    second = roundtrip(first, tmp_path, ini, "b.mid")
    assert second.tempo == first.tempo
    assert second.sections == first.sections
    assert second.events == first.events
    assert second.tracks == first.tracks
    return first


def test_tempo_sections_events(tmp_path):
    c = chart(
        sections=[Section(0.0, "Intro", tick=0), Section(t(960), "Verse 1", tick=960)],
        events=[TextEvent(t(1920), "[end]", tick=1920)],
    )
    c.tempo.tempos.append(TempoChange(t(960), 90.0, tick=960))
    c.tempo.time_signatures.append(TimeSignature(t(960), 7, 8, tick=960))
    got = assert_stable(c, tmp_path)
    assert [(x.tick, x.bpm) for x in got.tempo.tempos] == [
        (0, 120.0),
        (960, pytest.approx(90, 0.01)),
    ]
    assert [(x.numerator, x.denominator) for x in got.tempo.time_signatures] == [(4, 4), (7, 8)]
    assert [(s.name, s.tick) for s in got.sections] == [("Intro", 0), ("Verse 1", 960)]
    assert [e.text for e in got.events] == ["[end]"]


def test_frets_resolved_kinds_become_markers(tmp_path):
    expert = Track(
        "guitar",
        "expert",
        notes=[
            note(0, 0, 600),  # sustain
            note(480, 1, kind="strum"),
            note(600, 2, kind="strum"),  # natural HOPO, forced to strum
            note(1440, 3, kind="hopo"),  # too far for a natural HOPO
            note(1920, 4, kind="tap"),
            note(2400, OPEN),
            note(2880, 0),
            note(2880, 1),  # chord
        ],
        spans=[span(SpanKind.STAR_POWER, 0, 960), span(SpanKind.SOLO, 960, 1920)],
    )
    hard = Track("guitar", "hard", notes=[note(0, 2)], spans=list(expert.spans))
    got = assert_stable(chart(expert, hard), tmp_path)
    notes = got.track("guitar", "expert").notes
    assert [(n.tick, n.lane, n.kind) for n in notes] == [
        (0, 0, "strum"),
        (480, 1, "strum"),
        (600, 2, "strum"),
        (1440, 3, "hopo"),
        (1920, 4, "tap"),
        (2400, OPEN, "strum"),
        (2880, 0, "strum"),
        (2880, 1, "strum"),
    ]
    assert notes[0].tick_end == 600
    for diff in ("expert", "hard"):
        spans = got.track("guitar", diff).spans
        assert [(s.tick, s.tick_end) for s in spans if s.kind == SpanKind.STAR_POWER] == [(0, 960)]
        assert [(s.tick, s.tick_end) for s in spans if s.kind == SpanKind.SOLO] == [(960, 1920)]
    assert [(n.tick, n.lane, n.kind) for n in got.track("guitar", "hard").notes] == [
        (0, 2, "strum")
    ]


def test_sysex_open_tap_and_lanes(tmp_path):
    expert = Track(
        "bass",
        "expert",
        notes=[note(0, OPEN, flags=(NoteFlag.OPEN,)), note(960, 1)],
        spans=[
            span(SpanKind.OPEN, 0, 480, "sysex"),
            span(SpanKind.OPEN, 480, 960, "sysex"),  # back to back
            span(SpanKind.TAP, 960, 961, "sysex"),
            span(SpanKind.TREMOLO, 0, 960, "40"),
            span(SpanKind.TRILL, 960, 1920, "100"),
        ],
        text_events=[TextEvent(0.0, "[idle]", tick=0)],
    )
    hard = Track("bass", "hard", notes=[note(0, 1)], spans=[span(SpanKind.TREMOLO, 0, 960, "40")])
    got = assert_stable(chart(expert, hard), tmp_path)
    e = got.track("bass", "expert")
    assert [(n.lane, n.kind) for n in e.notes] == [(OPEN, "strum"), (1, "tap")]
    assert [s.kind for s in got.track("bass", "hard").spans] == [SpanKind.TREMOLO]
    assert [(s.kind, s.tick, s.tick_end) for s in e.spans if s.kind == SpanKind.OPEN] == [
        (SpanKind.OPEN, 0, 480),
        (SpanKind.OPEN, 480, 960),
    ]


def test_pro_drums(tmp_path):
    expert = Track(
        "drums",
        "expert",
        hits=[
            hit(0, 0),
            hit(0, 0, flags=(NoteFlag.DOUBLE_KICK,)),
            hit(240, 2, cymbal=True),
            hit(480, 2, cymbal=False),  # tom: marker added
            hit(960, 1, cymbal=False, flags=(NoteFlag.ACCENT,)),
            hit(970, 1, cymbal=False, velocity=127),  # not an accent
            hit(1440, 3, cymbal=True, flags=(NoteFlag.FLAM,)),
        ],
        spans=[span(SpanKind.FILL, 1440, 1920), span(SpanKind.ROLL, 1920, 2400, "100")],
    )
    got = assert_stable(chart(expert), tmp_path, {"pro_drums": "True"})
    hits = got.track("drums", "expert").hits
    assert [(h.tick, h.lane, h.cymbal) for h in hits] == [
        (0, 0, False),
        (0, 0, False),
        (240, 2, True),
        (480, 2, False),
        (960, 1, False),
        (970, 1, False),
        (1440, 3, True),
    ]
    assert NoteFlag.DOUBLE_KICK in hits[0].flags and NoteFlag.ACCENT in hits[4].flags
    assert hits[5].flags == () and hits[5].velocity == 126
    assert NoteFlag.FLAM in hits[6].flags
    assert [s.kind for s in got.track("drums", "expert").spans if s.kind == SpanKind.FILL]


def test_disco_and_big_rock_ending(tmp_path):
    expert = Track(
        "drums",
        "expert",
        hits=[hit(0, 1, cymbal=False), hit(960, 0)],
        spans=[span(SpanKind.BIG_ROCK_ENDING, 960, 1920)],
        text_events=[TextEvent(0.0, "[mix 3 drums0d]", tick=0)],
    )
    got = assert_stable(chart(expert), tmp_path, {"pro_drums": "1"})
    track = got.track("drums", "expert")
    assert NoteFlag.DISCO in track.hits[0].flags
    assert SpanKind.BIG_ROCK_ENDING in [s.kind for s in track.spans]
    assert [e.text for e in got.events] == ["[coda]"]


def test_drum_difficulties_that_disagree_on_a_tom_are_refused(tmp_path):
    c = chart(
        Track("drums", "expert", hits=[hit(0, 2, cymbal=True)]),
        Track("drums", "hard", hits=[hit(0, 2, cymbal=False)]),
    )
    with pytest.raises(ValueError, match="tom markers"):
        write_midi_chart(c, tmp_path / "x.mid")


def test_vocals_and_utf8(tmp_path):
    vox = Track(
        "vocals",
        notes=[
            Note(t(0), t(240), pitch=60, tick=0, tick_end=240),
            Note(t(240), t(480), pitch=62, tick=240, tick_end=480, flags=(NoteFlag.SLIDE,)),
            Note(t(960), t(960), tick=960, tick_end=960, flags=(NoteFlag.PITCHLESS,)),
        ],
        lyrics=[Lyric(t(0), "cœur", tick=0), Lyric(t(240), "+", tick=240)],
        spans=[span(SpanKind.PHRASE, 0, 960), span(SpanKind.STAR_POWER, 0, 960)],
        text_events=[TextEvent(0.0, "[play]", tick=0)],
    )
    got = roundtrip(chart(vox), tmp_path)
    track = got.track("vocals", None)
    assert [(n.pitch, n.tick, n.tick_end) for n in track.notes] == [
        (60, 0, 240),
        (62, 240, 480),
        (None, 960, 960),
    ]
    assert track.notes[1].flags == (NoteFlag.SLIDE,)
    assert [x.text.encode("latin-1").decode("utf-8") for x in track.lyrics] == ["cœur", "+"]
    assert [s.kind for s in track.spans] == [SpanKind.PHRASE, SpanKind.STAR_POWER]
    # a second pass over the parsed chart writes its bytes back unchanged
    assert roundtrip(got, tmp_path, name="b.mid").tracks == got.tracks


def test_events_without_ticks_are_placed_by_the_tempo_map(tmp_path):
    c = chart(Track("guitar", "expert", notes=[Note(0.5, 1.0, lane=2)]))
    n = roundtrip(c, tmp_path).track("guitar", "expert").notes[0]
    assert (n.tick, n.tick_end) == (480, 960)


def test_messy_file_survives(tmp_path):
    """Duplicates, crossing notes on two channels, animation notes and an unknown sysex."""
    tr = mido.MidiTrack([mido.MetaMessage("track_name", name="PART GUITAR", time=0)])

    def on(n, ch=0, time=0, vel=100):
        return mido.Message("note_on", note=n, velocity=vel, channel=ch, time=time)

    tr += [
        mido.Message("sysex", data=[1, 2, 3], time=0),
        on(96),
        on(96),
        on(40),
        on(40, ch=1, time=100),
        on(40, time=100, vel=0),
        on(96, vel=0),
        on(96, vel=0),
        on(40, ch=1, time=100, vel=0),
        mido.MetaMessage("end_of_track", time=0),
    ]
    mid = mido.MidiFile(type=1, ticks_per_beat=RES)
    mid.tracks.append(tr)
    mid.save(tmp_path / "src.mid")
    first = read_midi_chart(tmp_path / "src.mid")
    second = roundtrip(first, tmp_path)
    assert second.tracks == first.tracks
    assert len(first.tracks[0].notes) == 2


def test_parts_that_are_never_written(tmp_path):
    with pytest.raises(ValueError, match="never written"):
        write_midi_chart(chart(Track("pro_keys", "expert")), tmp_path / "x.mid")
