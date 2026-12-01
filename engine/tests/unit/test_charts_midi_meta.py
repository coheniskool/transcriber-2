"""S2c: .mid tempo, time signatures, sections, text events, vocals, lyrics and harmonies."""

import mido
import pytest

from t2.charts.midi_meta import read_midi_meta
from t2.schema import NoteFlag, SpanKind

TPB = 480


def _track(name, items):
    """items: (abs_tick, message). Returns a MidiTrack with delta times."""
    tr = mido.MidiTrack([mido.MetaMessage("track_name", name=name, time=0)])
    last = 0
    for tick, msg in sorted(items, key=lambda x: (x[0], x[1].type != "note_off")):
        tr.append(msg.copy(time=tick - last))
        last = tick
    tr.append(mido.MetaMessage("end_of_track", time=0))
    return tr


def _on(n, vel=100):
    return mido.Message("note_on", note=n, velocity=vel)


def _off(n):
    return mido.Message("note_off", note=n, velocity=0)


def _text(s, kind="text"):
    return mido.MetaMessage(kind, text=s)


@pytest.fixture
def midi(tmp_path):
    mid = mido.MidiFile(type=1, ticks_per_beat=TPB)
    mid.tracks.append(
        _track(
            "tempo",
            [
                (0, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120))),
                (0, mido.MetaMessage("time_signature", numerator=4, denominator=4)),
                (TPB * 4, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(60))),
                (TPB * 8, mido.MetaMessage("time_signature", numerator=7, denominator=8)),
            ],
        )
    )
    mid.tracks.append(
        _track(
            "EVENTS",
            [
                (0, _text("[music_start]")),
                (0, _text("[section intro]")),
                (TPB * 4, _text("[prc_verse_1]")),
                (TPB * 4, _text("[crowd_clap]")),
                (TPB * 8, _text("[section chorus]")),
                (TPB * 12, _text("[end]")),
            ],
        )
    )
    mid.tracks.append(
        _track(
            "PART VOCALS",
            [
                (0, _text("[lighting (verse)]")),
                (0, _on(105)),
                (0, _text("Hel-", "lyrics")),
                (0, _on(60)),
                (TPB, _off(60)),
                (TPB, _text("lo", "lyrics")),
                (TPB, _on(62)),
                (TPB * 2, _off(62)),
                (TPB * 2, _text("+", "lyrics")),
                (TPB * 2, _on(64)),
                (TPB * 3, _off(64)),
                (TPB * 3, _text("yeah#", "lyrics")),
                (TPB * 3, _on(96)),
                (TPB * 3 + 120, _off(96)),
                (TPB * 3 + 240, _off(105)),
                (TPB * 3 + 240, _on(116)),
                (TPB * 4, _off(116)),
            ],
        )
    )
    for i, (pitch, word) in enumerate([(55, "Ah"), (57, "Oo"), (59, "Mm")], start=1):
        items = [(0, _on(105)), (0, _on(pitch)), (TPB, _off(pitch)), (TPB, _off(105))]
        if i != 2:  # HARM2 carries no lyrics of its own (RB reuses HARM1's)
            items.append((0, _text(word, "lyrics")))
        mid.tracks.append(_track(f"HARM{i}", items))
    path = tmp_path / "notes.mid"
    mid.save(path)
    return path


def test_tempo_and_time_signatures(midi):
    chart = read_midi_meta(midi)
    assert chart.format == "mid"
    assert chart.tempo.resolution == TPB
    bpms = [(c.tick, round(c.bpm, 3), round(c.time, 3)) for c in chart.tempo.tempos]
    assert bpms == [(0, 120.0, 0.0), (TPB * 4, 60.0, 2.0)]
    sigs = [
        (s.tick, s.numerator, s.denominator, round(s.time, 3)) for s in chart.tempo.time_signatures
    ]
    assert sigs == [(0, 4, 4, 0.0), (TPB * 8, 7, 8, 6.0)]
    assert chart.tempo.seconds_at(TPB * 8) == pytest.approx(6.0)


def test_sections_and_global_events(midi):
    chart = read_midi_meta(midi)
    got = [(s.name, s.tick, round(s.start, 3), s.end and round(s.end, 3)) for s in chart.sections]
    assert got == [
        ("intro", 0, 0.0, 2.0),
        ("verse_1", TPB * 4, 2.0, 6.0),
        ("chorus", TPB * 8, 6.0, None),
    ]
    assert [e.text for e in chart.events] == ["[music_start]", "[crowd_clap]", "[end]"]
    assert chart.events[-1].tick == TPB * 12


def test_vocals_notes_lyrics_phrases(midi):
    t = read_midi_meta(midi).track("vocals", None)
    assert t is not None
    pitched = [(n.pitch, n.tick, n.tick_end) for n in t.notes if n.pitch is not None]
    assert pitched == [(60, 0, TPB), (62, TPB, TPB * 2), (64, TPB * 2, TPB * 3)]
    assert [(ly.text, ly.tick) for ly in t.lyrics] == [
        ("Hel-", 0),
        ("lo", TPB),
        ("+", TPB * 2),
        ("yeah#", TPB * 3),
    ]
    assert t.lyrics[0].end == pytest.approx(0.5)  # ends with its note
    slide = next(n for n in t.notes if n.pitch == 64)
    assert NoteFlag.SLIDE in slide.flags
    talky = next(n for n in t.notes if n.tick == TPB * 3)
    assert NoteFlag.PITCHLESS in talky.flags
    kinds = {(s.kind, s.tick, s.tick_end) for s in t.spans}
    assert (SpanKind.PHRASE, 0, TPB * 3 + 240) in kinds
    assert (SpanKind.STAR_POWER, TPB * 3 + 240, TPB * 4) in kinds
    assert [x.text for x in t.text_events] == ["[lighting (verse)]"]


def test_harmonies(midi):
    chart = read_midi_meta(midi)
    h1, h2, h3 = (chart.track(p, None) for p in ("harm1", "harm2", "harm3"))
    assert [n.pitch for n in h1.notes] == [55]
    assert [n.pitch for n in h2.notes] == [57]
    assert [n.pitch for n in h3.notes] == [59]
    assert [ly.text for ly in h1.lyrics] == ["Ah"]
    assert h2.lyrics == []  # verbatim: no inheritance from HARM1
    assert [ly.text for ly in h3.lyrics] == ["Mm"]
    assert any(s.kind == SpanKind.PHRASE for s in h2.spans)


def test_missing_tracks_and_no_tempo(tmp_path):
    mid = mido.MidiFile(type=1, ticks_per_beat=96)
    mid.tracks.append(_track("only", []))
    p = tmp_path / "bare.mid"
    mid.save(p)
    chart = read_midi_meta(p)
    assert chart.tempo.tempos == [] and chart.sections == [] and chart.tracks == []
    assert chart.tempo.resolution == 96
