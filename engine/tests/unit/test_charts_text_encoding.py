"""Chart text is UTF-8, with latin-1 as the fallback for older files (`.mid` and `.chart`)."""

from pathlib import Path

import mido
import pytest

from t2.charts.chart_reader import read_chart_file
from t2.charts.midi_notes import read_midi_chart
from t2.charts.midi_write import write_midi_chart

SECTION, LYRIC, EVENT = "Refrão 漢", "Mötley’ ", "[café]"


def as_bytes(text: str, encoding: str) -> str:
    """The str mido (latin-1) writes as `text` in `encoding`."""
    return text.encode(encoding).decode("latin-1")


def write_mid(path: Path, encoding: str, section: str, lyric: str, event: str) -> None:
    def text(kind: str, value: str, time: int = 0) -> mido.MetaMessage:
        return mido.MetaMessage(kind, text=as_bytes(value, encoding), time=time)

    name = mido.MetaMessage
    tempo = mido.MidiTrack([text("text", event)])
    events = mido.MidiTrack(
        [
            name("track_name", name="EVENTS"),
            text("text", f"[section {section}]"),
            text("text", event),
        ]
    )
    vocals = mido.MidiTrack(
        [
            name("track_name", name="PART VOCALS"),
            text("lyrics", lyric),
            mido.Message("note_on", note=60, velocity=100),
            mido.Message("note_off", note=60, time=120),
        ]
    )
    guitar = mido.MidiTrack(
        [
            name("track_name", name="PART GUITAR"),
            text("text", event),
            mido.Message("note_on", note=96, velocity=100),
            mido.Message("note_off", note=96, time=120),
        ]
    )
    mid = mido.MidiFile(type=1, ticks_per_beat=480)
    mid.tracks.extend([tempo, events, vocals, guitar])
    mid.save(str(path))


def texts(chart) -> tuple:
    by_part = {t.part: t for t in chart.tracks}
    return (
        [s.name for s in chart.sections],
        [e.text for e in chart.events],
        [x.text for x in by_part["vocals"].lyrics],
        [e.text for e in by_part["guitar"].text_events],
    )


@pytest.mark.parametrize(
    ("encoding", "section", "lyric", "event"),
    [
        ("utf-8", SECTION, LYRIC, EVENT),
        # a lone 0xE9 byte, and latin-1 bytes str.strip() would eat (0xA0, 0x85)
        ("latin-1", "Caf\xe9", "\xe9 ", "[caf\xe9]"),
        # UTF-8 bytes ending in 0xA0 / 0x85 must be decoded before anything strips them
        ("utf-8", "voil\xe0", "\xc5", "[\xe0]"),
    ],
)
def test_midi_text(tmp_path: Path, encoding: str, section: str, lyric: str, event: str) -> None:
    write_mid(tmp_path / "notes.mid", encoding, section, lyric, event)
    chart = read_midi_chart(tmp_path / "notes.mid")
    want = ([section], [event, event], [lyric], [event])
    assert texts(chart) == want
    write_midi_chart(chart, tmp_path / "again.mid")
    assert texts(read_midi_chart(tmp_path / "again.mid")) == want


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "latin-1"])
def test_chart_text(tmp_path: Path, encoding: str) -> None:
    name = "Caf\xe9" if encoding == "latin-1" else SECTION
    body = (
        '[Song]\n{\n  Name = "' + name + '"\n  Resolution = 192\n}\n'
        '[Events]\n{\n  0 = E "section ' + name + '"\n  192 = E "lyric ' + name + '"\n}\n'
    )
    (tmp_path / "notes.chart").write_bytes(body.replace("\n", "\r\n").encode(encoding))
    chart = read_chart_file(tmp_path / "notes.chart")
    assert chart.meta["Name"] == name
    assert [s.name for s in chart.sections] == [name]
    assert [e.text for e in chart.events] == [f"lyric {name}"]


def test_chart_mixed_lines(tmp_path: Path) -> None:
    """One latin-1 line does not turn the file's UTF-8 lines into mojibake."""
    data = (
        b'[Events]\n{\n  0 = E "section Caf\xe9"\n  192 = E "section '
        + SECTION.encode()
        + b'"\n}\n'
    )
    (tmp_path / "notes.chart").write_bytes(data)
    assert [s.name for s in read_chart_file(tmp_path / "notes.chart").sections] == [
        "Caf\xe9",
        SECTION,
    ]
