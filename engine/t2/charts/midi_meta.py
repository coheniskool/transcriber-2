"""`.mid` meta decoder (S2c): tempo, time signatures, sections, text events, vocals and harmonies.

Reads everything in a Rock Band / Clone Hero `.mid` that is *not* an instrument note track (those are
S2a's) into the shared event model (ADR-008) as a `Chart` with `format="mid"`:

- tempo map: every `set_tempo` and `time_signature` meta event, with ticks and seconds
  (`TempoMap.resolution` = the file's ticks per beat); no default is invented when a file has none;
- sections: `[section X]` and `[prc_X]` text events in the EVENTS track, in file order, each ending where
  the next begins; the name is whatever follows the prefix;
- global events: every other EVENTS text event and any text/marker in the tempo track, verbatim;
- vocals: `PART VOCALS` and `PART HARM1..3` become `Track`s (`difficulty=None`, parts `vocals`,
  `harm1..3`). Pitched notes 36..84 become `Note`s; notes 96/97 (percussion) are kept as unpitched
  `Note`s flagged PITCHLESS; note 105/106 -> PHRASE spans; note 116 -> STAR_POWER spans; other notes are
  ignored. Lyric events (the `lyrics` meta type, or unbracketed `text` events) become `Lyric`s kept
  verbatim; one ending with `+` flags its note SLIDE, one ending with `#` or `^` flags it PITCHLESS.
  Bracketed text events (`[lighting ...]`) go to `Track.text_events`.

HARM2/HARM3 usually have no lyrics of their own and Rock Band shows HARM1's; that is not inherited here
(the file is reported as written, per the lossless rule).
"""

from __future__ import annotations

import re
from pathlib import Path

import mido

from t2.schema import (
    Chart,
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

_VOCAL_TRACKS = {
    "PART VOCALS": "vocals",
    "PART HARM1": "harm1",
    "PART HARM2": "harm2",
    "PART HARM3": "harm3",
    "HARM1": "harm1",
    "HARM2": "harm2",
    "HARM3": "harm3",
}
_PITCHED = range(36, 85)
_PERCUSSION = (96, 97)
_PHRASE_NOTES = (105, 106)
_STAR_POWER_NOTE = 116
_SECTION_RE = re.compile(r"^\[(?:section|prc)[ _](.*)\]$", re.IGNORECASE)


def _absolute(track: mido.MidiTrack) -> list[tuple[int, mido.Message | mido.MetaMessage]]:
    tick = 0
    out = []
    for msg in track:
        tick += msg.time
        out.append((tick, msg))
    return out


def _track_name(track: mido.MidiTrack) -> str:
    for msg in track:
        if msg.type == "track_name":
            return msg.name.strip()
    return ""


def _is_text(msg) -> bool:
    return msg.type in ("text", "marker")


def read_midi_meta(path: Path | str | mido.MidiFile) -> Chart:
    """Parse the non-instrument content of a `.mid` chart into a `Chart` (see module docstring).

    Accepts an already-loaded `mido.MidiFile` so S2a's decoder parses the file once.
    """
    if isinstance(path, mido.MidiFile):
        mid = path
    else:  # clip: Phase Shift sysex carries 0xFF data bytes (S2a)
        mid = mido.MidiFile(str(path), clip=True)
    tempo = TempoMap(resolution=mid.ticks_per_beat)
    chart = Chart(tempo=tempo, format="mid")

    # Tempo and time signatures can sit on any track (usually the first).
    raw_tempos: list[tuple[int, float]] = []
    raw_sigs: list[tuple[int, int, int]] = []
    for track in mid.tracks:
        for tick, msg in _absolute(track):
            if msg.type == "set_tempo":
                raw_tempos.append((tick, mido.tempo2bpm(msg.tempo)))
            elif msg.type == "time_signature":
                raw_sigs.append((tick, msg.numerator, msg.denominator))
    raw_tempos.sort()
    raw_sigs.sort()
    tempo.tempos = [TempoChange(time=0.0, bpm=bpm, tick=tick) for tick, bpm in raw_tempos]
    for c in tempo.tempos:
        c.time = tempo.seconds_at(c.tick)
    tempo.time_signatures = [
        TimeSignature(time=tempo.seconds_at(tick), numerator=n, denominator=d, tick=tick)
        for tick, n, d in raw_sigs
    ]

    for index, track in enumerate(mid.tracks):
        name = _track_name(track)
        if name.upper() == "EVENTS":
            _read_events(track, chart)
        elif name.upper() in _VOCAL_TRACKS:
            chart.tracks.append(_read_vocals(track, _VOCAL_TRACKS[name.upper()], tempo))
        elif index == 0:  # tempo track: keep text/markers as global events
            for tick, msg in _absolute(track):
                if _is_text(msg):
                    text = decode_text(msg.text)
                    chart.events.append(
                        TextEvent(time=tempo.seconds_at(tick), text=text, tick=tick)
                    )

    chart.events.sort(key=lambda e: e.tick or 0)
    chart.sections.sort(key=lambda s: s.tick or 0)
    for cur, nxt in zip(chart.sections, chart.sections[1:], strict=False):
        cur.end = nxt.start
    return chart


def decode_text(text: str) -> str:
    """A text event as mido read it (latin-1, so the bytes are intact) -> UTF-8 when it is valid
    UTF-8, else unchanged. Call it before any `strip()`: latin-1 0x85 and 0xA0 count as blank.
    """
    try:
        return text.encode("latin-1").decode("utf-8")
    except UnicodeError:
        return text


def _read_events(track: mido.MidiTrack, chart: Chart) -> None:
    tm = chart.tempo
    for tick, msg in _absolute(track):
        if not _is_text(msg):
            continue
        text = decode_text(msg.text)
        m = _SECTION_RE.match(text.strip())
        if m:
            chart.sections.append(Section(start=tm.seconds_at(tick), name=m.group(1), tick=tick))
        else:
            chart.events.append(TextEvent(time=tm.seconds_at(tick), text=text, tick=tick))


def _read_vocals(track: mido.MidiTrack, part: str, tm: TempoMap) -> Track:
    out = Track(part=part)  # type: ignore[arg-type]
    pending_lyrics, closed = _pair_vocals(track, tm, out)
    lyric_at = {tick: text for tick, text in pending_lyrics}
    for pitch, start, end in sorted(closed, key=lambda x: (x[1], x[0])):
        if pitch in _PHRASE_NOTES or pitch == _STAR_POWER_NOTE:
            kind = SpanKind.PHRASE if pitch in _PHRASE_NOTES else SpanKind.STAR_POWER
            out.spans.append(
                Span(
                    kind=kind,
                    start=tm.seconds_at(start),
                    end=tm.seconds_at(end),
                    tick=start,
                    tick_end=end,
                )
            )
        elif pitch in _PITCHED or pitch in _PERCUSSION:
            out.notes.append(_vocal_note(pitch, start, end, lyric_at.get(start, ""), tm))
    note_end = {n.tick: n.offset for n in out.notes}
    for tick, text in pending_lyrics:
        out.lyrics.append(
            Lyric(time=tm.seconds_at(tick), text=text, end=note_end.get(tick), tick=tick)
        )
    return out


def _pair_vocals(
    track: mido.MidiTrack, tm: TempoMap, out: Track
) -> tuple[list[tuple[int, str]], list[tuple[int, int, int]]]:
    """(lyrics as (tick, text), notes as (pitch, start, end)); bracketed text goes onto `out`."""
    open_notes: dict[int, list[int]] = {}
    pending_lyrics: list[tuple[int, str]] = []
    closed: list[tuple[int, int, int]] = []
    for tick, msg in _absolute(track):
        if msg.type == "lyrics" or (msg.type == "text" and not msg.text.startswith("[")):
            pending_lyrics.append((tick, decode_text(msg.text)))
        elif _is_text(msg):
            text = decode_text(msg.text)
            out.text_events.append(TextEvent(time=tm.seconds_at(tick), text=text, tick=tick))
        elif msg.type == "note_on" and msg.velocity > 0:
            open_notes.setdefault(msg.note, []).append(tick)
        elif msg.type in ("note_off", "note_on"):
            starts = open_notes.get(msg.note)
            if starts:
                closed.append((msg.note, starts.pop(0), tick))
    for pitch, starts in open_notes.items():  # unterminated notes: zero length
        closed.extend((pitch, s, s) for s in starts)
    return pending_lyrics, closed


def _vocal_note(pitch: int, start: int, end: int, lyric: str, tm: TempoMap) -> Note:
    flags: list[NoteFlag] = []
    if lyric.endswith("+"):
        flags.append(NoteFlag.SLIDE)
    if lyric.endswith(("#", "^")) or pitch in _PERCUSSION:
        flags.append(NoteFlag.PITCHLESS)
    return Note(
        onset=tm.seconds_at(start),
        offset=tm.seconds_at(end),
        pitch=None if pitch in _PERCUSSION else pitch,
        flags=tuple(flags),
        tick=start,
        tick_end=end,
    )
