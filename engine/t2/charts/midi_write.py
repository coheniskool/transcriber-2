"""`notes.mid` serialiser (T17b): a `Chart` to the file S2 (`midi_notes.read_midi_chart`) reads.

The inverse of `docs/chart-encoding.md`'s `.mid` column. Per ADR-008 the raw encoding (lanes, velocities,
`flags`, marker `Span`s, text events) is written back as held, so a parsed `.mid` survives a round trip.
Where a generated chart states only the resolved meaning (`Note.kind`, lane `OPEN`, `DrumHit.cymbal`, a
flag with no span), the marker that encodes it is added.

- Events use `tick` / `tick_end`; an event without them is placed with `TempoMap.tick_at`.
- `Track.settings` read: `hopo_threshold_ticks`, `drum_type`, `chart_dynamics`. song.ini is T17c's: a pro
  drums chart with no tom at all, or a generated one with 2+ solos and no star power, needs `pro_drums` /
  `multiplier_note = 116` there to be read as meant.
- Vocal flags `SLIDE` / `PITCHLESS` come from the lyric's own '+' / '#' / '^', which the builder writes.
- Instrument-wide `.mid` notes (103-127) are the union over the part's difficulties.
- Not kept, because the model does not hold them: drum note lengths, marker velocities, channels, and
  tracks S2 does not decode (venue, beat, pro keys, ...).
- Text is written as UTF-8. A parsed `.mid` with latin-1 text therefore reads back the same but is not
  byte for byte equal.
"""

from __future__ import annotations

import bisect
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

import mido

from t2.charts.midi_notes import (
    _DIFFS,
    _DRUM_BASE,
    _FRET_BASE,
    _SYSEX_HEADER,
    _SYSEX_OPEN,
    _SYSEX_TAP,
    _TOM_MARKERS,
)
from t2.schema import Chart, Note, NoteFlag, Span, SpanKind, Track
from t2.schema.events import OPEN

_PART_NAMES = {
    "guitar": "PART GUITAR",
    "guitar_coop": "PART GUITAR COOP",
    "rhythm": "PART RHYTHM",
    "bass": "PART BASS",
    "keys": "PART KEYS",
    "drums": "PART DRUMS",
    "vocals": "PART VOCALS",
    "harm1": "PART HARM1",
    "harm2": "PART HARM2",
    "harm3": "PART HARM3",
}
_VOCAL_PARTS = ("vocals", "harm1", "harm2", "harm3")
_DEFAULT_RESOLUTION = 480
_VELOCITY = 100
_LANE_NOTES = {SpanKind.TREMOLO: 126, SpanKind.ROLL: 126, SpanKind.TRILL: 127, SpanKind.SWELL: 127}
#: A lane with no written velocity: the value that reaches the lowest difficulty carrying it.
_LANE_VELOCITY = {"easy": 30, "medium": 40, "hard": 50, "expert": _VELOCITY}
_TOM_NOTES = {kind: note for note, (_, kind) in _TOM_MARKERS.items()}
_TOM_LANES = {lane: note for note, (lane, _) in _TOM_MARKERS.items()}

# A note to write: (note number, start tick, end tick, velocity).
_Key = tuple[int, int, int, int]


def write_midi_chart(chart: Chart, path: Path | str) -> None:
    """Write `chart` as a Clone Hero `notes.mid`.

    Raises `ValueError` for what `.mid` cannot say: an undecoded part (`pro_*`, `ghl_*`), or difficulties
    that disagree on tom vs cymbal at one tick.
    """
    w = _Writer(chart)
    mid = mido.MidiFile(type=1, ticks_per_beat=w.resolution)
    mid.tracks.append(w.tempo_track())
    events = w.events_track()

    parts: dict[str, list[Track]] = {}
    for t in chart.tracks:
        if t.part not in _PART_NAMES:
            raise ValueError(f"part {t.part!r} is never written to notes.mid")
        parts.setdefault(t.part, []).append(t)
    for part, tracks in parts.items():
        if part in _VOCAL_PARTS:
            mid.tracks.append(w.vocal_track(part, tracks[0]))
        elif part == "drums":
            mid.tracks.append(w.drum_track(tracks))
        else:
            mid.tracks.append(w.fret_track(part, tracks))
    if events is not None:
        mid.tracks.insert(1, events)
    mid.save(str(path))


class _Items:
    """The messages of one track, collected at absolute ticks."""

    def __init__(self) -> None:
        self._items: list[tuple[tuple, mido.Message | mido.MetaMessage]] = []

    def add(self, tick: int, msg: mido.Message | mido.MetaMessage) -> None:
        """A text-like event: before any note at its tick, in the order added."""
        self._items.append(((tick, -1, len(self._items)), msg))

    def pair(self, start: int, end: int, on, off, *, fifo: bool = False) -> None:
        """An on/off pair, ordered so the reader's pairing gives back the same span: at one tick the
        ends come first; new spans open longest first (S2 pairs the latest open one) or shortest first
        (`fifo`, the vocal reader); a zero-length pair stays adjacent."""
        n = len(self._items)
        if end <= start:
            self._items.append(((start, 1, 1, n, 0), on))
            self._items.append(((start, 1, 1, n, 1), off))
        else:
            self._items.append(((start, 1, 0, end if fifo else -end, n), on))
            self._items.append(((end, 0, n), off))

    def notes(self, notes: list[_Key], *, fifo: bool = False) -> None:
        """Note pairs; spans of one note number that cross each other go on separate channels."""
        open_ends: dict[tuple[int, int], list[int]] = defaultdict(list)  # (note, channel) -> ends
        for note, start, end, vel in sorted(notes, key=lambda k: (k[0], k[1], -k[2])):
            channel = 0
            while not fifo:
                stack = open_ends[note, channel]
                while stack and stack[-1] <= start:
                    stack.pop()
                if not stack or end <= stack[-1]:
                    stack.append(end)
                    break
                channel += 1
            self.pair(
                start,
                end,
                mido.Message("note_on", note=note, velocity=vel, channel=channel),
                mido.Message("note_off", note=note, velocity=0, channel=channel),
                fifo=fifo,
            )

    def track(self, name: str | None = None) -> mido.MidiTrack:
        out = mido.MidiTrack()
        if name:
            out.append(mido.MetaMessage("track_name", name=name, time=0))
        last = 0
        for key, msg in sorted(self._items, key=lambda x: x[0]):
            out.append(msg.copy(time=key[0] - last))
            last = key[0]
        out.append(mido.MetaMessage("end_of_track", time=0))
        return out


class _Writer:
    def __init__(self, chart: Chart):
        self.chart = chart
        self.tempo = chart.tempo
        self.resolution = chart.tempo.resolution or _DEFAULT_RESOLUTION

    # ── Positions and text ──────────────────────────────────────────────────────

    def tick(self, tick: int | None, seconds: float) -> int:
        return tick if tick is not None else self.tempo.tick_at(seconds)

    def span_ticks(self, s: Span) -> tuple[int, int]:
        return self.tick(s.tick, s.start), self.tick(s.tick_end, s.end)

    def text(self, text: str, kind: str = "text") -> mido.MetaMessage:
        text = text.encode("utf-8").decode("latin-1")  # mido encodes latin-1: UTF-8 bytes
        if kind == "lyrics":
            return mido.MetaMessage("lyrics", text=text)
        return mido.MetaMessage(kind, text=text)

    def track_text(self, items: _Items, tick: int, text: str) -> None:
        """A track text event; `sysex:..` is S2's spelling of a sysex it does not model."""
        if text.startswith("sysex:"):
            data = [int(b, 16) for b in text[6:].split()]
            items.add(tick, mido.Message("sysex", data=data))
        else:
            items.add(tick, self.text(text))

    # ── Song-wide tracks ────────────────────────────────────────────────────────

    def tempo_track(self) -> mido.MidiTrack:
        items = _Items()
        for c in self.tempo.tempos:
            tempo = round(60_000_000 / c.bpm)
            items.add(self.tick(c.tick, c.time), mido.MetaMessage("set_tempo", tempo=tempo))
        for s in self.tempo.time_signatures:
            items.add(
                self.tick(s.tick, s.time),
                mido.MetaMessage(
                    "time_signature", numerator=s.numerator, denominator=s.denominator
                ),
            )
        return items.track()

    def events_track(self) -> mido.MidiTrack | None:
        items = _Items()
        texts = [(self.tick(e.tick, e.time), e.text) for e in self.chart.events]
        # Drum lane 120 is a big rock ending only from a [coda] on.
        bre = [
            self.span_ticks(s)[0]
            for t in self.chart.tracks
            if t.part == "drums"
            for s in t.spans
            if s.kind == SpanKind.BIG_ROCK_ENDING
        ]
        has_coda = any(x.strip().strip("[]").strip().lower() == "coda" for _, x in texts)
        if bre and not has_coda:
            texts.append((min(bre), "[coda]"))
        for tick, text in texts:
            items.add(tick, self.text(text))
        for s in self.chart.sections:
            items.add(self.tick(s.tick, s.start), self.text(f"[section {s.name}]"))
        return items.track("EVENTS") if texts or self.chart.sections else None

    # ── Vocals ──────────────────────────────────────────────────────────────────

    def vocal_track(self, part: str, track: Track) -> mido.MidiTrack:
        items = _Items()
        for e in track.text_events:
            # an unbracketed `text` would be read as a lyric, a marker is not
            kind = "text" if e.text.startswith("[") else "marker"
            items.add(self.tick(e.tick, e.time), self.text(e.text, kind))
        for lyric in track.lyrics:
            items.add(self.tick(lyric.tick, lyric.time), self.text(lyric.text, "lyrics"))
        notes: list[_Key] = []
        for n in track.notes:
            pitch = 96 if n.pitch is None else n.pitch
            start, end = self.tick(n.tick, n.onset), self.tick(n.tick_end, n.offset)
            notes.append((pitch, start, end, n.velocity or _VELOCITY))
        seen: Counter = Counter()
        for s in track.spans:
            start, end = self.span_ticks(s)
            if s.kind == SpanKind.STAR_POWER:
                notes.append((116, start, end, _VELOCITY))
            elif s.kind == SpanKind.PHRASE:
                # two identical phrases are the 105 + 106 pair of a harmony / face-off chart
                notes.append((105 + seen[start, end] % 2, start, end, _VELOCITY))
                seen[start, end] += 1
        items.notes(notes, fifo=True)
        return items.track(_PART_NAMES[part])

    # ── Instruments ─────────────────────────────────────────────────────────────

    def instrument_notes(self, tracks: list[Track]) -> Counter:
        """Instrument-wide notes (103+) and unmapped notes: the union of every difficulty's spans."""
        lowest: dict[tuple[SpanKind, int, int], str] = {}
        for t in sorted(tracks, key=lambda t: _rank(t.difficulty)):
            for s in t.spans:
                if s.kind in _LANE_NOTES:
                    lowest.setdefault((s.kind, *self.span_ticks(s)), t.difficulty or "expert")
        union: Counter = Counter()
        for t in tracks:
            mine: Counter = Counter()
            for s in t.spans:
                start, end = self.span_ticks(s)
                vel, note = _VELOCITY, None
                if s.kind == SpanKind.STAR_POWER:
                    note = 103 if s.value == "103" else 116
                elif s.kind == SpanKind.SOLO:
                    note = 103
                elif s.kind == SpanKind.TAP and s.value != "sysex":
                    note = 104
                elif s.kind == SpanKind.VERSUS:
                    note = 106 if s.value == "2" else 105
                elif s.kind == SpanKind.FLAM:
                    note = 109
                elif s.kind in _TOM_NOTES:
                    note = _TOM_NOTES[s.kind]
                elif s.kind in (SpanKind.FILL, SpanKind.BIG_ROCK_ENDING):
                    note = 120
                elif s.kind in _LANE_NOTES:
                    note = _LANE_NOTES[s.kind]
                    vel = int(s.value or _LANE_VELOCITY[lowest[s.kind, start, end]])
                elif s.kind == SpanKind.RAW_NOTE:
                    note, vel = (int(x) for x in s.value.split(":"))
                if note is not None:
                    mine[note, start, end, vel] += 1
            union |= mine  # a copy per difficulty counts once; real duplicates stay
        if self.chart.format != "mid":  # CH's docs want all of 120-124 for a fill / ending
            for (note, start, end, vel), n in list(union.items()):
                if note == 120:
                    for extra in range(121, 125):
                        union[extra, start, end, vel] = max(union[extra, start, end, vel], n)
        return union

    def texts(self, items: _Items, tracks: list[Track]) -> list[str]:
        texts = [(self.tick(e.tick, e.time), e.text) for t in tracks for e in t.text_events]
        for tick, text in sorted(texts, key=lambda x: x[0]):
            self.track_text(items, tick, text)
        return [text.strip().strip("[]") for _, text in texts]

    def fret_track(self, part: str, tracks: list[Track]) -> mido.MidiTrack:
        items = _Items()
        names = self.texts(items, tracks)
        notes: list[_Key] = []
        enhanced = False
        for t in tracks:
            diff = t.difficulty or "expert"
            base, byte = _FRET_BASE[diff], _DIFFS.index(diff)
            opens = self.covering(t, SpanKind.OPEN)
            for s in t.spans:
                if s.kind == SpanKind.OPEN:
                    self.sysex(items, byte, _SYSEX_OPEN, *self.span_ticks(s))
                elif s.kind == SpanKind.TAP and s.value == "sysex":
                    self.sysex(items, byte, _SYSEX_TAP, *self.span_ticks(s))
                elif s.kind in (SpanKind.FORCE_HOPO, SpanKind.FORCE_STRUM):
                    off = 6 if s.kind == SpanKind.FORCE_HOPO else 7
                    notes.append((base + off, *self.span_ticks(s), _VELOCITY))
            for n in t.notes:
                if n.lane is None:
                    raise ValueError(f"{part}/{diff}: a note has no lane")
                start, end = self.tick(n.tick, n.onset), self.tick(n.tick_end, n.offset)
                if opens(start):
                    off = 1  # any gem under a sysex open is read as the open note
                elif n.lane == OPEN:
                    off, enhanced = 0, True
                else:
                    off = n.lane + 1
                notes.append((base + off, start, end, n.velocity or _VELOCITY))
            self.add_forcing(items, notes, t, base, byte)
        if enhanced and "ENHANCED_OPENS" not in names:
            items.add(0, self.text("[ENHANCED_OPENS]"))
        notes += self.instrument_notes(tracks).elements()
        items.notes(notes)
        return items.track(_PART_NAMES[part])

    def covering(self, track: Track, kind: SpanKind):
        """tick -> is it inside one of the track's `kind` spans (S2's half-open rule)."""
        spans = sorted(self.span_ticks(s) for s in track.spans if s.kind == kind)
        starts = [s for s, _ in spans]
        reach, furthest = [], 0
        for s, e in spans:
            furthest = max(furthest, e, s + 1)  # a zero-length span covers its own tick
            reach.append(furthest)

        def covers(tick: int) -> bool:
            i = bisect.bisect_right(starts, tick)
            return i > 0 and tick < reach[i - 1]

        return covers

    def sysex(self, items: _Items, diff: int, kind: int, start: int, end: int) -> None:
        on, off = (
            mido.Message("sysex", data=[*_SYSEX_HEADER, diff, kind, state]) for state in (1, 0)
        )
        items.pair(start, end, on, off)

    def add_forcing(
        self, items: _Items, notes: list[_Key], track: Track, base: int, byte: int
    ) -> None:
        """Markers for notes whose flags or `kind` no span of the track already says."""
        hopo = self.covering(track, SpanKind.FORCE_HOPO)
        strum = self.covering(track, SpanKind.FORCE_STRUM)
        tapped = self.covering(track, SpanKind.TAP)
        threshold = int(track.settings.get("hopo_threshold_ticks", 1 + self.resolution // 3))

        def position(n: Note) -> int:
            return self.tick(n.tick, n.onset)

        prev: tuple[int, set[int]] | None = None
        for tick, group in groupby(sorted(track.notes, key=position), key=position):
            chord = list(group)
            flags = {f for n in chord for f in n.flags}
            kinds = {n.kind for n in chord}
            lanes = {n.lane for n in chord}
            natural = False
            if prev is not None and tick - prev[0] <= threshold and len(lanes) == 1:
                natural = not (lanes == prev[1] or (len(prev[1]) > 1 and lanes <= prev[1]))
            prev = (tick, lanes)

            tap = tapped(tick)
            if not tap and (NoteFlag.TAP in flags or "tap" in kinds):
                self.sysex(items, byte, _SYSEX_TAP, tick, tick + 1)
                tap = True
            forced_hopo, forced_strum = hopo(tick), strum(tick)
            want_hopo = NoteFlag.FORCE_HOPO in flags
            want_strum = NoteFlag.FORCE_STRUM in flags
            if not tap:  # `kind` says what no flag does
                resolved = (
                    "hopo"
                    if forced_hopo or want_hopo
                    else "strum"
                    if forced_strum or want_strum
                    else ("hopo" if natural else "strum")
                )
                if "hopo" in kinds and resolved != "hopo":
                    want_hopo = True
                elif "strum" in kinds and resolved != "strum":
                    want_strum = True
            if want_hopo and not forced_hopo:
                notes.append((base + 6, tick, tick + 1, _VELOCITY))
            if want_strum and not forced_strum:
                notes.append((base + 7, tick, tick + 1, _VELOCITY))

    def drum_track(self, tracks: list[Track]) -> mido.MidiTrack:
        items = _Items()
        names = self.texts(items, tracks)
        flagged = any(
            f in (NoteFlag.ACCENT, NoteFlag.GHOST) for t in tracks for h in t.hits for f in h.flags
        )
        dynamics = flagged or any(t.settings.get("chart_dynamics") for t in tracks)
        if dynamics and "ENABLE_CHART_DYNAMICS" not in names:
            items.add(0, self.text("[ENABLE_CHART_DYNAMICS]"))

        hits: list[tuple[int, int, int]] = []  # (note, tick, velocity)
        for t in tracks:
            base = _DRUM_BASE[t.difficulty or "expert"]
            for h in t.hits:
                note = base - 1 if NoteFlag.DOUBLE_KICK in h.flags else base + h.lane
                vel = h.velocity or _VELOCITY
                if NoteFlag.ACCENT in h.flags:
                    vel = 127
                elif NoteFlag.GHOST in h.flags:
                    vel = 1
                elif dynamics:
                    vel = min(max(vel, 2), 126)
                hits.append((note, self.tick(h.tick, h.time), vel))
        notes = self.instrument_notes(tracks)
        self.add_drum_markers(notes, tracks)

        # A hit has no length in the model: a 1/32 note, cut short at the next one on the same note.
        starts: dict[int, list[int]] = defaultdict(list)
        for note, tick, _ in sorted(hits):
            starts[note].append(tick)
        out = list(notes.elements())
        for note, tick, vel in hits:
            i = bisect.bisect_right(starts[note], tick)
            end = tick + max(self.resolution // 8, 1)
            if i < len(starts[note]):
                end = min(end, starts[note][i])
            out.append((note, tick, end, vel))
        items.notes(out)
        return items.track(_PART_NAMES["drums"])

    def add_drum_markers(self, notes: Counter, tracks: list[Track]) -> None:
        """Flam and pro-drums tom markers for hits that state them without a span; then check every
        pro hit reads back as stated (tom markers are shared by all difficulties)."""
        pro = any(
            t.settings.get("drum_type", "four_lane_pro") == "four_lane_pro" for t in tracks
        ) and any(h.cymbal is not None for t in tracks for h in t.hits)
        flam = _merged(notes, 109)
        toms = {n: _merged(notes, n) for n in _TOM_MARKERS}
        for t in tracks:
            for h in t.hits:
                tick = self.tick(h.tick, h.time)
                if NoteFlag.FLAM in h.flags and not flam(tick):
                    notes[109, tick, tick + 1, _VELOCITY] = 1
                note = _TOM_LANES.get(h.lane)
                if note is None or toms[note](tick):
                    continue
                if NoteFlag.TOM_MARKER in h.flags or (pro and h.cymbal is False):
                    notes[note, tick, tick + 1, _VELOCITY] = 1
        if not pro:
            return
        toms = {n: _merged(notes, n) for n in _TOM_MARKERS}
        for t in tracks:
            for h in t.hits:
                note = _TOM_LANES.get(h.lane)
                tick = self.tick(h.tick, h.time)
                if note is not None and h.cymbal and toms[note](tick):
                    raise ValueError(
                        f"drums/{t.difficulty}: tick {tick} lane {h.lane} is a cymbal, but another "
                        "difficulty has a tom there; .mid tom markers apply to all difficulties"
                    )


def _rank(difficulty: str | None) -> int:
    return _DIFFS.index(difficulty or "expert")


def _merged(notes: Counter, number: int):
    """tick -> is it covered by a marker note `number` (S2's half-open rule)."""
    spans = [(s, e) for n, s, e, _ in notes if n == number]
    return lambda tick: any(s == tick or s <= tick < e for s, e in spans)
