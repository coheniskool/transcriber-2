"""Shared note event model (ADR-008): one vocabulary for detector output and for charts.

Why one model: `analysis.json` (T8-T15), the chart parser (S2), the chart writer (T17), the difficulty
reducer (T18), lint (T19) and the chart bench (T20) all compare or convert the same kinds of events. If
the transcription side and the chart side each had their own note type, every comparison would need a
converter, and the converters would drift. So both sides use these classes:

- detector output is a `Track` with `difficulty=None` ("what was heard"), times in seconds, no ticks;
- a parsed or generated chart is a `Chart` whose `Track`s each carry a difficulty, with ticks kept so a
  `.chart`/`.mid` round trip is lossless (SPEC-chart-style §11 decision 3).

Conventions (every consumer relies on these):
- Times are seconds (float). In `analysis.json` they are seconds from the start of the source audio. In a
  `Chart` they are seconds from chart tick 0; add `Chart.audio_offset` to reach audio time.
- `tick`/`tick_end` are the chart's own integer positions, set only when the event came from or is written
  to a chart; `TempoMap.resolution` gives ticks per quarter note. `None` means "not a chart event".
- `confidence` is 0..1 and `None` when the source gives none (a human chart has none).
- `pitch` is a MIDI note number (int). Sub-semitone tuning lives once, at song level (`Tuning.cents`).
- `velocity` is MIDI 1..127, `None` when unknown.
- Lane numbers follow the `.chart` note numbers, so S2 stores what the file says (constants below).
- `flags` hold the *raw encoding* (what the file said); resolved meaning lives in typed fields
  (`Note.kind`, `DrumHit.cymbal`). Keeping both lets S3 analyse resolved notes and T17 re-write exactly.
- Anything a parser cannot place in a typed field is kept verbatim as a `TextEvent`, never dropped.

Adding a value to an enum, or an optional field, is a minor schema bump; renaming or removing is major
(see `t2.schema.analysis.SCHEMA_VERSION`).
"""

import bisect
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal

# ── Vocabularies ────────────────────────────────────────────────────────────────

#: Instrument parts. Names match `t2.data.chartio` (T4b) so the library index and S2 agree.
#: `harm1..3` are vocal harmony parts; `pro_*` and `ghl_*` are parsed for analysis, never written
#: (SPEC-chart-style §4.2 item 6).
Part = Literal[
    "guitar",
    "bass",
    "rhythm",
    "guitar_coop",
    "drums",
    "keys",
    "vocals",
    "harm1",
    "harm2",
    "harm3",
    "pro_keys",
    "pro_guitar",
    "pro_bass",
    "ghl_guitar",
    "ghl_bass",
]

#: Chart difficulties. A `Track` with `difficulty=None` is detector output, not a chart.
Difficulty = Literal["expert", "hard", "medium", "easy"]

#: Resolved 5-fret note type, after applying forced flags and the natural-HOPO threshold.
NoteKind = Literal["strum", "hopo", "tap"]

# 5-fret lanes (guitar, bass, rhythm, 5-lane keys). Values are the `.chart` note numbers.
GREEN, RED, YELLOW, BLUE, ORANGE = 0, 1, 2, 3, 4
OPEN = 7

# Drum lanes. Values are the `.chart` drum note numbers; 0-4 also match STRUM's `DrumHit.lane`.
KICK, SNARE, DRUM_YELLOW, DRUM_BLUE, DRUM_GREEN_4LANE = 0, 1, 2, 3, 4
#: Fifth pad on 5-lane (Guitar Hero) drums; lane 4 is then orange.
DRUM_GREEN_5LANE = 5


class NoteFlag(StrEnum):
    """Per-event encoding flags, stored as the source wrote them (raw, not resolved)."""

    FORCE_FLIP = "force_flip"  # .chart N 5: flips the natural strum/HOPO state
    FORCE_HOPO = "force_hopo"  # .mid: forced HOPO marker covers this note
    FORCE_STRUM = "force_strum"  # .mid: forced strum marker covers this note
    TAP = "tap"  # .chart N 6, or a .mid tap marker covers this note
    OPEN = "open"  # open note (lane OPEN); kept as a flag too because .mid encodes it several ways
    CYMBAL_MARKER = "cymbal_marker"  # .chart N 66-68 (pro drums: default is tom)
    TOM_MARKER = "tom_marker"  # .mid 110-112 covers this hit (pro drums: default is cymbal)
    ACCENT = "accent"  # .chart N 34-38 / .mid velocity 127
    GHOST = "ghost"  # .chart N 40-44 / .mid velocity 1
    DOUBLE_KICK = "double_kick"  # .chart N 32 / .mid 95 (Expert+ kick)
    PITCHLESS = "pitchless"  # vocals: talky (lyric '#' or '^'); pitch kept but not judged
    SLIDE = "slide"  # vocals: '+' continuation note joined to the previous one
    FLAM = "flam"  # .mid 109 covers this drum hit (S2a)
    DISCO = "disco"  # drums: inside a `mix ... d` disco-flip section (red/yellow hits) (S2a)
    DISCO_NOFLIP = "disco_noflip"  # drums: inside a `mix ... dnoflip` section (S2a)


class SpanKind(StrEnum):
    """Phrase-like markers that cover a time range of a track."""

    STAR_POWER = "star_power"  # overdrive phrase
    SOLO = "solo"
    PHRASE = "phrase"  # vocal phrase (.mid 105/106, .chart phrase_start/end)
    FILL = "fill"  # drum fill / overdrive activation (.mid 120-124)
    ROLL = "roll"  # single-lane drum roll (.mid 126)
    SWELL = "swell"  # two-lane drum roll (.mid 127)
    TREMOLO = "tremolo"  # 5-fret tremolo lane (.mid 126)
    TRILL = "trill"  # 5-fret trill lane (.mid 127)
    TOM_YELLOW = "tom_yellow"  # .mid 110 range, kept as written (resolved into DrumHit.cymbal)
    TOM_BLUE = "tom_blue"  # .mid 111
    TOM_GREEN = "tom_green"  # .mid 112
    FORCE_HOPO = "force_hopo"  # .mid forced-HOPO marker range, kept as written (resolved per note)
    FORCE_STRUM = "force_strum"  # .mid forced-strum marker range
    TAP = "tap"  # .mid tap marker range (note 104)
    RANGE_SHIFT = "range_shift"  # pro keys range shift; `value` holds the range
    BIG_ROCK_ENDING = "big_rock_ending"  # coda / BRE lanes
    FLAM = "flam"  # .mid drum flam marker (note 109) (S2a)
    OPEN = "open"  # .mid Phase Shift sysex open-note phrase, kept as written (S2a)
    VERSUS = "versus"  # .mid 105/106 / .chart S 0/1 on an instrument; `value` "1" or "2" (S2a)
    RAW_NOTE = "raw_note"  # a .mid note no rule maps (animations etc.); `value` "<note>:<velocity>"


# ── Events ──────────────────────────────────────────────────────────────────────


@dataclass(slots=True)
class Note:
    """One pitched or fretted note: a transcribed note (keys, guitar, bass, vocals) or a chart gem.

    A chord is several `Note`s with the same onset (and, in a chart, the same tick); it is derived,
    not stored, because `.mid` gives each lane its own length.
    """

    onset: float
    offset: float  # equals onset when there is no sustain / no length
    pitch: int | None = None  # MIDI pitch; None for 5-fret gems and drums-like unpitched notes
    lane: int | None = (
        None  # 5-fret / 5-lane-keys lane (GREEN..ORANGE, OPEN); None for pitched-only
    )
    velocity: int | None = None
    confidence: float | None = None
    kind: NoteKind | None = None  # resolved strum/HOPO/tap for 5-fret gems; None elsewhere
    flags: tuple[NoteFlag, ...] = ()
    tick: int | None = None
    tick_end: int | None = None  # tick + length; equals tick when there is no sustain


@dataclass(slots=True)
class DrumHit:
    """One drum hit (SPEC F2.2: `{time, lane, velocity, confidence}`)."""

    time: float
    lane: int  # KICK, SNARE, DRUM_YELLOW, DRUM_BLUE, DRUM_GREEN_4LANE / DRUM_GREEN_5LANE
    velocity: int | None = None
    confidence: float | None = None
    cymbal: bool | None = (
        None  # resolved pro-drums cymbal/tom; None when the source has no such info
    )
    flags: tuple[NoteFlag, ...] = ()
    tick: int | None = None


@dataclass(slots=True)
class Lyric:
    """A lyric word or syllable with its time.

    `text` is kept verbatim, including Clone Hero's syllable markers ('-', '=', '#', '^', '+', '$'), so a
    chart round trip is lossless; strip them for display.
    """

    time: float
    text: str
    end: float | None = None
    confidence: float | None = None
    tick: int | None = None


@dataclass(slots=True)
class Span:
    """A marker covering a time range of one track (star power, solo, vocal phrase, drum fill, ...)."""

    kind: SpanKind
    start: float
    end: float
    value: str | None = None  # extra payload, e.g. the pro-keys range for RANGE_SHIFT
    tick: int | None = None
    tick_end: int | None = None


@dataclass(slots=True)
class TextEvent:
    """Any event a parser does not model, kept verbatim so nothing is lost (lossless rule)."""

    time: float
    text: str
    tick: int | None = None


@dataclass(slots=True)
class Section:
    """A named song section ('Verse 1', 'Chorus'); from a detector (T13) or a chart's section events."""

    start: float
    name: str
    end: float | None = None  # None: runs to the next section or the song end
    confidence: float | None = None
    tick: int | None = None


# ── Tempo ───────────────────────────────────────────────────────────────────────


@dataclass(slots=True)
class TempoChange:
    time: float
    bpm: float
    tick: int | None = None


@dataclass(slots=True)
class TimeSignature:
    time: float
    numerator: int
    denominator: int
    tick: int | None = None


@dataclass(slots=True)
class Beat:
    """One detected beat (T9 `beat-this`, T13 STRUM grid). `confidence` follows v1 D13: per-beat."""

    time: float
    downbeat: bool = False
    confidence: float | None = None


@dataclass(slots=True)
class TempoMap:
    """Tempo changes, time signatures and beats.

    `resolution` (ticks per quarter note) is set for chart tempo maps; `None` for a detector's map
    until T17 picks a resolution to write it. The tick/time helpers below are the one conversion every
    chart consumer must share, so S2's parse and T17's write round-trip exactly.
    """

    tempos: list[TempoChange] = field(default_factory=list)
    time_signatures: list[TimeSignature] = field(default_factory=list)
    beats: list[Beat] = field(default_factory=list)
    resolution: int | None = None
    #: Audio time in seconds of tick 0 (R21d, schema 1.2). 0.0 for every map a detector or chart parse
    #: makes; a reference tempo map (`--reference-tempo`) sets it to where the reference's tick 0 falls
    #: in the audio. May be negative when the reference starts before the audio. Every time in
    #: `tempos`, `time_signatures` and `beats` is already in audio seconds; only the tick helpers use it.
    origin_s: float = 0.0

    def _anchors(self) -> tuple[list[int], list[float], list[float]]:
        """(ticks, seconds, seconds-per-tick) per tempo segment; needs ticks on every change."""
        if not self.resolution:
            raise ValueError("TempoMap.resolution is required for tick conversion")
        if any(c.tick is None for c in self.tempos):
            raise ValueError("every TempoChange needs a tick for tick conversion")
        changes = sorted(self.tempos, key=lambda c: c.tick)
        if not changes or changes[0].tick != 0:
            changes.insert(0, TempoChange(time=0.0, bpm=120.0, tick=0))  # .chart/.mid default
        ticks, secs, spt = [], [], []
        acc = self.origin_s
        for i, c in enumerate(changes):
            if i:
                acc += (c.tick - ticks[-1]) * spt[-1]
            ticks.append(c.tick)
            secs.append(acc)
            spt.append(60.0 / (c.bpm * self.resolution))
        return ticks, secs, spt

    def seconds_at(self, tick: int) -> float:
        """Chart time in seconds of `tick` (piecewise-constant tempo)."""
        ticks, secs, spt = self._anchors()
        i = max(bisect.bisect_right(ticks, tick) - 1, 0)
        return secs[i] + (tick - ticks[i]) * spt[i]

    def tick_at(self, seconds: float) -> int:
        """Nearest tick at chart time `seconds` (inverse of `seconds_at`)."""
        ticks, secs, spt = self._anchors()
        i = max(bisect.bisect_right(secs, seconds) - 1, 0)
        return ticks[i] + round((seconds - secs[i]) / spt[i])


# ── Containers ──────────────────────────────────────────────────────────────────


@dataclass(slots=True)
class Track:
    """All events of one part at one difficulty (or, with `difficulty=None`, one detector's output).

    Only the lists that fit the part are filled: drums use `hits`; 5-fret and keys use `notes`; vocals
    use `notes` + `lyrics` + PHRASE spans.
    """

    part: Part
    difficulty: Difficulty | None = None
    notes: list[Note] = field(default_factory=list)
    hits: list[DrumHit] = field(default_factory=list)
    lyrics: list[Lyric] = field(default_factory=list)
    spans: list[Span] = field(default_factory=list)
    text_events: list[TextEvent] = field(default_factory=list)
    #: Encoding settings that change how events read, as the source states them, e.g.
    #: `hopo_threshold_ticks`, `eighthnote_hopo`, `pro_drums`, `five_lane_drums`, `sustain_cutoff_ticks`.
    settings: dict[str, int | float | str | bool] = field(default_factory=dict)


@dataclass(slots=True)
class Chart:
    """A Clone Hero chart as events: S2's parse output and T17/T18's write input."""

    tempo: TempoMap
    format: Literal["chart", "mid"] | None = None  # source encoding; None when generated
    tracks: list[Track] = field(default_factory=list)
    sections: list[Section] = field(default_factory=list)
    events: list[TextEvent] = field(
        default_factory=list
    )  # global events ([music_start], [end], crowd)
    audio_offset: float = 0.0  # seconds; .chart `Offset` / song.ini `delay`, as encoded
    #: `[Song]` / song.ini fields as written (name, artist, charter, hopo_frequency, ...).
    meta: dict[str, str] = field(default_factory=dict)

    def track(self, part: Part, difficulty: Difficulty | None) -> Track | None:
        """The track for (part, difficulty), or None."""
        for t in self.tracks:
            if t.part == part and t.difficulty == difficulty:
                return t
        return None
