"""`analysis.json` schema v1 (SPEC F2.2, F2.3, AC5-AC7; ADR-003, ADR-008).

One file per song feeds every output (ADR-003). Shape:

    AnalysisFile
      schema_version   "1.0"
      source           what was analysed (input kind, audio hash, title/artist, duration)
      song             song-level fields: tuning, tempo map, key, chords, sections, lyrics
      stems            stem name -> separated audio (ADR-007 model per stem)
      parts            part name -> transcribed Track (shared event model, `t2.schema.events`)
      review           per-span confidence + review flags (v1 confidence pattern)
      run              engine version, per-stage timing and cache hits, peak VRAM (AC5, AC6)

Every detected field is wrapped in `Detected`, which names the detector (F2.3), records its status so a
failure is visible in the file while other stems still finish (AC7), and marks overrides from a tab or
reference chart (F2.3, T15). `t2 run` (T8d) writes a skeleton where every `Detected` is `pending` with
`value=None`; each detector task (T9-T15) fills its own.

Serialisation (T8b implements it): field names as written here; enums and Literals as strings; tuples
as arrays; `None` as null; `dict` keys as JSON object keys; times as float seconds. Unknown fields are
rejected (strict), because the engine, its validator and the app ship together.

Generic `Detected[T]`: resolve `T` with `field_types()` below, never by hand.
"""

import types
import typing
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any, Literal

from t2.schema.events import Lyric, Part, Section, TempoMap, Track

#: Major.minor. Minor: an added optional field or enum value (old files stay valid). Major: a rename,
#: removal or change of meaning (readers refuse other majors). Bump it in the same commit as the change.
#: 1.2 (R21d): `TempoMap.origin_s`. 1.1 (S2a): NoteFlag flam/disco/disco_noflip, SpanKind flam/open/versus/raw_note.
SCHEMA_VERSION = "1.2"

#: Stems by the part they feed, named like Clone Hero's audio files (F3.2) rather than by a model's
#: output name; `StemAudio.model_stem` records which model output it was (e.g. keys <- htdemucs `other`).
StemName = Literal["drums", "bass", "guitar", "keys", "vocals"]

Status = Literal["pending", "ok", "failed", "skipped"]

#: detector: a model or algorithm ran; override: a supplied tab/MIDI replaced the output;
#: reference: a supplied CH chart replaced it; input: given by the user (pre-split stems, metadata).
SourceKind = Literal["detector", "override", "reference", "input"]


# ── Provenance and the Detected envelope ────────────────────────────────────────


@dataclass(slots=True)
class Provenance:
    """Who produced a field (F2.3) and from what.

    `detector` is a dotted name: family then tool, e.g. `v1.key`, `v1.chords.chroma`, `beat_this`,
    `strum.drums`, `strum.tempo`, `lrclib`, `separation.htdemucs_ft`, `override.gp`, `reference.chart`.
    `inputs` names the fields it read, as paths into this file (`stems.drums`, `song.tempo`, `source`).
    """

    detector: str
    version: str = ""  # package version or commit (STRUM: vendored commit)
    source: SourceKind = "detector"
    settings: dict[str, Any] = field(
        default_factory=dict
    )  # JSON-serialisable, as given to the stage
    inputs: tuple[str, ...] = ()


@dataclass(slots=True)
class Check:
    """A comparison of a field against another source, e.g. a reference chart (T15 'checks' mode)."""

    by: Provenance
    metric: str  # e.g. "onset_f1_100ms"
    value: float
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Detected[T]:
    """One detected field: value plus who made it, how sure it is, and whether it worked.

    Invariants (T8b's validator enforces them): status `ok` has a value; `pending`/`failed`/`skipped`
    have `value=None`; `failed` has an `error`. A failure carries StageError's message and remedy (AC7).
    """

    by: Provenance
    status: Status = "pending"
    value: T | None = None
    confidence: float | None = (
        None  # field-level 0..1 (e.g. key or tempo confidence); spans go in review
    )
    error: str | None = None
    remedy: str | None = None
    seconds: float | None = (
        None  # detector runtime (T14 timings); None on a cache hit or when not run
    )
    checks: list[Check] = field(default_factory=list)


# ── Source ──────────────────────────────────────────────────────────────────────


@dataclass(slots=True)
class Source:
    """What was analysed (F2.4)."""

    kind: Literal["file", "youtube", "stems"]
    uri: str  # path or URL as given on the command line
    audio_sha256: str  # the mix's hash; for a stems folder, sha256 of the sorted stem hashes (T14)
    duration: float
    sample_rate: int
    channels: int
    audio_path: str | None = (
        None  # the ingested mix, relative to the song folder (POSIX separators)
    )
    title: str | None = None
    artist: str | None = None
    album: str | None = None


# ── Song level ──────────────────────────────────────────────────────────────────


@dataclass(slots=True)
class Tuning:
    """Global tuning offset (v1 `analysis/tuning.py`)."""

    cents: float  # offset from A440 equal temperament
    reference_hz: float  # the A4 that fits best


@dataclass(slots=True)
class Key:
    """Global key (v1 `analysis/key.py`)."""

    tonic: str  # pitch class, sharps: "C", "C#", ... "B"
    mode: str  # "major", "minor" or another mode name


@dataclass(slots=True)
class Chord:
    """One chord segment (v1 `ChordSegment`)."""

    start: float
    end: float
    root: str  # pitch class, or "N" for no chord
    quality: str  # "maj", "min", "7", "maj7", "min7", "dim", "aug", "sus4", ... ("" for N)
    bass: str | None = None  # slash-chord bass pitch class
    confidence: float | None = None


@dataclass(slots=True)
class SongAnalysis:
    """Song-level fields (F2.2). Default detectors per F2.3 in the comments."""

    tuning: Detected[Tuning]  # v1.tuning (T9)
    tempo: Detected[TempoMap]  # strum.tempo, cross-checked by beat_this (T9 beats, T13 map)
    key: Detected[Key]  # v1.key (T9)
    chords: Detected[list[Chord]]  # v1.chords.chroma by default (T9, chord ADR)
    sections: Detected[list[Section]]  # strum.sections (T13)
    #: Word-level lyric text with times (lrclib first, else whisper; T12). The vocals Track's own
    #: `lyrics` are syllables placed on notes and may read this field (`inputs=("song.lyrics", ...)`).
    lyrics: Detected[list[Lyric]]


# ── Stems and parts ─────────────────────────────────────────────────────────────


@dataclass(slots=True)
class StemAudio:
    """One separated (or supplied) stem file (ADR-007)."""

    path: str  # relative to the song folder, POSIX separators
    model: str | None  # separation model; None when supplied as input (pre-split stems folder)
    model_stem: str | None  # that model's output name, e.g. "other" for keys from htdemucs
    sample_rate: int
    channels: int
    duration: float
    rms_median: float | None = None  # median frame RMS; STRUM's envelope screen reads it (AC9)
    sha256: str | None = None


# ── Review spans ────────────────────────────────────────────────────────────────


@dataclass(slots=True)
class ReviewSpan:
    """A time range with a confidence score and review flags (v1 confidence pattern, F4.3 heat-map).

    `flags` are snake_case reason codes. Initial set: `low_confidence` (least-confident share of this
    field, relative to the song as in v1), `tempo_disagreement` (T13), `detector_failed`,
    `override_mismatch` (T15), `out_of_envelope` (AC9). Detectors may add codes; document them in ADR-008.
    """

    target: str  # path of the field it is about: "song.tempo", "parts.drums", "song.chords"
    start: float
    end: float
    detector: str  # who raised it
    score: float | None = None  # 0..1 confidence over the span
    flags: tuple[str, ...] = ()
    message: str | None = None


# ── Run record ──────────────────────────────────────────────────────────────────


@dataclass(slots=True)
class StageTiming:
    """One stage of the run, mirroring `t2.jobs.StageRecord` (T8c) minus its outputs."""

    stage: str
    key: str  # cache key
    status: Literal["ok", "failed", "skipped"]
    hit: bool  # served from cache (AC6)
    seconds: float
    error: str | None = None
    remedy: str | None = None


@dataclass(slots=True)
class RunInfo:
    """How this file was made (AC5 runtime + peak VRAM, AC6 cache hits)."""

    engine_version: str
    created_at: str  # ISO 8601 with offset
    device: str  # "cuda" or "cpu"
    seconds: float  # whole run
    peak_vram_mb: float | None = None
    stages: list[StageTiming] = field(default_factory=list)


# ── The file ────────────────────────────────────────────────────────────────────


@dataclass(slots=True)
class AnalysisFile:
    """Root of `analysis.json`."""

    source: Source
    song: SongAnalysis
    run: RunInfo
    stems: dict[StemName, Detected[StemAudio]] = field(default_factory=dict)
    #: Part -> detector output Track (`difficulty=None`). Vocals: `vocals` for the lead and
    #: `harm1..3` for harmonies, all from the vocals stem.
    parts: dict[Part, Detected[Track]] = field(default_factory=dict)
    review: list[ReviewSpan] = field(default_factory=list)
    schema_version: str = SCHEMA_VERSION


# ── Type helper for T8b (schema export, from_dict) ──────────────────────────────


def field_types(tp: Any) -> dict[str, Any]:
    """Field name -> concrete type for a dataclass or a parameterised generic like `Detected[Key]`.

    Why: `Detected` is generic, so `dataclasses.fields(Detected)` reports `T | None`; the schema exporter
    and the deserialiser both need `Key | None`. Doing the substitution in one place keeps them agreeing.
    """
    origin = typing.get_origin(tp) or tp
    if not is_dataclass(origin):
        raise TypeError(f"not a dataclass: {tp!r}")
    hints = typing.get_type_hints(origin)
    params = getattr(origin, "__type_params__", ())
    args = typing.get_args(tp)
    if params and args:
        mapping = dict(zip(params, args, strict=True))
        hints = {k: _substitute(v, mapping) for k, v in hints.items()}
    return {f.name: hints[f.name] for f in fields(origin)}


def _substitute(tp: Any, mapping: dict[Any, Any]) -> Any:
    if isinstance(tp, typing.TypeVar):
        return mapping.get(tp, tp)
    args = typing.get_args(tp)
    if not args:
        return tp
    new = tuple(_substitute(a, mapping) for a in args)
    if new == args:
        return tp  # nothing generic inside (also keeps Literal[...] untouched)
    origin = typing.get_origin(tp)
    if origin in (types.UnionType, typing.Union):
        out = new[0]
        for a in new[1:]:
            out = out | a
        return out
    return origin[new] if origin is not None else tp
