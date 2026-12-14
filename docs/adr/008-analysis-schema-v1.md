# ADR-008: `analysis.json` schema v1 and the shared note event model

Status: **Accepted** (Aaron, 2026-11-11). Proposed in T8a; real-song files from T8d and T8e validate against it.
Code: `engine/t2/schema/events.py` (event model), `engine/t2/schema/analysis.py` (`analysis.json` root).
Serves: SPEC F2.2, F2.3, AC5–AC7; ADR-003 (one file feeds every output); SPEC-chart-style §11 decision 3.

## Context

Every later task reads this schema. Detector output (T9–T15) and charts (parsed in S2, written in T17–T19,
scored in T20) describe the same things: notes, drum hits, lyrics, phrases, tempo. Two models would need
converters that drift. Charts must also round-trip losslessly, and a failed detector must be visible in the
file without stopping the others.

## Decision

1. **One event model for detector output and charts** (`events.py`). A `Track` holds one part's `notes`,
   `hits`, `lyrics`, `spans` and verbatim `text_events`. Detector output is a `Track` with
   `difficulty=None`; a `Chart` holds one `Track` per (part, difficulty) plus tempo, sections and global events.
2. **Seconds everywhere, ticks when the event comes from or goes to a chart.** `TempoMap.seconds_at` /
   `tick_at` is the single conversion S2 and T17 share. Chart time + `Chart.audio_offset` = audio time.
3. **Raw encoding and resolved meaning are both kept.** `Note.flags` / `DrumHit.flags` store what the file
   said (forced flip, tap, cymbal marker); `Note.kind` and `DrumHit.cymbal` store the resolved meaning.
   `.mid` marker ranges (forced HOPO, tom markers) are also kept as `Span`s. Anything a parser does not model
   becomes a `TextEvent`. Lane numbers are the `.chart` note numbers (drums 0–4 also match STRUM).
4. **Every detected field is a `Detected[T]` envelope**: `by` (a `Provenance`: detector name, version,
   source kind, settings, inputs), `status` (`pending`/`ok`/`failed`/`skipped`), `value`, field-level
   `confidence`, `error` + `remedy` (from `StageError`), runtime `seconds`, and `checks`. That one shape
   covers F2.3 (detector named on every field), AC7 (failure recorded, other fields still `ok`), T15
   overrides (`source="override"`/`"reference"`, or a `Check` in checks mode) and T8d's skeleton (all
   `pending`).
5. **Stems are named by the part they feed** (`drums`, `bass`, `guitar`, `keys`, `vocals`, matching Clone
   Hero's audio file names); `StemAudio.model` and `model_stem` record the ADR-007 source (keys ←
   `htdemucs` `other`). **Parts** are keyed separately, so vocals can carry `vocals` + `harm1..3` from one stem.
6. **Per-span confidence lives in `review`** (v1 pattern): `ReviewSpan(target, start, end, detector, score,
   flags, message)`, with `target` a path into the file. Per-event `confidence` stays on each event.
7. **Versioning:** `schema_version = "1.0"`. Minor = added optional field or enum value; major = rename,
   removal or change of meaning; readers refuse another major. Strict validation (unknown fields rejected),
   because engine, validator and app ship together.
8. **Serialisation rules for T8b:** field names as written; enums/Literals as strings; tuples as arrays;
   `None` as null. Resolve `Detected[T]` with `field_types()`, never by hand. Plain dataclasses, no pydantic.

## Fields and their consumers

Producer in bold; the rest read the field.

| Field | Type | Producer → consumers |
|---|---|---|
| `schema_version` | `"1.0"` | **T8b** validator; T24 app refuses other majors |
| `source.kind`, `uri`, `audio_path` | input kind, as given, ingested mix | **T8d** (file), **T14** (YouTube, stems folder) → T21, T24 |
| `source.audio_sha256` | mix hash | **T8d** → T8c cache keys, T14 |
| `source.duration`, `sample_rate`, `channels` | audio facts | **T8d** → T13, T16, T17, T25 |
| `source.title`, `artist`, `album` | metadata | **T14**/T12 lookup → T12 (LRCLIB), T15 (Chorus Encore), T17 `song.ini`, T21 |
| `song.tuning` | `Detected[Tuning]` | **T9** → T12 keys, T16 |
| `song.tempo` | `Detected[TempoMap]` (tempos, time signatures, beats, downbeats) | **T9** beats, **T13** map → T10–T12 (STRUM `tempo_bpm`), T16, T17 ticks, T18, T19 grid lint, T25 |
| `song.key` | `Detected[Key]` | **T9** → T16 score key signature |
| `song.chords` | `Detected[list[Chord]]` | **T9** (+ chord ADR) → T16 chord chart, T25 |
| `song.sections` | `Detected[list[Section]]` | **T13** → T17 section events, S4 priors, T25 |
| `song.lyrics` | `Detected[list[Lyric]]` (words) | **T12** (LRCLIB, else Whisper) → T12 vocals track, T16 lead sheet |
| `stems[name]` | `Detected[StemAudio]` | **T8d** (ADR-007 per stem), **T14** (supplied stems) → T10–T12 inputs, T17 audio files, T20 envelope (`rms_median`), T25 player |
| `parts.drums` | `Detected[Track]` with `hits` | **T10** → T15 override/check, T17, T20, T25 |
| `parts.guitar`, `parts.bass` | `Detected[Track]` with `notes` (lane and/or pitch) | **T11** → T15, T17, T20, T25 |
| `parts.keys` | `Detected[Track]` with pitched `notes` | **T12** → T16 piano output, T17 (5-lane keys), T25 |
| `parts.vocals`, `parts.harm1..3` | `Detected[Track]` with `notes`, `lyrics`, PHRASE spans | **T12** → T17, T20, T25 |
| `Detected.by` / `status` / `error` / `remedy` | provenance + outcome | every producer → T14 (AC7), T21 report, T24/F4.2 stage status |
| `Detected.checks` | comparisons against a reference | **T15** → T21, CP2 review |
| `review[]` | `ReviewSpan` | **T9**, **T13** (`tempo_disagreement`), **T10–T12** (`low_confidence`), **T15**, **T18** (review reason codes: `low_model_confidence`, `rule_added_notes`, `stem_quiet`, `stem_dropout`, `backend_disagreement`, `tempo_disagreement`, `density_outlier`; `review.json`) → T18 review file, T25 heat-map, CP2 |
| `run.stages[]` | `StageTiming` (key, hit, seconds, status) | **T8d** from T8c's `RunRecord` → T8e (AC6), T14, T21 |
| `run.peak_vram_mb`, `seconds`, `device` | AC5 evidence | **T8d**, **T14** → T12 AC5 re-check, T21 |

Event model consumers outside `analysis.json`:

| Type | Used by |
|---|---|
| `Chart`, `Track(difficulty=…)` | **S2** parse output; **T17** Expert writer; **T18** derived difficulties; T19 lint; T20 bench; S3 features; T15 reference charts |
| `Note.flags`, `Note.kind`, `Track.settings` (HOPO threshold, pro drums) | S2 (lossless), S3 HOPO/tap features, T17 writes for Clone Hero behaviour |
| `DrumHit.cymbal` + `flags` | T10 (from STRUM `is_cymbal`), S2, S3 drum features, T17 |
| `Span` (star power, solo, fill, roll, phrase, markers) | S2, S3, T17/T18 star power and phrases |
| `TempoMap.seconds_at` / `tick_at` | S2, T17, T18, T19 |

## Consequences

- Detector tasks only fill their own `Detected` field; none of them change the schema shape.
- A 4-minute song is a few thousand events, well under 1 MB of JSON, so loading it does not threaten AC6.
- S2 may need more `NoteFlag`/`SpanKind` values once it reads real files; each is a minor bump made in S2's commit.
- Not decided here: key changes (one global key in v1), sub-semitone pitch per note (tuning is song-level),
  and the TypeScript types for the app (generated from T8b's JSON Schema in T24).
