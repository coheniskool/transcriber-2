# S2a: encoding map and `.mid` instrument-note decoder (2026-12-01)

Table: `docs/chart-encoding.md` (both formats, every encoding the plan names plus flams, accents/ghosts,
2x kick, fills/BRE, rolls/swells, tremolo/trill, versus phrases and animations).
Decoder: `engine/t2/charts/midi_notes.py`, `read_midi_chart(path, ini=None) -> Chart` (S2c's meta plus
one `Track` per part × charted difficulty for guitar, bass, rhythm, guitar co-op, 5-lane keys, drums).
Helpers: `sustain_ticks(note, track)` and `played_drum(hit, drum_type)`, the shared resolution for the
two resolved meanings that have no typed field.
Tests: `engine/tests/unit/test_charts_midi_notes.py`, 34 tests, one synthetic mido fixture per table row.

## Sources and licences
- **scan-chart** (Geomitron, MIT), the "CH tools parser": `midi-file-parser.ts`, `parse-chart-file.ts`,
  `natural-hopo.ts` at commit `97e0a2f`, **read** for the resolution rules, not copied or vendored. These
  are the rules Bridge / Chorus Encore apply.
- **GuitarGame_ChartFormats** (CC0): note numbers, disco-flip meaning, inclusive `.chart` phrase ends.
- **STRUM parsers** (MIT, `vendor/strum/src/preprocessing/parsers/`): checked; they agree on drum lanes, tom
  markers (default cymbal) and 5-lane cymbals but read no forcing, taps, opens, sysex, disco or dynamics,
  so no code could be reused. They stay useful as S2d's second count.

## Decisions pinned by the table
- **Open notes (R4 §0.2 / §9):** canonical meaning is `Note.lane = OPEN (7)` with flag `OPEN`, never
  green. `.mid` encodes it as a Phase Shift sysex (`50 53 00 00 <diff> 01`) over a gem, or as note
  95/83/71/59 **only** with `ENHANCED_OPENS` in the track. `fret_score._read_mid` reading these as green is
  the bug R5's canonical reader must not copy. `.chart` `N 7` gives the same open lane (S2b).
- Natural HOPO: threshold `.mid` `floor(1 + res/3)` (161 at 480), `.chart` `floor(65/192 × res)`; the
  `.mid`-only "subset of the previous chord is strum" exception; precedence tap > forced HOPO > forced
  strum > flip/natural. Effective threshold in `Track.settings["hopo_threshold_ticks"]`.
- Sustains: `tick_end` is the length as written; `sustain_ticks` applies the cutoff (`.mid` default
  `floor(res/3) + 1`, `.chart` 0, song.ini `sustain_cutoff_threshold` overrides).
- Drums: `lane` is as written; `cymbal` resolved by drum type (ini, then tom markers → pro, then lane-5
  gems → 5-lane, else 4-lane with `cymbal=None`). Disco flip is a raw flag (`DISCO`/`DISCO_NOFLIP`);
  `played_drum` gives the pro-drums swap (red ↔ yellow). Accent/ghost flags only under
  `ENABLE_CHART_DYNAMICS`; velocity always kept.
- Spans are half-open `[tick, tick_end)`; S2b must store `.chart` inclusive ends (`soloend`, `S 64`)
  as `end + 1` to match.
- Nothing is dropped silently: unmapped notes and animations become `RAW_NOTE` spans
  (`"<note>:<velocity>"`), unknown sysex and track text go to `text_events`, all on the home (Expert) track.

## Schema change (ADR-008 allows minor bumps from S2)
`SCHEMA_VERSION` 1.0 → **1.1**: `NoteFlag` `flam`, `disco`, `disco_noflip`; `SpanKind` `flam`, `open`,
`versus`, `raw_note`. `analysis.schema.json` regenerated; old 1.0 files stay valid.

## Changes to S2c's `midi_meta.py`
- **Bug fixed:** it opened files without `clip=True`, so any chart with an all-difficulty Phase Shift
  sysex (difficulty byte `0xFF`) raised `ValueError: data byte must be in range 0..127`. Now clipped (mido
  then reads `0xFF` as `0x7F`, which the decoder treats as "all").
- `read_midi_meta` also accepts a loaded `mido.MidiFile`, so the file is parsed once.

## Real-chart check (read-only, 55 `.mid` from the library: 25 tier 1, 15 tier 2, 15 tier 3, seed 7, with song.ini)
All 55 parse. 178 guitar / 160 bass / 176 drums / 56 keys tracks; 216,574 strum, 20,921 HOPO and 5,095 tap
notes; 826 opens, **all from sysex** (no `ENHANCED_OPENS` in the sample); 45 pro-drum and 2 five-lane
drum parts; 18,499 tom-marked hits; accents/ghosts in the 10 parts with chart dynamics. This only checks
that real files decode. **Nothing was compared with scan-chart's counts**; that is S2d's job.

Speed: `TempoMap.seconds_at` rebuilds its anchors on every call. The decoder now builds them once per
file (`_Clock`, same arithmetic), which took the 55 files from 121 s to 28.5 s (0.52 s/file, ~35 min for
4,000 charts). Most of what is left is mido's pure-Python parse and S2c's vocals, which still call the slow
`seconds_at`. **Follow-up:** cache the anchors inside `TempoMap` itself (it is a slots dataclass in the
schema, so it needs a design call), which would speed up S2c and T17 too.

## Not done / limits
- Drum note lengths (5-lane GH drum sustains) have no field in `DrumHit` and are lost.
- A sysex open over a chord keeps the longest gem; the others are counted
  (`settings["sysex_open_dropped"]`), not kept.
- Not decoded: pro keys, pro guitar/bass, GHL 6-fret, `PART DRUMS_2X`; `hopofreq` and `chord_snap_threshold`
  not applied.
- One divergence from scan-chart, on purpose: a `mix` event with flag `easy`/`easynokick` turns disco flip
  off (the CC0 docs say modifications reset on every `mix` event); scan-chart leaves the state unchanged.
  Rare; S2d will show whether it matters.
- `ENHANCED_OPENS` anywhere in a track enables opens for the whole track (scan-chart: from the event on).
- No GPU used.
