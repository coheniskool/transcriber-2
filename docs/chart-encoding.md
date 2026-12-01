# Chart encoding map: Clone Hero / Rock Band → event model

S2a, 2026-12-01. This table decides how every instrument-note encoding in a `.chart` or `.mid` becomes
the shared event model (ADR-008, `engine/t2/schema/events.py`). S2a's `.mid` decoder
(`engine/t2/charts/midi_notes.py`) follows the `.mid` column; S2b's `.chart` reader follows the `.chart`
column and must produce the same events wherever the formats overlap. Vocals, tempo, sections and global
events are S2c's (`midi_meta.py`) and are not repeated here.

**Rule from ADR-008 decision 3:** the raw encoding is kept (lane as written, `flags`, marker `Span`s,
`velocity`, `tick_end`) *and* the resolved meaning is kept (`Note.kind`, `DrumHit.cymbal`, the open lane,
star power / solo spans). Where a resolved value has no typed field, a helper in `midi_notes.py` is the one
resolution everyone uses (`sustain_ticks`, `played_drum`).

## Sources (read, not copied)

| Source | Licence | Used for |
|---|---|---|
| scan-chart, github.com/Geomitron/scan-chart, `src/chart/midi-file-parser.ts`, `parse-chart-file.ts`, `natural-hopo.ts` at commit `97e0a2f` (the "CH tools parser"; R7 pins 8.0.3 on npm) | MIT | Every resolution rule below (HOPO threshold, forcing order, sysex, open promotion, drum type, tom/cymbal, disco, dynamics, roll velocities, legacy star power). Its behaviour is what Bridge / Chorus Encore see. |
| TheNathannator/GuitarGame_ChartFormats (`docs/Chart-File-Formats/{chart,mid}-format/Tracks/{5-Fret-Guitar,Drums}.md`) | CC0-1.0 | Note numbers, text-event spellings, disco-flip meaning, `.chart` inclusive-end phrases. |
| STRUM `vendor/strum/src/preprocessing/parsers/{midi_parser,guitar_parser}.py` | MIT | Agrees on drum lanes, 110–112 tom markers (default cymbal) and 5-lane cymbal lanes; it reads no forcing, taps, opens, sysex, disco or dynamics, so nothing else could be reused. S2d uses it as a second count. |

No code is vendored; the decoder is written against this table and tested on synthetic fixtures.

## Conventions

- **Ticks are kept as written.** `Note.tick/tick_end`, `DrumHit.tick`, `Span.tick/tick_end`. Seconds come
  from `TempoMap.seconds_at` (one conversion for S2 and T17).
- **Spans are half-open** `[tick, tick_end)`; a zero-length span covers only its own tick. This is the
  `.mid` rule. `.chart` phrases whose end is inclusive (`soloend`, drum activation `S 64`) are stored with
  `tick_end = written end + 1` so the same rule holds.
- **A modifier covers a note** when the note's tick lies in the modifier's span (same rule).
- **Instrument-wide `.mid` notes** (103–127) and sysex with difficulty `0xFF` apply to every *charted*
  difficulty (one with at least one gem), never to empty ones (scan-chart `distributeInstrumentEvents`).
- **Home track:** non-gameplay data that belongs to the instrument, not a difficulty (animation notes,
  versus phrases, unmapped notes, unknown sysex, track text events) is kept once, on the Expert track (or
  the hardest charted one).
- **Unmapped `.mid` notes are not dropped:** they become `Span(RAW_NOTE, value="<note>:<velocity>")` on the
  home track. Unterminated note-ons are dropped (as the game does) and counted in
  `Track.settings["unterminated_notes"]`.
- **Duplicates** (same tick, same lane) are kept; R4's canonicaliser collapses them.
- **song.ini values** that change decoding (`hopo_frequency`, `eighthnote_hopo`,
  `sustain_cutoff_threshold`, `pro_drums`, `five_lane_drums`, `multiplier_note` / `star_power_note`) are
  passed in by the caller and the effective value is written to `Track.settings`.

## 5-fret: guitar, bass, rhythm, guitar co-op, 5-lane keys

Tracks: `.mid` `PART GUITAR` (or `T1 GEMS`), `PART BASS`, `PART RHYTHM`, `PART GUITAR COOP`, `PART KEYS`.
`.chart` `[<Diff>Single]`, `DoubleBass`, `DoubleRhythm`, `DoubleGuitar`, `Keyboard`. Difficulty bases in
`.mid`: Easy 59, Medium 71, Hard 83, Expert 95 (= base+0 is the open note; green is base+1, so Expert
green is 96).

| Encoding | `.chart` | `.mid` | Raw in event model | Resolved in event model |
|---|---|---|---|---|
| Fret gem | `N 0..4 <len>` | base+1..base+5 (Expert 96–100) | `Note.lane` 0–4, `velocity` (`.mid`), `tick`, `tick_end` | same lane |
| **Open note** | `N 7` | (a) base+0 (Expert 95, Hard 83, Medium 71, Easy 59) **only if** the track has an `ENHANCED_OPENS` / `[ENHANCED_OPENS]` text event; (b) Phase Shift sysex `50 53 00 00 <diff> 01 <on/off>` over a fret gem | flag `OPEN`; (b) also `Span(OPEN, value="sysex")` per phrase | **`lane = OPEN (7)`**, always. Never green (lane 0). Under (b) all gems at a covered tick collapse to one open, the longest; the number dropped is `settings["sysex_open_dropped"]`. Without `ENHANCED_OPENS`, note 95/83/71 is not a gem (kept as `RAW_NOTE`); note 59 is a hand-animation note. |
| Natural HOPO | rule | rule | — | `kind="hopo"` when: a previous gem group exists; this group's tick − previous group's tick ≤ threshold; this group is not a chord; not (previous is a single gem and this is the same single gem); `.mid` only: not (previous is a chord and this group's lanes are a subset of it). Otherwise `kind="strum"`. Open counts as a lane. |
| HOPO threshold | `floor(65/192 × res)` | `floor(1 + res/3)` | `settings["hopo_threshold_ticks"]` | song.ini `hopo_frequency` (ticks) wins; else `eighthnote_hopo` → `floor(1 + res/2)` |
| Forced HOPO | — | base+6 (Expert 101), a span | flag `FORCE_HOPO`; `Span(FORCE_HOPO)` | `kind="hopo"` |
| Forced strum | — | base+7 (Expert 102), a span | flag `FORCE_STRUM`; `Span(FORCE_STRUM)` | `kind="strum"` |
| Strum/HOPO flip | `N 5` | — | flag `FORCE_FLIP` | `kind` = opposite of natural |
| **Tap** | `N 6` | note 104 span, or sysex `50 53 00 00 <diff> 04 <on/off>` | flag `TAP`; `Span(TAP)` (`value="sysex"` for the sysex form) | `kind="tap"`. Precedence: tap > forced HOPO > forced strum > flip/natural. |
| Sustain | `N` length | note-off − note-on | `tick_end`, `offset` as written | `sustain_ticks(note, track)`: 0 when length ≤ `settings["sustain_cutoff_ticks"]`. Cutoff: song.ini `sustain_cutoff_threshold` if set (≠ −1); else `.mid` `floor(res/3) + 1`, `.chart` 0 (no cutoff). Chords may have different lengths per gem (extended / disjoint sustains); each gem keeps its own. |
| Star power | `S 2 <len>` | 116 | `Span(STAR_POWER)` | same. Legacy GH1/2: if song.ini `multiplier_note` (or `star_power_note`) = 103, or the difficulty has no 116 phrase and more than one 103 phrase, the 103 phrases are star power (`Span(STAR_POWER, value="103")`, no SOLO), unless the ini says 116; a 116 phrase overruled by `multiplier_note=103` is kept as `RAW_NOTE`. |
| Solo | `E solo` … `E soloend` (end inclusive) | 103 | `Span(SOLO)` | same |
| Tremolo lane | — | 126 | `Span(TREMOLO, value=<velocity>)` | Expert always; Hard if velocity 21–50; Medium 21–40; Easy 21–30 |
| Trill lane | — | 127 | `Span(TRILL, value=<velocity>)` | as tremolo |
| Big rock ending | (global `coda`) | 120 (121–124 kept as `RAW_NOTE`) | `Span(BIG_ROCK_ENDING)` | same |
| Versus / face-off phrase | `S 0` / `S 1` | 105 / 106 | `Span(VERSUS, value="1"/"2")`, home track | not gameplay in CH |
| Hand animation | — | 40–58 (and 59 without `ENHANCED_OPENS`) | `Span(RAW_NOTE)`, home track | not gameplay |
| Track text | `E <text>` | text / marker events | `Track.text_events` (home track), verbatim | `ENHANCED_OPENS` also sets `settings["enhanced_opens"]` |

## Drums

Tracks: `.mid` `PART DRUMS` (or `PART DRUM`); `.chart` `[<Diff>Drums]`. `.mid` difficulty bases (the kick):
Easy 60, Medium 72, Hard 84, Expert 96. `PART DRUMS_2X` (RBN 2x-kick export) is not read.

| Encoding | `.chart` | `.mid` | Raw in event model | Resolved in event model |
|---|---|---|---|---|
| Kick | `N 0` | base+0 (Expert 96) | `DrumHit.lane = KICK (0)`, `velocity` | `cymbal=False` (pro, 5-lane); `None` (4-lane) |
| 2x / Expert+ kick | `N 32` | base−1 (Expert 95) | `lane = KICK`, flag `DOUBLE_KICK` | a kick (opt-in in the game) |
| Red / yellow / blue | `N 1/2/3` | base+1/+2/+3 | `lane` 1/2/3 | see cymbal row |
| 4-lane green / 5-lane orange | `N 4` | base+4 (Expert 100) | `lane = 4` | see cymbal row |
| 5-lane green | `N 5` | base+5 (Expert 101) | `lane = DRUM_GREEN_5LANE (5)` | see cymbal row. Kept on lane 5 even when orange and green share a tick (CH's 4-lane conversion moves it to blue; that is a display conversion, not the chart). |
| Drum type | song.ini | song.ini | `settings["drum_type"]` = `four_lane` / `four_lane_pro` / `five_lane`, `settings["pro_drums"]`, `settings["five_lane_drums"]` | song.ini `five_lane_drums` → 5-lane; else `pro_drums` → pro; else any cymbal/tom marker in the part → pro; else any 5-lane green gem → 5-lane; else 4-lane |
| **Pro cymbal / tom** | `N 66/67/68` cymbal markers on yellow/blue/green (**default tom**) | 110/111/112 tom-marker spans on yellow/blue/green (**default cymbal**) | `.chart`: flag `CYMBAL_MARKER`; `.mid`: flag `TOM_MARKER` + `Span(TOM_YELLOW/BLUE/GREEN)` | `DrumHit.cymbal`: pro → red, kick and lane 5 `False`; Y/B/G `True` unless a tom marker covers them (`.mid`) / `True` only with a cymbal marker (`.chart`). 5-lane → yellow and lane 4 (orange) `True`, others `False`. 4-lane (no pro info) → `None`. |
| **Disco flip** | `E mix_<d>_drums<c>d` / `…dnoflip` | text `[mix <d> drums<c>d]` / `…dnoflip` (brackets optional, space or `_`) | verbatim in that difficulty's `text_events`; flag `DISCO` / `DISCO_NOFLIP` on red and yellow hits while active | state per difficulty from that event until the next `mix` event for that difficulty (a `mix` without `d`/`dnoflip` turns it off). `played_drum(hit, drum_type)`: on pro with `DISCO`, red → yellow cymbal, yellow → red; `DISCO_NOFLIP` and non-pro change nothing (stems only). `lane` and `cymbal` stay as written. |
| Accent | `N 34..38` | velocity 127 | `velocity`; flag `ACCENT` | `.mid`: only when the track has `[ENABLE_CHART_DYNAMICS]` (with or without brackets), then `settings["chart_dynamics"]=True`; velocity is kept either way |
| Ghost | `N 40..44` | velocity 1 | `velocity`; flag `GHOST` | as accent |
| Flam | — | 109 span | flag `FLAM`; `Span(FLAM)` | every hit at a covered tick |
| Star power | `S 2` | 116 | `Span(STAR_POWER)` | same |
| Solo | `E solo` / `E soloend` (inclusive) | 103 | `Span(SOLO)` | same |
| Fill / activation | `S 64 <len>` (end inclusive) | 120 (121–124 kept as `RAW_NOTE`; scan-chart and most parsers read 120 only) | `Span(FILL)` | `Span(BIG_ROCK_ENDING)` instead when it starts at or after a global `[coda]` event |
| Single-lane roll | `S 65` | 126 | `Span(ROLL, value=<velocity>)` | Expert always; Hard if velocity 21–50; Medium 21–40; Easy 21–30 |
| Two-lane roll (swell) | `S 66` | 127 | `Span(SWELL, value=<velocity>)` | as roll |
| Drum sustain (5-lane GH) | `N` length | note length | **not kept**: `DrumHit` has no end; noted as a limit | — |
| Versus phrase | `S 0/1` | 105 / 106 | `Span(VERSUS)`, home track | — |
| Animation | — | 24–51 | `Span(RAW_NOTE)`, home track | — |

## Settings written to `Track.settings`

| Key | Parts | Meaning |
|---|---|---|
| `hopo_threshold_ticks` | 5-fret | effective natural-HOPO threshold |
| `sustain_cutoff_ticks` | 5-fret | lengths ≤ this are not sustains |
| `enhanced_opens` | 5-fret | track had `ENHANCED_OPENS` |
| `sysex_open_dropped` | 5-fret | gems removed when a sysex open collapsed a chord (only if > 0) |
| `drum_type`, `pro_drums`, `five_lane_drums` | drums | resolved drum type |
| `chart_dynamics` | drums | track had `ENABLE_CHART_DYNAMICS` |
| `unterminated_notes` | any | note-ons without a note-off, dropped (only if > 0) |

## Known limits (decoder v1)

- Drum note lengths (5-lane sustains) have no field and are lost.
- Channels are ignored except for pairing note-on/off; RB uses channel 0 throughout.
- A sysex open over a chord keeps only the longest gem; the others are counted, not kept.
- `ENHANCED_OPENS` anywhere in the track enables opens for the whole track (scan-chart enables from the
  event onward; the docs say it sits at the start, so the two agree on real charts).
- Pro keys, pro guitar/bass, GHL (6-fret) and `PART DRUMS_2X` are not decoded here.
- `hopofreq` (legacy 0–5 scale) and `chord_snap_threshold` are not applied.
