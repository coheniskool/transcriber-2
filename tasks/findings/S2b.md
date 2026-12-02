# S2b: `.chart` reader (2026-12-01)

Module `engine/t2/charts/chart_reader.py`, `read_chart_file(path, ini=None) -> Chart` (`format="chart"`).
Tests: `engine/tests/unit/test_charts_chart_reader.py`, 36 tests (one per `.chart` cell of
`docs/chart-encoding.md`, robustness, and one song written in both formats).

## What it reads
`[Song]` (Resolution, default 192 if absent; Offset into `audio_offset`, unapplied; other keys into `meta`),
`[SyncTrack]` (`B` millibpm, `TS n [log2 d]`), `[Events]` (`section X` / `prc_X` into sections, the rest
verbatim into `Chart.events`), and track sections
`{Easy,Medium,Hard,Expert}{Single,DoubleBass,DoubleRhythm,DoubleGuitar,Keyboard,Drums}`.
Reuses `_Clock`, `_MIX_RE`, `_state_at` and the ini helpers from `midi_notes.py`, so no rule is duplicated.

## Rules as built (all from S2a's table)
- 5-fret: lanes 0-4; `N 7` = `OPEN` lane + flag; `N 5` flip flag; `N 6` tap flag. Natural HOPO threshold
  `floor(65/192 x res)` (ini `hopo_frequency` / `eighthnote_hopo` win), without the `.mid` chord-subset
  exception. Precedence: tap > flip-of-natural > natural. `tick_end = tick + length`; sustain cutoff 0 unless ini.
- Drums: lanes 0-5; `N 32` = kick + `DOUBLE_KICK` (sorted before a plain kick, as in `.mid`); `N 66-68` cymbal
  markers (default tom) = `CYMBAL_MARKER`; `N 34-39` accent and `N 40-45` ghost flags; disco flags from
  `mix_<d>_drums<c>d|dnoflip`, pooled across difficulties and applied per the digit. Drum type is part-wide
  (ini, then any cymbal marker = pro, then any lane 5 = 5-lane), so an Easy track without markers is still pro.
- Phrases (half-open): `S 2` star power, `S 0/1` versus, drums `S 64` fill (end + 1; BRE at or after `coda`),
  `S 65` roll, `S 66` swell, `E solo` .. `E soloend` (end + 1). Roll and swell carry no `value` (`.mid` stores velocity).

## Done-when evidence
Every `.chart` flag has a fixture. The both-formats test builds one song as `.chart` text and as `.mid` (mido);
`read_chart_file` and `read_midi_chart` agree on tempo (incl. a change), time signature, sections, coda, guitar
notes (tick, tick_end, lane, kind, flags, onset seconds: chord with sustains, open + tap), drum hits (lane,
cymbal, seconds, double kick, disco/accent/ghost flags), star power, solo, fill, BRE and drum type.

## Where the formats cannot agree (by design)
- `.mid`-only: forced HOPO/strum spans, tap/open marker spans, tom markers, flams, tremolo/trill, velocities,
  sysex. `.chart`-only: flip flag, cymbal markers, accent/ghost notes, `N 7`.
- HOPO threshold differs (162 vs 161 at res 480) and `.mid` has the chord-subset exception, so real charts can
  differ on notes within 1 tick of the threshold or a single after a chord.
- `.chart` text events stay on the section they were written in; `.mid` puts them on the home (Expert) track.

## Not done / limits
GHL 6-fret, pro keys and other sections are ignored. A modifier with no gem at its tick is counted in
`settings["orphan_modifiers"]`; unreadable lines in `["unparsed_lines"]`; an unterminated `E solo` becomes a
zero-length span and is counted in `["unterminated_phrases"]`. Unknown `N` / `S` numbers become `RAW_NOTE`
spans. Not run on real library charts and not compared with scan-chart (S2d). No GPU used.
