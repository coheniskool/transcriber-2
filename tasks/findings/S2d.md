# S2d: cross-check on Tier 1 songs (2026-12-01)

Module `engine/t2/charts/crosscheck.py` (re-run: `python -m t2.charts.crosscheck --out <dir>` from `engine/`, CPU only,
about 50 s). Node side: `tools/scan/counts.mjs`, which prints scan-chart's own parsed counts per instrument x
difficulty. Tests: `engine/tests/unit/test_charts_crosscheck.py` (10, one Node-backed test skips without `npm ci`).
Report and the alias-to-id map are written outside git (`F:\transcriber-2\style\s2d\`); this file uses
hash aliases, no titles.

## Second parser
scan-chart 8.0.3 (MIT, R7's pin), `parseChartFile`, with the song's ini values (`pro_drums`, `five_lane_drums`,
`hopo_frequency`, `eighthnote_hopo`, `sustain_cutoff_threshold`, `multiplier_note`, `chord_snap_threshold`,
`end_events`) passed in. STRUM's parsers were not used: they read only drum lanes (S2a), so they could check
one metric of twenty.

## What is compared
Per part x difficulty (guitar, bass, rhythm, co-op, keys, drums), our reader vs scan-chart, 22 counts each:
gems, distinct onsets, sustained notes, opens, kicks, strum / HOPO / tap (resolved), double kick, tom, cymbal,
flam, ghost, accent, disco, disco-noflip, and the spans star power, solo, single and double flex lane
(roll/tremolo, swell/trill), drum fill, BRE. File-wide: tempo changes, time signatures, sections.
**Vocals** are not in scan-chart's parsed output (only a has-vocals flag), so they are checked against a plain
raw-MIDI count (notes 36-84, percussion 96/97, phrase markers 105/106, lyric events) for vocals and HARM1-3.
That is weaker: both sides use mido, and the lyric rule is the one S2c defined (a `lyrics` meta event or an
unbracketed text event).

## Sample
Seed 20260201. Tier 1 gold set has 1,649 songs, **1,648 `.mid` and 1 `.chart`**, so the 20 are 19 `.mid` plus the
one `.chart` (19 `.mid` seeded, with at least 6 charting keys, 1 rhythm, 10 vocals). Because one `.chart` is thin
evidence for the `.chart` reader, 5 Tier 2 `.chart` songs (seeded) were run as an extra group; they are reported
separately and are not part of the 20.

| | songs | parts present (songs) |
|---|---|---|
| Tier 1 (the 20) | 19 mid, 1 chart | guitar 19, bass 18, drums 18, keys 6, rhythm 1, vocals 17, HARM1 4, HARM2 4, HARM3 3 |
| Tier 2 extra | 5 chart | guitar 5, rhythm 1 (no drums, bass or keys) |

Events compared (sum of all counts): 465,296 in the 20, 46,298 in the extra five.

## Result (Done-when evidence)
- **19 of 20 songs: zero mismatches**, on every count above, every part and difficulty, plus vocals.
- **1 of 20 (the `.chart` song): 48 mismatches, all one cause, all explained.** The song carries `GHLGuitar` and `GHLBass`
  tracks (GHL 6-fret). scan-chart parses them (`guitarghl`, `bassghl`); our
  reader does not decode 6-fret tracks by design (S2a "Not decoded"), so every count on those 8 tracks is 0
  against 298-793 gems each. Its 5-fret guitar, bass and drums counts all agree.
- Extra Tier 2 `.chart` songs: zero mismatches on all five.

So counts agree on all 20 for everything we decode, and the only differences are the GHL tracks.

## What the check changed in the comparison (not in the readers)
Two counts needed defining the same way on both sides before they matched; neither is a reader bug.
- **Tom.** We store `cymbal=False` for the kick and snare ("not a cymbal"); scan-chart never flags the kick and
  does flag the snare as a tom. The count of toms is therefore "hits with `cymbal is False`, kick excluded".
- **Lyrics.** First pass counted only `lyrics` meta events and was off by the `+` continuation and 100%-text lyric
  files; our rule (S2c) also takes unbracketed text events, so the raw count does too.

## Not exercised by this sample (agreement unproven)
Zero occurrences in the 25 songs, so the check says nothing about them: Tier 1 open notes, double kick (95 / `N 32`),
flams, ghosts, accents, double flex lanes (swell/trill), pro-keys and GHL. Open notes were exercised only in the
Tier 2 extra (196, agree). S2a's real-chart check found 826 sysex opens in a wider library sample, so a follow-up
run on songs picked for these flags is worth doing before S3 relies on them.

## One divergence found on a synthetic fixture (no real song hit it)
A `.chart` with `N 0` and `N 32` on the **same tick** gives two hits in our reader (a double kick sorted before a
plain kick, per S2a) and **one** kick with the double-kick flag in scan-chart. All 20 real songs agree on kick counts
and none had a `N 32`, so this is untested on real data. The question for the S2b/S2a owner is which is right for
Moonscraper files that write both; the fixture in the tests deliberately avoids the case. Same-tick `.mid` 95 + 96
was not checked.

## Not done / limits
- Counts, not tick-for-tick equality: two parsers can agree on 22 counts and differ on a position. A per-event diff
  against scan-chart's `noteEventGroups` (ticks, lanes, lengths) is the stronger check and is a small step from here.
- Spans are counted per difficulty track, so a phrase copied to every difficulty counts once per track on both sides.
- Vocals checked against raw MIDI only; lyrics text and pitches are not compared.
- No GPU used; library read-only.
