# T4b findings: Clone Hero library index (2026-11-08)

Command: `t2 data index-ch M:\_Organized [--audio none|priority|all] [--workers N]`. Logic in
`engine/t2/data/ch_index.py` and `chartio.py`. The library was only read. Outputs in
`F:\transcriber-2\datasets\`: `ch-index.parquet`, `split.json`, `ch-separation-subset.json`,
`ch-index-summary.json`, `ch-calibration.json`, cache `ch-cache/` (per folder, keyed by file sizes and mtimes).

## Status: PARTIAL audio check (stopped on request so the PC is free; resumable)
- Metadata pass: complete, 7,978 folders, 0 errors.
- Audio check: **636 of 4,390 priority folders done** with the final decoder. Re-running the same command
  continues where it stopped (cached folders return in milliseconds).
- Projection: about 1.0 to 1.3 s per song with 14 workers, so the remaining ~3,750 priority folders take
  about 65 to 80 min. The non-priority checkable rest (~2,800 folders with a lone song file, not Tier 1)
  would add about 50 to 60 min. Whole job is about 2.5 h, hence "priority first" (separate stems, plus exact Tier 1).
- Cold metadata on the USB drive took ~1.5 h wall the first time (sf.info scans Opus files); replaced by a
  header read (`ogg_duration`), second pass is ~2 min.

## Counts (all 7,978 folders; 7,392 unique artist+title)
- Chart format: 5,398 .mid, 2,580 .chart. Flags: 89 `[dupN]`, 2 under `needs_review` (skipped by the check). GHL charts 110 (excluded_reason=ghl).
- Tier 1: 2,114 (2,106 charter exactly harmonix/neversoft; icons rb1dlc 210, rb2dlc 936, rb3dlc 629).
  Tier 2: 2,580 (icons rbn/ccc/csc = 2,534, plus 56 edited-official). Tier 3: 3,284.
- Separate stems (an instrument stem plus a song file, or two instrument stems): 4,423 folders.
- Fortnite/festival exclusion found no folder via charter/icon (0).

## Counts for songs with separate stems that PASS the match check (so far, 636 checked, 3 failed, 1 no-onsets)
Eligible: 627 folders / 604 songs (Tier 1: 248, Tier 2: 341, Tier 3: 38). Songs with that instrument charted
(and, in brackets, its own stem file present): drums 594 (593), guitar 600 (598), bass 598 (50), keys 198 (187),
vocals 553 (553), rhythm 12 (2), pro keys 188, pro guitar 27 (analysis only). These numbers grow when the check finishes.
Note bass is usually charted without its own stem (bass is mixed into the song file in most RB conversions).

## Match check and calibration
Score = best normalised correlation between the chart onset train (smoothed, 120 s window from 15 s) and the librosa
onset-strength envelope, lags within +-2 s. Methods: drums chart vs summed drums stems; all charts vs summed mix of all stems.
Positives: exact harmonix/neversoft charter pairs. Negatives: same chart vs 5 other songs' audio (other artists).
Threshold = 99th percentile of negatives.
| method | n pos / neg | AUC | threshold | TPR |
|---|---|---|---|---|
| mix | 250 / 1250 | 0.9974 | 0.125 | 0.992 |
| drums | 244 / 1220 | 0.9988 | 0.098 | 0.996 |
Song passes if either passes: TPR 0.996, FPR 1.6% (wrong-song pairs). Median negative ~0.03, median positive 0.54 to 0.61.
Median offset of passing pairs 0.035 s. Calibration uses only the ~250 Tier 1 songs checked so far; rerun after the full check (done automatically).
Name check: chart-embedded name vs song.ini flagged 122 folders; many are placeholder names (`xmkTempo`), a few real
(e.g. "Truck" with embedded "Smooth Criminal").

Mismatches found so far (failed check): Arctic Monkeys - I Bet You Look Good On The Dancefloor (charter foncho, score 0.03),
Beastie Boys - Sabotage (neversoft, 0.03), Ben Harper and Relentless7 - Number with No Name (neversoft, 0.04);
Alice Cooper - Elected has too few onsets in the window to score. Tier 1 failures need a listening check before concluding the chart is wrong.

## Important bug found and fixed
libsndfile fails on a large share of the library's Opus stems ("file is malformed") and returns garbage when seeking,
which silently produced empty or partial audio (an earlier ~4,400-folder run gave 713 "no-signal" and ~4% bad Tier 1 scores).
Decoding now uses ffmpeg (`-ss/-t`); per folder the cache records how many files decoded, and partial folders are not eligible.
All earlier cached envelopes were invalidated (ENV_VERSION=3). Needs ffmpeg on PATH.

## Splits and frozen test set
Artist-disjoint (collaboration credits union-find'd), versions of a song together; song counts train 5,912 / val 740 / test 740.
`split.json` keeps assignments on re-run. **Frozen test set: 48 songs** (separate stems, pass the check; 38 Tier 2, 9 Tier 1, 1 Tier 3),
>= 30 met. It is frozen from the current partial check; later runs keep it (use `--refreeze` to redo). Tier 1 is
under-represented in it because few Tier 1 folders were checked before stopping; you may want to refreeze after the full check.

## Separation subset (drums+bass+guitar+vocals stems, passing): 46 songs so far
`ch-separation-subset.json`. Will grow after the full check (many RB conversions have all four).

## Spot check (5 songs, parsed data vs raw files; script output kept by the coordinator on request)
Linkin Park - Shadow of the Day (mid, Tier 1): ini fields, stems and per-part note counts match (bass 337 = 337; drums/guitar differ only because the index counts unique onset ticks, raw counts include chord notes). Nightrage - Cloaked in Wolf Skin: bass 1012 = 1012, vocals 232 = 232. Betraying the Martyrs (colour-tagged charter -> "miscellany", .chart, guitar present). Metallica ft. Van Canto (.chart, single guitar, no icon -> Tier 3). INXS (mid, five parts match). Not done in Moonscraper: checked against raw files by an independent script instead.

## Not done
- Full audio check (see above); Moonscraper visual check; C3 charter list for Tier 2 (left to S1's tiers.yaml); `xmkTempo`-style placeholder names not filtered.
- Did not create `engine/t2/data/__init__.py` (namespace package) to avoid a merge clash with the other agent.
- cli.py: 3 small edits (import, `ch_index.register(sub)`, dispatch via `args.func`). `register` shares a `data` subparser if another module creates it first.

## Audio-match check completed (2026-11-09)
- All 4,390 priority folders checked; 0 errors. Statuses: pass 4,330, fail 39, no-onsets 20, skipped-flag 90, no-audio 1.
- Eligible: 4,278 folders / 4,119 songs (Tier 1 2,040; Tier 2 2,063; Tier 3 175).
- Calibration over the larger set: AUC 0.994 (mix) and 0.993 (drums stem); either-method TPR 0.987, FPR 1.4%. Slightly looser than the earlier 636-folder estimate (0.996 / 1.6%).
- Splits refrozen: train 5,912 / val 740 / test 740; test_frozen 425 songs; separation subset 231.
- Own-stem availability: drums ~4,022 songs, guitar ~4,072, vocals ~3,801, keys 1,054, bass 225. Pro keys charts 1,050 songs (keys stem on ~1,054 songs) are the real piano-in-band set for T5/T6.
