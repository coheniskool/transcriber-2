# Request to Aaron: chart-gate approval, songs to rate, audio and tab files

Prepared 2026-12-01 by plan task R9. Ready to send; this is the one batched request Stage 2F makes (plan.md, Stage 2F rules). Nothing below has been sent or run.

Four things, one reply:

1. **Approve** `SPEC-chart-gate.md` (7 decisions, each with a recommendation).
2. **Pick songs to rate:** strike any you would rather not play from a list of 30. The playing itself (about 2 hours, can be split) comes later, when R12 has built the sheet.
3. **Real-release audio:** 5 or more of 8 songs.
4. **Tab/MIDI files:** 3 files.

Short answers are fine. "Approve as recommended" covers part A.

---

## A. Approve the spec

`SPEC-chart-gate.md` is a gate that decides, per song and instrument, whether a community chart is good enough to be used as the answer key. It checks sync and drift, notes with no audio under them, missing sections, drum lane plausibility, and scan-chart hygiene. Your ratings are what it is checked against. Its decisions (§8):

| # | Decision | Recommendation |
|---|---|---|
| Q1 | Rated songs come from the dev split only, so gate thresholds are never tuned on the locked test songs | yes |
| Q2 | A constant chart offset does not fail the gate (the scorer removes it); drift and jumps do | yes |
| Q3 | Your "no" rejects a chart whatever the checks say; your "yes" on a chart a check fails is logged as a disagreement, and the chart stays out until that check is shown to have misfired | yes |
| Q4 | The gate never uses separated stems, only the chart folder's own audio | yes |
| Q5 | You rate drums only in this batch; guitar later, only if you play guitar charts | drums only |
| Q6 | Few Tier 1 songs are both outside STRUM's training data and in the frozen test set, so Rock Band Network (Tier 2) charts may join the locked drum set | yes |
| Q7 | One extra question per rating, "would you accept this chart as the answer key?", used to calibrate the gate (not part of the AC14 playtest items) | yes |

## B. Songs to rate (drums, Expert)

**What happens later.** R12 copies about 20 chart folders, renamed `R01`…`R20` with the charter, source and icon removed, into one folder for Clone Hero, plus a rating sheet. You play each on drums, Expert, and score 5 items from 1 to 5 (sync, completeness, kit mapping, pattern feel, playability; anchors are in the spec §4), answer yes/no/unsure to "would you accept this chart as the answer key?", and optionally note the worst spot. About 4 minutes per song plus a minute to rate; 20 plays is roughly 2 hours, in as many sittings as you like. Some of the 20 are deliberately damaged and one song appears twice; you won't be told which.

**What I need now.** Strike any songs below you'd rather not play. Not knowing a song is fine: you can judge sync and kit mapping without it. Please keep at least 20. Don't look up who charted them: the ratings must be blind to that.

| Code | Artist - Title | Length |
|---|---|---|
| C01 | The Dandy Warhols - Bohemian Like You | 3:38 |
| C02 | Coldplay - The Nappies (I Am Your Baby's Daddy) | 3:45 |
| C03 | Avenged Sevenfold - Warmness On The Soul | 4:23 |
| C04 | The White Stripes - Blue Orchid | 2:42 |
| C05 | Kirby Krackle - Vault 101 | 3:42 |
| C06 | Metallica - Disposable Heroes | 8:21 |
| C07 | Foxy Shazam - I Like It | 2:53 |
| C08 | Citizen Cope - I Couldn't Explain Why | 4:12 |
| C09 | Tiffany - I Think We're Alone Now (2019) | 4:40 |
| C10 | ABBA - Gimme! Gimme! Gimme! (A Man After Midnight) | 4:57 |
| C11 | Michael Jackson - Remember the Time | 4:01 |
| C12 | Sum 41 - Handle This | 3:41 |
| C13 | Oasis - I'm Outta Time | 4:09 |
| C14 | Yeah Yeah Yeahs - Dull Life | 4:02 |
| C15 | The Slip - Children of December | 4:54 |
| C16 | Aerosmith - Love in an Elevator | 5:43 |
| C17 | The Police - Demolition Man (Live) | 4:14 |
| C18 | Midnight Riders - One Bad Man | 3:06 |
| C19 | Macy Gray - I Try | 4:09 |
| C20 | Eagles - Life In The Fast Lane | 4:50 |
| C21 | George Michael - Careless Bees | 3:33 |
| C22 | Paramore - The Only Exception | 4:30 |
| C23 | MJ Kroll - Believe | 3:36 |
| C24 | C&O - Wings of Infinity | 3:56 |
| C25 | Carrie Underwood - Good Girl | 3:29 |
| C26 | Maroon 5 - She Will Be Loved | 4:24 |
| C27 | The Gufs - Smile (Live) | 6:58 |
| C28 | Christina Marie Magenta - Flags | 2:27 |
| C29 | Look Left - Top | 3:41 |
| C30 | Bruce Springsteen - I'm on Fire | 2:34 |

(Lengths are the chart folder's audio. The list is a seeded draw, not hand-picked; the method is at the end, for R12.)

**Three quick questions:**
- B1. Do you play on a kit with cymbal pads (pro drums), or a 4-lane/5-lane controller?
- B2. Double kick pedal: should 2x-kick notes be on or off while you rate? (The gate ignores them either way.)
- B3. Any time limits on when you can do the ~2 hours?

## C. Real-release audio (need 5 or more of these 8)

These are songs whose charts the bench will score against the real record rather than the chart's own stems (SPEC AC9 needs ≥5, outside STRUM's training data). Rows 1–5 count toward AC9 directly; 6–8 are backups. Send whichever you own.

| # | Artist - Title | Album | Chart audio length | Note |
|---|---|---|---|---|
| 1 | Queens of the Stone Age - Avon | Queens of the Stone Age (1998) | 3:23 | |
| 2 | Queens of the Stone Age - How To Handle A Rope | Queens of the Stone Age (1998) | 3:27 | |
| 3 | Beastie Boys - Gratitude | Check Your Head (1992) | 2:49 | |
| 4 | Les Wampas - Manu Chao | Never Trust a Guy Who After Having Been a Punk, Is Now Playing Electro (2003) | 2:53 | |
| 5 | Dire Straits - Money for Nothing | Brothers in Arms (1985) | 5:41 | The chart is a shorter cut than the full album track. Send it only if you have a version close to 5:41 |
| 6 | Wolfmother - Back Round | Cosmic Egg (2009) | 4:00 | Also has the tempo drift we need for part D |
| 7 | Cancer Bats - Dead Wrong | Bears, Mayors, Scraps & Bones (2010) | 2:49 | Rock Band Network chart |
| 8 | Devin Townsend - N9 | Ziltoid the Omniscient (2007) | 6:21 | Rock Band Network chart |

**File rules.**
- The album version, matching the chart's length within a few seconds. Not a live version, radio edit or different mix. A remaster is fine if the length matches.
- Lossless (FLAC, WAV, ALAC) if you have it, otherwise MP3/AAC at 256 kbps or better.
- Put them in `F:\transcriber-2\inputs\r14-release\` (create it), named `Artist - Title.ext`.
- If you don't own one but are happy for R14 to use the official YouTube upload through the existing YouTube path, say "YouTube OK" for that row.
- They stay on F:. Nothing is committed or uploaded.

## D. Tab or MIDI files (3)

These test the "use my own tab" feature on real files; so far only synthetic ones have been tried.

| # | Song | What the file is for |
|---|---|---|
| 1 | Wolfmother - Back Round (any part; drums or guitar best) | The recording drifts in tempo; the tab is on a fixed grid |
| 2 | Garbage - Why Do You Love Me (guitar or bass) | A file that uses **repeat signs** |
| 3 | No Doubt - Bathwater | A **full-band** file with several tracks (guitar, bass, drums), to check the right track is picked for each part |

Any song in your library with an official chart can stand in for 2 or 3, if that is easier; tell me which. These three have their stems in the chart folder, so each part can be checked against its own stem.

**File rules.**
- Guitar Pro 3–5 (`.gp3`, `.gp4`, `.gp5`) or plain MIDI (`.mid`). Newer Guitar Pro formats (`.gpx`, `.gp`) can't be read; export to `.gp5` or `.mid` if your editor can.
- Put them in `F:\transcriber-2\inputs\r18-tabs\` (create it), named `Artist - Title.ext`.
- Say which file has repeats, if you know.

## Reply checklist

- [ ] A: approve as recommended, or the decisions you want changed
- [ ] B: struck codes (keep ≥20), and answers to B1–B3
- [ ] C: which rows you put in `r14-release`, and any "YouTube OK"
- [ ] D: the 3 files in `r18-tabs`, and which one has repeats

---

## For R12 and R14: how the lists were drawn

Index `F:\transcriber-2\datasets\ch-index.parquet` joined to R8's `strum-leakage.csv` on `id`. Common filter: `match_pass`, not `dup`, no `excluded_reason`, Expert drums (`X` in `diffs_drums`), `notes_drums` ≥ 300, not `audio_partial`.

- **Rating list (B).** Plus: `split` in {train, val}; a `drums*` file in `stem_files`; `tag` not `in-strum-train` (so rated songs can also serve a STRUM dev set); folder name without "2x Bass Pedal". Pool: Tier 1 99, Tier 2 1,060, Tier 3 89. Per tier 1, 2, 3 in turn: permute the pool with `numpy.random.default_rng(20261201)` (one generator, used in that order), take the first 10 rows with an artist not already taken; then permute the 30 with the same generator to hide tier by order, and number them C01–C30. Tiers: 10 each.
- **R12 selection from Aaron's kept codes.** In code order: reserve the last 3 kept Tier 1 songs for the damaged charts (1 % drift, ~15 % deleted section, kick↔snare swap; spec §6.2); rate the first 16 of the rest; repeat one of the 16 (seeded) at least 8 plays after its first play. If fewer than 4 of any tier survive in the 16, report it; do not redraw.
- **Real-release list (C).** Plus: `split` = test, Tier 1, `tag` not `in-strum-train`. That gives 8 rows: 6 in the frozen 425 and 2 outside it. Dropped: Beastie Boys "Make Some Noise" (`unknown` but the artist is in STRUM's training, which fails R4 §6.3) and Naast "Mauvais Garçon" (only `song` and `crowd` audio, obscure release). Kept: rows 1–6. Rows 7–8 are from the Tier 2 equivalent (all RBN; 150 frozen rows from 85 artists), chosen as the most easily bought releases from a `default_rng(20261202)` permutation. Selecting locked songs by audio availability is a bias; R13 records it.
- Draw scripts are not committed (they print library titles); this section is enough to repeat them.
