# Chart-Quality Gate: Specification

Version 0.1 · 2026-12-01 · Status: **approved 2026-12-01 by Aaron, all seven open questions (Q1–Q7, §8) as recommended** (plan task R9)
Parent spec: `SPEC.md` (F3.3, F3.4 "Charts used as truth", AC9, AC14, §5 "Evaluation rules"). Source: `tasks/plan-checkpoint2-followups.md` §B. Uses `tasks/findings/R4.md` (`eval-v2`), `R7.md` (scan-chart), `R8.md` (leakage tags), `R16.md` (aligner on Slakh). Implemented by R10 (metric design), R11 (code), R12 (ratings), R13 (re-freeze). Nothing here has been run.

---

## 1. Objective

Decide, per song **and per instrument**, whether a community chart can be used as truth: as the answer key in `t2 bench charts`, as a tempo reference (follow-ups §D), and as input to style mining (S3–S7).

**Why:** every chart score so far treats the chart as correct. T4b only checks that the chart belongs to the audio (one 120 s window, one global lag). It says nothing about drift later in the song, missing sections, wrong lanes, or broken conversions. Tier comes from `charter`/`icon` text, not from the chart.

**What the gate is not:** a measure of how good a chart is to play. Aaron's rating (§4) answers that; the gate is checked against it. A chart that leaves notes out on purpose (simplification) is not a fail.

**Output:** `T2_DATA/datasets/chart-gate.csv`, one row per (song id, instrument): `status`, failing and flagged checks with their values, `gate_version`, `thresholds_sha256`, `rating_status`, leakage tag. Every scored report carries the row's status and gate version (R4 §10).

## 2. Rules (apply to every check)

1. **Independence.** The gate never uses STRUM, any detector under test, or separation output. Its inputs are the chart, the chart folder's own audio files, and fixed signal processing (the onset envelope in `t2.overrides.align`, band energy, RMS). Separation is excluded because the real-release arm scores the separated pipeline; a gate that used it would keep songs separation handles well. Enforced by a unit test: the gate module imports nothing from `t2.transcribe`, `t2.separate`, `t2.detect` or `vendor/strum`.
2. **Own stem first.** Each check uses the instrument's own stem in the chart folder (drums = all `drums*` summed, or the per-piece files where §3.5 needs them; bass = `bass`, else `rhythm` per T14's rule; guitar, keys, vocals by T14's names). Without one it uses the folder's summed mix and records `mix_only`. Checks that cannot work on a mix (§3.5) are `untestable`, never `pass`.
3. **Prerequisites.** T4b `match_pass` is true and the R1 input guard passes for the audio used. Otherwise the row is `not_gated`.
4. **Thresholds are tuned on dev songs only** (R4 §6.1): mutation results on dev charts and the calibration half of the ratings (§6). Locked-set charts are gated, never used to choose a threshold.
5. **No silent drops.** Every rejected (song, instrument) is listed with its reasons. Constant offsets, `mix_only` and flags are recorded even when the row passes.
6. **Expert only** for checks 2–5. Hygiene (check 6) reads every difficulty but fails only on Expert (R7: RB conventions trip `difficultyForbiddenNote` on lower difficulties).

## 3. Checks

Exact statistics, windows and initial thresholds are R10's job. This section fixes what each check measures, its signal, and what it may and may not fail.

| # | Check | Signal | Fails | Never fails on |
|---|---|---|---|---|
| 1 | Leakage | R8 tags | never (tag only) | — |
| 2 | Sync and drift | windowed offset, chart vs own stem | drift, local jumps, aligner refusal over the whole song | a constant offset |
| 3 | Phantom notes | charted notes with no onset near them | windows full of notes with no audio | quiet ghost notes in otherwise matched windows |
| 4 | Missing parts | windows where the stem plays and the chart is empty or far sparser | contiguous gaps | low overall density (simplification) |
| 5 | Lane plausibility (drums) | band energy or per-piece stems at charted hits | swapped or nonsense lane mapping | single wrong hits |
| 6 | Hygiene | `t2.charts.scan` (R7) plus own drum checks | scan-chart errors on Expert; 3-hand drum chords | lower-difficulty RB conventions |
| 7 | Aaron's rating | §4 rubric | a "no" on the trust question | — |

### 3.1 Leakage (1)
Copy R8's tag (`in-strum-train`, `strum-holdout`, `unknown`) and `artist_in_strum_train`. The gate does not exclude; R4 §6.3 decides per use (only the STRUM comparison drops `in-strum-train`). Mining (S3–S7) is unaffected by leakage.

### 3.2 Sync and drift (2)
- Global offset `a` from `t2.overrides.align.estimate_offset` (after R16b), chart Expert hits vs the own stem's onset envelope. Signal order as R4 §1, summed arm.
- Then per window (R10 sets length and hop; start at 20 s windows, 10 s hop), the offset searched only within ±half a beat of `a`, capped at 150 ms (Q5 amended, §10: at slow tempi half a beat reaches 8th-note aliases). The narrow search avoids R16's beat-multiple ambiguity.
- Statistics: robust slope of window offsets over time (ms per minute), largest run of consecutive windows deviating from `a` by more than a set amount, share of windows where the aligner refuses.
- `a` itself is recorded, not failed: the bench's independent offset (R4 §1) removes it. An `|a|` over 150 ms is flagged `large_offset` (it matters for playtests via `song.ini delay`).
- **Tempo-reference use** (follow-ups §D): a chart is `tempo_usable` when check 2 passes on the instrument with the most notes and no window jumps. The octave (half/double time) is a convention and is not judged by the gate.

### 3.3 Phantom notes (3)
Chance-corrected (Q6 amended, §10; definitions in `tasks/findings/R10.md` §2.3): a charted gem event (chords collapsed, 2x kick dropped, after offset `a`) is phantom-like when its onset-envelope evidence within ±25 ms is at or below the 25th percentile of the evidence at random times in the same 10 s of audio. The song fails on the share of such events, on a run of 10 s windows in which at least half the events are at or below the window's median, or on a run of notes over silent audio. The earlier "onset within ±50 ms" share was at chance level (49 to 98 %) and is not used.

### 3.4 Missing parts (4)
Per window: the own stem is active (RMS above a floor relative to that stem's own loud level) while the chart's density is zero or under a fraction of the song's median density over active windows. Fails on contiguous runs (start: 2 windows, 20 s) or a share of active duration. The chart's own Hard difficulty, played as Expert, must pass (§5): that is the simplification control.

### 3.5 Lane plausibility, drums (5)
- **Per-piece stems** (most Rock Band folders ship `drums_1..3` or `_1..4`, often kick, snare, kit/toms, cymbals): for each lane class, the share of its hits with an onset in each piece stem. The lane-to-stem mapping is fitted per song (best assignment), not assumed; a song whose best assignment is weak falls back to band energy.
- **Band energy fallback** (one drum stem): per-song z-scored energy in a low band (kick), a snare band, and a high band with decay (cymbal) in the first 30 ms after each charted hit. Statistic: separation (AUC) between lane classes on the band that should distinguish them: kick vs snare on low band, snare vs kick on snare band, cymbal vs tom on high band (pro charts only).
- `mix_only`: untestable.
- **Repeated sections** (same base name, e.g. "Chorus 2" vs "Chorus 1"): bar-level lane-pattern similarity, reported as a warning only in v1 (arrangements do change between choruses). The pattern-feel rating calibrates whether it can become a fail.
- Guitar, bass and keys have no lane check in v1 (known gap, §5 last row). Fret direction against pitch contour is a candidate for v2.

### 3.6 Hygiene (6)
- `t2.charts.scan` issue codes with R7's severity map. Fail: any `error` code on the instrument's Expert. Warnings and info are recorded.
- Own drum checks: more than two non-kick lanes on one tick (3-hand chord) fails; a pro chart (`pro_drums = True`) with no tom markers is flagged `pro_markers_missing` (the row drops out of R4's K/S/T/C tables, not out of the gate); 5-lane is flagged (R4 §3).
- Signs of auto-generation: flagged, not failed, until a rating supports failing them. R10 defines them: a charter-name list (started from names seen in `ch-index.parquet`) and statistical tells, such as every note on one grid with no pattern change between sections.

### 3.7 Instruments in v1

| Instrument | Checks |
|---|---|
| Drums | 1–7 |
| Guitar, bass, keys (5-lane) | 1–4, 6 (7 only if a guitar rating batch is done, §8 Q6) |
| Vocals | 1, 6 only. Vocals gate nothing (F3.7) |

### 3.8 Status values
`verified` (passes and Aaron rated it trusted) · `screened` (passes, not rated) · `rejected` (fails a check or a rating "no"; reasons listed) · `untestable` (a required check could not run; reasons) · `not_gated` (prerequisite failed). Charts used as truth must be `verified` or `screened`. Only `verified` may be called verified in any report; 20 ratings are a rough calibration, not a proof.

**Rating overrides.** A rating "no" rejects the chart whatever the checks say. A rating "yes" on a chart a check fails is a **disagreement**: the chart stays out, and the disagreement is listed. It goes back in only if R10/R11 show that check misfired on it, with the reason logged.

## 4. Rating rubric (`rubric-v1`, shared with SPEC AC14)

The five items and their anchors are the same text for the gate ratings (R12) and the blind paired playtest (AC14, also AC15's week-later rating). Any change to the wording is a new rubric version, and ratings from different versions are not pooled.

Score each item 1–5 for the instrument just played, Expert. Halves are not allowed. "N/A" only where stated.

| Item | 5 | 4 | 3 | 2 | 1 |
|---|---|---|---|---|---|
| **Sync** (notes land on the hits) | on the hits everywhere | one or two short spots off | noticeably early or late in places, or a constant offset that needed calibrating | drifts, or off for whole sections | cannot be played to the audio |
| **Completeness** (what the instrument plays is charted; consistent simplification is fine) | nothing missing | a fill or a few bars missing | a section missing or clearly too sparse | several sections missing | most of the song missing |
| **Lane / kit mapping** (drums: kick, snare, hi-hat, toms, cymbals where you expect them; fret: movement follows the pitch) | as expected throughout | a few odd choices | recurring wrong choices you notice | often wrong | makes no sense |
| **Pattern feel** (the same musical idea is charted the same way each time) | consistent | minor variation | noticeable inconsistency | frequent inconsistency | random |
| **Playability** (feels like playing the instrument; physically sensible) | feels like the instrument | a few awkward spots | some awkward or impossible bits | often awkward | cannot be played as the instrument |

Gate-only questions (not part of AC14's five items):
- **Trust:** "Would you accept this chart as the answer key for this instrument on this song?" yes / no / unsure. This is the calibration label. "Unsure" counts as not trusted for threshold setting and is reported separately.
- **Worst spot:** time (mm:ss) and one line, optional.
- **Familiarity** with the song: know it well / heard it / new. Used only to split results, never to drop a rating.

**Blinding.** The sheet and the folders Aaron plays hide tier, charter, icon, the folder's original name and every automated result. The song name is visible (he has to know what he is playing). Order is random, seed recorded. Each folder gets a code (`R01`…).

## 5. Mutation set

Applied to the **chart** of a real dev song, with the song's real audio unchanged, so every check sees its real signal. Songs: the 5 drum and 3 guitar dev charts with the highest ratings (drums) or the Tier 1 dev charts that pass unmutated (guitar). Random mutations use seeds 20261201 + 0…4; results are reported per song and seed.

"Must catch" rows are acceptance criteria (§7). "Must pass" rows guard against rejecting simplification. "Record" rows are reported without a target.

| Mutation | Doses | Check expected | Target |
|---|---|---|---|
| none (unmutated) | — | all | must pass |
| global shift | 20, 50, 100 ms | 2 | must pass; `a` recovered within 2 ms of the dose |
| linear drift, time × (1 + r) | 0.25, 0.5, 1, 2 % | 2 | must catch ≥ 1 %; record below |
| step: offset jump from a random section start to the end | 30, 60, 120 ms | 2 | must catch ≥ 60 ms; record 30 |
| deleted section (contiguous, where the stem is active) | 10, 20 % of duration | 4 | must catch both |
| random deletions | 10, 25, 50 % | none | must pass 10 %; record 25 and 50 |
| chart's own Hard played as Expert | — | none | must pass (simplification control) |
| inserted notes, each > 100 ms from any stem onset | 10, 25 % | 3 | 25 %: caught on at least 4 of the 5 drum mutation songs, each miss listed with its cause (Q1 amended, see §10); record 10 |
| a 10 s block of notes over a silent stretch of the stem | — | 3 | must catch |
| drums: kick and snare swapped throughout | — | 5 | must catch |
| drums: cymbal and tom markers flipped throughout (pro charts) | — | 5 | must catch |
| drums: random lane swaps | 10, 25, 50 % | 5 | must catch 50 %; record below |
| drums: 3-hand chords inserted | 5 events | 6 | must catch |
| drums: pro markers removed | — | 6 | flagged `pro_markers_missing` |
| wrong song (chart of another dev song, tempo within 10 %) | — | prerequisite / 2 | must fail |
| guitar: lanes mirrored (green↔orange, red↔blue) | — | none in v1 | record: known gap |

The bench's own metric mutations (R4 §7) are separate: those test the scorer, these test the gate.

## 6. Calibration protocol

1. **Rated set (R12).** About 20 plays, drums first: 16 real dev charts, 3 damaged charts, 1 hidden repeat. Dev means T4b split `train` or `val`; songs are artist-disjoint from the locked set by construction (T4b's split is artist-disjoint). The candidate draw is in `tasks/findings/R9-aaron-request.md` (seeded, stratified by tier so that bad charts are likely to appear).
2. **Damaged charts** are made from Tier 1 songs on Aaron's kept list that are not otherwise rated: one 1 % drift, one deleted section of about 15 %, one kick↔snare swap. Aaron is not told which, or how many.
3. **Hidden repeat**: one real chart played twice, at least 8 plays apart. A difference of 2 or more on any item is reported as a sign that single ratings are noisy.
4. **Split.** Before any automated result is looked at, the rated charts are split into halves A and B, stratified by tier and by damaged/real, seed 20261201; the repeat pair goes to one half. The split is written to `T2_DATA/ratings/r12-split.csv` and its sha256 recorded in R12's finding.
5. **Set thresholds on A** (R10's initial values are the starting point). For each check, the most lenient threshold that (a) still meets every "must catch" row of §5 on the dev mutation songs, and (b) on half A rejects every damaged chart and every chart with the matching item ≤ 2, while rejecting the fewest charts Aaron trusts. Matching items: sync → check 2; completeness → 4; lane/kit → 5; completeness and sync → 3. If (a) and (b) conflict, report the conflict; do not pick silently.
6. **Test on B** with thresholds frozen. Decision rule, written now: the gate is accepted for use if on half B **every damaged chart is rejected** and **at most 1 trusted real chart is rejected**. Report the full confusion table (gate pass/fail × trust yes/no/unsure) per check and overall, with counts, not percentages with intervals (n ≈ 10).
7. **If B fails the rule**, one revision is allowed, made on half A and dev mutations only, and reported as a revision. B is not re-used for a second revision; after that the gate is used as a screen with its measured error stated, and every report says so.
8. **Swap check.** Thresholds are also set on B and tested on A, and both results are reported. The A-derived thresholds stay the ones used.
9. **Selection-bias check** (follow-ups §B3). After the gate runs over the test set, compare passed vs rejected songs on drum density, tempo, genre, envelope RMS and tier, and score STRUM on a seeded sample of 10 rejected (song, instrument) rows. Those scores are reported in their own table, never in a headline. This sizes how much an onset-based screen favours clean, easy audio.

## 7. Acceptance criteria

- **G1.** The independence test passes (§2.1).
- **G2.** Every "must catch" and "must pass" row of §5 holds on every mutation song (5 drums, 3 guitar where applicable), or each miss is listed with its reason and accepted by Aaron.
- **G3.** On rating half B, every damaged chart is rejected and at most 1 trusted real chart is rejected (§6.6).
- **G4.** The gate runs over T4b's test set (425 songs) and writes `chart-gate.csv`, with every rejection's reasons, the count per status per instrument, and the selection-bias table (§6.9). No GPU.
- **G5.** R13 re-freezes the dev and locked sets from `verified` and `screened` rows only, and every bench report row carries `gate_version`.

## 8. Decisions needed (with recommendation)

- **Q1 Rated songs come from dev only** (T4b `train`/`val`), so gate thresholds are never tuned on locked songs. *Recommend: yes.* Consequence: the earlier Set 1 songs (T10d's five, "Foolin'") are not rated; they stay `screened` at best.
- **Q2 Constant offsets do not fail the gate**; only drift, jumps and refusals do. *Recommend: yes* (the bench removes a constant offset; `large_offset` is still flagged).
- **Q3 A rating "no" overrides the checks; a "yes" on a failed chart is a logged disagreement, not a pass.** *Recommend: yes.*
- **Q4 No separated stems in the gate**; songs without their own instrument stem get `mix_only` checks and no lane check. *Recommend: yes.* Cost: Wolfmother "Back Round" (only `song.opus`) can be gated for sync on the mix only.
- **Q5 Drums only in this rating batch.** Guitar, bass and keys are calibrated by mutation and Tier 1 base rates only and stay `screened`. A 10-song guitar batch later only if Aaron plays guitar charts. *Recommend: drums only now.*
- **Q6 The real-release pool not in STRUM's training is small** (`tasks/findings/R9-aaron-request.md` §B). In T4b's frozen test set, only 5 Tier 1 drum charts meet R4 §6.3's STRUM-comparison rule, from 4 artists, all `strum-holdout` with the artist in STRUM's training. AC9 needs ≥5 real-release songs, and some will fail the gate. Tier 2 (all RBN) has 150 eligible frozen charts from 85 artists. *Recommend:* ask for 8 candidates, allow Tier 2 charts into the locked drum set, and let R13 add Wolfmother "Back Round" (test split, not in the frozen 425).
- **Q7 "Trust" question added** to the gate ratings as the calibration label, kept out of AC14's five items. *Recommend: yes.*

## 9. Boundaries

- **Always:** tag, never silently drop; record gate version in reports; keep ratings and manifests in `T2_DATA`, not the repo.
- **Ask first:** changing the rubric wording (new version); moving a threshold after half B has been read; failing on a "flag" check (auto-generation, repeated-section consistency).
- **Never:** use STRUM, a detector under test, or separation output in the gate; tune on locked songs; call an unrated chart verified.

## 10. Change log

- 2026-12-01: Q5/Q6 amended by boss after R10 measurement, 2026-12-01 (drift-window search capped at 150 ms, section 3.2; phantom-note statistic replaced by the chance-corrected test, section 3.3).
- 2026-12-01: Q1 amended by Aaron after R10 measurement, 2026-12-01 (25 % inserted-notes target is "caught on at least 4 of 5 mutation songs, each miss listed with its cause", section 5).
