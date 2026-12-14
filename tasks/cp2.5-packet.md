# Checkpoint 2.5 review packet (2026-12-14)

**ANSWERED 2026-12-14** (Aaron: "Take all recs"): C01 b, C02 b, C03 to C13 yes, N yes, P1 yes, P2 yes, P3 yes,
S6 = a. Applied in `engine/t2/charts/rules/complete.yaml`; details and follow-ups at the top of
`docs/chart-style-conflicts.md`. Still open: the spot checks in section 3.

One sitting. Answer the decisions in one message, e.g. `C01 b, C02 b, C03 yes, N yes, P1 yes, P2 yes, P3 yes`.

## 1. What to read
1. This page.
2. `docs/chart-style-conflicts.md`: the summary table, then the sections you disagree with.
3. `docs/chart-style-guide.md`: skim one instrument (guitar), the charter profiles and the sources. Rules that carry little weight are in the appendix file.
4. `tasks/findings/S7d.md`: the reducer verdict.

## 2. Decisions
None of these is resolved in the guide or the rule file.

| id | question (consequence) | recommendation |
|---|---|---|
| C01 | Orange and blue on Medium and Easy (high) | b: no orange on Medium, no orange or blue on Easy; lane consistency stays an RB3 convention |
| C02 | Sustain gap on Medium and Easy (high) | b: measured gaps (1/16 Medium, 1/8 Easy) as priors; lint only the 1/32 minimum |
| C03 | Which notes get a sustain on Expert and Hard (high) | measured tail lengths as prior; C3 threshold to info until five examples are checked by hand |
| C04 | C3 thinning tips against Harmonix practice (high) | background only; measured limits as priors, the reducer learns the rest |
| C05 | Drums Medium and Easy kick and time-keeping tips (medium) | keep Easy no-kick-with-hands as warning; Medium tips stay info |
| C06 | Drum Overdrive phrases touching fills (medium) | re-measure with the strict overlap reading, then warning |
| C07 | Neversoft sustain tails and gaps (medium) | keep as Rock Band lineage rules; writer leaves 1/32 note and 40 ms |
| C08 | Overlapping notes and extended sustains (medium) | no extended sustains for now |
| C09 | Forced HOPOs on Medium and Easy (medium) | keep both HOPO rules as warnings |
| C10 | Keys rules borrowed from 5-fret guitar (medium) | C3 keys over scan-chart; keys sustain tips as priors |
| C11 | Chords on Easy guitar, Guitar Hero (low) | keep no chords on Easy |
| C12 | Unquantized notes (low) | info until the grid classes are fixed |
| C13 | Capital at the start of harmony phrases (low) | re-read harmony phrase starts; stays info |
| N | 24 near-miss cells in 8 rules: keep the rules and read official breaks as slips? | yes |
| P1 | S6a had only 31 usable test songs (R13 locked sets hold 152 of 185 Tier 1 test songs). Accept that for AC-S2/S3 as noisy evidence? | yes; do not spend locked songs |
| P2 | 635 records include mined "rules" from 1 rhythm chart and thin keys slices (A1, A2). Add a 30-chart floor to mining? | yes, as a follow-up; the guide already sets them apart |
| P3 | Accept the reducer verdict (section 4), including keys Easy on only 17 songs? | yes, as is; keys cells are underpowered |
| S6 | AC-S6 FAILED (16 songs, all in STRUM training data). Failed: F1 drop above 0.01 at 50 ms on drums (0.014) and guitar (0.011); diversity excess on guitar and bass. Which: a) no priors on STRUM charts for now; b) priors on bass only (bass F1 rose 0.055 at 50 ms, but bass diversity still fails). Guitar and bass show this diversity excess without the priors too (raw 0.250 and 0.393, with priors 0.256 and 0.365); c) redesign the post-processor | no recommendation: Aaron picks a, b or c |

## 3. Spot checks in Moonscraper (seeded, from the guide)
Seed 20261214, drawn from 290 rules (published, mined rule or guideline; guitar, bass, drums or keys; with a timed example). Times are seconds of chart time. Open the folder's chart, pick the track, jump to the time.

1. `mined.chord_size_max_by_difficulty.keys_medium.max_size_3`: `chord_size <= 3` _(Rock Band only, no Guitar Hero data)_
   - Song: Sublime - Wrong Way; folder `M:\_Organized\Songs\Sublime - Wrong Way`
   - Track: keys medium, at 1:25.4
   - Look for: the rule HOLDS here: confirm notes around this time obey it.
2. `mined.sustain_gap_by_difficulty.bass_easy.min_gap_0_0625`: `gap_after_sustain_beats >= 0.0625 (when sustain_beats > 0 and has_next)` _(rock band convention)_
   - Song: Kiss - I Was Made for Lovin' You; folder `M:\_Organized\Songs\Kiss - I Was Made for Lovin' You`
   - Track: bass easy, at 0:33.8
   - Look for: the rule is BROKEN here: confirm you see the break.
3. `mined.sustain_gap_by_difficulty.keys_medium.min_gap_0_0625`: `gap_after_sustain_beats >= 0.0625 (when sustain_beats > 0 and has_next)` _(Rock Band only, no Guitar Hero data)_
   - Song: Gym Class Heroes (ft. Adam Levine) - Stereo Hearts; folder `M:\_Organized\Songs\Gym Class Heroes (ft. Adam Levine) - Stereo Hearts`
   - Track: keys medium, at 0:25.3
   - Look for: the rule is BROKEN here: confirm you see the break.
4. `mined.chord_size_max_by_difficulty.guitar_expert.max_size_3`: `chord_size <= 3`
   - Song: Guns N' Roses - Chinese Democracy; folder `M:\_Organized\Songs\Guns N' Roses - Chinese Democracy`
   - Track: guitar expert, at 0:46.1
   - Look for: the rule HOLDS here: confirm notes around this time obey it.
5. `mined.chord_shape_by_difficulty.guitar_expert.a_g_b_o`: `not (has("G") and has("O"))`
   - Song: Rise Against - Re-Education (Through Labor); folder `M:\_Organized\Songs\Rise Against - Re-Education (Through Labor)`
   - Track: guitar expert, at 2:37.1
   - Look for: the rule is BROKEN here: confirm you see the break.

## 4. S7d reducer verdict
Run once on the locked set; reported as is, nothing retuned. Details: `tasks/findings/S7d.md`.

- **Learned:** bass Hard (F1 0.883 against STRUM 0.779), bass Easy (0.599 against 0.164), keys Easy (0.444 against 0.253, 17 songs).
- **STRUM:** the other 9 cells. Learned beats STRUM on F1 in all of them, but a density, chord-rate or hand-movement range fails.
- Worst failure: drums Easy (in-band rate 0.18 to 0.41 below human charts).
- STRUM is also beaten by plain copying of Expert in 7 cells (bass medium, drums easy and medium, guitar hard and medium, keys hard and medium). T18a has to deal with that.
- T20d (blind playtest) cell: bass Easy.
- `reducer_default.json` now needs the fitted models on F: for bass and keys.

## 5. Acceptance criteria

| AC | status | note |
|---|---|---|
| S1 analysis report | not re-checked in S8 | built in S3 |
| S2 rules hold on test | checked, noisy | S6a: 31 songs; failing rules demoted |
| S3 false positives | checked, noisy | same run; 351 pass, 167 demote, 117 no test data (of 635) |
| S4 mutation test | met | 45/45 published, 567/567 mined, 25/25 scan |
| S5 style guide | met for guitar, bass, drums, keys; vocals have no difficulty levels | your spot check (section 3) is still open |
| S6 priors make a difference | **FAIL** | 4 of 6 checks hold; f1_holds and diversity_priors fail. 16 songs, all in STRUM's training data (3 artists). Decision S6 (section 2) |
| S7 charter profiles | met | 16 charters, 5 features each |
| S8 conflicts listed, none resolved | met | section 2 |
| S9 human ceiling | partly | drums 10 and bass 12 songs; guitar 9 and keys 0 blocked (accepted 2026-12-12) |
| S10 learned reducer | decided per cell | learned in 3 of 12, STRUM keeps 9 (section 4) |
| S11 artist cap, no split leak | covered by tests | |
| S12 loads in Clone Hero | pending | needs the writer (T17) |
| S13 only gated charts | met | train and test gated; frozen sets gate-v2, training gate-v3 |
| S14 strength with counts and interval | met, with the A1/A2 caveat | P2 |
| S15 ceiling metric and copies | reported | S5: two of ten drum songs are identical charts; without them 8 songs |

**S6d** (full validation run) ran: AC-S6 FAIL, see `tasks/findings/S6d.md`. S6a numbers come from 31 songs and are noisy.

## Note on C01
Until you decide C01, `engine/t2/charts/rules/complete.yaml` already behaves like option (b): the mined "no orange
on Medium" rule is a warning and the two published rules it contradicts are `info`. Do not lint with that file for
real until C01 is answered.
