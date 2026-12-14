# S6c: mutation harness and priors effect

Date: 2026-12-14. Branch `wave13/s6c`. Code: `engine/t2/style/{mutation_harness,apply_priors,priors_effect}.py`, `engine/scripts/{s6c_mutations,s6c_run}.py`, `tests/unit/test_style_s6c.py`. `distance.py` is unchanged.

## 1. Mutation harness (AC-S4): holds for every lint rule of severity error or warning, and every mined rule

| Side | Total | Caught |
|---|---|---|
| Published rules (error, warning) | 45 | 45 |
| Mined rules (`mined.yaml`, every part x difficulty of each) | 567 | 567 |
| scan-chart (entry, code) pairs | 25 | 25 |

Full table: `T2_DATA/out/s6c/mutations.{json,md}`. Published info rules have no mutation (S6b section 4: not required). scan-chart ran from the main checkout's `tools/scan` (`--scan-tools`); the worktree has no `node_modules`.

## 2. Priors effect (AC-S6): numbers PENDING the nightq jobs

`T2_DATA/out/s6c/report.{md,json}` after `s6c_run.py run` then `score`. Copy the numbers here.

**Songs.** 16 Tier 1 test-split songs, drums, guitar and bass all gate-v2 passed, in no R13 manifest (dev or locked). They are all No Doubt (8), Wolfmother (5) and Def Leppard (3): R13 had already taken one song per artist. **All 16 are tagged `in-strum-train`.** Raw STRUM is therefore probably closer to the official charts here than on unseen songs, and the bootstrap over songs ignores the artist clustering.

**STRUM runs.** Fresh `t2 run` on the summed mix of each chart folder (same as R15's summed arm). Cached outputs covered only 4 usable test songs, from before the R32 latency fix and the current tempo map.

**Raw chart.** STRUM notes on the song's detected tempo map (`baseline_clamp` by default), Expert drums, guitar, bass; ticks snapped to the nearest 32nd or 16th triplet; sustains of 1/3 beat or less dropped. No corpus knowledge. There is no T17 chart builder yet, so this is the minimal one.

**Priors post-processor** (`apply_priors.py` docstring): changes a chart only where it is outside the p10/p90 band of its (tempo, genre) slice of `priors.json`, back to the band edge; never adds a note. Grid excess moves to a coarser position; density excess and chord excess drop the lowest-confidence onsets or gems; drum pads over `max_hands` p90 drop; short sustains, tight release gaps and excess sustain share are trimmed. It cannot raise density, chord rate or sustain when STRUM is below the band.

**Metrics.** S6b's distance, specificity and diversity, unchanged. Onset F1: R5's independent offset, +-50 ms primary. Pass needs: distance interval above 0, no instrument's mean F1 down more than 0.01, specificity raw and priors, diversity with priors, at least 10 songs.

## 3. Smoke (one train song, Bon Jovi - Lay Your Hands on Me; not evidence for AC-S6)

Cached R25 analysis; only one train/val song was at hand. It predates the `baseline_clamp` default.

| Tempo map | distance raw -> priors | F1 50 ms drums / guitar / bass, priors minus raw |
|---|---|---|
| cached `strum` method (constant 100.11 BPM, drifts) | 0.250 -> 0.113 | -0.320 / -0.252 / -0.401 |
| `baseline_clamp` rebuilt from the same beats | 0.117 -> 0.112 | +0.000 / +0.003 / +0.044 |

No priors rule was changed after seeing this. The first row shows the grid rule is destructive when the tempo map drifts: the raw notes look off-grid and get moved. A song with a bad map in the real run would show as an F1 drop.
