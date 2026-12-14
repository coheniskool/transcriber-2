# S6c: mutation harness and priors effect

Date: 2026-12-14. Branch `wave13/s6c`. Code: `engine/t2/style/{mutation_harness,apply_priors,priors_effect}.py`, `engine/scripts/{s6c_mutations,s6c_run}.py`, `tests/unit/test_style_s6c.py`. `distance.py` is unchanged.

## 1. Mutation harness (AC-S4): holds for every lint rule of severity error or warning, and every mined rule

| Side | Total | Caught |
|---|---|---|
| Published rules (error, warning) | 45 | 45 |
| Mined rules (`mined.yaml`, every part x difficulty of each) | 567 | 567 |
| scan-chart (entry, code) pairs | 25 | 25 |

Full table: `T2_DATA/out/s6c/mutations.{json,md}`. Published info rules have no mutation (S6b section 4: not required). scan-chart ran from the main checkout's `tools/scan` (`--scan-tools`); the worktree has no `node_modules`.

## 2. Priors effect (AC-S6): FAIL. Result in section 4.

`T2_DATA/out/s6c/report.{md,json}` after `s6c_run.py run` then `score`.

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

## 4. AC-S6 result

Source: `F:/transcriber-2/out/s6c/report.md` (overall verdict FAIL, 16 songs). All 16 songs are in STRUM's training data (`in-strum-train`), from 3 artists (No Doubt 8, Wolfmother 5, Def Leppard 3). The bootstrap over songs ignores the artist clustering.

### Six checks (from `engine/t2/style/priors_effect.py`, `aggregate`)

| Check | Holds | Criterion in code |
|---|---|---|
| enough_songs | yes | `len(res) >= MIN_SONGS` (MIN_SONGS = 10); 16 songs |
| distance_improves | yes | `distance.improvement`: 95% CI low end of (raw minus priors) > 0 |
| f1_holds | **no** | `-priors_minus_raw.mean <= F1_MAX_DROP` (0.01) at 50 ms, for every part |
| specificity_raw | yes | `specificity`: 95% CI high end of median log ratio < 0 |
| specificity_priors | yes | same test, priors arm |
| diversity_priors | **no** | `diversity`: 95% CI low end of (generated minus official self-BLEU) <= 0, for every part |

Overall `passes` = all six = false.

### Style distance (lower is closer; 95% bootstrap over songs)

- raw: 0.1793 [0.1535, 0.2079]
- with priors: 0.1541 [0.1295, 0.1806]
- raw minus priors: 0.0252 [0.0131, 0.0370]

### Onset F1 (independent offset)

| Part | Tolerance | raw | priors | priors minus raw |
|---|---|---|---|---|
| drums | 50 ms | 0.863 | 0.849 | -0.0140 [-0.0519, 0.0211] |
| drums | 100 ms | 0.904 | 0.896 | -0.0073 [-0.0203, 0.0005] |
| guitar | 50 ms | 0.673 | 0.663 | -0.0107 [-0.0440, 0.0169] |
| guitar | 100 ms | 0.706 | 0.702 | -0.0042 [-0.0142, 0.0036] |
| bass | 50 ms | 0.713 | 0.768 | 0.0546 [-0.0006, 0.1031] |
| bass | 100 ms | 0.745 | 0.811 | 0.0655 [0.0385, 0.0957] |

### Specificity (median log own/others; below 0 is song-specific)

- raw: -0.343 [-0.524, -0.207], own closer in 88%
- priors: -0.387 [-0.498, -0.180], own closer in 88%

### Diversity (self-BLEU excess over the official set)

- raw drums: -0.007 [-0.071, 0.067]
- raw guitar: 0.250 [0.181, 0.321]
- raw bass: 0.393 [0.300, 0.487]
- priors drums: -0.001 [-0.058, 0.062]
- priors guitar: 0.256 [0.187, 0.325]
- priors bass: 0.365 [0.286, 0.448]

### The two failed checks

- **f1_holds (FAIL).** The criterion is a drop of more than 0.01 in mean F1 at 50 ms. Two parts break it:
  - drums: priors minus raw -0.0140, a drop of 0.0140 (> 0.01).
  - guitar: priors minus raw -0.0107, a drop of 0.0107 (> 0.01).
  - Bass rose (+0.0546), so it does not break the check. The 100 ms rows are not part of this criterion.
- **diversity_priors (FAIL).** The criterion fails when the 95% CI low end is above 0. Two parts break it:
  - guitar: excess 0.256, CI [0.187, 0.325], low end 0.187 > 0.
  - bass: excess 0.365, CI [0.286, 0.448], low end 0.286 > 0.
  - Drums holds (CI [-0.058, 0.062] includes 0).

The four passing checks hold on the numbers above. The distance test passes with a CI low end of 0.0131.

Not a per-rule check. Nothing here changes a lint rule.

## Note on the earlier pending state

Sections 2 and 3 were written before the run, as the plan asked. The numbers are in section 4 now.
