# S7c findings: baseline reducers and agreement metric (2026-12-01)

Code: `engine/t2/style/baselines.py` (reducers, metric, evaluation, driver), tests `engine/tests/unit/test_style_baselines.py` (13).
Re-run: `python -m t2.style.baselines` from `engine/` (CPU, 75 s for 185 songs). Full report with per-song rows (song ids are hash aliases):
`F:\transcriber-2\style\s7c\s7c-baselines.json`, not in git.

## Licence and what was ported
`vendor/strum` declares MIT (`pyproject.toml` `license = {text = "MIT"}`, README "License: MIT"); there is no LICENSE file in the vendored copy, so
the MIT text and copyright line should be added to the vendor folder before any redistribution. Ported with the same thresholds:
- drums: `src/export/midi.py` `_reduce_to_hard/medium/easy`, chained Expert > Hard > Medium > Easy (ms gaps, velocity, lane rules).
- guitar, bass, rhythm: `scripts/chart_enhancer.py` `apply_difficulty_reduction` (seed 42, downbeat/backbeat/on-beat thinning, chord and lane limits).
- keys: `apply_keys_difficulty_reduction`, generate branch.
- **There is no `EasyChartGenerator` in the vendored STRUM** (searched all of `vendor/strum`). The Easy rules are the easy branches above.
STRUM assumes 4/4 from tick 0 for beat position; ported as is (no time-signature awareness).

## Interface and metric
`reduce(expert: Chart, to: Difficulty) -> Chart` (every charted part's Expert track to `to`; drums chain through the in-between steps).
`reduce_track(track, to, resolution, chain=False)` applies one rule to any source difficulty (used for the hop scores).
Metric (interim, until S7a): `note_f1(reference, predicted)` = T10c `onset_f1`, one-to-one, label = lane, tolerance 30 ms, no offset search
(both tracks share a file and tempo map, so times agree exactly). Also reports lane-blind `onset_f1`. Swappable: `evaluate_chart(chart, metric=...)`.
Drum labels are lane only (cymbal/tom not distinguished).

## Protocol
Held-out = S1 gold set, tier 1, `split == "test"`: 185 songs, 0 parse errors. Human pairs come from the same file (Expert, Hard, Medium, Easy as charted).
- **Hop rows** (`strum`): source is the human track one step up (Expert, Hard, Medium), target is the human next step down.
- **Direct rows** (`strum-direct`): the `reduce` interface from the human Expert to Medium and Easy.
- **identity**: the source track unchanged, scored against the same target. This is the floor: a reducer that scores under it is worse than copying the chart.

A row needs both tracks non-empty. Rhythm and co-op have too few songs and are not reported. Mean F1 is over songs with a 95% bootstrap interval
over songs (1000 resamples); micro F1 pools notes; density = predicted notes / human notes.

## Baseline numbers (note-level F1, mean per song [95% CI])
| part | step | n | STRUM | identity | STRUM density |
|---|---|---|---|---|---|
| drums | expert>hard | 183 | 0.872 [0.854, 0.887] | 0.870 | 1.23 |
| drums | hard>medium | 183 | 0.778 [0.768, 0.789] | 0.832 | 1.14 |
| drums | medium>easy | 183 | 0.545 [0.529, 0.560] | 0.791 | 0.63 |
| drums | expert>medium (direct) | 183 | 0.678 [0.663, 0.694] | 0.719 | 1.36 |
| drums | expert>easy (direct) | 183 | 0.369 [0.346, 0.389] | 0.550 | 0.90 |
| guitar | expert>hard | 182 | 0.716 [0.701, 0.729] | 0.785 | 1.10 |
| guitar | hard>medium | 182 | 0.363 [0.348, 0.378] | 0.452 | 0.66 |
| guitar | medium>easy | 182 | 0.230 [0.215, 0.244] | 0.362 | 0.38 |
| guitar | expert>medium (direct) | 182 | 0.324 [0.311, 0.339] | 0.380 | 0.87 |
| guitar | expert>easy (direct) | 182 | 0.194 [0.181, 0.208] | 0.179 | 0.44 |
| bass | expert>hard | 182 | 0.775 [0.756, 0.792] | 0.843 | 1.04 |
| bass | hard>medium | 182 | 0.387 [0.361, 0.413] | 0.447 | 0.91 |
| bass | medium>easy | 182 | 0.238 [0.221, 0.255] | 0.404 | 0.39 |
| bass | expert>medium (direct) | 182 | 0.351 [0.326, 0.373] | 0.390 | 1.09 |
| bass | expert>easy (direct) | 182 | 0.165 [0.151, 0.181] | 0.189 | 0.36 |
| keys | expert>hard | 34 | 0.830 [0.804, 0.856] | 0.882 | 1.04 |
| keys | hard>medium | 34 | 0.430 [0.353, 0.505] | 0.738 | 0.35 |
| keys | medium>easy | 34 | 0.290 [0.239, 0.348] | 0.617 | 0.57 |
| keys | expert>medium (direct) | 34 | 0.397 [0.322, 0.471] | 0.645 | 0.37 |
| keys | expert>easy (direct) | 34 | 0.255 [0.196, 0.317] | 0.391 | 0.44 |

Done-when: baseline numbers per instrument and step are the table above; the full grid (micro F1, onset-only F1, all methods) is in the JSON report.

## What the numbers say
- **STRUM's reducers lose to copying the chart almost everywhere.** Ties or wins over identity: drums Expert>Hard (0.872 vs 0.870, a tie), guitar Expert>Easy
  direct (0.194 vs 0.179) and bass Expert>Medium direct is below identity (0.351 vs 0.390). Identity has no CI here, so close cases are not settled. A learned reducer has
  to clear identity, not just STRUM.
- Easy is the weak spot: STRUM keeps 0.38-0.63 of the human Easy note count at the Medium>Easy hop and F1 collapses (0.23-0.55). Human Easy charts are not a thinned
  Medium (lane remap and timing differ), which a note-and-lane metric punishes. Compare lane-blind onset F1 (in the report) before blaming the density rule.
- Drum Easy: STRUM keeps only kick and snare; human Easy drums keep yellow cymbals, so recall suffers.
- Keys has 34 songs and wide intervals.

## Caveats and not done
- The metric is interim and note-exact; S7a's metric may rank things differently. Density ranges per difficulty (AC-S10) are only reported as a ratio here.
- Hop rows give STRUM a human source at each step; the direct rows are the realistic use of the `reduce` interface.
- STRUM's fretted reducers are single hops from Expert (not chained), so `hard>medium` on a human Hard source applies the Expert-based rule to a thinner chart.
- Tier 1 test songs only (185). Tier 2 is not scored. No CLI registration (module run only), no GPU.
