# Archify findings we accept

Recorded 2026-12-10, after the cleanup on `chore/archify-cleanup` (spec: `SPEC-archify-fixes.md`).
Archify 0 errors; Python 22 warnings (was 41), TypeScript 13 warnings (was 13 and 1 error). Every
remaining warning is listed here. Info-level findings are out of scope. A complexity warning means
complexity >= 25 or nesting >= 6: a maintenance signal, not a known defect.

Nothing is suppressed in the analyzer. Aaron's calls (2026-12-10): the app's large functions wait
until after Milestone 4; benchmark and research code is left alone.

## Python (22)

| File | Functions | Reason | Revisit |
|---|---|---|---|
| `engine/scripts/r18b_follow_spike.py` | `metrics` | One-off experiment script | Never, unless reused |
| `engine/scripts/r18b_run.py` | `run` | One-off experiment script | Never, unless reused |
| `engine/t2/bench/a2_metrics.py` | `five_fret_metrics` | Measurement code behind recorded results; R13, R15 and R22 are open | After Checkpoint 2 |
| `engine/t2/bench/drum_score.py` | `_read_chart` | same | After Checkpoint 2 |
| `engine/t2/bench/eval_report.py` | `render_markdown` | same | After Checkpoint 2 |
| `engine/t2/bench/eval_v2.py` | `score_part` | same | After Checkpoint 2 |
| `engine/t2/bench/piano_mix.py` | `aggregate` | same | After Checkpoint 2 |
| `engine/t2/bench/piano_stem.py` | `aggregate`, `run_bench`, `run_song` | same | After Checkpoint 2 |
| `engine/t2/bench/separation.py` | `aggregate` | same | After Checkpoint 2 |
| `engine/t2/bench/tempo_bench.py` | `run_arm` | same | After Checkpoint 2 |
| `engine/t2/data/ch_index.py` | `apply_scores`, `build_splits`, `run_index` | Dataset tooling | When next edited |
| `engine/t2/style/audio_align.py` | `audio_features` | Research tooling; Stage 2S still changing | When next edited |
| `engine/t2/style/baselines.py` | `_reduce_notes` | same | When next edited |
| `engine/t2/style/features.py` | `drum_features`, `fret_features` | same | When next edited |
| `engine/t2/style/index.py` | `classify` | same | When next edited |
| `engine/t2/ratings/build.py` | `build` | Rating-sheet tooling | When next edited |
| `engine/t2/separate/_vendor/models/bs_roformer/mel_band_roformer.py` | `MelBandRoformer.forward` | Third-party code stays as upstream wrote it | Never |

The second `mel_band_roformer.py` copy differs from the first in one import line. No action.

## TypeScript (13)

M4 (T24-T26) rewrites the processing UI and the main-process runner, the app has almost no tests, and
the code is forked from upstream StemKit, so splitting now adds merge conflicts and work that gets
redone. Revisit all of these after Milestone 4 and split what survives.

| File | Functions |
|---|---|
| `src/main/env.ts` | `bootstrap`, `detectJsRuntime`, `detectTools`, `ensureGpuEngine` |
| `src/main/index.ts` | `app.whenReady` callback |
| `src/main/pipeline.ts` | `runSeparation` |
| `src/main/smoke.ts` | `runSmoke` |
| `src/renderer/src/App.tsx` | `App` |
| `src/renderer/src/components/Home.tsx` | `Home` |
| `src/renderer/src/components/Player.tsx` | `Player` |
| `src/renderer/src/components/Processing.tsx` | `Processing` |
| `src/renderer/src/components/Settings.tsx` | `Settings` |

Also accepted: the `src/main` concentration warning (44% of analyzed lines). It reflects the Electron
layout, not a defect.
