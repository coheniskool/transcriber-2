# R18b-null: accept only against a null (2026-12-06)

Fixes the refusal rule of R18b-design section 3. Audio-only kappa is selection-biased (the matcher picks onsets whose content agrees with the tab; the warp is fitted to the tab's content), so lane-permuted tabs and noise passed (kappa 0.57-0.59 on synthetic drums). Code: `engine/t2/overrides/follow/{null,metrics,api,settings,dtw}.py`; real-material runner `engine/scripts/r18b_null_run.py`; raw rows `tasks/findings/R18b-null/real.json`.

## Rule

For each part, score the real alignment and `null_k` = 21 null alignments (seed 0, deterministic), cycled over three kinds (7 each):

| kind | what changes | re-warped? |
|---|---|---|
| `relabel` | lanes (drums) / pitch classes (pitched) permuted by a derangement, timing kept | yes (joint, coarse pass) |
| `shuffle` | events' contents dealt to the event times in random order: same lane/pitch mix and timing, sequence destroyed | yes (joint, coarse pass) |
| `shift` | the recording's onset stream and content evidence circularly shifted against the real warp | no (the real warp predicts, the audio is unrelated) |

The binding null is the kind with the highest 95th percentile. A part is accepted only if `kappa - p95 >= null_margin` (0.05, DEV-TUNED), on top of the old kappa floors (0.30). The song is accepted only if the mean kappa over rated parts beats the p95 of the per-replicate part means by the margin. z = (real - null mean) / max(null sd, 0.02), reported per part (`metrics.null`) and per song (`song_null`), in the CLI report as `null_z`, `song_null_z`. `FollowSettings`: `null_k`, `null_seed`, `null_margin`, `null_min_std`, `null_coarse_only`. `FOLLOW_VERSION` is `r18b-2`. Tempo still never enters.

Why three kinds: `relabel` alone (my first version) accepted Black Dog's drum chart against Stairway To Heaven's drum stem (kappa 0.475 vs relabel p95 0.203, z 4.3). A different song has the right lane mix, so only `shuffle` (null p95 0.529 there) catches it.

Runtime: coarse-only re-warp in the altered-tab nulls. Real controls took 30 to 230 s per file on a loaded machine (single drum part about 60 s, three parts about 90 s); roughly 3x the pre-null cost. Features and events are cached; only the tab features, a coarse DTW (5 transpositions) and the matching are redone per replicate.

## Verified

Coarse-only vs full-fine null (synthetic, 6 cases): same accept/refuse verdict on all six; z differs by about 2 (accept 12.1 vs 10.2). On real files the full null was not run, so coarse-only is shown to preserve the verdict on synthetic data only.

Synthetic drums (unit-test world, `scripts` not needed; tests in `test_follow_null.py`), coarse null:

| case | kappa | binding null p95 | z | excess | verdict |
|---|---|---|---|---|---|
| rubato tab (must accept) | 1.000 | 0.586 (shuffle) | 12.1 | +0.414 | accepted |
| lane-permuted tab | 0.588 | 1.000 (relabel) | -0.7 | -0.412 | refused |
| pure noise | 0.601 | 0.650 | 0.4 | -0.049 | refused |
| shuffled lane order | 0.449 | 0.561 | -0.8 | -0.112 | refused |
| other song's tab (seed 2 / seed 7) | 0.545 / 0.490 | 0.576 / 0.637 | 0.7 / -2.0 | -0.031 / -0.147 | refused |

(Relabel p95 is 1.0 for the lane-permuted tab because with 3 lanes one of two derangements is exactly the audio's mapping.)

Real material, 21 nulls, CPU, audio only (no detector). Library drum charts as tabs against their own `drums.opus`; real MIDIs (all 3 parts, joint) against their own stems:

| control | part | kappa | null p95 | z | excess | verdict |
|---|---|---|---|---|---|---|
| ACCEPT Black Dog chart | drums | 0.625 | 0.247 | 11.0 | +0.378 | accepted |
| ACCEPT Whole Lotta Love chart | drums | 0.727 | 0.247 | 12.2 | +0.480 | accepted |
| ACCEPT Black Dog MIDI (song z 22.9) | drums / bass / guitar | 0.607 / 0.328 / 0.615 | 0.184 / 0.105 / 0.106 | 9.9 / 6.1 / 12.4 | +0.42 / +0.22 / +0.51 | accepted |
| ACCEPT Gallows Pole MIDI (song z 24.1) | drums / bass / guitar | 0.441 / 0.807 / 0.556 | 0.219 / 0.173 / 0.127 | 6.7 / 18.5 / 10.4 | +0.22 / +0.63 / +0.43 | accepted |
| REFUSE lane-permuted chart (BD / Stairway / WLL / Viva) | drums | 0.253 / 0.257 / 0.265 / -0.05 | 0.419 / 0.281 / 0.361 / 0.215 | 0.4 / -0.1 / 0.9 / -0.6 | -0.17 / -0.02 / -0.10 / -0.27 | all refused |
| REFUSE noise stem (same four) | drums | 0.341 / 0.316 / 0.435 / 0.614 | 0.426 / 0.457 / 0.453 / 0.646 | -2.2 / -2.3 / 0.6 / -0.5 | -0.09 / -0.14 / -0.02 / -0.03 | all refused |
| REFUSE other song's chart (BD vs Stairway, Stairway vs WLL, WLL vs Viva, Viva vs BD) | drums | 0.475 / 0.229 / 0.039 / 0.184 | 0.529 / 0.254 / 0.162 / 0.354 | 1.2 / 1.1 / -1.0 / -1.3 | -0.05 / -0.03 / -0.12 / -0.17 | all refused |
| REFUSE BD MIDI vs GP stems (song z 0.27, song excess -0.04) | drums / bass / guitar | 0.035 / 0.182 / 0.047 | 0.217 / 0.117 / 0.092 | -1.5 / 2.6 / 0.3 | -0.18 / +0.07 / -0.05 | song refused |
| REFUSE GP MIDI vs BD stems (song z 1.03, song excess +0.002) | drums / bass / guitar | 0.097 / 0.150 / 0.188 | 0.178 / 0.138 / 0.168 | -0.8 / 1.9 / 1.6 | -0.08 / +0.01 / +0.02 | song refused |

Unit tests (synthetic, fast): the former xfail `test_tab_with_the_wrong_lanes_is_refused` now passes; new `tests/unit/test_follow_null.py` covers lane-permuted, shuffled, noise, other-song refusals, the rubato accept, determinism, coarse-vs-full verdict, the decide rule and margin edge.

## Not accepted, not hidden

- Two own-stem accept controls were not accepted: Stairway To Heaven drum chart (kappa 0.239, excess -0.128) and Coldplay Viva la Vida (kappa 0.215, excess -0.006). Both are also below the old 0.30 kappa floor, so the null did not cause this; their own-stem kappa is simply low (separation quality, chart sync, or the metric on those songs; not investigated). The "each library chart accepts" criterion is therefore met for 2 of 4 charts.
- The wrong-song MIDI cross controls are close at part level: BD bass vs GP stems has excess +0.065 (z 2.6), GP bass +0.012, GP guitar +0.02. Those parts alone would pass the null by the margin only for BD bass; the song-level test (and the 0.30 floors) is what refuses them. Margin 0.05 sits between the largest refused song excess (+0.002) and the smallest accepted (+0.22), a wide gap, but only 4 refused songs and 4 charts were measured.
- Part-level borderline: lane-permuted Stairway excess -0.023, WLL noise -0.018, Stairway vs WLL -0.026; synthetic other-song -0.031. All below zero, none near the accepts.

## Not measured

- Pitched controls from library charts: chart guitar/bass notes carry no pitch, so only MIDIs serve as pitched accepts (two songs).
- Full-fine null on real files (coarse-only verified on synthetic only); K sensitivity (K=7 per kind makes p95 close to the max, noisy: the Stairway-vs-BD shuffle sd was 0.16); other seeds.
- Different-song controls beyond four chart pairs and two MIDI pairs; a detector-in-the-loop run; any accept control of a tab with a genuinely different arrangement of the same song.
- Margin 0.05 and `null_min_std` 0.02 are dev-tuned on this material only; R18b-run must re-measure.
