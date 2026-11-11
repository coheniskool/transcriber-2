# T7b real-piano stems test

Generated 2026-11-11 05:32 by `t2 bench piano-mix` (tag `m1b`, seed 20261110). 150 MAESTRO test-split excerpts x 3 levels. Transcriber: ByteDance `note_F1=0.9677_pedal_F1=0.9186.pth`, batch size 1.

## Decision (SPEC section 7, applied as written)

**STEMS HELP.** Primary comparison: `htdemucs other` vs `mix`, median paired change in exact-pitch onset F1.

| level (dB) | n | median change | better / worse | Wilcoxon p |
|---|---|---|---|---|
| 0.0 | 150 | +0.124 | 148 / 2 | <1e-4 |
| -6.0 | 150 | +0.134 | 148 / 2 | <1e-4 |
| -12.0 | 150 | +0.065 | 142 / 5 | <1e-4 |

Rule: helps at >= 2 levels with median >= +0.02 and p < 0.01; does not help if no level reaches that or if the change is negative at 2+ levels; mixed otherwise.

## Piano level 0.0 dB over the backing (n=150)

| metric | mix | 6s piano | 6s piano+other | htdemucs other | htdemucs_ft other | oracle | backing only |
|---|---|---|---|---|---|---|---|
| onset F1 (exact pitch) | 0.518 | 0.562 | 0.587 | 0.645 | 0.636 | 0.974 | 0.000 |
| onset precision | 0.718 | 0.516 | 0.531 | 0.696 | 0.705 | 0.989 | 0.000 |
| onset recall | 0.404 | 0.635 | 0.723 | 0.619 | 0.608 | 0.960 | 0.000 |
| onset+offset F1 | 0.240 | 0.273 | 0.297 | 0.336 | 0.317 | 0.854 | 0.000 |
| notes out / notes in truth | 0.56 | 1.21 | 1.38 | 0.85 | 0.84 | 0.97 | 0.02 |
| share of oracle onset F1 | 0.53 | 0.58 | 0.60 | 0.66 | 0.65 | 1.00 | 0.00 |
| change in onset F1 vs mix, exact (better/worse, p) |  | +0.046 (105/45, p=<1e-4) | +0.081 (125/25, p=<1e-4) | +0.124 (148/2, p=<1e-4) | +0.116 (141/9, p=<1e-4) |  |  |
| change in onset F1 vs mix, pitch class (better/worse, p) |  | +0.068 (118/32, p=<1e-4) | +0.108 (131/18, p=<1e-4) | +0.136 (148/2, p=<1e-4) | +0.125 (145/5, p=<1e-4) |  |  |

## Piano level -6.0 dB over the backing (n=150)

| metric | mix | 6s piano | 6s piano+other | htdemucs other | htdemucs_ft other | oracle | backing only |
|---|---|---|---|---|---|---|---|
| onset F1 (exact pitch) | 0.229 | 0.399 | 0.440 | 0.383 | 0.375 | 0.974 | 0.000 |
| onset precision | 0.572 | 0.409 | 0.403 | 0.600 | 0.596 | 0.989 | 0.000 |
| onset recall | 0.147 | 0.429 | 0.524 | 0.298 | 0.291 | 0.960 | 0.000 |
| onset+offset F1 | 0.076 | 0.140 | 0.159 | 0.157 | 0.147 | 0.854 | 0.000 |
| notes out / notes in truth | 0.27 | 1.03 | 1.30 | 0.51 | 0.50 | 0.97 | 0.02 |
| share of oracle onset F1 | 0.23 | 0.41 | 0.45 | 0.39 | 0.39 | 1.00 | 0.00 |
| change in onset F1 vs mix, exact (better/worse, p) |  | +0.161 (140/10, p=<1e-4) | +0.204 (142/8, p=<1e-4) | +0.134 (148/2, p=<1e-4) | +0.124 (145/5, p=<1e-4) |  |  |
| change in onset F1 vs mix, pitch class (better/worse, p) |  | +0.204 (143/7, p=<1e-4) | +0.256 (144/6, p=<1e-4) | +0.149 (149/1, p=<1e-4) | +0.145 (147/3, p=<1e-4) |  |  |

## Piano level -12.0 dB over the backing (n=150)

| metric | mix | 6s piano | 6s piano+other | htdemucs other | htdemucs_ft other | oracle | backing only |
|---|---|---|---|---|---|---|---|
| onset F1 (exact pitch) | 0.035 | 0.229 | 0.295 | 0.120 | 0.120 | 0.974 | 0.000 |
| onset precision | 0.263 | 0.348 | 0.300 | 0.449 | 0.396 | 0.989 | 0.000 |
| onset recall | 0.020 | 0.186 | 0.297 | 0.081 | 0.075 | 0.960 | 0.000 |
| onset+offset F1 | 0.008 | 0.049 | 0.073 | 0.036 | 0.028 | 0.854 | 0.000 |
| notes out / notes in truth | 0.10 | 0.58 | 1.00 | 0.21 | 0.19 | 0.97 | 0.02 |
| share of oracle onset F1 | 0.04 | 0.23 | 0.30 | 0.12 | 0.12 | 1.00 | 0.00 |
| change in onset F1 vs mix, exact (better/worse, p) |  | +0.158 (147/3, p=<1e-4) | +0.233 (150/0, p=<1e-4) | +0.065 (142/5, p=<1e-4) | +0.061 (141/7, p=<1e-4) |  |  |
| change in onset F1 vs mix, pitch class (better/worse, p) |  | +0.198 (147/3, p=<1e-4) | +0.300 (150/0, p=<1e-4) | +0.081 (140/9, p=<1e-4) | +0.075 (140/10, p=<1e-4) |  |  |

## Sanity checks

- ok: synthetic: self onset F1 = 1.0 (expect [1.0, 1.0])
- ok: synthetic: self onset+offset F1 = 1.0 (expect [1.0, 1.0])
- ok: synthetic: empty estimate = 0.0 (expect [0.0, 0.0])
- ok: synthetic: self, second implementation = 1.0 (expect [1.0, 1.0])
- ok: synthetic: lag search recovers -0.137 s = -0.137 (expect [-0.139, -0.135])
- ok: real truth: self onset F1 = 1.0 (expect [1.0, 1.0])
- ok: real truth: self onset+offset F1 = 1.0 (expect [1.0, 1.0])
- ok: real truth: empty estimate = 0.0 (expect [0.0, 0.0])
- ok: real truth: self, second implementation = 1.0 (expect [1.0, 1.0])
- ok: real truth: lag search recovers -0.137 s = -0.137 (expect [-0.139, -0.135])
- ok: synthetic: 20 ms late, onset F1 = 1.0 (expect [1, 1])
- ok: synthetic: 80 ms late, onset F1 = 0.0 (expect [0, 0])
- ok: synthetic: +1 semitone, exact F1 = 0.0 (expect [0, 0])
- ok: synthetic: +1 octave, exact F1 = 0.0 (expect [0, 0])
- ok: synthetic: +1 octave, pitch-class F1 = 1.0 (expect [1, 1])
- ok: synthetic: chart 2 octaves low, best octave shift = -2 (expect [-2, -2])
- ok: synthetic: half the notes, onset F1 = 2/3 = 0.6667 (expect [0.666, 0.667])
- ok: oracle: median onset F1 on clean MAESTRO excerpts = 0.9744 (expect [0.85, 1.0])
- ok: backing-only: median notes/s as a share of the oracle's = 0.0159 (expect [0.0, 0.1])
- ok: oracle best lag ~0 (max abs, s) = 0.003 (expect [0, 0.03])
- ok: known shift: oracle +137 ms recovered (lag + 0.137, s) = 0.001 (expect [-0.002, 0.002])
- ok: second F1 implementation agrees (max abs diff) = 0.0 (expect [0, 0.001])
- ok: contamination: share of kept backings that are piano-like = 0.0 (expect [0, 0.05])
- ok: mix level error (max abs dB) = 0.0 (expect [0, 0.1])
