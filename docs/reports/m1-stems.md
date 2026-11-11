# M1 report: do stems improve piano accuracy?

Date: 2026-11-10. Inputs: T2 (STRUM setup), T5 (`t2 bench separation`), T6 (`t2 bench piano-stem`). Raw outputs are in
`F:\transcriber-2\out\bench\` (not in git); the per-task findings are in `tasks/findings/`.

## Answer

**On synthetic songs, no. On real songs, a little, and only with the 4-stem `other` stem. Separation does not fix over-notation.**

- **Slakh (16 songs, synthetic):** no separated input beats the plain mix. Median onset F1 (exact pitch): mix 0.385,
  `htdemucs other` 0.350, `6s piano+other` 0.322, `6s piano` 0.261. `6s piano` is worse than the mix (p=0.029).
  The true piano stem fed to the same transcriber scores 0.892, so the ceiling is high and separation recovers little of it.
- **CH (40 songs, real, truth = pro keys chart):** `htdemucs other` beats the mix. Onset F1 gains over the mix:
  exact +0.013 (p=0.0002), octave-aligned +0.031 (29 better / 9 worse), pitch class +0.050 (29 / 10, p=0.0001).
  `6s piano` is not better than the mix (pitch class 0.059 vs 0.209) because its stem is near-silent on most real songs.
- **Over-notation:** notes out per note in truth is 2.6 to 3.7 for the mix and for every stem input, and 1.65 even for the
  oracle on CH (1.13 on Slakh). Precision on CH is 0.03 to 0.06. Feeding stems instead of the full band does not remove the
  v1 over-notation problem. (The CH truth is a simplified chart, which inflates this, so read it as relative.)
- **Absolute numbers on real songs are low** (best exact onset F1 0.074 on CH), and the CH truth is a poor yardstick for
  piano (at most 8 keys, simplified; charts sit 1 to 2 octaves below the keys, so exact-pitch F1 is near 0 even for the oracle).

## Piano/keys model choice

| Option | Slakh onset F1 (exact) | CH onset F1 (pitch class) | Verdict |
|---|---|---|---|
| mix (no separation) | **0.385** | 0.209 | baseline; best on Slakh |
| `htdemucs` `other` | 0.350 | **0.249** | best on CH; level with mix on Slakh (p=0.19) |
| `htdemucs_6s` `piano` | 0.261 | 0.059 | reject: near-silent stem on real songs |
| `htdemucs_6s` `piano`+`other` | 0.322 | 0.200 | no gain |
| oracle (true piano stem) | 0.892 | 0.552 | ceiling |

- **6s `piano` fails on real songs.** SDR against the keys reference is 0.01 dB (the silent-estimate floor) on CH, and the
  estimate is 18 to 50 dB below the reference on 8 of the 10 songs T5 inspected. CH "keys" stems are often synth, organ or
  pads, which the model sends to `other` or `guitar`.
- **`htdemucs_ft` `other`** was scored in the stem bench (SDR -4.79 vs -4.82 for `htdemucs`, a tie) and on Slakh in T6
  (0.338, same as `htdemucs`), but **not on CH in T6**. `htdemucs_ft` is 4× slower (9.2 vs 2.25 s per audio minute), so
  there is no reason to prefer it for piano.
- Recommendation: see ADR-007 (provisional `htdemucs other` for real songs, mix as fallback, no 6s piano).

## STRUM's setup for its own instruments (confirmed)

STRUM uses `htdemucs_6s` and `htdemucs_ft` for drums. Nothing here argues against that (120 CH songs, medians):

| Stem | Best model | SDR (dB) | Next best | Notes |
|---|---|---|---|---|
| drums | `htdemucs_ft` | 10.73 | `htdemucs` 10.35 | Slakh gap is larger (13.52 vs 12.23) |
| bass | `htdemucs_ft` | 10.23 | `htdemucs` 10.03 | models within 0.2 to 0.6 dB |
| guitar | `htdemucs_6s` | 4.23 | none (only 6s has it) | weak: 0.58 dB on Slakh |
| vocals | `melband_roformer` | 9.66 | `htdemucs_ft` 9.02 | +0.64 dB; Roformer also best SDRi (17.19) |

Single-song differences under about 0.3 dB are noise: Demucs with `shifts=1` applies a random shift (up to 0.25 dB run to run).

## VRAM against the 6 GB limit

| Model | Peak VRAM median / max (MB) | s per audio minute (CH) |
|---|---|---|
| `htdemucs` | 1,123 / 2,193 | 2.25 |
| `htdemucs_ft` | 2,306 / **4,292** | 9.23 |
| `htdemucs_6s` | 1,368 / 2,947 | 2.03 |
| `melband_roformer` | 1,246 / 1,693 | 6.16 |
| STRUM drum stack (T2) | 409 resident / 964 load peak | n/a |

Every model fits in 6 GB on its own, with no CPU fallbacks in 120 CH + 16 Slakh songs. The worst case (4.3 GB) came from a
10-minute song on `htdemucs_ft`. Jobs run one at a time under `gpu.lock`, so peaks do not add.

## Verified

- Metrics: 25/25 (Slakh) and 30/30 (CH) separation sanity checks; 18/18 piano-stem sanity checks (self-score = 1, empty = 0,
  known time shift recovered, octave shift detected, true piano stem on Slakh scores in range).
- SDR agrees with a second implementation (`torchmetrics`) to 3 decimals on 15 targets; frame SDR is within 0.12 dB of
  `museval` on 5 targets. F1 agrees with a second implementation to within 0.0007.
- Slakh mix equals the sum of the stems; CH mix durations match the index on 12 songs.
- Demucs input normalisation does not explain the weak piano stem (A/B on 5 songs, at most 0.06 dB for piano).
- STRUM: 16 checkpoints fetched with sha256 verified; drum stack loads and runs one forward pass within 964 MB.
- Counts: separation bench 136 songs (16 Slakh + 120 CH) with 664 records; piano-stem bench 56 songs (16 + 40).
  Stem cache converted to 24-bit FLAC (samples above 1.0 clipped: 393k of 49.5 billion); scores computed earlier on the
  unclipped WAV stems were not re-run.

## Not verified / not measured

- **Real piano audio with real note truth.** Slakh pianos are synthesised and CH keys charts are simplified, so no result
  here says how stems help a real recorded piano. MAESTRO-style data is the missing test.
- **Piano evidence on real songs is thin.** In the separation bench only 36 of 120 CH songs have a keys stem. The note-F1
  bench used a separate sample of 40 CH songs drawn from the 91 frozen-test songs with a pro-keys chart.
- **`htdemucs_ft` `other` on CH** (piano-stem bench), `shifts>1`, other Roformer settings, CPU runtime.
- **Stems that mix several instruments:** `other` includes guitars and the rest, so its piano SDR is negative
  (-4.8 dB); the note-F1 gain on CH is a relative improvement over the mix, not a clean piano.
- **A STRUM whole-song run** and any concurrent GPU use (T10).
- **Whether Demucs trained on Rock Band multitracks** (CH numbers would then be optimistic).
- **Statistical caveat:** the CH gains are paired Wilcoxon tests over 40 songs with a weak truth; they show a consistent
  direction, not a calibrated effect size.
- The known-answer checks caught one real bug during T6 (the lag search picked the edge of the F1 plateau); it is fixed.
  Other metric bugs outside the cases the checks cover are possible.

## Decision for Aaron (Checkpoint 1)

Stems give a modest, real-song-only gain and do not address over-notation. Whether 2.0 continues as designed is your call:

1. **Continue as designed**, with ADR-007's per-stem models and `htdemucs other` as the optional piano front end.
2. **Continue, but move piano accuracy work to a better test set** (MAESTRO-style audio with aligned MIDI) before relying on
   stems for piano.
3. **Rethink the piano path**, since stems do not fix over-notation: look at the transcriber or post-processing instead.

Recommendation: 2, with 1's drums/bass/vocals choices adopted now (they are settled and independent of piano).

## Addendum (2026-11-11): real-piano test, T7b

Spec `SPEC-piano-testset.md`; findings `tasks/findings/T7b.md`; full tables `docs/reports/data/t7b-results-m1b.md`.

**Result, by the pre-set rule: stems help.** 150 real MAESTRO test-split excerpts, mixed into CH band backings with no keys at piano levels 0, -6 and -12 dB. `htdemucs other` beats the plain mix in exact-pitch onset F1 at all three levels: +0.124, +0.134, +0.065 (148/2, 148/2, 142/5 excerpts better/worse; p < 1e-4). The mix finds few notes (recall 0.40 at 0 dB, 0.02 at -12 dB); stems raise recall at about equal precision.

| onset F1 (median) | mix | 6s piano | 6s piano+other | htdemucs other | htdemucs_ft other | oracle |
|---|---|---|---|---|---|---|
| 0 dB | 0.518 | 0.562 | 0.587 | 0.645 | 0.636 | 0.974 |
| -6 dB | 0.229 | 0.399 | 0.440 | 0.383 | 0.375 | 0.974 |
| -12 dB | 0.035 | 0.229 | 0.295 | 0.120 | 0.120 | 0.974 |

Not the same as M1's first answer: Slakh (synthetic) showed no gain; real piano does. The 6s inputs are inconsistent: they help on MAESTRO mixes (best at low piano levels) but not on real CH songs (cross-check below), so only `htdemucs other` is supported on both. `htdemucs_ft` gives no gain over `htdemucs`.

Real-mix cross-check (40 CH songs with a keys stem; pseudo-truth = ByteDance on the clean keys stem), median change vs mix, exact / pitch class: `htdemucs other` +0.013 (p=0.0002) / +0.050 (p=0.0001); `htdemucs_ft other` +0.011 / +0.061; `6s piano` -0.005 / -0.020 (not better); `6s piano+other` 0.000 / +0.015 (marginal).

Limits: clean-sum mixes of classical solo piano, no pop piano; backings were redrawn when ByteDance found 3+ notes/s in them (72 of 150 excerpts), which skews toward quieter bands. ADR-007's piano row is unchanged pending Aaron's OK.
