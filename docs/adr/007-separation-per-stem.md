# ADR-007: Separation model chosen per stem by M1's measurements

Status: **Accepted** (Aaron, Checkpoint 1, 2026-11-10; piano row confirmed by the T7b real-piano test and approved by Aaron 2026-11-11)
Evidence: `docs/reports/m1-stems.md` (including the T7b addendum), `tasks/findings/T7b.md`

## Context

No one separation model wins every stem, and 2.0 must fit a 6 GB GPU. M1 measured four models (`htdemucs`,
`htdemucs_ft`, `htdemucs_6s`, `melband_roformer`) on 16 Slakh and 120 CH songs, and measured piano note F1 for five
transcriber inputs on 16 Slakh and 40 CH songs.

## Decision

| Stem | Model | Why |
|---|---|---|
| drums | `htdemucs_ft` | best SDR (10.73 dB CH, 13.52 Slakh); matches STRUM's setup; 4.3 GB peak fits |
| bass | `htdemucs_ft` | best by 0.2 dB, within noise of `htdemucs`; used because it is already loaded for drums |
| guitar | `htdemucs_6s` | the only model with a guitar stem; weak (4.2 dB CH), so downstream treats it as a draft |
| vocals | `melband_roformer` | +0.64 dB SDR over `htdemucs_ft`, 1.2 GB median, 6 s per audio minute |
| piano / keys | **`htdemucs` `other` stem as the transcriber input for real recordings; the mix as fallback** | see below |

Piano/keys, specifically:
- **Do not use `htdemucs_6s` `piano`.** Its stem is near-silent on most real songs (SDR 0.01 dB) and worse than the mix on
  both datasets.
- `htdemucs` `other` beats the mix on real songs (CH pitch-class onset F1 0.249 vs 0.209, p=0.0001) and ties it on
  synthetic ones (Slakh 0.350 vs 0.385, not significant). It costs 2.25 s per audio minute, so it is cheap to offer.
- **T7b confirmed it on real piano** (150 MAESTRO test-split excerpts mixed into CH band backings, piano at 0, -6 and -12 dB):
  `htdemucs` `other` beats the mix by +0.124, +0.134 and +0.065 onset F1 (p < 1e-4, 148/2, 148/2, 142/5 excerpts better/worse).
  The stem path is therefore the default for real recordings; fall back to the mix if separation fails.
- `htdemucs_ft` `other` gives no gain over `htdemucs` (0.636 vs 0.645 at 0 dB) at 4x the time: do not use it for piano.
- `6s piano+other` is better than `htdemucs` `other` when the piano is quiet (0.295 vs 0.120 at -12 dB) but does not help on real
  CH songs, so it is not adopted.

## Consequences

- The engine's stem step is a per-stem table (model per stem), not one model for all.
- Separation jobs run one at a time under `gpu.lock`; the largest peak (`htdemucs_ft`, 4.3 GB) bounds the plan.
- The stems cache is 24-bit FLAC (clips samples above 1.0), not float WAV, to save about 60% of disk.
- Over-notation is **not** solved by separation (2.6 to 3.7 notes out per note in truth on every input), so piano
  quality work cannot rely on stems alone.

## Open

- T7b limits: clean-sum mixes of classical solo piano; backings skew toward quieter bands (72 of 150 were redrawn); pop piano parts are unmeasured.
- Even the best input recovers only about two thirds of the clean-piano ceiling at 0 dB and under a third at -12 dB, so piano
  quality still depends on the transcriber and post-processing, not on stems alone.
- Whether a low-piano-level fallback (`6s piano+other`) is worth adding is open, given its disagreement on real CH songs.
