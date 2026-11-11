# ADR-007: Separation model chosen per stem by M1's measurements

Status: **Accepted for drums, bass, guitar, vocals; piano row provisional** (Aaron, Checkpoint 1, 2026-11-10: option 2, continue 2.0 and test piano on a better set before relying on stems)
Evidence: `docs/reports/m1-stems.md`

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
| piano / keys | **mix by default; `htdemucs` `other` as an opt-in front end for real recordings** | see below |

Piano/keys, specifically:
- **Do not use `htdemucs_6s` `piano`.** Its stem is near-silent on most real songs (SDR 0.01 dB) and worse than the mix on
  both datasets.
- `htdemucs` `other` beats the mix on real songs (CH pitch-class onset F1 0.249 vs 0.209, p=0.0001) and ties it on
  synthetic ones (Slakh 0.350 vs 0.385, not significant). It costs 2.25 s per audio minute, so it is cheap to offer.
- Treat the stem path as a flagged option with the mix as fallback, not a default, until a real piano test set confirms it.

## Consequences

- The engine's stem step is a per-stem table (model per stem), not one model for all.
- Separation jobs run one at a time under `gpu.lock`; the largest peak (`htdemucs_ft`, 4.3 GB) bounds the plan.
- The stems cache is 24-bit FLAC (clips samples above 1.0), not float WAV, to save about 60% of disk.
- Over-notation is **not** solved by separation (2.6 to 3.7 notes out per note in truth on every input), so piano
  quality work cannot rely on stems alone.

## Open

- Piano on real recorded audio with real note truth is unmeasured; revisit this ADR once it is.
- `htdemucs_ft` `other` on CH was not run for piano; no reason to expect a gain over `htdemucs` at 4× the time.
- Next piano step (Aaron's call at CP1): a real-piano test set (MAESTRO-style audio with aligned MIDI; do not use CH keys charts as truth). Needs a spec before any plan task is written.
