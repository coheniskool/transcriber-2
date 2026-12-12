# R31-design worker report (2026-12-11)

Status: DONE. Branch `wave8/r31-design`. Design only: no GPU, no downloads, no builds, no nightq. One read-only CPU diagnostic ran on 7 dev songs (R25 rep1, stems arm). No locked song was opened beyond R15's published aggregates.

Deliverable: `tasks/findings/R31-design.md`; diagnostic in `tasks/findings/R31-design/` (`diag.py`, `diag-guitar.txt`, `diag-bass.txt`).

## Diagnosis
- Guitar uses STRUM's MLP v4 (absolute-pitch features, ±2 onsets of context) plus Viterbi. Bass never uses it: `harmonic_collapse` skips it, so bass gets the rule mapper (5 linear bins over p5 to p95). The adapter drops the pitch (`pitch=None`).
- Dev, measured: guitar two-stage lane acc 0.499 against a shuffled-lane null of 0.350 (Spearman 0.41, orange under-predicted). Bass 0.139 against a null of 0.160 (below chance), but 0.390 with the best per-song constant shift (+2 on 4 of 7). So bass is an anchor/register error and guitar a compressed contour.
- R15's lane accuracy has no chance level. Its two-stage pairing inflates the number (dev null 0.35, not 0.20).

## Recommendation
Stage 0, CPU (R31a metrics + null, R31b inter-charter ceiling on up to 57 songs + pro-track exact-pitch oracle on ~190 train/val songs), then Gate 0, then R31c pitch probe + `t2.lanes`, R31d quantile mapper, R31e/f retrain of STRUM's MIT mapper with relative features on the library train split (selected on val, confirmed on dev), and R31g one locked run if Aaron allows it. About 2.5 local GPU-hours via nightq, capped at 3. The sequence model (R31h, 10 to 20 GPU-h) only on a go. tab-hero (MIT) is a probe only. audio2chart has no licence, so nothing is copied from it.

## Stop rules
In findings section 6: inter-charter lane acc < 0.60 or lift < 0.15; oracle lift < 0.10; ship only if the dev paired gain is at least the MDE (~0.05) with CI > 0; stop if Stage 2 beats Stage 1 by less than 0.03 on val.

## Questions for Aaron (findings section 8)
Target (absolute vs relative lanes); second locked run; training-data scope and tiers; GPU cap and Kaggle; bass open notes; tab-hero download; SPEC 10.9 scope pulled forward.
