# T7b findings: real-piano stems test (DONE 2026-11-11)

Branch `t2/T7b` (from `t2/build`), local commits only. Spec `SPEC-piano-testset.md`. Run tag `m1b`, seed 20261110.
Full report: `docs/reports/data/t7b-results-m1b.md`; manifest: `docs/reports/data/t7b-manifest-m1b.json`; raw outputs in `F:\transcriber-2\out\bench\piano-mix\`.

## Decision (SPEC section 7, applied as written): STEMS HELP

`htdemucs other` vs plain mix, 150 MAESTRO test-split excerpts (60 s), exact-pitch onset F1, paired:

| piano level over backing | median change | better / worse | Wilcoxon p |
|---|---|---|---|
| 0 dB | +0.124 | 148 / 2 | < 1e-4 |
| -6 dB | +0.134 | 148 / 2 | < 1e-4 |
| -12 dB | +0.065 | 142 / 5 | < 1e-4 |

Medians of onset F1 (exact pitch), mix / 6s piano / 6s piano+other / htdemucs other / htdemucs_ft other / oracle:
- 0 dB: 0.518 / 0.562 / 0.587 / 0.645 / 0.636 / 0.974
- -6 dB: 0.229 / 0.399 / 0.440 / 0.383 / 0.375 / 0.974
- -12 dB: 0.035 / 0.229 / 0.295 / 0.120 / 0.120 / 0.974

## What the numbers say (secondary, not decision-bearing)

- The gain is mostly **recall**: at 0 dB the mix finds 40% of notes, `htdemucs other` 62%; precision is level (0.72 vs 0.70).
- Best input depends on level: at 0 dB `htdemucs other` (66% of the oracle's F1); at -6 and -12 dB `6s piano+other` is best (45% and 30% of the oracle). `6s piano` alone is better than `htdemucs other` at -12 dB.
- `htdemucs_ft other` is no better than `htdemucs other` at 4x the time. Not worth it.
- Over-notation is not the problem here: notes out per truth note is 0.56 (mix) and 0.85 (htdemucs other) at 0 dB; 6s inputs over-generate (1.2 to 1.4).
- Even the best input recovers only about two thirds of the oracle at 0 dB and under a third at -12 dB. Separation helps but is far from the ceiling.
- Real-mix cross-check (SPEC 4a, 40 CH songs, pseudo-truth): `htdemucs other` and `_ft` also improve there (exact +0.013, p=0.0002). **`6s piano` and `6s piano+other` do not agree**: they help on MAESTRO mixes, not on real CH songs. Table in `docs/reports/m1-stems.md` addendum.

## Verified

- 24 sanity checks pass, including: oracle median F1 0.974 (range 0.85 to 1.0); backing-only notes/s is 1.6% of the oracle's (limit 10%); known 137 ms shift recovered to 1 ms; second F1 implementation agrees to < 1e-3; mix level within 0.1 dB of target (max error 0.0); no kept backing is piano-like by the fixed threshold.
- 450 mixes, 150 excerpts from 150 distinct MAESTRO test pieces (one piece skipped: too few notes or too short); 142 distinct backing songs, none used more than twice.
- Unit tests: 193+ pass; ruff check and format clean.
- Transcription speed 7.1 s per audio minute for every input; peak VRAM 304 MB for the transcriber.

## Not verified / limits

- Mix is a clean sum of a Disklavier and CH stems: no shared room, no bleed. Classical solo piano, not pop piano. The real-mix cross-check uses a pseudo-truth (ByteDance on the clean keys stem) and shows the 6s results do not carry over, so "stems help" is firm for `htdemucs other`, not for 6s.
- **Selection bias, stated up front:** 72 of 150 excerpts needed a backing redraw (126 redraws) because ByteDance transcribed 3 or more notes/s from the backing alone. Kept backings (median 1.0 notes/s) skew toward quieter bands, which are easier for separation. The 3 notes/s threshold was set from the 10-excerpt smoke run (kept 0.3, 1.8, 0.3; rejected 5, 7, 10), before the full run. Effect on the result is untested.
- Not tested: pop piano parts, non-piano keys, other transcribers, stems from other separators (roformer), notewise SDR.
- Onset+offset F1 stays low for every input (0.34 best at 0 dB); offsets were not tuned.

## Bug found and fixed during the run

`decide()` treated a p-value rounded to 0.0 as missing (`p or 1`), so the first report read "do not help" for a 148/2 sweep. Caught by reading the table against the verdict. Fixed (unrounded p, explicit None check), regression test added, report regenerated with `--report-only`. The rule itself was not changed.

## Resource use

About 59 GB on F: (mostly cached stems for 450 mixes, 5.1 GB of mix FLACs). Run took about 9 h wall including the manifest build (about 1.5 h, backing redraws). Disk use above 50 GB was approved by Aaron.

## Effect on the plan

ADR-007's piano row was updated on 2026-11-11 with Aaron's OK: `htdemucs other` is the default front end for real recordings, the mix is the fallback, `htdemucs_ft` and `6s piano` are not used. Whether a `6s piano+other` low-level fallback is worth adding stays open (it disagrees on real CH songs). Pop piano is unmeasured.
