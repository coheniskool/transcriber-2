# Checkpoint 2.5 review packet (PRELIMINARY, 2026-12-12)

Not ready for review: the style guide and conflicts report do not exist yet. They need the night runs.

## Ready now
- Published rules: `engine/t2/charts/rules/published.yaml` (68 rules; five-note chords and 2x kicks are warnings).
- Human agreement ceiling (S5), onset F1@50: drums 0.71 (10 songs), bass 0.76 (12); guitar and keys blocked.
- Reducer design (S7a) with the -0.10 non-inferiority margin; code merged, not fitted.
- Style distance and mutation specs (S6b): `tasks/findings/S6b.md`, fixed before any result was seen.

## Waiting on night runs
- Mined rules, then S4d conflicts (`docs/chart-style-conflicts.md`), which you decide one by one.
- Priors and charter profiles (S4c).
- Held-out compliance (S6a), mutation harness and priors effect (S6c, S6d).
- Reducer verdict (S7d), then the style guide (S8).

## Decisions you will need to make
- Every conflict S4d lists.
- S6a: the R13 locked sets hold 152 of 185 Tier 1 test songs, leaving 33. Is that enough for AC-S2/S3?
- The bass-only scope of AC-S9 (already accepted 2026-12-12).
