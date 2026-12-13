# S6b mutation specs and style distance (wave11/s6b)

Done. Two commits, as the manager asked on resume: the mine.py fix first, on its own, so it can merge without the rest.

## Built
- `engine/t2/style/distance.py`: the AC-S6 style distance (density rate and 10 s profile, chord-size, grid and
  sustain distributions as TV distances; equal group weights; a missing track scores 1). It also has the
  song-specificity test (own song against the median of neighbours in the same tempo bin and genre family,
  widened when a bin is thin; holds when the bootstrap upper bound of the median log ratio is < 0), the
  self-BLEU diversity check (shape and IOI tokens, n = 1..4, paired per song, bootstrap) and `improvement`
  (raw minus priors, bootstrap low end > 0).
- `engine/t2/style/mutations.yaml` + `mutations.py`. The yaml has 45 published entries (every error or warning
  rule), 18 template recipes (every `kind: rule` template, filled from a mined record through `combo_of`) and
  6 scan-only entries. `not_covered` lists, with reasons, `reduction_subset` (feature_threshold, never a lint
  record), badStarPower, and the folder, ini, audio and art codes. `materialise` writes a song folder (.chart,
  or .mid for vocals). `validate_spec` checks coverage of rules, templates and every `scan.SEVERITY` code.
- `tasks/findings/S6b.md`: the definitions and their reasons, written before any result. No real data was
  opened.
- mine.py fix (commit 1): a lineage convention takes `min_compliance` from its own lineage. The test was written
  first and failed on the old code with 0.5 instead of 1.0.

## Checks (measured)
- Self-distance is exactly 0 on a real `.chart` read twice. A generic pasted chart fails specificity (CI upper
  bound >= 0) and diversity (self-BLEU 1.0). Faithful charts pass both.
- Mutation lint side executed, not only loaded: all 45 published entries and every template combination (first
  part and difficulty, plus drums where covered) are clean on base and caught on mutated. 166 test cases.
- `pytest tests/unit -q`: 1829 passed, 3 skipped, 1 deselected (244 s). `ruff check .`: only the 3 pre-existing
  errors in `scripts/r33_eval.py`.

## Not done / for S6c
- The scan-chart side of the spec was not run (no Node or npm install in the worktree). The expectations come
  from reading scan-chart 8.0.3's source.
- mine.py is in the counting signature, so any `counts.jsonl` from before the fix is recounted on resume. The
  mining job has not run, so nothing is lost.
