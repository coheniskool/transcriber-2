# R16b weak-drift flag

Date: 2026-12-01. Branch `wave3/r16b-weak-flag` (from `t2/build`). Boss ruling: the 10 ms sparse-drift threshold in `engine/t2/overrides/align.py` is unchanged (`SPARSE_SPREAD_FRAC = 0.5`, `DENSE_HITS = 96`).

## What changed (additive)

- `AlignResult.drift_check_weak: bool = False`, set true by `estimate_offset` when the reference has fewer than `DENSE_HITS` (96) hits. It is serialised by `to_dict()`, so it appears wherever the aligner result is written (`rep.align` in the apply path, hence analysis output). No other field changed.
- `bench/offsets.judge` adds the flag `drift_check_weak` to an accepted offset (both `aligned_within` and `drift_untested`), so it travels in `OffsetRecord.flags`, the offset cache and every eval-v2 row.
- `bench/eval_report.build_report` has a top-level `drift_check_weak` list (`song`, `instrument`, `arm`; empty list when none), rendered as a `## drift_check_weak` section in the Markdown report (`none` when empty). T3 already shows the flag in its Flags column.

## Tests (`engine/tests/unit/test_drift_check_weak.py`)

Default false and serialised; 95 hits flags, 96 does not (synthetic noise-burst audio, no GPU); `judge` carries the flag only for the sparse part; report lists flagged parts and an empty list when none.

## Not done

Parts rejected by the aligner carry no flag (the flag marks accepted offsets whose drift check was weak). `ALIGNER_VERSION` was not bumped: decisions are unchanged, but cached offset records written before this change lack the flag in `flags`; bump it if the cached records should be regenerated.
