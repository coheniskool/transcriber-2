# S6a held-out compliance and false positives (wave11/s6a)

Code and job only. **The test split has not been gated or read**: the mined rules come from the queued mining job
(`1212-67cb`).

## Built
- `engine/t2/style/holdout.py`, `engine/scripts/s6a_run.py`: exclude R13 locked songs, gate the held-out songs,
  count them with `mine`'s per-song counter and cache, judge, write outputs.
- `engine/tests/unit/test_style_holdout.py`: 12 tests (verdict table, lineage rule, demotion steps, locked
  exclusion by id, version id and song_key, and an end to end run where a rule that fails on test is demoted with
  its reason while `mined.yaml` and `published.yaml` stay byte-identical).
- Outputs in `F:\transcriber-2\style\s6a\`: `table.md` / `table.json` (rule x train, test, false positives),
  `demotions.json` (rule, change, reasons), `mined-demoted.yaml`, `published-demoted.yaml`, `summary.json`,
  `locked-excluded.json`, `chart-gate-test.csv`, `counts-test.jsonl`. The train gate CSV is not touched.
- The run stops if the rules or counting code changed since mining, if the mining output is a smoke run, if there
  are no locked manifests, or if more than 1 % of songs crash the gate or the counter.

## Finding that needs a decision: only 33 Tier 1 test songs are left
Measured on the gold set and `sets/r13/*-locked.json` (ids only, no chart opened): 372 test songs, 185 Tier 1.
All 185 locked ids are gold test songs, by id and by song_key. Excluding them leaves **33** Tier 1 test songs
(181 without `reducer-locked`, which holds 152). With at most 33 charts per part x difficulty, one firing is over
3 %, so AC-S3 on a mined rule means zero firings, and AC-S2 moves 3 points per chart. Built as briefed (all
locked sets excluded). Whether `reducer-locked` should count for S6a is for the manager or Aaron; the job only
writes copies, so running it as is does no harm.

## Readings (change if wrong)
- A mined `guideline` record is not a lint check (SPEC-chart-style section 4): AC-S2 applies to it, AC-S3 does
  not. Its false positives are still in the table.
- AC-S2 is "within 3 points" in both directions, so a rule followed more on test is demoted too.
- AC-S3 also covers the published rules (the only error rules are there). AC-S2 does not.
- Compliance is the share of charts (song x part x difficulty) with no violation, as S4b classifies. A lineage
  convention is compared on its own lineage.
- Demotion: mined to guideline to prior, severity info. Published keeps its strength and drops one severity; one
  that is already info is listed with change "none".
- A rule with no test chart is "no test data": not demoted, not a pass.

## Checks
- `pytest tests/unit -q`: 1668 passed, 3 skipped, 1 deselected, 266 s.
- `ruff check .`: 3 errors, all in `scripts/r33_eval.py` (pre-existing).

## Smoke (real TRAIN and DEV songs, output in the session scratchpad, 2026-12-12)
- Train gate: 12 Tier 1 songs, 0 crashed. Mining: 12 songs, 1,229 candidates.
- `s6a_run.py --split val --limit 8`: 7 of 8 songs pass the gate, 0 locked, 461 rules (68 published), 348 pass,
  96 demote, 17 no test data, 46 s. The numbers mean nothing at this size; table and demotions were written.
- The worktree has no `tools/scan/node_modules`, so every chart gates as `scan_unavailable` there. The smoke
  pointed `scan.TOOLS_DIR` at the main checkout with a wrapper (nothing installed). The main checkout has it.

## Job (manager queues after merge)
CPU only, resumable. Estimate from the smoke and S4b's 11.4 s per song: about 5 min for 33 songs, about 20 min
if `reducer-locked` stops counting (181 songs).

```bash
~/Projects/nightq/nightq.cmd add --name t2-s6a-holdout --lane night --cwd "C:/Users/aaron/Claude and Projects/transcriber-2/engine" --env PYTHONPATH="C:/Users/aaron/Claude and Projects/transcriber-2/engine" --est 15 --timeout 60 --retries 1 --after 1212-67cb --output F:/transcriber-2/style/s6a -- "C:/Users/aaron/Projects/transcriber-2/engine/.venv/Scripts/python.exe" "C:/Users/aaron/Claude and Projects/transcriber-2/engine/scripts/s6a_run.py" --workers 2
```

Merge before the job can start. The merge must not change `mine.py`, `contexts.py`, `compiled.py`, `features.py`,
`published.yaml` or `templates.yaml` after mining has run, or S6a refuses the mining output.
