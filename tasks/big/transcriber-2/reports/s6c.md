# s6c worker report (2026-12-14)

Status: code done; AC-S6 numbers pending two nightq jobs. Method, AC-S4 table and smoke numbers: `tasks/findings/S6c.md`.

## Checks (worktree engine, main venv)
- `pytest tests/unit -q`: 2215 passed, 3 skipped, 1 deselected (305 s). After the last edit (skip a song whose STRUM detector failed) only `test_style_s6c.py` and `test_style_mutations.py` were rerun.
- `ruff check .`: 3 errors, all pre-existing in `scripts/r33_eval.py`.
- `s6c_mutations.py`: published 45/45, mined 567/567, scan 25/25 (14 s). Output `F:/transcriber-2/out/s6c/mutations.{json,md}`.
- `s6c_run.py plan` (to scratch): 16 songs. `score` on one train song: runs end to end, about 20 s. `run` (GPU) not exercised; it reuses R15's `summed_mix`, `t2_run`, `finished`.

## nightq jobs (add after merge into the main checkout; not added)

PowerShell. Job 2 takes the id printed by job 1.

```
$nq  = "C:\Users\aaron\Projects\nightq\nightq.cmd"
$py  = "C:/Users/aaron/Projects/transcriber-2/engine/.venv/Scripts/python.exe"
$eng = "C:/Users/aaron/Claude and Projects/transcriber-2/engine"

& $nq add --name s6c-run --project transcriber-2 --cwd $eng --env "PYTHONPATH=$eng" --gpu --lane night --est 80 --timeout 240 --retries 1 --output F:/transcriber-2/out/s6c -- $py "$eng/scripts/s6c_run.py" run

& $nq add --name s6c-score --project transcriber-2 --cwd $eng --env "PYTHONPATH=$eng" --lane night --after <id-of-s6c-run> --est 10 --timeout 60 --output F:/transcriber-2/out/s6c/report.md --output F:/transcriber-2/out/s6c/report.json -- $py "$eng/scripts/s6c_run.py" score
```

Estimate: R15 summed-arm songs took about 4.7 min each cold; 16 songs is about 80 min. `run` writes `plan.json` if absent, resumes, and exits 1 if fewer than 10 songs finish.

Optional rerun of the harness (seconds, no job needed), from the main engine: `python scripts/s6c_mutations.py`.

## For the boss
- All 16 available test songs are in STRUM's training data and come from 3 artists (see findings section 2). Unseen Tier 1 test songs outside every R13 manifest with all three parts gated: none.
