# r32-fix: 8 ms guitar/bass latency adapter and the prepared locked rerun (2026-12-12)

## Change
- `strum_guitar.LATENCY_MS = 8` is set as `STRUM_GUITAR_LATENCY_MS` for the duration of each STRUM guitar/bass call, over
  any environment value. Recorded as `parts.<part>.by.settings.adapter.latency_ms` (None for non-hybrid backends).
  No `vendor/` edits. Drums do not use this path.
- Adapter version 4 in `strum_guitar` and `guitar_bass`. `guitar_bass` still said "2" while `strum_guitar` said "3",
  so the earlier bump never reached the stage cache key; a test now holds them equal.
- `scripts/r15_run.py`: run id `cp2-r15-charts-locked-2`, out `F:\transcriber-2\out\r15b`, `rerun_of` the first run,
  refuses to start without the first run's log line, refuses `r15` as out dir. Decision rule (same AC9 rule, rerun
  note, prior locked runs = 1) is in code.

## Drum outputs
Not reused: every stage runs through `t2 run` in a new out dir. Only the content-addressed separation cache hits. The
summed `mix.flac` is the first run's file, hardlinked, so the audio is identical.

## Read before queuing
- The 8 ms was chosen from locked-set errors (R32 re-scored the R15 locked outputs), against R4 section 6.1. Rerun
  guitar and bass numbers are not an untouched holdout. The decision rule says so; the checkpoint write-up should too.
- R4 6.2 allows one repeat only for an invalid run. The first run was valid; this repeat rests on Aaron's approval
  (in `rerun_reason`), and it uses up the log's one allowed repeat for CP2.

## Checks
- Vendor sign check (test on the vendored `detect_onsets`): default adds +25 ms, the adapter gives +8 ms.
- Dev smoke, one song (`di-rect-johnny`), real pipeline on GPU: `run` rc 0 in 265 s, `score` valid=True in 45 s.
  Median onset shift against the R15 smoke output: guitar -17.0 ms, bass -17.0 ms (818 / 719 notes, was 820 / 722).
  That song has no drum notes, so the smoke says nothing about drums.
- The first smoke attempt failed with `WinError 1117` (I/O device error) reading the chart folder on M:. The retry
  passed. A recurrence fails that song loudly; re-running the job resumes.
- Ruff and full pytest: see the worker reply.

## nightq (after merge; main checkout clean)
Time: R15 took about 3.2 h of GPU run time (interrupted by a Windows restart, finished next day); separation now hits
the cache, so about 2 to 3 h. `--min-free-disk 5` is needed: F: has 17 GB free, under the 20 GB the R15 jobs carried.
The new out dir adds little (R15's holds about 104 MB not shared with the cache).

```
~/Projects/nightq/nightq.cmd add --name r15b-run --lane night --cwd "C:/Users/aaron/Claude and Projects/transcriber-2/engine" --env "PYTHONPATH=C:/Users/aaron/Claude and Projects/transcriber-2/engine" --est 180 --timeout 420 --retries 2 --gpu --min-free-gpu 4000 --min-free-disk 5 --output F:/transcriber-2/out/r15b -- "C:/Users/aaron/Projects/transcriber-2/engine/.venv/Scripts/python.exe" "C:/Users/aaron/Claude and Projects/transcriber-2/engine/scripts/r15_run.py" run

~/Projects/nightq/nightq.cmd add --name r15b-score --lane night --after <r15b-run id> --cwd "C:/Users/aaron/Claude and Projects/transcriber-2/engine" --env "PYTHONPATH=C:/Users/aaron/Claude and Projects/transcriber-2/engine" --est 20 --timeout 120 --min-free-disk 5 --output F:/transcriber-2/out/r15b/report -- "C:/Users/aaron/Projects/transcriber-2/engine/.venv/Scripts/python.exe" "C:/Users/aaron/Claude and Projects/transcriber-2/engine/scripts/r15_run.py" score
```

## Follow-up
Read `F:\transcriber-2\out\r15b\report\report.md`: check `valid`, `prior_locked_runs_on_set` 1, and report both
runs side by side. If `run` fails on some songs, re-queue the same command (it resumes and logs nothing new).
