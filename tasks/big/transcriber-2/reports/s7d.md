# S7d report (wave10/s7d): learned difficulty reducer, code and jobs

STATUS: code, tests and jobs ready. Nothing has been fitted on the full data, no verdict exists, no locked song was scored.

## What is built
- `engine/t2/style/reducer_features.py`: S7a section 3 features; one function for S7b rows and parsed tracks.
- `engine/t2/style/reducer.py`: chained keep/drop GBDT, band guard, target-shape GBDT (B-0 and B-AR), `reduce(expert, to)`, `reduce_step`, `REDUCERS`, `reduce_default`, `reducer_info`.
- `engine/t2/style/reducer_eval.py`: lane-correct F1 at 25 ms (replaces S7c's `note_f1` for S7d), AC-S10 ranges, bands, paired intervals, decision rule.
- `engine/t2/style/reducer_train.py`: truth filter, weights, fitting, one tuning round.
- `engine/t2/style/reducer_default.json`: STRUM everywhere until the locked verdict.
- `engine/scripts/s7d_gate.py`, `s7d_train_dev.py`, `s7d_locked.py` (decision rule in its docstring; NOT queued).
- Tests: `test_style_reducer.py`, `test_style_reducer_eval.py` (30).

## Edits outside the new files
- `pyproject.toml`, `uv.lock`: `scikit-learn>=1.9` as a direct dependency. It was already in the venv (1.9.1, joblib 1.6.0) and in the lock through librosa; nothing was installed. `uv lock` added two lines.
- `t2/gate/runner.py`: `scan_errors_other` added to `ROW_FIELDS`. The gate computed it but dropped it from the CSV, and S7a section 4 asks S7d to report it. Gate statuses and thresholds do not change.

## Choices and deviations from S7a
- Density denominator (bands, guard, AC-S10) is the last event of the part's Expert track, not S3's `[end]`: S7b rows have no `[end]`. Human and reduced charts share it.
- S7b rows have no fret forced flags, so the features use the resolved kind only.
- Band guard for drums picks whole onsets (by their most likely hit), since density is counted per onset.
- B-AR and B-0 are both fitted (18 shape models plus 12 keep models, not 9 plus 12) so dev can choose.
- The 45-minute fit limit is applied by a 10-iteration probe that projects the time before fitting.
- Tuning is per (part, step) in the order hard, medium, easy, each on the direct rows with earlier steps fixed. `tune.json` entries are never recomputed.
- Reading `reducer-locked.json`: ids only, for the AC-S11 check (and a song count while exploring). No locked chart was opened.

## Smoke runs (12 train songs, 3 dev songs per part, temp dirs; numbers mean nothing)
- Gate: 12/12 songs, 0 gate exceptions, 129 s with 3 workers.

## Jobs (queue after merge into the main checkout; from Git Bash)
Gate job:
```
~/Projects/nightq/nightq.cmd add --name s7d-gate --lane night --cwd "C:/Users/aaron/Claude and Projects/transcriber-2/engine" --env "PYTHONPATH=C:/Users/aaron/Claude and Projects/transcriber-2/engine" --est 130 --timeout 400 --retries 1 --output "F:/transcriber-2/out/s7d" -- "C:/Users/aaron/Projects/transcriber-2/engine/.venv/Scripts/python.exe" "C:/Users/aaron/Claude and Projects/transcriber-2/engine/scripts/s7d_gate.py" --workers 6
```
Train and dev job (replace GATE_ID with the id the gate job got):
```
~/Projects/nightq/nightq.cmd add --name s7d-train-dev --lane night --after GATE_ID --cwd "C:/Users/aaron/Claude and Projects/transcriber-2/engine" --env "PYTHONPATH=C:/Users/aaron/Claude and Projects/transcriber-2/engine" --est 300 --timeout 900 --retries 1 --output "F:/transcriber-2/style/reducer/v1" -- "C:/Users/aaron/Projects/transcriber-2/engine/.venv/Scripts/python.exe" "C:/Users/aaron/Claude and Projects/transcriber-2/engine/scripts/s7d_train_dev.py"
```
Both resume on rerun: the gate caches per song; train/dev caches features, each model and each tuned (part, step).

Estimates: gate from the smoke run (about 32 worker-seconds per song, 1,274 songs, 6 workers). Train/dev is a rough guess above S7a's 1-3 h for fitting, because 30 models are fitted and B-AR decoding slows tuning; it has not been measured at full size.

Memory: 6 gate workers is S7a's figure. The machine has been tight (4.7 GB free during the smoke run); if the gate dies or reports gate exceptions, rerun with `--workers 3` (about twice the time).

## Follow-up each job needs
- s7d-gate: read `chart-gate-train-summary.json` and `.meta.json`; exit 1 means short coverage or more than 2 % gate exceptions.
- s7d-train-dev: review `s7d-dev.md` / `s7d-dev.json` in the output dir (dev numbers are tuned-on, not a verdict), plus `manifest.json` (gate counts, filter counts, choices, subsampled models).
- Then, not queued: `python scripts/s7d_locked.py` once (about 10 min plus loading), copy its `reducer_default.json` into `engine/t2/style/`, write `tasks/findings/S7d.md` (S7a section 10 list) and name the T20d cell.
