# S4c priors and charter profiles (wave10/s4c)

Code complete and smoke-tested. **The full run has not happened**: it needs nightq jobs after S4c is merged, and
the build step needs S4b's gate over the whole train split.

## Built
- `scripts/s4c_run.py`: `activity`, `gameplay` (CPU, resumable per song) and `build`, which writes `priors.json`
  and `profiles.json` to `F:\transcriber-2\style\s4c\`.
- `t2/style/priors.py`: pooled Tier 1 train priors, slices on S4a's bins, fallback with a note (`lookup`),
  section density by section energy, v5 gameplay prior, profiles (AC-S7).
- `t2/style/gameplay.py`, `stem_activity.py`, `s4c_common.py`; `tests/unit/test_style_priors.py` (10 tests).
- `build` reads S4b's `style/mining/chart-gate-train.csv` and never gates on its own. It refuses to run when the
  activity, gameplay or gate inputs cover under 98 % of the train songs (`--partial` overrides).

## Changes to the previous worker's unreviewed files
- The v5 gameplay prior now includes vocals (lead vocal; "ends on a sustain" left empty for sung notes).
- `lookup` now reaches `section_density` slices: `section_energy=` was silently answered with the pooled prior and
  no note. An unknown dimension name now raises.
- Two tests added for the above.

## Readings S4d and T17f should know
- A part with no gate verdict is left out (`guitar_coop` has none). Harmonies use the vocals verdict.
- Profiles: charter eligibility counts Tier 1-2 songs of all splits (16 charters have 30 or more); the numbers
  use gate-passed train charts only. Separation is Cliff's delta against all other charters, best
  part and difficulty per feature.
- **The stem activity dimension barely discriminates** on the smoke sample: guitar 54 of 57 `full`, drums 55 of
  57, bass 48 of 53. Only vocals spread (25 full, 30 partial, 2 sparse). The 0.4 / 0.75 edges were guesses
  (`bins.yaml`); check `stem_activity_counts` after the full run and move edges on dev only, if at all.
- `build` slices tempo, genre and activity; the optional ge160 split at 170 in `bins.yaml` was not done.

## Smoke (2026-12-12, real songs, output in the session scratchpad, not the data folder)
- `activity --limit 40 --workers 4`: 39 songs (one smoke id has no job), 0 errors, 76 s.
- `gameplay --limit 40 --workers 4`: 40 songs, 0 errors, about 7 s.
- Gate on the same songs with `t2.gate.batch.run_cli`, 4 workers, 208 s; `activity.jsonl` then held 57 songs from
  this and the previous worker's smoke runs, and the gate CSV covers those 57.
- `build` without `--partial` fails: `activity covers 57 of 1279 train songs`.
- `build --gate ... --partial` wrote both files. Guitar Expert pooled n=43; 952 of 965 slices fall back (expected at
  this size); `lookup(genre=metal)` gives `thin slice: genre=metal has 8 songs, using pooled_tier1`.
- `build --no-gate --partial` over the full `features.parquet` (ungated preview, AC-S13): 16 profiles, each with 5
  features; 648 of 1,332 slices fall back. Example: neversoft `fill_count_per_min` -0.96.
- Unit suite: 1593 passed, 1 deselected. Ruff: only the 3 errors in `scripts/r33_eval.py`.

## Jobs (manager queues after merge)
All CPU only. `build` must run `--after` S4b's `t2-s4b-gate-all` job (and after `activity` and `gameplay`); the
first two jobs need no gate. Put the ids printed by `add` into the `--after` flags.

```bash
~/Projects/nightq/nightq.cmd add --name t2-s4c-activity --lane night --cwd "C:/Users/aaron/Claude and Projects/transcriber-2/engine" --env PYTHONPATH="C:/Users/aaron/Claude and Projects/transcriber-2/engine" --est 50 --timeout 150 --retries 1 --output F:/transcriber-2/style/s4c -- "C:/Users/aaron/Projects/transcriber-2/engine/.venv/Scripts/python.exe" "C:/Users/aaron/Claude and Projects/transcriber-2/engine/scripts/s4c_run.py" activity --workers 4
~/Projects/nightq/nightq.cmd add --name t2-s4c-gameplay --lane night --cwd "C:/Users/aaron/Claude and Projects/transcriber-2/engine" --env PYTHONPATH="C:/Users/aaron/Claude and Projects/transcriber-2/engine" --est 10 --timeout 60 --retries 1 --output F:/transcriber-2/style/s4c -- "C:/Users/aaron/Projects/transcriber-2/engine/.venv/Scripts/python.exe" "C:/Users/aaron/Claude and Projects/transcriber-2/engine/scripts/s4c_run.py" gameplay --workers 4
~/Projects/nightq/nightq.cmd add --name t2-s4c-build --lane night --cwd "C:/Users/aaron/Claude and Projects/transcriber-2/engine" --env PYTHONPATH="C:/Users/aaron/Claude and Projects/transcriber-2/engine" --est 10 --timeout 30 --retries 1 --after <s4b gate-all id> --after <s4c activity id> --after <s4c gameplay id> --output F:/transcriber-2/style/s4c -- "C:/Users/aaron/Projects/transcriber-2/engine/.venv/Scripts/python.exe" "C:/Users/aaron/Claude and Projects/transcriber-2/engine/scripts/s4c_run.py" build
```

Estimates: activity measured at about 7.8 worker-seconds per song, so about 42 min for 1,279 songs on 4 workers;
gameplay about 4 min. The full `build` was not timed with a full gate CSV.

## Follow-up
1. After `build`: read the printed slice and fallback counts, `stem_activity_counts` and the 16 profiles.
2. T17f reads `priors.json` (`gameplay` and `parts`) through `t2.style.priors.lookup`.
