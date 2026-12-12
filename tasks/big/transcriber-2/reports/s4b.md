# S4b mining engine (wave10/s4b)

Code complete and smoke-tested. **The full mining has not run**: it needs two nightq jobs, the second after the first.

## Built
- `t2/style/mine.py` (`t2 style mine`): input selection, per-song counting with a resumable cache, Wilson bound,
  classification, outputs. `contexts.py` computes the rule vocabulary per onset, phrase, track and song;
  `compiled.py` evaluates checks as closures (no eval; a test holds it equal to `rules.evaluate`).
- `scripts/s4b_gate.py`: the chart-quality gate over the gold set's train split (AC-S13).
- `tests/unit/test_style_mine.py`: bands (100 % rule, 90 % guideline), 97 % on 30 opportunities is "insufficient
  data" (AC-S14), AC-S11 on synthetic and on the real gold-set mining input, identical output on rerun (cached and
  recounted), published strength and status unchanged.
- Outputs in `F:\transcriber-2\style\mining\`: `mined.yaml` (rule and guideline records), `published-support.yaml`
  (published rules with support and real examples), `support.json` (every candidate), `gate-rejected.json`,
  `summary.json`. The repo's `published.yaml` is not rewritten by the job.

## Aaron's decision (2026-12-12)
Five-note chords and 2x kicks on Hard and below are warnings: noted in `published.yaml` (both were already
`warning`) and applied in `t2/charts/scan.py`. The frozen gate (gate-v3) still fails an Expert five-note chord, so
gate verdicts do not change (`hygiene.py`, `batch.py`). All other unclear rules stay unclear.

## Readings S4d should know
- The 97 % / 80 % bands are shares of charts with no violation (the section 4 table: "of charts comply"); the
  opportunity count and Wilson bound are per opportunity. `level_by_opportunity` gives the other reading.
- A pattern one lineage holds is its convention even when the other lineage lacks data (the note says which).
- Only Tier 1 train classifies; Tier 2 train is reported beside it. Eras are Tier 1 only.
- `guitar_coop` has no gate verdict, so it is not mined.
- `drum_close_hands_window` changed to count hand gems inside the window (new `hands_in_*ms` names).
- Time-keeping detector: two or more equal cymbal gaps of at most a quarter note.
- Feature-threshold examples have `time_s` 0 (a parquet row has no time).

## Smoke
Real songs, output in scratch (not the data folder), 2026-12-12.
- Gate: 24 songs, 2 workers, 4 min 33 s (11.4 s per song), 0 crashed, 0 without a row.
- Mining: 21 gate-passed songs (11 Tier 1, 10 Tier 2), 1 worker, 36 s, 0 song errors, 1,235 candidates; all outputs
  passed the rule validator. Levels on this sample mean nothing (21 songs): do not read them.
- Sanity check: `pub.gb.all.sustain_gap_32nd` (guitar expert) is 100 % on Rock Band and 0.8 % on Neversoft. This is
  real: Neversoft `.mid` sustains end 1 to 4 ticks (of 480) before the next note. S4d should expect lineage splits.

## Jobs (manager queues after merge)
All CPU only. Add in this order; put the id printed by each `add` into the next `--after`. All are resumable.
Gate estimate from the smoke: 1,279 Tier 1 songs about 245 min, the other 1,750 about 335 min. Together they exceed
one 448 min window, so expect the second gate job and the mining on the second night.

```bash
~/Projects/nightq/nightq.cmd add --name t2-s4b-gate-tier1 --lane night --cwd "C:/Users/aaron/Claude and Projects/transcriber-2/engine" --env PYTHONPATH="C:/Users/aaron/Claude and Projects/transcriber-2/engine" --est 270 --timeout 420 --retries 1 --output F:/transcriber-2/style/mining -- "C:/Users/aaron/Projects/transcriber-2/engine/.venv/Scripts/python.exe" "C:/Users/aaron/Claude and Projects/transcriber-2/engine/scripts/s4b_gate.py" --tier 1 --workers 2
~/Projects/nightq/nightq.cmd add --name t2-s4b-gate-all --lane night --cwd "C:/Users/aaron/Claude and Projects/transcriber-2/engine" --env PYTHONPATH="C:/Users/aaron/Claude and Projects/transcriber-2/engine" --est 360 --timeout 440 --retries 1 --after <tier1 id> --output F:/transcriber-2/style/mining -- "C:/Users/aaron/Projects/transcriber-2/engine/.venv/Scripts/python.exe" "C:/Users/aaron/Claude and Projects/transcriber-2/engine/scripts/s4b_gate.py" --workers 2
~/Projects/nightq/nightq.cmd add --name t2-s4b-mine --lane night --cwd "C:/Users/aaron/Claude and Projects/transcriber-2/engine" --env PYTHONPATH="C:/Users/aaron/Claude and Projects/transcriber-2/engine" --est 60 --timeout 180 --retries 1 --after <gate-all id> --output F:/transcriber-2/style/mining -- "C:/Users/aaron/Projects/transcriber-2/engine/.venv/Scripts/python.exe" -m t2.cli style mine --workers 3
```

The mining job fails loudly if any train song has no gate row, if more than 1 % of songs fail, or on an engine bug.
Its estimate (60 min) is generous: 36 s for 21 songs on 1 worker.

## Follow-up
1. After the gate job: check `chart-gate-train-summary.json` (rejected and untestable shares).
2. After the mining job: read `summary.json`; S4d reads `mined.yaml`, `published-support.yaml`, `support.json`.
3. 167 Tier 2 train songs have no audio match, so the gate marks them `not_gated` and they are left out.
