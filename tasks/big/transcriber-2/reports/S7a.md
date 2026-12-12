# S7a worker report (2026-12-11)

Status: DONE. Branch `wave9/s7a`. This task produced a design only. Nothing was trained, the GPU was not used, nightq was not used and no locked song was scored. Design evidence came from read-only CPU aggregations of data that already existed, about 10 s each:
- S3 `features.parquet` (Tier 1 train rows);
- S7c `s7c-baselines.json` (aggregates);
- the first 401 songs of S7b `train.jsonl.gz`;
- the headers of R13's reducer manifests.

The scripts were throwaway files in the session scratchpad and were not kept. The numbers are in the findings, section 1.

Deliverable: `tasks/findings/S7a.md`.

## Decision
- **Model:** a small learned model inside fixed rules, using gradient-boosted trees (`sklearn` HistGradientBoosting; CPU only; no new dependency). Each step down has:
  - a keep/drop classifier on the source onsets (drums: on single hits);
  - for guitar, bass and keys, a target-shape classifier for chord collapse and lane remap.
- **Chain:** the steps run Expert>Hard>Medium>Easy in order, so each difficulty is a subset of the one above.
- **Guards and fixed rules:** a density band guard, and fixed rules for 2x kick, lane sets, kind and sustains.
- **Why this shape:**
  - Human lower onsets sit on upper onsets 99-100% of the time (S3 median 1.000; S7b 0.1-1.0% off).
  - Guitar and bass Medium/Easy move 41-52% of the kept notes to another lane. That explains why STRUM loses to copying the chart.
  - Drums are thinning per hit (lane changes 2-5%).
  - There are at most 25 target shapes per step.

## Metric and protocol
- **Primary metric:** lane-correct gem F1 at 25 ms with a fixed offset of 0, through R5's `canonicalise` and `score_part`, taken as the mean over songs.
- **"Better":** the paired per-song bootstrap interval against STRUM has a lower bound above 0 (R5 `boot_indices`, B=10000).
- **Cells:** decided per (part, difficulty) cell, 12 cells.
- **Sets:**
  - train on S7b train ∩ gate-v3 pass ∩ pair sanity;
  - tune once on R13 `reducer-dev` (`tau`, the AR lane feature, the band guard);
  - score R13 `reducer-locked` once.
- **AC-S10 ranges:**
  - density, chord rate and lane changes per second;
  - bands are p10-p90 per part × difficulty × tempo bin (<100, 100-140, >=140 BPM), taken from train human charts;
  - pass rule: non-inferiority against the human locked charts' own in-band rate, with a margin of -0.10.

## Interface
`reduce(expert: Chart, to: Difficulty) -> Chart` is unchanged, and the contract is in section 9. Also added:
- `reduce_step` for hop rows;
- a `REDUCERS` registry;
- `reduce_default`, which reads the committed `reducer_default.json`. This is T18's entry point.

The S7c `reduce` already fits the contract. S7b needs no change. S7d replaces the S7c metric (`note_f1`, 30 ms, not canonicalised) and adds a manifest-based driver with the paired bootstrap.

## Compute
All CPU, through nightq:
- gating the about 1,274 train songs: about 2 h;
- building features: 10-20 min;
- fitting 21 models: about 1-3 h;
- dev tuning and locked scoring: about 25 min.

## Open points (in the findings, section 12; none block S7d)
1. The literal AC-S10 rule ("each chart inside p10-p90") is failed by 20% of the human charts. The -0.10 margin needs a boss or Aaron confirmation.
2. Training uses gate-v3 and the frozen sets use gate-v2.
3. Keys has 17 locked songs, so that cell is underpowered.
4. T18 will reduce generated Expert charts, not human ones. That shift is unmeasured.
