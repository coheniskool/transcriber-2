# rules-cp25: Checkpoint 2.5 answers and the 30-chart floor (wave15/rules)

## Done
- Recorded: `docs/chart-style-conflicts.md` (all C01-C13, N, P1-P3, S6=a, follow-ups), packet marked answered.
- Applied through the generator: each conflict in `engine/t2/style/conflicts.yaml` has `answer`, `applied` and
  `apply`; `s4d_rules.py` makes the changes. `published.yaml`, mining output and S6a output untouched.
- P2: `mine.classify` gives "insufficient data" under 30 Tier 1 charts (tests added); the generator applies the
  same floor to `complete.yaml`.
- C06 and C13 re-counts: `engine/scripts/cp25_recounts.py` (3 min, writes `<data>/style/mining/cp25-recounts.json`).
- Style guide regenerated. The five Moonscraper spot checks came out the same as in the packet.

## Numbers
- `complete.yaml`: 635 -> 524 records. 112 mined records removed by the floor; 1 added
  (`pub.gb.hard.lane_consistency`, split off for C01). 21 records changed by the answers. 9 S6a severity demotions
  are overridden by the answers.
- Floor on cells: 205 of the mining cells read "insufficient data"; 16 of them are in 7 published records.
- C06, Tier 1 train drum charts with no Overdrive phrase against a fill (999): touching 21.1 %, strict overlap
  79.7 %. Rock Band 17.0 % -> 78.7 % (RB1 66, RB2 72, RB3 92). Phrases 68.9 % -> 97.7 %. Tier 2 64.1 % -> 98.3 %.
  Touching reproduces S4b's numbers exactly. Guitar Hero 98 % is empty (no fills).
- C13, HARM2 Tier 1: all-capital charts 28.1 % as mined (reproduces S4b), 82.1 % counting only phrase starts
  shared with HARM1; phrase starts capital 75.7 % -> 96.7 %. A reading artefact.

## Judgement calls (check these)
1. C06: the warning's check is still "neither overlaps nor touches" (C3 wording; the vocabulary has no strict
   overlap and adding it changes the mining signature). Official charts mostly abut, so lint would flag them.
2. "As priors" = never lint: named mined records went to info and `mined` -> `guideline` (8 records).
3. C10: keys removed from the two scan-chart orange/blue rules; the green-orange keys rule stays listed at info.
4. P2 removes thin mined records from `complete.yaml` instead of keeping them at another strength, which is what a
   future mining run would give.
5. `mine.py` is part of the mining signature. `s4d_rules.py` pins one allowed pair (`CLASSIFY_ONLY`: new code,
   old run `5e39540040ac8838`). Any other change to hashed files stops it, as before. `t2 style holdout` (S6a)
   has no such pair: it now refuses the old mining output until S4b is rerun (the next run recounts every song).

## Open follow-ups
C02/C04 writer and reducer priors (T17, T18); C03 five failing examples by hand; C05 time-keeping detector by
hand; C06 strict reading before T19; C07 writer leaves 1/32 note and 40 ms; C08 extended sustains later; C12 grid
classes; C13 HARM2 phrase starts from HARM1 in `contexts.py` at the next mining run; S6 diversity check and
post-processor before retrying priors. Moonscraper spot checks: Aaron's.

## Checks (from `engine/`)
- `pytest tests/unit -q`: 2225 passed, 3 skipped, 1 deselected (301 s). After a later cosmetic edit to
  `s4d_rules.py`, `test_s4d_rules.py` + `test_style_mine.py`: 34 passed.
- `ruff check .`: 3 errors, all in `scripts/r33_eval.py` (pre-existing).
- `scripts/s4d_rules.py --check` and `scripts/s8_guide.py --check`: exit 0. The validator passes.
