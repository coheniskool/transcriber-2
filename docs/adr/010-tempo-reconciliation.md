# ADR-010: Tempo map comes from beat-this beats (R21i baseline with the plausibility rule)

Status: **Accepted** (Aaron, Checkpoint 2, 2026-12-11, relayed by the go-between session; proposed from R22's
locked run by Opus 5.5 the same day). Replaces the T13a proposal (2026-11-11), which is kept below as history.
Review: `tasks/findings/R22.md` (section 7's three wording fixes are applied below; the decision is unchanged).
Evidence: locked run `cp2-r22-tempo-locked-1` (logged once in `F:\transcriber-2\bench\locked-runs.jsonl`, decision
rule written before the run), `F:\transcriber-2\out\r22\tempo-locked\tempo-bench.md` and `.json`; R13 tempo-locked
manifest (12 songs, 3 per class, sha256 `0a0e5bcf...`); dev work in `tasks/findings/R20.md`, `R21h.md`, `R21i.md`,
`R21j.md`. The plausibility rule (R21i) and fold tolerance (R21j) are the dev values; D4a/D1 ran at the code
defaults (`max_err_ms` 20, `min_switch_s` 4), not R21h's dev-tuned 10 ms / 2 s, which were never run on the locked
set. Nothing was tuned on the locked set.

## Decision

1. **The tempo map is built from beat-this's beats, not STRUM's grid.** Method: `baseline_clamp` (R21i): raw
   beat-this beats, the D4a level choice and fold (with R21j's parity fix), then `beatmap.clamp_beats` (the
   plausibility rule: 0.5x to 2x the song's median tempo, 40 to 300 BPM). No D1 fit, no D3 refit.
2. **Tempo events:** one tempo event per clamped beat interval, so the map's grid lines sit on the clamped beats.
   No smoothing: smoothing is what the D1 fit did, and it lost (below). `detect.tempo` gets this as a method; its
   default changes from `strum` in a follow-up build task, not in this ADR's commit.
3. **STRUM's grid is no longer the map**, and T13a's reconcile flags (which measure STRUM against beat-this) no longer
   describe the shipped map. Which review flags the new map raises is open (see Consequences).
4. **D1 (`beatmap` fit) and D3 (`refit`) are not used.** Their code can go in a cleanup task; neither is a default.
5. **R28 (section-wise arbitration, D7) is not triggered.** See "R28" below; this is a judgement call Aaron can
   overrule at Checkpoint 2.

## Numbers (locked set, 12 songs; mean over songs with 95% bootstrap interval)

Reference: the gate-passed chart's beats (hit35 = share of chart beats with a candidate beat within 35 ms; prec35 =
share of candidate beats near a chart beat; worst10 F = the worst 10 s window, precision-aware, R22 input 1). R25's
repeat runs gave MDE 0 for tempo (deterministic), so the floor is the one-point T = 0.01.

| Method | Arm | hit35 | prec35 | worst10 F | Songs not at the chart's level | Implausible intervals |
|---|---|---|---|---|---|---|
| STRUM (ships today) | stems | 0.190 [0.060, 0.368] | 0.195 [0.069, 0.355] | 0.066 | 6 | 0 |
| | mix | 0.270 [0.096, 0.483] | 0.279 [0.110, 0.480] | 0.149 | 7 | 0 |
| beat-this raw | stems | 0.934 [0.895, 0.970] | 0.917 [0.817, 0.981] | 0.590 | 1 | 323 |
| | mix | 0.949 [0.915, 0.978] | 0.902 [0.794, 0.978] | 0.611 | 2 | 323 |
| baseline (no clamp) | stems | 0.943 [0.892, 0.981] | 0.920 [0.811, 0.987] | 0.658 | 1 | 151 |
| | mix | 0.949 [0.900, 0.982] | 0.924 [0.817, 0.985] | 0.673 | 1 | 128 |
| **baseline_clamp** | stems | **0.942** [0.889, 0.981] | **0.921** [0.811, 0.986] | **0.647** | **1** | **0** |
| | mix | **0.948** [0.897, 0.982] | **0.926** [0.819, 0.986] | **0.674** | **1** | **0** |
| D1 `beatmap` | stems | 0.896 [0.828, 0.955] | 0.874 [0.759, 0.956] | 0.507 | 1 | 70 |
| | mix | 0.909 [0.845, 0.957] | 0.885 [0.773, 0.958] | 0.418 | 1 | 96 |
| D3 `refit` | stems | 0.591 [0.349, 0.828] | 0.568 [0.341, 0.795] | 0.385 | 4 | 0 |
| | mix | 0.351 [0.172, 0.548] | 0.336 [0.159, 0.534] | 0.092 | 1 | 76 |

Paired differences, `baseline_clamp` minus the other method (per song, 12 songs; wins/losses are songs more than
0.01 apart):

| Against | Arm | hit35 | prec35 | worst10 F | hit35 wins / losses |
|---|---|---|---|---|---|
| STRUM | stems | +0.752 [+0.576, +0.890] | +0.726 [+0.555, +0.874] | +0.581 [+0.364, +0.794] | 11 / 0 |
| | mix | +0.679 [+0.429, +0.876] | +0.648 [+0.354, +0.869] | +0.525 [+0.181, +0.787] | 10 / 1 |
| D1 `beatmap` | stems | +0.046 [+0.021, +0.075] | +0.047 [+0.021, +0.076] | +0.140 [+0.037, +0.261] | 9 / 0 |
| | mix | +0.040 [+0.020, +0.064] | +0.041 [+0.021, +0.067] | +0.255 [+0.138, +0.373] | 10 / 0 |
| D3 `refit` | stems | +0.351 [+0.105, +0.602] | +0.353 [+0.124, +0.591] | +0.262 [+0.014, +0.508] | 7 / 1 |
| | mix | +0.597 [+0.395, +0.784] | +0.590 [+0.384, +0.784] | +0.582 [+0.381, +0.774] | 10 / 1 |
| beat-this raw | stems | +0.007 [-0.022, +0.034] | +0.004 [-0.010, +0.016] | +0.057 [-0.018, +0.136] | 4 / 2 |
| | mix | -0.001 [-0.025, +0.017] | +0.024 [-0.010, +0.078] | +0.063 [+0.011, +0.119] | 4 / 1 |
| baseline (no clamp) | both | within +-0.003 | within +-0.003 | within +-0.011 | 1 / 2 pooled |

**Dev findings partly re-confirmed, not re-tuned.** R21h's dev-tuned D1 values (10 ms, 2 s) were not run; the
locked result confirms the 4 s `min_switch_s` default that R21i and R21j also used, and says nothing about 2 s.
R21i's dev result (drop the D1 fit; the clamped baseline beats it by
0.038 hit35) holds on the locked set (+0.046 stems, +0.040 mix, intervals above zero). The plausibility rule leaves
zero implausible intervals on every locked arm, against 323 per 12-song arm for raw beat-this. R21j's fold-parity fix holds:
the clamped baseline's worst window beats raw beat-this's (+0.06 F) instead of losing to it as before the fix.

**Why STRUM loses, beyond octave.** Level explains part of it (6 to 7 songs at half or double the chart), but STRUM's
constant grid misses even where its tempo matches the chart's: Memory of a Melody (steady class, 148.96 vs 149 BPM)
hit35 0.049 stems / 0.235 mix; Garden of Eden (127.0 vs 126) 0.156; Giraffes 0.223 / 0.116; Deception of a Ghost
0.281 / 0.128. T13a's reconcile check does what it was built for: pooled over the 24 arms, its flags cover 99% of
STRUM's wrong seconds at 93% precision, but STRUM is wrong for most of most songs, so the flags fire almost everywhere.

**Clamp edits** per arm: 0 to 31 beats dropped (double-fires) and 0 to 50 filled (gaps); R22 input 3, where
`clamp_beats` keeps the earlier of a 0.08 s double-fire pair, is not separately measured here.

## Level (half and double time) and Aaron's taps

The metric scores against the chart's level, and that level is a charting convention, not a fact about the song:

- On the "2x bass pedal" and fast songs (Andy Timmons 238, Cauldron 256, Free Electric State 165, Hyperdrive 156
  BPM in the chart, and Lucy Seven 170 on the mix arm only; on stems STRUM's 170 equals the chart) the chart runs at
  double STRUM's tempo. beat-this's level matches the chart; STRUM
  is "half".
- On the three half-time-candidate songs the chart sits at the slow level (Jonathan Lee 87, Mada 80, Underoath 90).
  beat-this matches the chart on Jonathan Lee and Mada (STRUM is at double); on Underoath every beat-this method runs
  at double (176); STRUM is at the chart's 90 BPM on both arms, with the right phase only on the mix arm.
- Aaron's taps match the chart's level on 9 of 12 songs and run at double it on exactly those three half-time
  candidates. Aaron says he taps double time by habit (`F:\transcriber-2\ratings\r20t\tapping-note.md`), so the
  taps are weak evidence on level and are reported per song, not used to halve anything.

Folded to the chart's level, STRUM scores 0.232 / 0.317 against 0.940 / 0.947, so the decision does not rest on
the level convention. R20's D4b revisit rule is formally met (Jonathan Lee and Mada disagree with the taps) but in
the direction of Aaron's double-time habit; D4b is not revisited.

**Aaron's call (Checkpoint 2):** the target is the chart's convention; octave-ambiguous songs get a review flag;
a per-song level override (D5) is added, and Underoath gets a manual override.

So the remaining level miss of the chosen method is one song in twelve (Underoath), a whole-song level question. It is
what D5's level override (R21a) and an octave review flag are for, not a reason to change the map method.

## R28: not triggered

The rule written before the run: R28 is triggered if different methods win on different songs or sections. Taking
the best min(hit35, prec35) per arm, with ties inside 0.01, `baseline_clamp` is among the winners on 21 of 24 arms.
The three exceptions:

- **Underoath, both arms**: the whole-song level case above (STRUM wins the mix arm at 0.994; refit "wins" the stems
  arm at 0.496, still at double). This is a level choice, handled by D5 and a flag, not by switching methods by
  section.
- **Andy Timmons, mix arm**: refit 0.948 against 0.916. Refit loses on the same song's stems arm (0.798 against 0.910)
  and is far behind on the set (mix mean 0.351), so a combiner could not pick it reliably.

No other method wins any song, so a section-wise combiner has nothing consistent to combine. Sections were not scored
per method. **Aaron's call (Checkpoint 2):** score sections per method first (CPU only, no new runs) and report
whether any method wins by section; build nothing for R28 until that report is read.

## Consequences

- STRUM's notes were quantized to STRUM's grid. With a beat-this map, the chart writer (T17) must place notes on the
  new map's grid; snapping against the old grid would carry STRUM's drift into the chart.
- The review flags for the map need redefining: candidates are octave ambiguity (level share under the D4a cut, or
  the two trackers at different levels), dense clamp edits, and the half-time class. AC16's lift test decides whether
  they ship.
- Time signatures still come from beat-this downbeats, as in the T13a proposal.
- Follow-up tasks (not in this commit): wire `baseline_clamp` as `detect.tempo`'s default with per-beat tempo events
  and a test that rendering the map back to beats keeps hit35 within 0.01; T17 note placement on the new map; drop or
  archive the D1 fit and D3 refit; review flags for the new map.
- Limits: 12 locked songs (3 per class), 2 arms each; the arms share songs, so read the per-arm intervals, not a
  pooled 24. The reference is the chart's level, which is a convention (above). Leakage into beat-this's training
  data is not screened.

---

# History: T13a proposal (2026-11-11), superseded by the decision above

Status (then): **Proposed** (coordinator, T13a, 2026-11-11; for Aaron at Checkpoint 2)
Evidence: `engine/t2/tempo/reconcile.py`, `engine/tests/unit/test_tempo_reconcile.py`, `tasks/findings/T13a.md`

## Context

Two tempo sources reach the song:

- **STRUM's own analysis of the mix** (`strum_tempo`, T10a): one BPM, sometimes a few tempo events, and a phase
  offset. Every STRUM instrument (drums now, guitar and bass in T11) is snapped to this grid.
- **`beat-this`** (T9): an independent beat and downbeat tracker. It follows tempo drift and meter, but its beats are
  not what STRUM's notes were quantized to.

The chart writer (T17) needs one tempo map, and review (T18) needs to know where it may be wrong.

## Decision

1. **The tempo map is STRUM's.** `tempos` are STRUM's segments, with the first one placed on STRUM's phase (its first
   grid beat), so T17 can anchor bar 1 there. Replacing it with beat-this's tempo would misalign every snapped note.
   `beats` are beat-this's beats, kept for display and later use.
2. **beat-this is the check.** Where the two disagree, a `ReviewSpan` goes in `review` with target `song.tempo`,
   detector `t2.tempo.reconcile`, flags `("tempo_disagreement", <kind>)` and `score` = the lowest share of agreeing
   beats in the span. The kinds are `bpm`, `phase`, `octave` and `meter`.
3. **Field confidence** for `song.tempo` is the share of all beat-this beats within 70 ms of a grid line.
4. **Time signatures** come from beat-this downbeats (STRUM gives none). The plan said `list[Span]`; the schema type
   is `ReviewSpan`, so the function returns `Reconciled(tempo_map, review, confidence, stats)`.

### The rule

| Step | Rule | Threshold and reason |
|---|---|---|
| Metrical level | Median beat-this inter-beat interval vs STRUM's beat period. Within 8% of 2x or 0.5x: compare at the finer level and raise one whole-song `octave` span. | 8%: wide enough for tracker jitter, far from 1.5x (dotted feel) |
| Windows | 8 beat-this beats, hop 4. Skip windows with fewer than 6 beats or a gap over 4 s. | About two bars at 4/4; a gap is a break or silence, not a disagreement |
| Agreement | A beat agrees when a grid line is within **70 ms**. | The mir_eval beat F-measure window, the common beat-tracking tolerance |
| `bpm` | Local beat-this BPM off STRUM's (at the folded level) by more than **3%**. | 3% at 120 BPM is 15 ms per beat, a full window of drift every ~5 beats |
| `phase` | Otherwise, median offset over **35 ms** or under **75%** of beats agreeing. | Half the agreement window; 75% allows one or two tracker slips in 8 beats |
| Span | **2 or more** consecutive disagreeing windows. | A single window is a fill or a tracker slip |
| `meter` | A bar length (in STRUM beats) other than the baseline that holds for **4 bars** becomes an n/4 change and a span. Baseline 4/4, or the most common bar length when the octave step fired. | A single odd bar is usually a downbeat miss |

All numbers live in `Thresholds` and are recorded in the stage output, so a change re-keys the cache.

## Consequences

- A live recording that drifts against STRUM's constant tempo gets `bpm` or `phase` spans exactly where the drift
  passes a window; the notes there are likely mistimed too, so the flag points review at the right place.
- An octave disagreement is a whole-song question (which beat should the chart use), not a local one; it does not
  change the map.
- Not decided here: whether a disagreeing span should ever take beat-this's tempo instead. That needs re-snapping
  STRUM's notes (T17 territory) and evidence from T13d's real songs.
- Thresholds were set from beat-tracking practice and synthetic tests, not tuned on real songs. T13d's real-song run
  is the first test on real material; revisit them at Checkpoint 2 if spans fire on songs that sound steady.
