# ADR-010: Tempo map keeps STRUM's grid; beat-this checks it

Status: **Proposed** (coordinator, T13a, 2026-11-11; for Aaron at Checkpoint 2)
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
