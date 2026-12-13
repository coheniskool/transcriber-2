# S6b: mutation specs and style distance

Date: 2026-12-12. Branch `wave11/s6b`. Everything here was fixed before any S6c result, priors output on real data or test-split chart was looked at. Only synthetic charts were used. Code: `engine/t2/style/distance.py`, `engine/t2/style/mutations.py`, `engine/t2/style/mutations.yaml`. Tests: `tests/unit/test_style_distance.py`, `tests/unit/test_style_mutations.py`.

## 1. Style distance (AC-S6)

**Unit.** One generated chart against one official chart of the same song, compared track by track (part x difficulty, the fret parts and drums). Vocals are left out: chord, grid and sustain have no meaning for them. Every component is a number in [0, 1]:

| Group | Component | Definition | Weight |
|---|---|---|---|
| density | rate | \|ln(onsets per s, A / B)\| / ln 2, capped at 1 (a factor of 2 is the maximum) | 1/8 |
| density | profile | total variation (TV) between the shares of onsets in 10 s windows of the song | 1/8 |
| chord | chord sizes | TV between the distributions of gems per onset: 1, 2, 3, 4+ (drums: kick and hands alike) | 1/4 |
| grid | grid classes | TV between the S3 grid-class distributions (4th, 8th, 16th, 32nd, triplet, other), each chart on its own tempo map | 1/4 |
| sustain | sustain lengths | TV between sustain-length classes in beats after the cutoff: none, <=1/2, <=1, <=2, <=4, >4 (fret parts only) | 1/4 |

- Drums have no sustain, so their three groups weigh 1/3 each.
- A track that one chart has and the other lacks scores 1; a track neither chart has is left out of the mean, and if none of the requested tracks is in either chart it raises ValueError. The chart distance is the mean over the tracks compared; S6c passes the tracks it scores (e.g. Expert guitar, bass and drums).
- A chart against itself gives exactly 0 (tested on a real `.chart` read through `read_chart_file`).

**Why these choices, fixed in advance.**
- *Equal group weights.* AC-S6 names four things (density, chord rate, grid, sustain) and ranks none of them. Equal weights are the only choice that uses no data.
- *TV distance.* It is bounded, needs no smoothing, is 0 only for equal distributions, and reads as "share of onsets that would have to move class".
- *Density in two halves.* The rate is the style number. The profile over time is what ties a chart to its own song; without it the specificity test could only be passed by luck, because songs of similar tempo and genre have similar overall distributions.
- *Log rate capped at a factor of 2.* Symmetric in A and B, and one half or one double of the notes is already as wrong as density can be on this scale.
- The ChartGenEval lesson (R3): a proxy can be gamed. Every component is a distribution compared with the official chart of the same song, so deleting notes moves the rate and the profile, and pasting one pattern everywhere fails specificity and diversity (below).

**AC-S6 main test (`distance.improvement`).** Per song, d(raw STRUM, official) minus d(STRUM with priors, official). It holds when the 95 % bootstrap interval (2,000 resamples over songs, seed 20261212, percentile) of the mean difference lies above 0. The onset-F1 condition (drop of at most 1 point) is S6c's, with T10c's module.

## 2. Song-specificity test (`distance.specificity`)

- **Neighbours.** For each test song, the other test songs in the same bins.yaml tempo bin and genre family. With fewer than 3 such songs, the same tempo bin only; with fewer than 3 still, all other test songs. The level used is recorded per song.
- **Per song.** own = d(generated chart of s, official chart of s); others = median over neighbours o of d(generated chart of s, official chart of o); `log_ratio = ln(own / others)`.
- **Holds** when the upper end of the 95 % bootstrap interval of the median log ratio is below 0 (own song clearly closer). The share of songs with own < others is reported next to it.
- Run once on raw charts and once on charts with priors; AC-S6 needs both to hold.
- **Known-answer test.** 12 synthetic songs at 120 BPM, each made of 16 s blocks with their own note step, chord and sustain habits. A "faithful" chart (part of the official notes) holds. A "generic" chart (the same 8th-note pattern pasted on every song) fails: its distance to its own song is no smaller than to the others, so the interval does not lie below 0.

## 3. Diversity check (`distance.diversity`)

- **Tokens.** One per onset: the lanes (and cymbals) at the onset plus the IOI to the previous onset in 5 classes (edges 3/16, 3/8, 3/4, 3/2 beats), so a token is "shape and rhythm", the 5-fret version of ChartGenEval's interval-and-type token.
- **Self-BLEU.** For each chart in a set: clipped n-gram precision (n = 1..4) against the highest count among the set's other charts, add-one smoothed, geometric mean, no brevity penalty. 1 means every n-gram also occurs elsewhere.
- **Check.** Per song, self-BLEU of the generated chart (within the generated set) minus self-BLEU of the official chart (within the official set). The check holds unless the 95 % bootstrap interval of the mean excess lies above 0, i.e. the generated set is more self-similar than the official set by more than the bootstrap noise.
- Following R3 (point 8), n-gram similarity is a diagnostic against the official range, never a quality score.
- **Known-answer test.** The pasted pattern gives a generated self-BLEU of 1.0 and fails; the faithful set holds.

## 4. Mutation spec (AC-S4)

`engine/t2/style/mutations.yaml` is data S6c executes. `mutations.materialise(entry, "base" | "mutated", folder)` writes a song folder (`notes.chart`, or `notes.mid` for vocals, plus `song.ini`) that `t2.style.features._read` reads like any library song.

- **Published rules.** All 45 rules of severity error or warning have one entry: a clean base chart and an edit (`drop`, `remove`, `add` of chart lines), e.g. a G+O chord at Hard, a 3-hand drum hit, a fill under a roll, a sustain 13 ms before the next note, a TS event off the measure, a pitch-84 vocal note. Info rules (23) are not required by AC-S4 and have none.
- **Mined rules.** `mined.yaml` does not exist yet, so the spec holds one recipe per `kind: rule` template (18), with placeholders filled from the mined record's combination. `combo_of(record)` recovers the combination from S4b's checks, because `mine.mined_records` does not store it. `entry_for(record)` picks the published entry or the template recipe. The one `feature_threshold` template (`reduction_subset`) never becomes a lint record, so it is listed under `not_covered` with that reason.
- **scan-chart (R7).** Every chart-content code of `t2.charts.scan.SEVERITY` is claimed by an entry (`scan: [code]`): 12 through the published entries and 6 through scan-only entries (noNotes, emptyFlexLane, smallLeadingSilence, noStarPower, babySustain, noSections). The others are listed under `not_covered` with the reason: badStarPower (a song.ini `multiplier_note` setting), and the folder, ini, metadata, audio, art and video codes. Thresholds come from scan-chart 8.0.3's source (leading silence 1000 ms, minimum sustain 100 ms, sustain gap 40 ms, broken note 15 ms).
- **Semantics S6c checks.** Lint: the rule (or mined check) on the entry's part x difficulty has no failing opportunity on the base chart and at least one on the mutated chart. Scan: each claimed code is absent on base and present on mutated.
- **Proved in S6b.** The lint side was run, not only loaded. All 45 published entries, and every combination of every rule template (on its first part and difficulty, and on drums where the template covers drums), have a clean base and a mutated chart that the rule catches (`test_style_mutations.py`, 166 cases). The scan-chart side was **not run**: no Node install in the worktree. It is S6c's.

## 5. Mining fix (S4b)

`mine.mined_records` took `threshold.min_compliance` from pooled Tier 1 even for a lineage convention. It now takes the chart compliance of the lineage the rule was classified on; pooled Tier 1 stays for lineage `all`. The test was written first and fails on the old code (0.5 instead of 1.0). `mine.py` is part of the counting signature, so any `counts.jsonl` cache written before this change is recounted on resume. Since the mining job has not run, nothing is lost.

## For S6c

- Use `distance.chart_styles(chart)` and then `chart_distance(a, b, tracks)`. Use `specificity(dist, neighbours(songs))` for raw and for priors, `diversity(gen_tokens, off_tokens)` with `tokens_of`, and `improvement(raw, priors)`. Do not change a constant in `distance.py` after seeing results; a change needs a new dated section here first, with the reason.
- Run the scan-chart side of `mutations.yaml` with `scan_chart_folder` on both folders of each entry that has a `scan` list. A failed scan expectation is a finding about the spec or the severity map, not a reason to edit a rule.
