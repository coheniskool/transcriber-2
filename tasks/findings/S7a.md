# S7a: learned difficulty reducer, design (2026-12-11)

Design only. Nothing was trained, no GPU was used and no locked song was scored. Section 1 reads data that already exists: S3's `features.parquet` (Tier 1 train rows), S7c's `s7c-baselines.json` aggregates, the first 401 train songs of S7b's `train.jsonl.gz` and R13's reducer manifests. These were read-only CPU aggregations of about 10 s each. Inputs: plan S7a-S7d and the v4 A1 notes, SPEC-chart-style §3.1, §4.2.3 and AC-S10/S11/S13/S15, S3, S7b, S7c, R3, R5, R13 and R33.

## 0. Decision in brief

- **Model:** a small learned model inside fixed rules. Each step down (Expert>Hard, Hard>Medium, Medium>Easy) has two parts:
  - a **keep/drop classifier** over the source onsets (for drums, over source hits);
  - for fret and keys parts, a **target-shape classifier** over the kept onsets. It does the chord collapse and the lane remap.
  
  Both are gradient-boosted trees (`sklearn.ensemble.HistGradientBoostingClassifier`, which is already in the venv; LightGBM is not installed and is not needed). Training is CPU only.
- **Chain:** `reduce(expert, to)` runs the steps in order (Expert>Hard>Medium>Easy). Each lower difficulty is then a subset of the one above by construction, which is what human charts do (section 1).
- **Primary metric:** lane-correct gem F1 at 25 ms with a fixed offset of 0. It comes from R5's `eval_v2.score_part` on `canon.canonicalise` tracks, taken as the mean over songs.
- **"Better":** the paired per-song difference (learned minus STRUM) has a 95% bootstrap interval with a lower bound above 0. It uses R5's `eval_stats` indices (B=10000, seed 20261201).
- **Verdict cells:** each (part, difficulty) cell is decided on its own, over 4 parts (drums, guitar, bass, keys) and 3 difficulties (Hard, Medium, Easy), using R13's frozen **reducer-locked** manifest.
- **Training data:** S7b's train split, kept only for instruments that pass the gate (gate-v3). Tuning uses only R13's **reducer-dev** manifest and gets one round.
- **Interface:** `reduce(expert: Chart, to: Difficulty) -> Chart` **stays as written**. Section 9 sets out the contract. S7c's `reduce` already matches it. S7b needs no change. S7c needs a metric swap and a scoring driver on the manifests (section 9.3).

## 1. What the data says (and why this shape of model)

| Measured on Tier 1 train | guitar | bass | drums | keys |
|---|---|---|---|---|
| Lower onsets that sit on an upper onset (S3 `red_lower_in_upper_share`, median; 5th percentile) | 1.000; >=0.954 | 1.000; >=0.970 | 1.000; >=0.959 | 1.000; >=0.982 |
| Lower onsets not on any upper onset (S7b, 401 songs: E>H / H>M / M>E) | 0.4 / 0.7 / 1.0 % | 0.1 / 0.3 / 0.5 % | 0.1 / 0.1 / 0.8 % | 0.1 / 0.2 / 0.3 % |
| Kept onsets whose lane set is **changed** (not equal and not a subset) (E>H / H>M / M>E) | 10 / **52** / **41** % | 5 / **43** / **45** % | 5 / 4 / 2 % | 7 / 9 / 18 % |
| Kept onsets whose lane set is a strict subset (chord thinned) (E>H / H>M / M>E) | 6 / 7 / 29 % | <1 / <1 / <1 % | 13 / 14 / **41** % | 12 / 15 / 42 % |
| Distinct target shapes per step (top-10 cover) | 20 / 14 / 8 (89 / 99.8 / 100 %) | 15 / 13 / 7 (>=99.6 %) | n/a | 25 / 18 / 11 (77 / 82 / 100 %) |
| Kept share of source onsets, p10-p90 (S3, lower row) | H 0.58-0.89, M 0.54-0.78, E 0.52-0.80 | H 0.65-0.96, M 0.55-0.85, E 0.51-0.82 | H 0.68-0.97, M 0.57-0.93, E 0.74-0.98 | H 0.64-0.99, M 0.58-0.96, E 0.58-0.98 |
| Survival by beat strength, Medium (downbeat / beat / off) | 0.99 / 0.88 / 0.38 | 1.00 / 0.97 / 0.32 | 1.00 / 0.99 / 0.51 | 1.00 / 0.93 / 0.48 |
| Lanes used (median) E/H/M/Easy | 5/5/4/3 | 5/5/4/3 | n/a | 5/5/5/5 |

What follows from this:
1. **Selection is a subset problem.** Almost every lower note sits on a note of the difficulty above. So "which source onsets survive" is a binary decision per source onset, and the model never has to invent a time.
2. **The fret problem is mostly lane remapping, not thinning.** At Medium and Easy, 41-52% of the guitar and bass notes that survive move to another lane. That is why STRUM's guitar Medium>Easy lane-correct F1 is 0.230 while its lane-blind F1 is 0.358 (S7c report). It is also why copying the chart (identity: 0.362 lane-correct, 0.624 lane-blind) beats STRUM: STRUM keeps lanes and mostly drops notes in the wrong places. A reducer that only thins notes is capped near the identity lane numbers.
3. **Drums are thinning at the level of single hits.** Changed lanes are 2-5%, but at Easy 41% of the kept onsets lose a limb. So the drum unit is the hit, not the onset, and there is no lane model.
4. **Survival rates are neither 0 nor 1 in any bin.** For example, guitar Medium keeps 88% of on-beat notes and 38% of off-beat ones. A fixed rule set like STRUM's thresholds has to guess. A classifier on the same quantities learns how they interact (tempo × grid × local density) and gives a probability that can be tuned for density.
5. **The vocabulary is small** (at most 25 shapes per step), so target shapes are a small multiclass problem rather than a sequence-generation problem.

**Rejected:**
- *A pure rule set* (STRUM-style, or hand rules from S3 rates). STRUM's rules lose to identity in 18 of 20 S7c rows (one tie, one win), and S4's mined rules do not exist yet.
- *A neural sequence model* (transformer or LSTM over tokens). It needs a GPU, about 1,000 gated songs is little data for it, it is harder to audit, and a GBDT is the cheaper first try. It is the redesign path if S7d misses.
- *Direct Expert>X models.* Nesting would not be guaranteed and they would not match the human process. "Chain loss" (section 6.4) measures whether this choice costs anything.

## 2. Formulation

### 2.1 Units
- **Fret and keys parts** (guitar, bass, keys; rhythm and guitar_coop reuse the guitar models and are not scored):
  - the unit is the source **onset**, meaning all gems on one tick;
  - stage A is keep/drop;
  - stage B gives the target shape (a set of lanes, open = 7) for each kept onset.
- **Drums:**
  - the unit is the source **hit** (tick, lane);
  - stage A is keep/drop per hit;
  - there is no stage B.

### 2.2 Per step (source difficulty `s` to `t = s - 1`)
1. **Pre-rules (fixed):**
   - drums: drop `DOUBLE_KICK` hits below Expert;
   - fret parts: none.
2. **Stage A:** `p_keep` for each unit from the step's keep model. Keep `p_keep >= tau[part, step]`. `tau` is tuned on dev (section 7.2); the start value is 0.5.
3. **Band guard on density** (section 8): if the step's kept-onset density per second falls outside the human p10-p90 band for (part, `t`, tempo bin), re-select the top-k units by `p_keep`, with k set to the band edge (ties broken by tick). The guard cannot keep more than the source has; when the source is already below p10, everything is kept.
4. **Stage B (fret and keys only):**
   - Decode kept onsets in time order. For each one, take the argmax over the step's shape vocabulary, with three masks:
     - only shapes seen in training at that step with frequency >=0.1%;
     - size no larger than the source size;
     - lanes inside the step's lane set, taken from the vocabulary. In practice that is Easy G-Y and Medium G-B for guitar and bass, and all 5 lanes for keys.
   - Variant B-AR adds the previous *predicted* target shape as a feature (teacher-forced in training, greedy at inference). Variant B-0 does not. Dev picks one per (part, step).
5. **Copy and post-rules:**
   - **Sustains:** each target note takes its source onset's longest `tick_end`.
   - **Spans:** star power, solo and fill spans are copied from the source track.
   - **Drums:** `cymbal`, accent, ghost, flam and disco flags are copied from the source hit.
   - **Kind:** at Medium and Easy, `kind="strum"` and HOPO/tap forcing is cleared. Human HOPO share falls from 18% (Expert) to 6% (Hard) to <1% (Medium and Easy) on guitar train. At Hard, raw force flags are kept and natural HOPO is re-resolved on the reduced sequence with the song's threshold.
   - Kind is not scored, only reported as a diagnostic (`hopo_share` against human).

`reduce(expert, "easy")` is three steps. `reduce(expert, "medium")` is two steps and `reduce(expert, "hard")` is one.

## 3. Features (SPEC §3.1 headings; all computed from the source track, the tempo map, time signatures and spans; never from audio or the target)

One function, `unit_features(source rows, tempo, ts, spans, res)`, serves training (built from S7b jsonl rows) and inference (built from a `Track`). Section 10 has a parity test for the two paths.

| §3.1 heading | Features (per unit; "window" = +-1 bar and +-8 onsets, both computed) |
|---|---|
| **Beat strength** | S3 `_strength` (downbeat / beat / off, time-signature aware, not STRUM's 4/4-from-0); beat index in bar; backbeat flag (beats 2 and 4 of 4/4); tick position within beat in 1/48 units |
| **Grid coarsening** | S3 `grid_codes` (4th / 8th / 16th / 32nd / triplet / other); is the onset in a run at constant inter-onset gap, the run's length, and the position and parity in the run; share of the window on a finer grid than this onset |
| **Duration** | sustain in beats and seconds; gap to the previous and next onset in beats and seconds; window density (onsets/s); local median gap; tempo at the onset (BPM) and song median BPM; song-level source density |
| **Pitch extremes** (charts carry lanes, not pitch; S3 reads this as extreme lanes) | lowest and highest lane of the onset; whether it is the window lane minimum or maximum; position in window range `(lane - wmin) / (wmax - wmin)`; window range; jump from the previous onset and to the next; contour turn (sign change of the jump) |
| **Chord collapse** | source shape id; chord size; span; contains open; G+O; same shape as the previous onset; repeated-note run length; shapes of +-2 neighbours; (B-AR) previous predicted target shape and the source lane delta since the previous kept onset |
| **Context** | in star power / solo / fill span (fill for drums); note kind and forced flags; Expert-only flags |
| **Drums only** (hit unit) | lane; cymbal flag (None means not pro); lanes at the same tick as a bitmask; hands at the tick; kick present; same-lane gap before and after (beats and seconds); any-lane gap; hi-hat run length and parity; accent, ghost, flam, disco |

Section type (verse or chorus) is **not** used: S7b rows carry no section events, and solo, star power and fill spans cover the cases that matter. If S7d wants it, S7b must add `sections` to `_song_meta` and be rebuilt (CPU, about 20 min).

## 4. Training target and data

- **Targets:**
  - Stage A: `keep = 1` if the unit's tick (for drums, tick and lane) appears in the human target track of the step.
  - Stage B: the human target shape at that tick, restricted to kept onsets whose target shape is in the vocabulary. Rows with an out-of-vocabulary shape are dropped and counted.
- **Data:** S7b `train.jsonl.gz` (Tier 1, S1 split), adjacent human pairs. Every source is human, so each step trains on clean inputs. Chained inference feeds model output forward; section 6.4 measures what that costs.
- **Truth filter (AC-S13), applied before any training:**
  1. **Gate:** keep a (song, part) only if the gate row for that instrument is `screened` or `verified` (`t2.bench.sets.PASSING`) under **gate-v3** (current default; R33). Train songs have never been gated. This is S7d's first job (section 11). `untestable` is excluded. Expected pass rate, judging by the frozen test split, is about 78-82% for drums, guitar and bass and about 50% for keys. That gives roughly 1,000 / 1,000 / 1,000 / 150 train songs.
  2. **Pair sanity (training only):** drop a pair if its target has more than 10% of onsets off the source (`lower_in_upper < 0.90`), or more onsets than the source (`kept_share > 1.0`). These are re-authored or mislabelled difficulties (S3 saw kept shares up to 1.19). Counts are reported. Identical copies stay: a sparse part can rightly be unreduced.
- **The gate checks Expert only.** Lower difficulties count as truth because their Expert passed and the pair passed sanity. S7d reports scan-chart non-Expert error counts (`scan_errors_other`) for the training set as a known gap.
- **Weights:** each (song, part, step) gets equal total weight (`sample_weight = 1 / n_units`, rescaled to mean 1). This matches the mean-over-songs metric and stops dense metal songs from dominating.
- **Hyperparameters (fixed, not tuned):** `max_iter=300, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=50, l2_regularization=1.0, early_stopping=False, random_state=20261211`. Early stopping is off because sklearn's validation split is row-wise, which would leak notes of the same song.
- **Models:** 12 keep models (4 parts × 3 steps) and 9 shape models (guitar, bass, keys × 3 steps).

## 5. Agreement metric

- **Primary:** per song and cell, lane-correct gem F1 at **25 ms**, from `eval_v2.score_part(canonicalise(ref, side="reference"), canonicalise(pred, side="prediction"), a=0.0, tols=TOLS_S, search=False)["lane_correct"]["25"]["f1"]`.
  - Both tracks come from the same file and tempo map, so the offset is fixed at 0 and the tolerance only absorbs rounding.
  - 25 ms is R5's strict tolerance (An et al.'s one-to-one 25 ms). At 50 ms, neighbouring 32nds at >=150 BPM become interchangeable, which would credit keeping the wrong note.
  - `canonicalise` drops 2x kick and dedupes on both sides, as R5 does.
  - The unit is the gem, so a 2-note human chord against a correct single note scores TP 1 / FN 1.
- **Secondary** (reported, not deciding):
  - lane-agnostic onset F1 at 25 and 50 ms;
  - lane-correct F1 at 50 ms (R5's headline tolerance, comparable to S5's ceilings);
  - per-lane F1;
  - for fret parts: chord agreement, direction (contour) agreement against its chance level, and the sustain score with `beat_of` from the tempo map;
  - for pro drums: tom/cymbal accuracy;
  - pooled (micro) F1 from `eval_stats.bootstrap_pooled`;
  - the AC-S10 band rates (section 8).
- **Diagnostics** (R3: not quality scores):
  - transition familiarity, meaning the share of predicted target-shape trigrams unseen in the human train targets at that (part, difficulty), next to the same rate for the human locked charts (ChartGenEval);
  - `hopo_share` against human;
  - the decomposition in section 6.4.
- **Known-answer tests for the metric** (ChartGenEval's method; written before S7d scores anything):
  1. A human track against itself gives F1 1.0 on every metric.
  2. Deleting k% of gems (k = 10, 30, 50) gives recall 1-k (within one gem) and precision 1.
  3. Moving k% of gems one lane gives lane F1 ≈ 1-k and leaves onset F1 at 1.0.
  4. Shifting every gem by a 32nd at 120 BPM (62.5 ms) gives lane F1 under 0.1 on an aperiodic track.
  5. Reordering gems in the list changes nothing.
- **No lower-difficulty human ceiling exists.** S5's ceiling is Expert only, so the report states this beside the numbers.

## 6. Held-out protocol (S1 splits, R13 manifests)

### 6.1 Sets
| Use | Set | Songs |
|---|---|---|
| Train | S7b `train` ∩ gate-v3 pass per instrument ∩ pair sanity | ~1,000 per fret/drum part, ~150 keys (measured in S7d) |
| Dev (all tuning) | `F:\transcriber-2\sets\r13\reducer-dev.json` (sha256 `6d5d1f74...`), `ids_by_instrument` | drums 49, guitar 45, bass 49, keys 17 |
| Locked (verdict, one run) | `F:\transcriber-2\sets\r13\reducer-locked.json` (sha256 `596574c7...`), `ids_by_instrument` | drums 118, guitar 132, bass 134, keys 17 |

- Load manifests with `t2.bench.sets.load_manifest`, which checks the hash, and record both sha256 values in the S7d report.
- Within a cell, a song is scored only if both its Expert and target-difficulty tracks have gems. The locked set does **not** get the training pair-sanity filter (human truth is not edited). The report counts locked pairs with `lower_in_upper < 0.90`, because those cap any subset reducer's recall.
- The other val songs (about 124, outside `reducer-dev`) are not used.
- **Gate versions:** the frozen manifests are gate-v2, and R33 says they are not regenerated. Training uses gate-v3, which only loosens `phantom.run_s.drums`; this moved 4 of 514 drums rows on the gated population. Record both versions.
- **AC-S11:**
  - S7b's `check_dataset` already holds for the splits;
  - S7d adds a test that no (alias) song is in both the training set and either manifest, and no song id is in both manifests;
  - artists may overlap between train and locked (S1 caps them but does not separate them), so S7d also reports the locked subgroup whose artist has no train song, if it has n >= 8.
- **Prior look:** S7c scored baselines on S7b's whole test split before R13 froze it (R13 §9). That is the locked set's one earlier look. Nothing learned may be tuned on it.

### 6.2 Rows scored per cell (part × target difficulty)
- **Direct** (the deciding rows): `reduce(human Expert, t)`, chained, for learned, `strum` (S7c `reduce`; the hard row equals S7c's `strum` Expert>Hard hop) and `identity` (the floor).
- **Hop** (diagnostic): one step from the *human* source difficulty, for learned (`reduce_step`), STRUM and identity.

### 6.3 Statistics
- **Reporting:** per cell, the mean of per-song F1 with a 95% interval from `eval_stats.bootstrap_mean` (none under 8 songs).
- **Paired difference:** `d_s = F1_learned - F1_strum` per song, mean with a 95% percentile interval. It uses `eval_stats.boot_indices(n)`, so the same resample indices serve every method of a cell.
- **Reported, not deciding:** `F1_learned - F1_identity`.
- **12 cells at 95%** means about one false "win" by chance is possible. The band check (section 8) lowers that risk, and the report says so. No other multiplicity correction is applied.

### 6.4 Decomposition (dev only, for the report and for a redesign)
- **Chain loss:** hop F1 minus direct F1 per cell.
- **Oracle selection:** human keep/drop with model shapes (shape error alone).
- **Oracle shapes:** model keep/drop with human shapes at kept onsets that exist in the target (selection error alone).

## 7. Tuning (the one round S7d gets)

### 7.1 Order
1. Fit all models on train.
2. Do the single tuning pass on dev (7.2).
3. Freeze the tuning choices into `reducer\<version>\manifest.json`.
4. Score locked once.

Running the locked set again after its numbers are seen goes into the report as a second look, and it cannot change a verdict. If the dev result already shows the learned reducer below STRUM in a cell, S7d still runs locked (the verdict comes from locked). S7d does not tune again. It reports and hands any redesign back to Opus.

### 7.2 What may be chosen on dev, per (part, step), and nothing else
- `tau` from {0.30, 0.35, ..., 0.70}, maximising dev mean primary F1 of the **direct** rows.
- B-AR against B-0.
- Band guard on or off.

## 8. AC-S10 ranges: density, chord rate, hand movement

### 8.1 Features, per chart, computed by the same code for human and reduced charts
- **Density** = onsets / s, using S3's `common_features` (song duration from `[end]` or the last event).
- **Chord rate** = share of onsets with >=2 lanes. For fret and keys parts this is S3's `chord_rate`. For drums it is the share of multi-limb onsets, kick included.
- **Hand movement** = lane changes per second, a new function:
  - frets and keys: consecutive onsets whose lane set differs, divided by duration;
  - drums: consecutive non-kick onsets whose non-kick lane set differs, divided by duration.

### 8.2 Bands
- p10 and p90 per (part, difficulty, tempo bin), from **train gate-passed human** charts. They are written to `bands.json`.
- Tempo bins use S3's `bpm_median`: **slow <100, mid 100-140, fast >=140 BPM**. Before the gate, train has 313-578 charts per bin for guitar, bass and drums, and 62-148 for keys.
- A bin with fewer than 30 gated charts merges with its neighbour, and the merge is recorded.
- Charts authored at half or double time land in another bin. That is accepted and stated.

### 8.3 Pass rule (interpretation, flagged for the boss)
- **Why the literal rule cannot be used:** read literally, "each reduced chart's values fall inside the 10th-90th percentile range" is failed by 20% of the human charts themselves, by construction.
- **Rule applied instead:**
  - per (part, difficulty) and per feature, compare the in-band rate of reduced locked charts with the in-band rate of the *human* locked charts of the same songs;
  - the feature passes if the paired bootstrap 95% interval of (reduced rate minus human rate) has a lower bound >= **-0.10**;
  - all three features must pass.
- Density is also enforced chart by chart through the band guard, wherever the source allows it.
- Every chart outside a band is listed in the JSON report.
- STRUM's rates are reported for comparison but do not gate STRUM.

### 8.4 Verdict per cell
| Outcome in the cell | Default for that cell |
|---|---|
| Paired interval against STRUM excludes zero in the learned reducer's favour, and section 8.3 passes | **learned** |
| Anything else | **STRUM** (the better existing reducer) |

Notes on the verdict:
- "STRUM" here also covers "EasyChartGenerator". S7c found no class of that name in `vendor/strum`; the easy branches it ported are STRUM's Easy rules. So AC-S10's "both" comes down to STRUM.
- If STRUM stays the default where identity beats it, the report says so for T18a.
- S7d names one lower difficulty for AC14's blind playtest (T20d): the cell with the largest learned gain that passed.

## 9. Interface (fixed)

### 9.1 Contract
```python
def reduce(expert: Chart, to: Difficulty) -> Chart
```
- **Input:**
  - a `Chart` with `tempo.resolution` set and `tick` on every gem;
  - parts reduced: guitar, bass, rhythm, guitar_coop (the last two with the guitar models), drums and keys, Expert tracks only.
- **Errors:** missing ticks or resolution raise `ValueError`. Detector tracks must first be written to ticks (T17). `to == "expert"` raises `ValueError`.
- **Output:**
  - a new `Chart` that shares `tempo`, `sections`, `events`, `audio_offset` and a copy of `meta`;
  - `tracks` holds only the reduced tracks at `to`, one per reducible Expert track that has gems;
  - vocals, pro and GHL tracks are not included.
- **Guarantees:**
  - the input is not mutated;
  - output is deterministic;
  - the onsets of every output step are a subset of its source step;
  - no reducer provenance is written into `meta` or `settings`, since the writer would put them into `song.ini` or the chart.
  - Provenance is available from `reducer_info() -> dict` (version, model hashes, gate version, `tau` table).
- **Same module, used by S7d and T18:**
  - `reduce_step(source: Track, chart: Chart) -> Track` takes one step down from `source.difficulty`. It is used for hop rows.
  - `REDUCERS: dict[str, Callable[[Chart, Difficulty], Chart]]` = `{"learned", "strum", "identity"}`.
  - `reduce_default(expert, to)` dispatches per part according to the committed verdict table `engine/t2/style/reducer_default.json`. That table holds only (part, difficulty) -> method name, with no song data. **This is T18's entry point.**
- **Model location:** artifacts live in `F:\transcriber-2\style\reducer\<version>\`:
  - `manifest.json`: train ids hash, gate version, feature list, sklearn version, `tau`, the AR choice, the guard choice;
  - one `joblib` per model;
  - `bands.json`.
- **Loading:** artifacts are loaded lazily. The `T2_REDUCER_DIR` environment variable overrides the location. A missing model raises an error that names the path, so it never falls back silently.

### 9.2 What is already built, and how it differs
- **S7c `baselines.reduce`:**
  - The signature matches, so no change is needed for it to serve as `REDUCERS["strum"]`.
  - It reduces only `("drums","guitar","bass","keys","rhythm")`. It should treat `guitar_coop` like guitar; this is a small fix and does not affect scoring.
  - Fret parts are one hop from Expert, as in STRUM, which is correct for a baseline.
- **S7c metric and driver:**
  - `note_f1` uses T10c's `onset_f1` at 30 ms with no canonicalisation. 2x kick is kept in the source, so identity drums rows are slightly pessimistic.
  - `aggregate` bootstraps each method separately with 1000 resamples.
  - It scores all 185 test songs without the gate.
  - Section 9.3 lists what S7d replaces.
- **S7b dataset:**
  - No change is needed. Rows carry ticks, lanes, kinds, drum flags, the tempo and time-signature maps, and source spans, which is everything in section 3.
  - It has no gate status and no sections. The gate is joined at load time through `aliases.json` (alias to id) against the train gate CSV. Sections are not used.

### 9.3 Required changes (S7d does them)
1. Add `agreement(reference: Track, predicted: Track) -> dict` (section 5) and pass it as `evaluate_chart(chart, metric=agreement)`. `note_f1` stays for continuity.
2. Add a manifest-based driver:
   - it scores `learned`, `strum` and `identity` on `reducer-dev` and `reducer-locked`, per `ids_by_instrument`;
   - it writes per-song rows and the paired-difference table;
   - S7c's `run()` stays as it is.
3. Re-score the S7c baselines on the locked manifest with the new metric. Those numbers replace S7c's table for the verdict; S7c's table stays as history.

## 10. Inputs for S7d (checklist)

**Files to create:**
- `engine/t2/style/reducer_features.py` (section 3)
- `engine/t2/style/reducer.py` (sections 2 and 9)
- `engine/t2/style/reducer_eval.py` (sections 5-8; reuses `baselines.py`)
- `engine/t2/style/reducer_default.json`
- tests: `test_style_reducer*.py`

**Tests, written before fitting:**
- the five metric known-answer tests (section 5);
- feature parity, jsonl rows against a parsed `Chart`, on 3 real train songs (or fixtures);
- `reduce` contract tests: no mutation, determinism, subset per step, ValueErrors, lane set per difficulty, no `DOUBLE_KICK` below Expert;
- band and hand-movement known answers (a chart against itself; doubled notes double density);
- the AC-S11 disjointness test (section 6.1).

**Steps:**
1. Gate the train songs (section 11), then build features.
2. Fit the models (section 4).
3. Run the dev tuning round (section 7).
4. Score locked once.
5. Write the verdict JSON and `tasks/findings/S7d.md`.

**S7d.md must contain:**
- the gate pass counts;
- the training filter counts;
- the dev choices;
- the locked table per cell: n, learned, STRUM and identity mean F1 with intervals, the paired difference and its interval, the band pass rates, the verdict;
- the hop rows and the decomposition;
- the diagnostics;
- the manifest hashes;
- the gate versions;
- the cells sent to T20d.

**Stop rule (plan):** one tuning round. If no cell is won, STRUM stays the default everywhere, the numbers are reported, and the redesign goes back to Opus. The redesign options are the section 6.4 decomposition and then a sequence model.

## 11. Compute

**Everything is CPU and queued with nightq. No GPU.**

| Job | Estimate | Basis |
|---|---|---|
| Gate the S7b train songs (`t2.cli data gate`, gate-v3, about 1,274 songs, `--workers 6`, output `F:\transcriber-2\out\s7d\chart-gate-train.csv`) | about 2 h | R13: 527 songs in about 45 min. Pass ids in batches or add an `--ids-file` option, since about 1,274 ids overflow the Windows command line |
| Feature build from S7b jsonl (about 9M source units in train before the gate) | 10-20 min, under 3 GB parquet on F: | S3 did 0.2 s per song |
| Fit 12 binary and 9 multiclass HGB models (largest about 2M drum-hit rows × about 60 features) | about 1-3 h, RAM under 8 GB | If any model passes 45 min, subsample units per song to 50% for that model and record it |
| Dev tuning (9 tau values × 2 × 2 settings per cell on 59 songs) | about 15 min | |
| Locked scoring (152 songs, 3 methods, hop and direct) | about 10 min | S7c: 75 s for 185 songs with 2 methods |

## 12. Open points for the boss (none block S7d)

1. **AC-S10 range rule** (section 8.3): the literal reading cannot be met, so the non-inferiority margin of -0.10 needs confirming by the boss or Aaron. Until it is confirmed, S7d reports the raw rates as well.
2. **Gate on training data:** train uses gate-v3 and the frozen sets use gate-v2 (R33 left them frozen). The recommendation is to keep this as it is and record it.
3. **Keys:** 17 dev and 17 locked songs and about 150 train songs. The cell will be decided but has wide intervals. A "STRUM stays" result for keys should be read as underpowered.
4. **T18 input shift:** T18 will reduce *generated* Expert charts, not human ones. This design and AC-S10 measure on human Expert charts only. T18a and T20 must check the shift.
