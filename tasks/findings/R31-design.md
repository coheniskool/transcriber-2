# R31 design: guitar and bass lane models (2026-12-11)

Branch `wave8/r31-design`. **Design only.** No GPU, no downloads, no builds, no nightq. One read-only CPU diagnostic ran on the 7 R6 Set 1 dev songs (R25 rep1 outputs, stems arm). No locked-set song was opened beyond R15's published aggregates. Script and raw output: `tasks/findings/R31-design/diag.py`, `diag-guitar.txt` and `diag-bass.txt`.

## 0. Summary

1. **What assigns lanes now.** STRUM's hybrid backend. CRNN onsets plus basic-pitch pitches go to a pitch-to-fret mapper. **Guitar** uses STRUM's learned MLP (`fret_mapper_v4.pt`, 95 features) with Viterbi smoothing. **Bass never uses it**: `harmonic_collapse=True` skips the learned path, so bass uses the rule `PitchToFretMapper`, five equal-width pitch bins over the song's p5 to p95 range. Our adapter drops the pitch (`Note.pitch` is None on hybrid), so no t2 code can fix lanes after the fact.
2. **Why it is near chance. Bass is a register (anchor) error.** Lane accuracy is 0.14 on dev, *below* a lane-shuffled null of 0.16. A single per-song lane shift lifts it to 0.39, and the shift that does it is +2 on 4 of 7 songs. On 2 of the 7 songs bass predicts green for 61% of notes while the chart sits on R and Y. **Guitar is a contour-compression error.** It is above the null (0.50 against 0.35), but the predictions bunch low: orange gets 1 to 7% of predictions against 2 to 19% in the charts, and the rank correlation with chart lanes is only 0.41. The v4 features are absolute (root pitch / 127, pitch-class histogram) with ±2 onsets of context, so nothing in them tells the model where in its range the song or section sits.
3. **The metric hides part of this.** R15's lane accuracy pairs same-lane notes first, which inflates it on dense or chordal parts. R15 gave a chance level only for direction, not for lane accuracy. The shuffled null on dev is 0.35 for guitar, not 0.20.
4. **Labels we already have, all local:** about 3,300 train/val songs per part with real instrument stems and Expert charts. About 190 train/val songs also carry RB3 **pro guitar and pro bass** tracks, which give the exact pitch next to the 5-fret lanes from the same charter. Up to 57 songs have charts by two or more charters (a ceiling for inter-charter agreement).
5. **Recommendation (section 4):** run a CPU-only Stage 0 first: fix the chance level, measure the ceiling, and run the pro-track oracle. Then, if Stage 0 says lanes are learnable: Stage 1, a rank (quantile) mapper with an octave fold for bass, and Stage 2, retrain STRUM's MLP + Viterbi (MIT code) on our library with song- and section-relative features, guitar and bass separately. Total GPU for Stages 0 to 3 is under 2 hours. A sequence model (Stage 4, about 15 to 20 GPU-hours) only after a go from Aaron. An adopted end-to-end chart model is a probe at most.
6. **Seven questions for Aaron** (section 8) must be answered before any GPU work.

## 1. Diagnosis

### 1.1 Code path (`engine/t2/transcribe/strum_guitar.py`, `vendor/strum/src/inference/guitar_hybrid_v2.py`)

| Step | Guitar | Bass |
|---|---|---|
| Onsets | STRUM V2 onset CRNN | same |
| Pitches | basic-pitch, snapped to onsets within 75 ms | same, with the bass MIDI range and octave-harmonic collapse |
| Pitch to lane | `_learned_fret_mapping`: MLP v4 (5 sigmoids) then `viterbi_decode` (fixed transition weights from env defaults). We load the real decoder from below the shim (`_install_viterbi`, T11) | `PitchToFretMapper` rule: `round(4 * (p - p5) / (p95 - p5))`, at least a 15-semitone range, a soft per-pitch cache with a 32-call TTL, reset after a 1.5 s gap. The learned path is skipped because `harmonic_collapse` is set |
| What we keep | lane, onset, sustain flag; `pitch=None` (hybrid) | same |

v4 features (`vendor/strum/scripts/build_mapper_dataset.py`): 19 per onset (a 12-bin pitch-class histogram, number of pitches, root/127, span, amplitude, duration, power-chord flag, chord flag) times 5 (±2 onsets). Nothing locates the onset within the song's or section's own range. Pitch class says almost nothing about lane. STRUM trained it on its own corpus with a 90/10 split by song; its lane quality was never published (README: lane-agnostic onset F1 only).

The rule mapper's end bins (green, orange) are half-width and use p5 and p95 of the *whole song*. A bass line that sits on its roots puts most notes in the bottom bin, which is green. Charters centre roots on R or Y.

The R18b merge has no pitch-to-lane mapping (`overrides/follow/merge.py` line 16: "Gap"). A matched tab note keeps the detector's lane or gets None. A mapper built here closes that gap too.

### 1.2 Numbers

R15 locked aggregates (published, not re-opened): guitar lane accuracy 0.388 / 0.428 (release / summed), bass 0.174 / 0.204. Per-lane F1 for orange is 0.03 to 0.07 on guitar and 0.05 to 0.07 on bass. Bass direction is 0.685 against a chance of 0.617.

Dev diagnostic (7 songs, chart stems as input, offset searched ±150 ms, ±50 ms pairs; means of per-song values):

| | Two-stage lane acc (R15 metric) | Shuffled-lane null (20 draws) | One-stage lane acc | Best constant shift | Spearman (lanes) |
|---|---|---|---|---|---|
| Guitar | 0.499 | 0.350 | 0.329 | 0.348 (shift 0 on 3 of 7) | 0.408 |
| Bass | 0.139 | 0.160 | 0.138 | **0.390** (+2 on 4 of 7, ±1 or -2 on 3) | 0.254 |

- Guitar confusion (one-stage): a monotone diagonal that is pushed toward green. Reference orange is predicted orange on 64 of 583 notes. Reference blue is mostly predicted Y or B. The order is roughly right but compressed.
- Bass: the per-song register offset flips sign between songs (Bon Jovi wants -2, Blink-182 wants +2). No global shift fixes it, so it is a per-song anchor problem. Predicted note counts are 1.3 to 2.5 times the reference (an onset problem, out of R31's scope; it hurts lane F1, not lane accuracy). Two of the 7 songs have 20 to 22% **open** notes, which STRUM never emits.
- Seven songs from four or five charters is a small sample. The direction of the finding is clear; the sizes are rough.

### 1.3 What labels exist

| Source | What it gives | Size (train/val, gate not yet applied) | Notes |
|---|---|---|---|
| Library Expert charts + instrument stems | onset and lane set (chord, open, HOPO) per note | guitar ~3,630 songs in Tiers 1-2 (1,796 Tier 1), bass ~3,640 (1,788 Tier 1; `rhythm` counted as bass audio per S3) | `ch-index` split is artist-disjoint (T4b). Dev songs came from train/val, so they and their artists must be removed from training |
| RB3 pro guitar / pro bass tracks | **exact pitch** (string and fret) for each 5-fret note from the same official charter | 190 / 189 songs | Oracle for the pitch-to-lane mapping, with no audio pitch error |
| Songs with 2+ charters | the same song charted twice | up to 57 song keys (145 with 2+ rows) | Ceiling for absolute lane agreement. Test-split songs must be excluded |
| S3 `features.parquet` | per-chart lane shares, jump size, repeat rate, chord shapes | 3,336 guitar and 3,207 bass Expert train/val rows | Priors for a quantile mapper. Library bass Expert shares are G .23, R .23, Y .24, B .20, O .12, open .004. `aud_contour_agreement` stays **DO NOT MINE** (S3 ruling) |
| User tabs/MIDI (R18b) | pitch | per song, at run time | A consumer of the mapper, not training data |

## 2. Options (ranked)

Rank = expected gain per cost and risk, with licences checked under the prefer-existing-repos rule.

| Rank | Option | Adopt | Inputs, labels | Cost | Expected gain (dev, two-stage) | Main risk |
|---|---|---|---|---|---|---|
| **0** | **Metric fix + ceiling + oracle** (precondition) | none needed | charts only; pro tracks for the oracle | S+S, CPU | none directly; decides whether anything below is worth doing | ceiling low, so the stop rule fires (that is a useful answer) |
| **1** | **Rank/quantile mapper**: lane = quantile of the onset's pitch within a sliding window (about 8 s or one section), with cut points from the part's library lane shares. Bass: fold octaves to the window median ±6 semitones first. Chords: the shape keeps adjacent lanes (as now) | STRUM's power-chord rules (MIT) | basic-pitch pitches (needs the pitch probe, R31c) | S, CPU plus <0.2 GPU-h (STRUM re-run on dev via nightq) | bass 0.14 to 0.30-0.40 (best-shift evidence says 0.39 is reachable by anchoring alone); guitar +0.03 to 0.08 (de-compresses orange) | windows cut across section changes; open notes still missing |
| **2** | **Retrain the MLP + Viterbi** on our library, guitar and bass separately, adding relative features: the pitch's percentile in ±8 s, pitch minus the window median, the interval to the previous onset, an octave-folded root, section position. Train on chart onsets matched to basic-pitch onsets (STRUM's recipe) with an `open` output for bass | **STRUM `build_mapper_dataset.py`, `train_fret_mapper.py`, `viterbi_fret_decode.py` (MIT)**, copied into `engine/t2/lanes/` with attribution; `vendor/` is not touched. basic-pitch (Apache-2.0, already a dependency) | ~1,600 to 3,300 songs per part; labels = chart lane sets | M, CPU ~3 to 5 h wall (basic-pitch on 6 workers, nightq) + training on CPU or <1 GPU-h | guitar +0.05 to 0.15 over Stage 1; bass +0.05 to 0.10 over Stage 1 | label noise (ungated charts, charter style); train/inference onset mismatch |
| 3 | **Sequence model on the stem**: CQT or basic-pitch posteriorgram around each onset, then a BiGRU or small transformer over the onset sequence (sees whole phrases), lane-set output, then Viterbi | design new; DDC-style step selection (MIT) as the pattern | same labels; features ~3 MB per song per part (fp16 CQT) | L; 3 to 5 training runs of ~3 GPU-h each = 10 to 20 GPU-h (local GPU via nightq; Kaggle if Aaron allows uploading stem-derived features) | unknown; plausibly guitar 0.6+ two-stage if the ceiling allows | cost; overfitting to charter style; needs its own design pass |
| 4 | **Adopt an end-to-end chart model for lanes only**, keeping STRUM's onsets | **tab-hero** (HF `MattGroho/tab-hero`, MIT; trained on "a dataset of Clone Hero charts", unnamed). **audio2chart** (`3podi/audio2chart`): no licence file found, so **copy nothing**. MuScriptor-encoder head (SPEC 10.9; weights CC BY-NC, fine for personal use, but it is a new design) | mel of the stem; whole chart out | S probe after a download (needs Aaron's OK) | unknown; neither publishes lane accuracy (audio2chart reports token accuracy 0.76, likely teacher-forced, not comparable) | **leakage**: the training charts are unknown and may include locked songs, so a locked score could not be trusted |
| 5 | Per-song style transfer (fit the mapping to a reference chart of the same song at another difficulty) | none | needs a reference chart, so it does not help the default path | S | only where a chart exists | narrow use; deferred |

**Not recommended:** tuning Viterbi weights or the rule mapper's bins on the existing features. The dev confusion shows the inputs lack the information, not the decoder.

## 3. Evaluation design

**Isolate lanes.** Every comparison keeps STRUM's onsets fixed and swaps only the lane pass. The same `analysis.json` notes are relabelled, so onset F1 cannot move and lane differences are paired per song. The lane pass becomes `t2.lanes` with backends `strum` (now), `quantile` and `mlp`; the backend goes in settings and the cache key (adapter version bump).

**Metrics** (added to `a2_metrics.five_fret_metrics`; the R15 metric stays for continuity):
- lane accuracy, two-stage (R15), **and its shuffled-lane null** (lanes permuted within the song, 20 seeded draws, so marginals are kept). The headline is the **lift**: accuracy minus null;
- one-stage lane accuracy (pairs chosen lane-blind) and within-±1-lane accuracy;
- best-constant-shift accuracy (how much error is the anchor) and Spearman of lanes on pairs;
- direction agreement with its chance (as now), chord agreement, per-lane F1, and the L1 distance between predicted and reference lane shares;
- open-note recall for bass.

**Intervals:** song-level bootstrap with 2,000 resamples, 95% (as R15), on the **paired difference** against the `strum` backend. MDE per R25: 2.8 × paired SD / √n. With an assumed paired SD of 0.08: about 0.05 on guitar dev (21 songs) and 0.055 on bass dev (17). R25 shows the pipeline is deterministic (noise floor 0), so the noise is song sampling only.

**Splits** (honours R13's locked-set rules):

| Use | Set | Rule |
|---|---|---|
| Train | library `train` split, Tier 1 (+ Tier 2 if Q3 says so) | drop every dev song and every dev artist (any benchmark); the test split is already artist-disjoint |
| Model selection, thresholds, window sizes | library `val` split, gate-v2 passed subset | all tuning happens here (hundreds of songs, not 21) |
| Confirmation | R13 dev (guitar 21, bass 17) | the pre-registered go rule is read here; no tuning after reading it |
| Final | R13 locked (guitar 18, bass 22), **one run**, rule written before | only if Aaron allows a second locked use (Q2); nothing is tuned on it; reported as `prior_locked_runs_on_set` 1 |
| Ceiling / oracle | multi-charter songs and pro tracks, train/val only | never test-split songs |

## 4. Recommendation and staged build plan

**Recommended path: Stage 0, then 1, then 2.** Stage 3 (a locked run) and Stage 4 (the sequence model) each need an explicit go. R31 is the SPEC 10.9 "replacement lane model" question brought forward from Checkpoint 3. It replaces STRUM's *lanes* only; STRUM's onsets, chords-per-onset and sustains stay.

| Row | Task | Model / effort | Size | Compute | Depends on |
|---|---|---|---|---|---|
| R31a | Lane metrics: shuffled-lane null, one-stage, within-1, best-shift, Spearman, lane-share L1, open recall in `a2_metrics` and the eval report. Mutation tests: lane permutation keeps the lift near 0; a constant shift lowers absolute accuracy but not Spearman or direction. Re-score R15's stored outputs **aggregate-only** for the new null (scoring only, no tuning) | Sonnet 5.5 / medium | S | CPU | none |
| R31b | Ceiling and oracle: (1) inter-charter agreement (two-stage, one-stage, direction) on the non-test multi-charter songs, aligned by chart time after tempo-map conversion; (2) pro-track oracle on ~190 train/val songs: exact pitch to lane with the current rule mapper, the Stage 1 quantile mapper, and a 5-fold-by-artist logistic baseline. Report what share of the gap is the mapping and what share is audio pitch error | Sonnet 5.5 / medium | S | CPU | R31a |
| **Gate 0** | Boss + Aaron read R31b against the stop rule (section 6) | | | | R31b |
| R31c | Pitch probe and lane pass: capture basic-pitch buckets per STRUM onset (extend `strum_probe`; no `vendor/` edits); write `Note.pitch` (lowest) and a pitch set; new `t2.lanes` with backend `strum`; adapter version bump; unit tests | Sonnet 5.5 / medium | S-M | <0.2 GPU-h (re-run dev via nightq) | Gate 0 |
| R31d | Quantile mapper + bass octave fold (+ open-note rule only if Q5 says so); choose window and cut points on **val**; confirm on dev | Sonnet 5.5 / medium | S | CPU + val/dev STRUM runs via nightq (~1 GPU-h for ~150 val songs) | R31c |
| R31e | Dataset build: port STRUM's `build_mapper_dataset` (MIT, attributed) to `engine/t2/lanes/dataset.py`, add relative features and an open label, run on train/val stems through nightq (CPU lane), npz cache on `F:\transcriber-2\lanes\`; manifest with the exclusion list hashed | Sonnet 5.5 / medium | M | CPU ~3-5 h wall | R31c |
| R31f | Train MLP + Viterbi per part; select on val (Viterbi weights included); dev confirmation with the paired bootstrap | Sonnet 5.5 / medium | S-M | ≤1 GPU-h or CPU | R31e, R31d (baseline) |
| R31g | Locked confirmation: one run per part, decision rule written first; report | Haiku 5.5 / low run, Sonnet 5.5 / medium report | S | ~0.3 GPU-h | R31f + Aaron Q2 |
| R31h | (optional) Sequence-model design (Opus) then build (Sonnet) | Opus 5.5 / high + Sonnet | L | 10-20 GPU-h | Aaron go after R31f |

GPU budget for R31a to R31g: **about 2.5 GPU-hours, all local through nightq**, well inside one night and far under Kaggle's 30 h a week (Kaggle is not needed). R31h would use 10 to 20 GPU-h, which fits local nightq over 2 or 3 nights, or about half to two-thirds of one Kaggle week.

## 5. Expected gain (honest ranges, dev two-stage lane accuracy)

| | Now | After Stage 1 | After Stage 2 | Basis |
|---|---|---|---|---|
| Bass | 0.14 (null 0.16) | 0.30 to 0.40 | 0.35 to 0.50 | best-shift 0.39 on dev; the library lane shares are flat, so anchoring is most of the gap |
| Guitar | 0.50 (null 0.35) | 0.53 to 0.58 | 0.55 to 0.65 | compression and orange under-use; the ceiling is unknown until R31b |

These are guesses tied to 7 dev songs. R31b replaces them with a measured ceiling.

## 6. Stop / no-go rules (written before any result)

- **Gate 0 (after R31b): stop model work** if either (a) inter-charter two-stage lane accuracy is below 0.60, or its lift over the shuffled null is below 0.15 (charters disagree too much for absolute lanes to be a target), or (b) the pro-track oracle's best mapper lift is under 0.10 for that part (exact pitch does not predict lanes). In that case R31 ends with: lanes headlined by direction, Spearman and best-shift accuracy instead of absolute accuracy; the Stage 1 mapper is built only if it raises direction or Spearman on val.
- **Go to Stage 2** only if Stage 1's dev paired lift over `strum` has a 95% CI lower bound above 0, *or* the oracle shows the mapping (not pitch) is the bottleneck.
- **Ship a stage** (make it the default backend) only if, on dev, the paired gain in lift over null is at least the MDE (about 0.05) with a CI lower bound above 0, and direction agreement does not fall by more than 0.02.
- **Stop R31 overall** if Stage 2 does not beat Stage 1 on val by at least 0.03 lift. Then R31h is not proposed, and SPEC 10.9 goes back to Checkpoint 3 with these numbers.
- **Hard cap:** 3 GPU-hours and 6 Sonnet build tasks for R31a to R31g. Anything more goes back to Aaron.

## 7. Risks

- **Label noise and charter style.** Ungated train charts include bad and other-song charts (T4b). Use `match_pass` rows only and weight Tier 1 higher. Validation is gate-v2 only.
- **Leakage.** STRUM's v4 mapper trained on GH, RB and C3 charts that overlap our library. Our retrain is cleaner (artist-disjoint). Option 4 (tab-hero) cannot be screened.
- **Onset mismatch.** Training on chart-matched basic-pitch onsets, then running on CRNN onsets. Mitigation: evaluate with CRNN onsets on val, the same as at inference.
- **Bass audio.** For ~1,590 Tier 1 songs the bass audio is the `rhythm` stem (S3: 93% verified). Filter on `aud_stem_source` or use own `bass` stems first.
- **Dev contamination.** Dev songs came from train/val, so the exclusion list must be applied before any feature is cached (R31e manifest hash).
- **Locked reuse.** A second locked run per part weakens the set's independence (Q2).
- **Metric drift.** The new lift metric changes what the headline means. Keep the R15 number next to it in every report.

## 8. Questions Aaron must answer before any GPU build

1. **Target:** is the goal *absolute* lane agreement with community charts, or *playable lanes that follow the music* (direction, relative shape)? This picks the headline metric and which half of the Gate 0 rule binds.
2. **Locked set:** may R31g spend one more locked run per part (guitar 18, bass 22) on the final lane model, or should the locked check wait for a Checkpoint 3 bundle?
3. **Training data:** may R31e train on the local library's train split (and select on val), excluding dev songs and artists? Tier 1 only, or Tier 1 + Tier 2?
4. **GPU budget and place:** is a cap of 3 GPU-hours on the local GPU via nightq for R31a to R31g acceptable? For the optional R31h (10 to 20 GPU-h): local only, or may stem-derived features go to a private Kaggle dataset?
5. **Bass open notes:** should the lane pass emit open notes? STRUM never does. Two of 7 dev bass charts are 20 to 22% open, but the library average is 0.4%.
6. **External models:** may we download and probe tab-hero (MIT, training data unknown, so it cannot be used on locked)? audio2chart is excluded either way (no licence).
7. **Scope:** R31 brings SPEC 10.9 (replace STRUM's lane model) forward from Checkpoint 3 for lanes only, keeping STRUM's onsets. Agreed?

## Sources

- STRUM vendored code (MIT): `vendor/strum/src/inference/guitar_hybrid_v2.py`, `vendor/strum/scripts/{build_mapper_dataset,train_fret_mapper,viterbi_fret_decode}.py`.
- [audio2chart paper (arXiv 2511.03337)](https://arxiv.org/html/2511.03337v1); [audio2chart repo](https://github.com/3podi/audio2chart) (no licence found 2026-12-11).
- [tab-hero model card (MIT)](https://huggingface.co/MattGroho/tab-hero/blob/main/README.md).
