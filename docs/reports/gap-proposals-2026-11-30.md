# Proposals for the eight follow-on gaps (2026-11-30)

Follows `docs/reports/design-review-2026-11-30.md` and plan v4. Research: three agents (game conventions, evaluation methods, local code survey). Nothing was built or run. Confidence: **H** primary source or code read, **M** secondary or reasoned, **L** inference.

Main source caveat: the C3/RBN authoring docs (`docs.c3universe.com/rbndocs`) were unreachable (expired certificate), so every RBN rule below is from search summaries (M). TheNathannator's GuitarGame_ChartFormats, the YARG wiki, scan-chart's source and the CHOpt README were read (H).

## What already exists (local code, H)

- **STRUM already writes gameplay structure**, in `vendor/strum/scripts/chart_enhancer.py`, run as pipeline step 7: star power as the 8 densest 8-beat windows (`num_sp_phrases=8`), drum fills as notes 120–124 "2 beats before each SP section ends" (L792), and sections from a librosa self-similarity heuristic (Intro/Verse/Chorus/Bridge/Outro). An outside agent reported "STRUM does not generate SP"; the code says otherwise.
- **engine/t2** carries sections (T13b) and has schema slots for `STAR_POWER` and `FILL` spans, but nothing produces them and `chart_ref.py` does not read them.
- **Confidence:** every STRUM adapter (drums, guitar/bass, keys, vocals) sets per-note confidence to `None` ("STRUM exposes no per-hit probability"). Real review spans exist only for tempo disagreement, keys absent, and override mismatch.
- **Vocals:** the adapter outputs pitch 36–84, slides, pitchless notes, per-syllable lyrics with times, phrases and harmonies. The chart reader does not parse vocals; no vocal scoring exists.
- **Keys:** v1 piano model (default) or basic-pitch, folded to 5 lanes by STRUM's `lane_of`. No keys-chart scoring.
- **Sustains:** adapters emit offsets, but the guitar/bass hybrid backend writes a 100 ms placeholder unless basic-pitch heard ≥400 ms. `chart_ref.py` parses sustains (shorter than 1/16 treated as none). The bench uses onsets only.
- **Regression baseline:** SPEC promises "keep last good result, fail on a drop"; no code implements it.
- **Metric tests:** self, shift and shuffle controls exist in unit tests with synthetic fixtures; no dose-response or invariance tests.
- **Moonscraper / chart diff:** none.

## G1. Star power, sections, drum fills

**Findings**
- Encoding (H): SP = note 116 (.mid) / `S 2 len` (.chart); fills = 120–124 (.mid) / `S 64 len`; BRE = `[coda]` plus 120–124; sections = `[section Name]` on EVENTS; `[end]` event.
- Gain (H, YARG wiki): a phrase gives 25% of the meter; activation needs 50%. On drums, SP activates only by hitting the note at the end of a fill.
- RBN heuristics (M): about 1 phrase per 10 measures of 4/4; fills about 1 measure long, about every 4 bars of gameplay, ending on their last hit; no fill over a roll or solo, before a long rest, or touching an SP phrase.
- scan-chart floor (H): `noStarPower` (track >50 note groups and >60 s with no SP), `emptyStarPower`, `noDrumActivationLanes`, `noSections`.
- **STRUM's fill rule conflicts with the convention (M-H):** it places fills *inside* the last 2 beats of each SP phrase. Fills belong in gaps *after* the player has ≥50% meter, not on top of a phrase. Its SP is "densest windows", which tends to put SP on the hardest passages and clusters near choruses.

**Proposal**
1. Replace STRUM's enhancer output with our own `gameplay` stage (T17f) that keeps STRUM's section detector as one input:
   - **SP:** count, length and spacing targets mined from Tier 1 (new S4c prior: phrases per minute, length in beats, gap distribution, share starting on a downbeat, share overlapping a sustain end), per instrument. Place by dynamic programming over phrase-boundary candidates (bar lines and section starts) to hit those targets, preferring phrases that end on a sustain on guitar/bass (whammy value).
   - **Fills (drums):** after the meter could reach 50% (two phrases), place a 1-measure fill in the next gap that has no SP phrase, roll or solo, ending on a strong-beat hit; spacing from the mined Tier 1 prior.
   - **Sections:** use `analysis.json` sections; name with CH free text; minimum section length from the Tier 1 prior.
   - **BRE:** off by default (rare and stylistic).
2. Evaluate: scan-chart zero errors on these checks; SP/fill/section statistics inside the Tier 1 10th–90th percentile; CHOpt runs and reports a path. Also compare SP placement with the human chart (share of human phrases overlapped) as a diagnostic only; SP placement is taste, so no accuracy gate.

## G2. Review-flag calibration

**Findings (method M-H):** treat flags as a span detector. Recommended at ~10 songs:
- span-level flag precision, recall, flag rate, and **lift = precision / base error rate** (lift 1 = random);
- an **error-capture curve** (errors found vs share of song reviewed), the review-effort view;
- PR-AUC of span confidence vs error;
- threshold chosen leave-one-song-out; bootstrap by song, never by span.
ECE and reliability diagrams need far more data (skip). Sources: Geifman and El-Yaniv 2017 (arXiv 1705.08500), Guo et al. 2017 (1706.04599), WMT word-level QE (MCC).

**Blocking fact (H):** STRUM gives no per-note confidence, so today flags can only come from tempo, keys and override checks.

**Proposal**
1. A span confidence score from signals we already have, combined by a small logistic model fitted on the dev set: separated-stem energy and its drop-outs, agreement between two detector backends (STRUM hybrid vs basic-pitch for guitar/bass/keys; STRUM drums vs onset strength), tempo disagreement, onset density outliers vs priors, and distance from STRUM's training envelope.
2. Optionally (needs your OK, question 3): a small patch to vendored STRUM to return the per-note probabilities its models already compute.
3. "Error" is defined against the gate-passed human chart on the dev set (missed, extra, wrong-lane notes in 2-bar spans), fixed before looking at flags. T20e later checks against Aaron's real edits.
4. Gate for flags to ship: lift ≥1.5 at the shipped threshold, with the bootstrap interval above 1. Otherwise flags are shown as "experimental".

## G3. Draft usefulness (time saved in Moonscraper)

**Findings (M):** MT post-editing practice: time-to-edit plus an HTER-style edit distance (edits ÷ final notes), and a productivity ratio (from-scratch time ÷ post-edit time). Time and edit distance correlate only moderately. One person and a few songs supports only descriptive, per-song conclusions; the main threats are song difficulty and learning/order effects. No published study for rhythm-game charting was found.

**Proposal**
- **Design:** 2 matched pairs of songs (4 songs, plus 1 unscored warm-up), matched on tempo, density and genre. In each pair, one song is post-edited from our draft and the other charted from scratch, counterbalanced (pair 1 AB, pair 2 BA). Same instrument for all (your choice, question 1), Expert only, a 60–90 s span per song to bound your time.
- **Measurement:** a stopwatch log you fill in (start/stop, breaks excluded); we save the draft and your finished chart and compute HTER-style edits by type (added, deleted, moved, re-laned, sustain changed) with a new `t2 chart diff`. A quality check: the finished charts are rated blind on the R9 rubric a week later.
- **Report:** per-pair time ratio and edit rate, stated as "consistent in this sample" or not; no significance claim. This replaces the single-span "from scratch" comparison in AC15, which was confounded by doing the same song twice.
- `t2 chart diff` also feeds flag scoring (G2) against real edits.

## G4. Vocals evaluation

**Findings**
- Scoring in-game (H, YARG wiki): pitch window on Expert is ±0.8 semitone (perfect ±0.48); Easy 1.7. Whether CH scores vocals at all is unverified (L).
- Methods (H): `mir_eval.transcription` note F1 with onset 50 ms, pitch 50 cents, offset max(50 ms, 20%); Molina et al. 2014's COnPOff / COnP / COn map onto it; frame-level raw pitch accuracy as a diagnostic. Lyrics alignment (M): mean absolute word-onset error and share within 0.3 s.

**Proposal**
- Extend `chart_ref.py` to read PART VOCALS (notes, lyric events with markup, phrases 105/106, pitchless `#`/`^`).
- Metrics: **COnP** at ±50 ms and ±1 semitone (human charts are semitone-quantised, so 50 cents is too tight to mean anything), an **octave-folded** variant, **COn** at ±100 ms (the STRUM comparison), pitchless-note agreement, phrase-boundary F1 (±250 ms), and word-onset error / share within 0.3 s. Raw pitch accuracy only as a diagnostic.
- Truth vetting: vocal charts get gate checks too (phrase markers present, pitches in 36–84).

## G5. Sustains

**Findings:** mir_eval's 20% offset rule penalises charting convention (trimmed, quantised sustains) (M). Conventions (H, scan-chart): sustain ≥100 ms (`babySustain`), ≥40 ms gap before the next note (`badSustainGap`), notes ≤15 ms apart are `brokenNote`. CH drops sustains under 1/12 of a step.

**Proposal**
1. **Sustain-vs-tap F1** on matched notes (the main charting decision).
2. For notes both charts sustain: **canonicalise both** (same cut-off and gap rules), then compare length in beats, within ±1 grid step (1/16), and report IoU of the sustain intervals.
3. Fix the generator side: the 100 ms placeholder in the hybrid backend means sustain decisions are mostly not being made today; a sustain decision from stem energy decay (note held vs released) is a candidate detector, measured by (1).
4. Not folded into the onset F1 headline.

## G6. Keys and vocals in the bench

**Proposal (follows from G4 and the survey):**
- Keys: score the 5-lane PART KEYS chart with the guitar metric set (onset, lane, fret direction, chord agreement, sustains). Pro keys (pitched) uses the existing `piano_stem.note_scores` path. Gate truth: only songs whose chart has a keys part and whose audio has a keys stem (most songs have none; report counts).
- Vocals: G4's metrics. Both arms (summed stems, real releases) as for other instruments.
- Expect small n for keys (few charted keys parts); report as blocked when fewer than 8 songs pass.

## G7. Testing the metrics

**Findings (H as practice; ChartGenEval arXiv 2607.12857 is the model):** dose-controlled perturbations with expectations written first; assert monotonicity, magnitude and invariance in CI.

**Proposal:** one `tests/unit/test_metric_mutations.py` suite on real gate-passed charts (as local fixtures listed in the gitignored manifest) plus synthetic ones:

| Perturbation | Doses | Expectation |
|---|---|---|
| Global shift | 15, 30, 60, 100, 150 ms | flat inside tolerance, cliff just past it (fixed-offset score); searched score flat throughout (shows the search hides shifts) |
| Drift (linear) | 0.5, 1, 2% | fixed-offset score falls with dose; windowed sync check flags it |
| Gaussian jitter | σ 10, 20, 50 ms | monotone decline; ±25 ms score falls first |
| Delete k% | 5, 10, 25% | recall ≈ 1−k (±0.02), precision unchanged |
| Insert k% | 5, 10, 25% | precision ≈ 1/(1+k), recall unchanged |
| Lane swap k% | 5, 25% | lane metrics fall about k, onset F1 unchanged |
| Octave shift (vocals) | 1 octave | COnP falls, octave-folded unchanged |
| Sustain trim | to 0 | sustain-vs-tap F1 falls, onset unchanged |
| Identity, empty, other song | | 1.0; 0 without crashing; near the shuffled floor |
| Invariances | note order, `.chart` vs `.mid` of same chart, leading silence trimmed | unchanged |

Monotonicity is asserted as non-increasing across doses; magnitudes within the stated tolerance.

## G8. Regression tolerance

**Findings (M, reasoned rule; methods H):** paired bootstrap or sign-flip permutation over songs (Berg-Kirkpatrick et al. 2012; Dror et al. 2018); with n=5 a 0.05 sign-flip result is impossible, with n=10 it is possible. Minimum detectable effect ≈ 2.8 × SD(paired diff) / √n, so about 2–4 F1 points at n=10–20.

**Proposal (concrete rule):**
1. **Noise floor:** 5 repeat runs of the unchanged pipeline on the dev set (seeds fixed, deterministic flags on), redone when drivers, models or hardware change.
2. **Regression** only if all three: the paired-bootstrap 95% interval of the mean change is entirely below 0; the mean drop exceeds max(2 × noise floor, 1 point); and at least 70% of songs move the same way.
3. Between the noise floor and the MDE: "inconclusive", logged with per-song differences, never "no change".
4. The baseline file stores per-song scores, commit and provenance; it updates only on an explicit `--accept-baseline`.

## Questions for Aaron (one batch)

1. **Which instruments do you actually play, and in which game (Clone Hero or YARG)?** This sets the priority order for G1–G6 and the instrument for the draft trial. It also decides vocals: if you play vocals in YARG, its ±0.8 semitone Expert window becomes our tolerance; if you never play vocals, vocals evaluation can drop to "report only". *Recommendation: drums and guitar first, vocals report-only unless you play them.*
2. **Star power and fills:** OK to replace STRUM's star power and fill placement with our own rule-based placement driven by Tier 1 statistics (STRUM's sections kept as an input)? *Recommended: yes. STRUM's fills sit on top of SP phrases, which is against convention.* Big Rock Endings off by default?
3. **Confidence from STRUM:** may we patch the vendored STRUM (kept as a small, documented patch file, like the viterbi fix) to return the per-note probabilities its models compute? This breaks "STRUM vendored unmodified". *Recommended: first build flags from signals we already have (no patch); patch only if lift stays under 1.5.*
4. **Your time for the draft trial:** 5 songs (1 warm-up, 2 matched pairs), a 60–90 s span each, about 2–4 hours in total, plus a blind re-rating a week later. Acceptable, or cut to 1 pair? *Recommended: 2 pairs.*
5. **Compute and dependencies:** (a) the noise floor needs 5 repeat runs of the dev-set bench, roughly 6–10 GPU hours, run overnight; (b) scan-chart is an MIT npm package (Node is already present via StemKit), added as a dev dependency and called from Python. OK to both? *Recommended: yes to both.*

## After the answers

1. Amend `SPEC.md` (A2): F3.2 gameplay stage, F3.4 vocals/keys/sustain metrics, §5 metric-mutation suite and regression rule, AC15 redesigned (matched pairs).
2. Add the tasks to `tasks/plan.md` and `todo.md`: a confidence design and implementation pair, `t2 chart diff`, the vocals/keys readers and metrics (into R4/R5), the gameplay stage replacing T17f's current text, the metric mutation suite (into R5), and the noise-floor + baseline task (with T20b).
