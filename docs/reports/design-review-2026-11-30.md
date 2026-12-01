# Testing and design review: gaps, flaws, improvements (2026-11-30)

Scope: `SPEC.md` §3-§5, `SPEC-chart-style.md`, `tasks/plan.md`, `tasks/plan-checkpoint2-followups.md` (draft, same day), findings T4b, T10c, T10d, T11, T13d, T15, plus outside research (papers, tools, community, last 90 days).
Nothing was run or changed. Confidence: **H** = checked in the repo or a primary source; **M** = good evidence but not verified; **L** = inference or a single weak source.

The Checkpoint 2 follow-ups draft already fixes much of what is wrong (drum input guard, two-arm drum rerun, chart-quality gate, STRUM leakage screen, tempo options, a feel rating of community charts). This review gives that draft credit and focuses on what it still leaves open.

## 1. Already found and planned (agree, no change)

| Issue | Where it is handled | Conf. |
|---|---|---|
| T10d and Kings and Queens scored drums on a drumless `song.*` | Follow-ups A, input guard A1 | H |
| Chart used as truth without vetting | Follow-ups B (gate B3, mutation tests) | H |
| STRUM trained on the same community sources | Follow-ups B-leak | H |
| Tempo octave errors, constant-grid drift | Follow-ups D1-D6 | H |
| Lane F1, per-lane F1 and edge-of-window offsets to be reported for drums | Follow-ups A "Report" | H |

## 2. Gaps still open, by priority

### P1. The offset search makes every accuracy number optimistic (H)
`onset_f1.search_offset` picks the shift (±200 ms, 10 ms steps) that maximises F1 on the very notes being scored. That is a free parameter fitted to the test data: it lifts weak results most, and a best offset at the window edge (Blink-182, T10d) means the search, not the detector, set the score. STRUM's paper uses the same method and never reports the unsearched number (arXiv:2605.12135, H).
**Fix:** estimate the offset once per song from something independent of the detector under test (reference-chart alignment from `overrides/align.py`, or a different stem), then score at that fixed offset. Report F1 at 0 ms, at the independent offset and at the searched offset side by side. Follow-ups A only flags the edge, which is not enough.

### P1. Test inputs are not the product's inputs (H)
T11 and the planned drum rerun score summed chart stems. The product takes YouTube rips and mastered releases (F2.4): those carry mastering, reverb tails, lossy codecs and different mixes. Follow-ups A lists this as a "limit" with an optional owned-audio arm.
**Fix:** make a real-release arm mandatory in the T20/AC9 headline (owned FLAC or the YouTube path through T14), at least 5 songs, aligned to the chart with T15's aligner. The summed-stem arm stays as the upper bound.

### P1. No evaluation of generated charts by a person (H for the gap; H that no paper has done it)
AC8 and the Checkpoint 3 playtest check that a chart loads and "feels right" on 3 songs. Follow-ups B3.7 rates *community* charts, not ours. None of the published systems (STRUM, ChartGenEval, An et al., audio2chart, DDC, TaikoNation, GenéLive!) ran a human preference study (agent A, H).
**Fix:** a blind paired test at Checkpoint 3: for 10-15 songs, Aaron plays generated and community Expert charts in random order, labels hidden, rating the B3.7 rubric. Report the generated-minus-human gap per item. Add 2-3 deliberately degraded charts as attention checks. This is the only test that answers the project's real question.

### P1. Lane accuracy is the real bottleneck and has no acceptance criterion (H)
Onset F1 is 0.57-0.82 on guitar and bass, but lane F1 is 0.17-0.40 (T11); STRUM's issue #5 and paper put lane accuracy near 0.20 for guitar, bass and the drum blue lane (H). AC9 gates on onset F1 only, so a chart with right timing and random frets passes.
**Fix:** add lane metrics to AC9, and for 5-fret parts a convention-independent one: agreement on fret *direction* (up, down, same) between consecutive notes, and chord vs single-note agreement. Absolute lane is partly charter choice; contour is not. ChartGenEval's transition-familiarity and n-gram typicality metrics are a ready template (arXiv:2607.12857, github.com/JacobLinCool/ChartGenEval, M-H; built for Taiko, needs adapting).

### P2. ±100 ms is looser than the game (M)
Clone Hero's hit window is tighter than ±100 ms, and a 60-80 ms error is visible on the highway. ±100 ms comes from STRUM, chosen for comparability.
**Fix:** keep ±100 ms for the STRUM comparison, and also report F1 at ±50 ms and ±25 ms plus the median absolute timing error of matched notes. Check the current CH hit window before choosing the gate (not verified here).

### P2. No uncertainty on any number (H)
Every result so far is n=4-5 songs with a mean. AC9 asks for ≥10 songs and compares to STRUM's 83.8% on n=29.
**Fix:** report per-song values and a bootstrap 95% interval over songs for every headline metric; state the AC9 pass rule against the interval's lower bound or as "not distinguishable", not against the mean. With n=10 the interval will be wide; say so rather than claim parity.

### P2. Style-mining thresholds have no sample-size rule (H for the gap)
SPEC-chart-style §4 sets "rule ≥97%, guideline 80-97%" and AC-S2 allows a 3-point train/test gap. A rule seen 30 times at 97% has a 95% interval of roughly 83-99.9%, so the same rule can land in either band by chance.
**Fix:** require a minimum count of opportunities per rule (for example ≥200) and classify on the Wilson lower bound, not the point estimate. Apply the same to per-charter profiles, which will often have too few songs.

### P2. Tier 1 pools two different conventions (M)
Tier 1 mixes Harmonix (Rock Band) and Neversoft (Guitar Hero). They differ in HOPO rules, sustains, open notes, chord shapes and drum conventions (Pro drums vs 5-lane origins). Pooled rules may describe neither. Follow-ups B1 mentions the difference for vetting only.
**Fix:** mine per lineage first, pool only rules that hold in both, and tag each rule with its lineage. An et al. found cross-game transfer hurts (arXiv:2610.14955, H on the abstract).

### P2. Style distance can reward imitation (M)
AC-S6 scores closeness to official charts. A model can minimise that by copying frequent patterns regardless of the song (low diversity, repeated n-grams).
**Fix:** pair it with a song-specificity check: distance of the generated chart to its *own* song's human chart must beat distance to other songs' charts in the same genre and tempo. ChartGenEval's self-BLEU and corruption tests cover the diversity side.

### P2. Output hygiene is checked by eye only (H)
SPEC §5's playtest checklist catches impossible chords and sustain problems manually. `scan-chart` (github.com/Geomitron/scan-chart, the parser and checker behind Bridge/Encore) already flags `difficultyNotReduced`, `badSustainGap`, `babySustain`, `invalidChord` and more (H; licence not yet checked).
**Fix:** run scan-chart on every generated chart in T20 and make zero errors part of AC8/AC-S12. Use the same checker in gate B3.6 for input charts. CHOpt can confirm star power paths are valid.

### P2. Tuning and the final test share one set (M)
The plan freezes a 425-song test set and the follow-ups add vetted sets, thresholds fitted on half the ratings and smoothing tuned "on other songs". It is not written anywhere that one locked set is scored only once at the end. With several tuning loops (D-design, reducer round, gate thresholds) the test set will leak through repeated looks.
**Fix:** split into dev (iterate freely) and a locked final set; log every scoring run of the locked set in its report.

### P3. Lower difficulties judged only against official reductions (M)
AC-S10 compares reducers by agreement with human Hard/Medium/Easy. Agreement is a fair proxy, but players judge lower difficulties by readability and fairness. A Reddit comment says EasyChartGenerator's output does not match official charts (M, single source).
**Fix:** add note-density and hand-movement statistics per difficulty against human ranges, and include one lower difficulty in the blind playtest.

### P3. Separation is judged against stems that contain bleed (M)
T5-T7 use chart stems as separation truth; follow-ups B2 notes stem bleed and silence are unvetted.
**Fix:** run SDR on a few songs with clean multitracks (MUSDB18-HQ, MoisesDB) as the anchor, and treat chart-stem SDR as relative only.

### P3. Published references not yet read (H)
SPEC-chart-style lists references that no task has read. The most useful ones for design decisions: An et al. 2610.14955 (encoder choice), ChartGenEval 2607.12857 (metrics), audio2chart 2511.03337 (audio adds only about 3 points of token accuracy, which suggests a strong pattern prior matters as much as the detector), and STRUM 2605.12135 (limits of the baseline).

## 3. Dependency risk: STRUM (H)
No commits since 2026-05-10; the lane-accuracy PR (#4) and the reducer re-thinning fix (#6) were closed unmerged; T11 had to patch a SyntaxError in `viterbi_fret_decode.py`; checkpoints are about 6 GB. Recommendation: keep STRUM as the baseline, but keep the detector interface clean enough to swap the guitar/bass lane model. Candidate: a MuScriptor-encoder head as in An et al. (MuScriptor code MIT, weights CC BY-NC; fine for personal use, M).

## 4. Tools and research worth knowing

| Item | Use here | Licence / status | Conf. |
|---|---|---|---|
| scan-chart (Geomitron) | Hygiene checker for input and output charts | Check licence | H |
| ChartGenEval (Lin 2026) | Metric suite: timing, transitions, n-grams, density spikes, self-BLEU, corruption tests | Code on GitHub | M-H |
| An, Pruyne, Donahue, Jeong (2610.14955) | Frozen AMT encoder best; 2,782 CH Expert guitar charts from Chorus Encore | Paper | H |
| audio2chart (2511.03337) | Token accuracy 0.761, audio adds ~3 points | Paper | H |
| Autochart (dvar0, autochart.org) | Closest working product: Demucs + Beat This + "Fretformer", lead guitar only | AGPL app, CC BY-NC-SA weights: reference only | H |
| EasyChartGenerator (Eerovil) | Reducer baseline already in plan | MIT | H |
| tucabrum/ai-charter | Self-reported drum F1 0.69 with admitted leakage | No licence: do not reuse | L-M |
| MuScriptor (2607.08168) | Alternative detector / encoder | MIT code, CC BY-NC weights | M |
| Noise-to-Notes (2509.21739), Melucci et al. (2601.09520) | Newer drum transcription | Papers | M |
| GAPS, GOAT, TART, Guitar-TECHS | Guitar transcription data, all clean tone: weak for distorted rock | Datasets | H |
| TheNathannator GuitarGame_ChartFormats | Format reference | CC0 | H |
| CHOpt | Star power path validation | Tool | M |
| Community policy on AI charts | None found; norm seems to be self-labelling in `song.ini` | | L |

No public audio-plus-chart dataset exists (H, agent A). Community chatter in the last 90 days is thin: two Autochart YouTube videos (2026-09-26, 2026-11-12) and STRUM at 33 stars; Reddit returned nothing because ScrapeCreators credits ran out.

## 5. Suggested spec and plan changes

1. **SPEC F3.4 / AC9:** fixed independent offset as the primary number; searched offset reported, not gated. Add lane metrics (direction agreement for 5-fret). Report ±100/±50/±25 ms and median timing error. Bootstrap intervals. Real-release arm mandatory.
2. **SPEC §5 / AC8 / AC-S12:** scan-chart zero-error gate on outputs.
3. **New AC (M3):** blind paired playtest of generated vs community Expert charts, 10-15 songs, B3.7 rubric, attention checks.
4. **SPEC-chart-style §4:** minimum opportunity count and Wilson lower bound for rule strength; mine per lineage; song-specificity check alongside AC-S6.
5. **plan.md:** dev/locked-final split with a scoring log; a reading task for the four papers above before S7a design (Sonnet medium summary, Opus decision).
6. **Follow-ups B-spec** can absorb items 1-4 since it is already scheduled as new scope needing a short spec.

## 6. Coverage notes
- "sci-bot" is not an installed skill. The Hugging Face papers skill needs `/mcp` authorisation, so HF paper search was not used; arXiv was searched through web search instead.
- ScrapeCreators returned HTTP 402 (credits used up): no Reddit, TikTok, Instagram, Threads or YouTube comments. Raw run: `C:\Users\aaron\Documents\Last30Days\ai-auto-generated-clone-hero-charts-raw-v3.md`.
- Not read in this review: ADR-007 to ADR-010, `docs/datasets.md`, `SPEC-piano-testset.md`, findings T2-T9, T12, T14. Piano evaluation was not reviewed.
