# Checkpoint 2 follow-ups: drum rerun, chart quality, tab/MIDI, tempo

Draft 2026-11-30. **Folded into `tasks/plan.md` v4 (Stage 2F) on 2026-11-30**, together with spec amendment A1 (`docs/reports/design-review-2026-11-30.md`). This file keeps the detail the plan tasks point to. Nothing here has been run.

A1 changes to this draft: the drum rerun reports F1 at an independent fixed offset as primary (searched offset beside it), at ±100/±50/±25 ms, with bootstrap intervals; gate B3.6 runs `scan-chart`; the B3.7 rubric is reused for the blind playtest of generated charts (SPEC.md AC14).

## 0. What the audit found (2026-11-30)

| Check | Result |
|---|---|
| T10d drums (5 songs) | Input was `song.ogg` beside `drums_*.ogg`: backing only. Invalid (T15 already found this). |
| T13d Kings and Queens | **Also invalid.** Input was `song.opus` beside `drums_1-4.opus`. Not flagged before. Its missed burst, STRUM phase error, single section and octave result were all measured without the drum audio. |
| T13d Garbage, No Doubt | OK: `source.flac` is byte-identical to the T11 summed mix. |
| T13d Wolfmother | OK: the folder has one audio file. |
| T12 and T14 folder inputs | Not checked: which audio the song-level stages received. |
| T11 summed mixes | Not checked: that every `drums_N` was included and `crowd`/`preview` were left out. |

## A. Drum rerun (covered by SPEC.md F3.4 / AC9)

**Inputs.** For each song, sum every music stem, including all `drums_N`, plus `song`. Exclude `crowd` and `preview`. Reuse `CH_STEM` / `load_backing` logic.

**Input guard (permanent).** Bench and `t2 run` must refuse, or sum, a lone `song.*` that has instrument stems beside it. A run is scored only if:
1. the mix includes at least one non-silent `drums*` file;
2. the separated drum stem's RMS is logged, with STRUM's in-envelope screen (>= 0.018, measured as in SPEC AC9).
Out-of-envelope songs are reported separately, not dropped.

**Song sets.**
- Set 1, repair check: T10d's five plus Def Leppard "Foolin'" (summing removes its missing-mix problem). Picked before chart vetting, so diagnostic only.
- Set 2, headline: at least 10 songs that pass gate B, distinct artists, seeded draw, not in STRUM's training data (B3). Mix of genres and tiers. Frozen before any scoring.

**Two arms per song.** (1) full mix -> separation -> STRUM; (2) the chart's own drum stems -> STRUM. The gap is separation loss; arm 2 against the chart is detector plus chart disagreement.

**Report.** Per song: onset F1, lane F1, per-lane F1, precision, recall, best offset (flag if at the +-200 ms edge), shuffled floor, drum RMS. Controls first: self = 1.000, 40 ms shift recovered. Compare onset F1 to STRUM's 83.8% on in-envelope songs only, and say which metric is compared.

**Limit.** Summed stems are not a mastered release. If you own audio files for 3 of the songs, add them as a separate arm.

| Task | Model / effort |
|---|---|
| A1 input guard + tests (include the lone-backing case) | Sonnet medium |
| A2 audit T11, T12, T14 inputs | Haiku low |
| A3 run Set 1 and Kings and Queens tempo with correct audio | Haiku low |
| A4 run Set 2 (after B) and report | Haiku low run, Sonnet medium report |

A1-A3 do not wait for B.

## B. Chart quality gate (NEW SCOPE: needs a short spec before it is built)

### B1. What current checks do not cover
- **T4b audio match** asks "is this chart for this audio?". Threshold 0.098-0.125 against a typical true pair of 0.54-0.61, one 120 s window, one global lag, pass if either method passes. It says nothing about missing sections, drift later in the song, wrong lanes or simplification.
- **Tier** comes from `charter`/`icon` text only. Conversions can be broken; GH (Neversoft) and Rock Band conventions differ.
- **Global offset search** hides a constant sync error. It does not hide drift, which then looks like detector error.
- **Self / shuffle controls** test the scorer, not the chart.
- **Chart tempo maps** were used as tempo truth. A charter's map is made to sync the chart, and its half/double-time choice is a convention.
- **Intentional simplification:** even a good Expert chart is not a transcription. Extra detector notes may be real hits. 2x kick is dropped by default; disco flip, fills and activation zones have not been checked in the reader.
- **Training leakage:** STRUM trained on about 5k community charts from the same sources (GH, C3, RB). T4b's test split is not STRUM's split, so T11/T15 scores may be inflated. `vendor/strum/paper/` has `holdout_inventory.json` and `holdout_check.txt`; what each list means is not yet verified.

### B2. What this affects
| Uses chart as truth | Effect of bad charts |
|---|---|
| T10d, T11, T15 scores; T20 / AC9 | Score reflects chart error |
| T13d tempo reads, ADR-010 | Tempo truth unverified |
| S3-S7 mining, priors, reducer training | Bad habits become rules |
| Frozen test set (425 songs) | Selected by T4b match only |
| T5-T7 separation (stem audio as truth) | Chart quality irrelevant; **stem** bleed or silence matters, also unvetted |
| T6 CH keys | Already recorded as weak truth |

### B3. Gate design (per song **and per instrument**)
1. **Leakage screen:** exclude or tag songs found in STRUM's training data.
2. **Sync and drift:** windowed offset against the instrument's own stem (extend `overrides/align.py`) over the whole song.
3. **Phantom notes:** share of charted notes with an audio onset within 50 ms, per 10 s window.
4. **Missing parts:** windows where the stem is active and the chart is empty or far sparser than elsewhere. Low overall coverage alone is not a fail (simplification).
5. **Lane plausibility (drums):** band energy at charted kick/snare/cymbal hits; consistency across repeated sections.
6. **Hygiene:** more than two hand hits at once, missing pro tom/cymbal markers, 5-lane, signs of auto-generation.
7. **Your feel rating:** the only direct answer to "does it feel like playing the instrument". About 20 songs, drums first, blind to tier and automated scores, 1-5 on: sync, completeness, lane/kit mapping, pattern feel (same musical idea charted the same way), playability. Include a few deliberately damaged charts.

**Rules.**
- The gate must not use STRUM or any detector under test. Otherwise it keeps charts the detector already agrees with.
- Prove it by mutation: injected shift, drift, deleted section, lane swap, random deletions and added notes. Report which are caught.
- Set thresholds on one half of your ratings, test on the other.
- Report rejected songs with reasons. An onset screen favours clean, easy audio, so also score a sample of rejects to size that bias.
- 20 ratings give a rough calibration, not a proof. Unrated songs are "screened", not "verified".

| Task | Model / effort |
|---|---|
| B-spec: spec and rating rubric | Opus high |
| B-leak: match library against STRUM's lists | Sonnet medium |
| B-metrics design, then implementation + mutation tests | Opus high, then Sonnet medium |
| B-rate: rating sheet, then Aaron rates | Sonnet medium + Aaron |
| B-calibrate, re-freeze vetted set | Opus high |

S3-S7 and the T20 bench should wait for this. S1 can run alongside it.

## C. Tab and plain-MIDI override test

MIDI already in testing: Slakh per-instrument MIDI, MAESTRO MIDI, and CH `notes.mid` (chart lanes, read by `chart_ref.py`; run on real songs in T15).
Untested on real files: `--override` with an outside **transcription** of a song: Guitar Pro, or an ordinary General MIDI file (pitches, drums on channel 10, its own tempo). That is a different code path in `overrides/tab.py`; only synthetic files have exercised it.

**Risk seen by reading the code:** with no track named, `_pick_midi_track` / `_pick_gp_track` take the first non-drum track for any pitched part. In a full-band file, "guitar", "bass" and "keys" can all get the same, possibly wrong, track.

- C1 (Sonnet medium): Slakh songs as known-answer tests, per part, then with injected offset and tempo stretch. Expect correct alignment or a clear refusal.
- C2 (Sonnet medium): require a track choice (or match by name/program) when more than one track qualifies.
- C3: 3 real files you supply (`.gp3-5` or `.mid`), one with repeats and one against a recording with tempo drift. `.gpx`/`.gp` stay unsupported.
- Chorus Encore live search and download is a separate untested item.

## D. Tempo

**Do A3 first:** part of the evidence came from the invalid Kings and Queens run.

**Premise to recheck:** ADR-010 keeps STRUM's map because notes are snapped to it. T11 finding 1 says the guitar/bass adapters return unsnapped audio-time onsets. If drums, vocals and keys are the same (check T10a and T12), changing the map source does not misalign stored notes. STRUM still receives its BPM as an input or fallback.

| Problem (evidence) | Options |
|---|---|
| Constant STRUM grid drifts (Wolfmother, 35-105 ms) | **D1** build the map from beat-this beats, smoothed to per-bar or per-section tempo events; STRUM becomes the checker. **D2** keep STRUM, swap in beat-this only inside flagged spans (seams need care). **D3** refit tempo and phase per section against drum-stem onsets. |
| Half/double time (Garbage 80 vs 160; Kings and Queens 165 vs about 82.5, no flag) | **D4** infer the quarter note from the backbeat (snare on 2 and 4), with a tempo-range prior as tie-break; flag when ambiguous, even if both trackers agree (half-time feels are a real trap). **D5** halve/double override in CLI and app. |
| Missed burst (needs rerun) | If it persists: shorter windows for local change, or compare against drum-onset spacing. |
| False flags (No Doubt) | Label spans true/false on vetted songs before changing thresholds. |
| Any hard song | **D6** take the tempo map from a supplied MIDI, tab or reference chart; last resort, edit in Moonscraper. |

**D7 (combined method, conditional).** Grade STRUM, D1, D3 and any D6 reference section by section with a judge independent of every candidate's own evidence. Join the winners under beat-continuity constraints and flag weak or all-bad sections.

**Recommendation (agreed 2026-12-01; task IDs are in `plan.md`):**
1. **D5 first**, as its own task (R21a).
2. Compare **D1, D3 and current STRUM** (R20-R22), after Kings and Queens is rerun with drums (R6).
3. **D4:** design it in R20; build it only if R20 finds octave errors on more than one song, and record the count.
4. **D6:** keep as the fallback. T15 does not replace the tempo map (reported by the plan session, from `overrides/chart_ref.py` and `apply.py`), so it is added to R21 as `--reference-tempo`.
5. **D7:** only if R22 shows different methods winning on different songs or sections (R28a design, R28b build). Keep it only if it beats the best single method, with intervals, on locked songs it wasn't tuned on; otherwise ADR-010 records that it was dropped.
6. **D2:** dropped; D7 covers it. The D2 mention in the table above is history.

**Measure:** share of beats within 35 ms of the reference grid, worst 10 s window, octave correct, flag precision and recall. References must pass gate B's tempo check or be tapped by you; at least 8 songs, including drift, a real tempo change and a half-time feel. Smoothing and thresholds are tuned on other songs.

| Task | Model / effort |
|---|---|
| D-check snapping in all adapters | Haiku low |
| D-design D1/D3/D4 and the measurement | Opus high |
| D-implement + tests | Sonnet medium |
| D-run and update ADR-010 | Haiku low run, Opus high decision |

## Order
1. A1, A2, A3, D-check, C1, C2 (no decisions needed).
2. B-spec -> gate -> your ratings.
3. A4, then the D comparison, on the vetted set.
4. Decide ADR-009 and ADR-010; close Checkpoint 2.
