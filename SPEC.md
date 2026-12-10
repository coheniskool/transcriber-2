# Transcriber 2.0: Specification

Version 1.2 · 2026-12-01 · Status: **approved 2026-11-08; amendment A1 accepted 2026-11-30** (evaluation rigour, from `docs/reports/design-review-2026-11-30.md`; changed items are marked *A1*); **amendment A2 accepted 2026-12-01** (gameplay structure, confidence, vocals/keys/sustain metrics, draft trial, regression rule, overnight queue; from `docs/reports/gap-proposals-2026-11-30.md` and Aaron's answers; changed items are marked *A2*) (plan in `tasks/plan.md`)
Sources: `Notes & Planning/BRAINSTORM-transcriber-2.md` (decisions from 2026-11-08), the piano-transcriber v1 SPEC v3 and its vault hub, StemKit @ 24c2dde, and STRUM @ 9f420cb.

---

## 1. Objective

Turn any song into material for learning and charting it. Separate the song into clean stems, analyse each stem, and produce:

1. **Guide data** for every stem: tempo map and beat grid, key/scale/chords, notes and intervals, sections, and confidence.
2. **Piano sheet music** (score, lead sheet, piano roll, MIDI) made from the piano/keys stem, not the full mix.
3. **Draft Clone Hero charts** for guitar, bass, drums (pro), keys and vocals. They are meant to be finished in Moonscraper and flag the spans that most need review.

**User:** Aaron, on his own Windows 11 laptop (RTX 3060 Laptop 6 GB, 16 GB RAM). Personal tool; not distributed.

**Priorities (*A2*):** Aaron plays **drums and guitar in Clone Hero**. Those two instruments come first in every chart task and gate. Bass and keys follow. He does not play vocals, but wants vocal charts generated: vocals are produced and measured, never gated.

**Why 2.0:** v1's main open quality complaint was over-notation. Its root cause was feeding a full band to a piano model (vault: `project_over_notation_open_for_t27`). v1's separation heuristic never triggered on real full-band music (`project_t13_heuristic_miscalibration`). 2.0 therefore separates stems first, every time, and measures whether that helps before building on it.

**Supersedes:** the 2026-08-16 rule that piano-transcriber stays separate from the Clone Hero tools. As of 2026-11-08, Aaron wants one tool serving both goals. The Clone Hero *library* tool still stays separate; see §9.

### What it is built from

| Source | Licence | Role in 2.0 |
|---|---|---|
| **StemKit** (this repo, forked from `danielravina/stemkit`) | MIT | App shell: Electron + React UI, private Python runtime bootstrap, yt-dlp, bundled ffmpeg, Demucs/Roformer separation, synced stem player |
| **STRUM** (`opria123/strum`, vendored) | MIT (declared in README, `pyproject.toml` and the HF model card; no LICENSE file) | Chart engine: drum transcription, guitar/bass onset + fret mapping, vocals (Whisper + pYIN), keys, grid alignment, `.mid` export with 4 difficulties. Checkpoints come from HF `opria123/strum` (~1.8 GB) |
| **piano-transcriber v1** (copied in, not imported) | Aaron's | Tuning, key, chords, rhythm, piano notes, notation chain, confidence report, accuracy harness, lyrics and song lookups |
| **Clone Hero tools** (copied in) | Aaron's | `.chart`/`.mid`/`song.ini` parsing and naming rules, Chorus Encore client, audio offset finder |

---

## 2. Features and acceptance criteria

Milestones run in order. **Each milestone stops at a checkpoint for Aaron's review; do not start the next one without it.**

### M1: Do stems improve accuracy? (headless, no UI work)

This answers the question the whole design rests on.

- **F1.1 Separation benchmark.** Run each candidate model on a reference set and score it per stem (SDR, via `museval` or equivalent). Candidates: Demucs `htdemucs`, `htdemucs_ft`, `htdemucs_6s`, Mel-Band Roformer (vocals).
- **F1.2 Piano-on-stem accuracy.** Run v1's piano note detection on (a) the full mix and (b) the separated piano/keys stem, and score both against ground-truth MIDI with v1's harness (`mir_eval` note F1, onset and offset).
- **F1.3 Report.** One markdown report: the numbers per model and per stem, the chosen model for each stem with its reason, runtime and peak GPU memory per model, and what could *not* be measured and why.

Acceptance criteria:
- **AC1.** The benchmark runs end to end from one command on real audio. Mocks alone don't count.
- **AC2.** The report states note F1 for mix vs stem on at least 10 songs that contain piano in a band context, with per-song values, not only means.
- **AC3.** Each measurement is sanity-checked once against a case with a known answer (e.g. the ground-truth piano track alone should score near the ceiling).
- **AC4.** A model choice is recorded per stem as an ADR. If stems do *not* help, the report says so plainly, and the checkpoint decides whether 2.0 continues as designed.

Reference data (decide at the M1 checkpoint if it's not available):
- **Slakh2100**, CC BY 4.0, synthesized multitracks with per-instrument MIDI. Start with the `BabySlakh` subset; the full set is ~100 GB, so ask first.
- **v1's Tier C hand-labelled songs** (vault: `project_tier_c_label_provenance`).
- MUSDB18-HQ for separation SDR, if the vocals/drums/bass numbers need real recordings.

### M2: Shared core (engine)

- **F2.1 Job runner.** A Python engine entry point that takes a source (YouTube URL, audio file, folder of pre-split stems), runs the stages and emits JSON-lines progress (StemKit's `emit()` protocol: `progress`, `stem`, `done`, `error`). Every stage caches its output in the song's folder and is skipped on re-run unless its inputs or settings changed.
- **F2.2 Song analysis file** `analysis.json` (versioned schema, `schema_version`):
  - song level: duration, tuning offset, tempo map (BPM changes, beat times, downbeats, time signatures), key + scale, chord timeline, sections;
  - per stem: note events `{onset, offset, pitch, velocity, confidence}`, plus drum hits `{time, lane, velocity, confidence}` for drums and lyric words with times for vocals;
  - per span: a confidence score and review flags (the v1 confidence pattern).
  - *A2:* per-note confidence comes from the probabilities STRUM's own models compute (onset peak height and the class/lane probability of the chosen lane), read by a runtime probe in our adapters (`t2.transcribe.strum_probe`); STRUM's files stay unmodified. Notes added by STRUM's rule passes (rescues, snaps), which have no model probability, are marked `source=rule` with no confidence. Span confidence combines these with the signals in AC16.
- **F2.3 Detector routing.** Each analysis field names which detector produced it.
  - Defaults: STRUM for drums, guitar, bass and vocals; v1 for tuning, key, chords and piano/keys notes; STRUM's grid alignment for the tempo map, cross-checked against v1's `beat-this` tracker.
  - Overrides: a supplied Guitar Pro/MIDI tab or reference chart replaces or checks the detector output for that stem.
- **F2.4 Inputs.** YouTube + local audio (StemKit's ingest), a folder of pre-split stems (skips separation), a Guitar Pro (`.gp*`) or MIDI file, and an existing CH chart (folder, or a Chorus Encore lookup by artist/title).

Acceptance criteria:
- **AC5.** One command turns a 4-minute song into `analysis.json` plus stems in **≤15 min** on the RTX 3060 6 GB, with peak GPU memory reported. The schema validates.
- **AC6.** Re-running with unchanged inputs finishes in under 30 s, because every stage hits its cache.
- **AC7.** If one stem's detector fails, the other stems and outputs still complete. The failure is recorded in `analysis.json` (carrying over v1's rule that `piano.mid` must survive a partial failure).

### M3: Outputs

- **F3.1 Piano output.** v1's notation chain on the keys/piano stem: score (MusicXML, PDF if MuseScore is present), lead sheet, piano roll, MIDI, chord chart.
- **F3.2 Chart output.** A Clone Hero song folder: `notes.mid`, `song.ini`, audio stems named per CH rules (`song.ogg`, `guitar.ogg`, `bass.ogg`, `drums.ogg`, `vocals.ogg`, `keys.ogg`) and album art when available.
  - Expert is generated; Hard/Medium/Easy are derived (STRUM's reducer first, EasyChartGenerator as the alternative).
  - Uncertain spans are marked in a review file (and as MIDI text events if Moonscraper shows them).
  - *A1:* gameplay structure is written too: practice sections, star power phrases and drum activation fills, placed by rule from sections and phrase boundaries, and validated with CHOpt (a chart with no star power is playable but incomplete).
  - *A2:* a `gameplay` stage owns this and **replaces STRUM's star power and fill placement** (`chart_enhancer.py` puts fills inside the last 2 beats of each star power phrase, against convention). Rules:
    - **Star power:** phrase count, length in beats and spacing per instrument come from a Tier 1 prior (S4c). Phrases start and end on bar lines or section starts, chosen by dynamic programming to meet the prior; on guitar and bass, prefer phrases that end on a sustain.
    - **Drum fills:** only once the meter could reach 50% (after two phrases); a one-measure fill in the next gap with no star power phrase, roll or solo, ending on a strong-beat hit; spacing from the Tier 1 prior. Never over or touching a star power phrase.
    - **Sections:** `analysis.json` sections (STRUM's section detector stays as an input), named as CH free text, with a minimum length from the prior.
    - **Big Rock Endings:** off by default; a setting turns them on.
    - **Encoding:** `.mid` note 116 (star power), 120–124 (fills), `[section ...]` text events, `[end]`.
- **F3.3 Chart lint.** Rule checks on the generated chart (impossible chords, overlapping notes, extreme density, notes off the grid) with measured counts, modelled on v1's notation lint. *A1:* also run `scan-chart` (the checker Bridge and Chorus Encore use; licence checked first) on every generated chart, and on reference charts in the chart-quality gate.
- **F3.4 Chart accuracy.** Extend the harness against community charts as ground truth. *A1 replaces "±100 ms with global offset search" as the headline:*
  - **Offset.** The primary score uses one offset per song estimated independently of the detector being scored (reference-chart alignment against the mix or another stem). F1 at 0 ms and at STRUM's searched offset (±200 ms, the method behind its published numbers) are reported beside it, never as the gate. A searched offset within 20 ms of the window edge is flagged.
  - **Tolerance.** F1 at ±100 ms (for the STRUM comparison), ±50 ms and ±25 ms, plus the median absolute timing error of matched notes.
  - **Lanes.** Per-lane F1 and lane accuracy of matched notes; for 5-fret and keys, agreement on fret direction between consecutive notes (up, down, same) and on chord vs single note, which do not depend on the charter's absolute lane choice; for drums, kick/snare/tom/cymbal separately, and tom vs cymbal on pro drums.
  - **Notes beyond onsets.** Sustain length agreement; vocals pitch accuracy (share of matched notes within 1 semitone) and lyric word timing.
    - *A2, sustains:* sustain-vs-tap F1 over matched notes is the main sustain number. For notes both charts sustain, both are first canonicalised with the same rules (`scan-chart`: under 100 ms is no sustain, at least 40 ms gap before the next note), then compared as length in beats (share within one 1/16 grid step) and as interval IoU. Never folded into onset F1.
    - *A2, vocals:* read PART VOCALS (notes, lyrics, phrase markers 105/106, pitchless notes). Report COnP (onset ±50 ms, pitch within 1 semitone), an octave-folded COnP, COn at ±100 ms (STRUM's comparison), pitchless-note agreement, phrase-boundary F1 (±250 ms), and lyric word onset error (mean, and share within 0.3 s). Frame pitch accuracy is a diagnostic only.
    - *A2, keys:* the 5-lane PART KEYS chart gets the guitar metric set; pro keys uses the `piano_stem` note scores. Only songs whose chart has a keys part and whose audio has a keys stem count; under 8 such songs, keys accuracy is reported as blocked.
  - **Uncertainty.** Per-song values, and a bootstrap 95% interval over songs for every headline number.
  - **Inputs.** Two arms: summed chart stems (upper bound) and real releases (owned files or the YouTube path), aligned to the chart. The real-release arm is the headline for the product; the summed arm explains the gap.
  - **Charts used as truth** pass the chart-quality gate first (`tasks/plan-checkpoint2-followups.md` §B), per song and per instrument.
- **F3.6 Draft usefulness (*A1*).** The objective is drafts to finish in Moonscraper, so measure that directly:
  - a blind paired playtest of generated vs community Expert charts;
  - the editing effort to finish a draft (minutes, and note edits made) compared with charting the same span from scratch;
  - whether review flags point at the errors (error rate inside flagged spans vs outside).
- **F3.7 Vocal charts (*A2*).** PART VOCALS is generated (STRUM's vocals path: notes 36–84, lyrics, phrases, pitchless notes, harmonies when present) and checked by `scan-chart`. Vocals accuracy is measured (F3.4) but gates nothing; Aaron reviews vocals by watching, not playing.
- **F3.5 Handoff.** Finished song folders are written to an output folder the existing CH library tool can ingest. 2.0 never writes into the live library. *A3 (2026-12-10):* the handoff contract (ready folder, Finish action, filing) is `SPEC-suite.md` §2.

Acceptance criteria:
- **AC8.** A generated song folder loads and plays in Clone Hero with audio on all stems. Checked manually with the playtest checklist (§5).
- **AC9.** Chart accuracy is reported per instrument on ≥10 songs with community charts. Each chart is first checked to match its audio.
  - Baseline to match or beat: STRUM's published numbers (drums 83.8%, guitar 65.1%, bass 69.4%, vocals 53.9% F1).
  - The comparison uses only songs inside STRUM's envelope (median `htdemucs_6s` drum-stem RMS ≥ 0.018), the screen those numbers were measured on. Out-of-envelope songs are reported separately.
  - A shortfall is reported, not hidden.
  - *A1:* the comparison with STRUM uses the same method STRUM used (±100 ms, searched offset) and says so; the headline is F3.4's fixed-offset score with its interval. The pass rule is that STRUM's figure lies inside or below our interval, not that our mean is higher. Songs come from the locked final set (§5), are not in STRUM's training data, and include ≥5 real-release songs.
  - *A1:* lane metrics (F3.4) are reported for every instrument; there is no lane gate yet. The first full run sets the baseline, and a later drop beyond the bootstrap noise fails the bench.
- **AC10.** Piano output from the stem scores at least as well as v1 on the full mix (from M1's numbers).
- **AC13 (*A1*).** `scan-chart` reports zero errors on every generated chart, and CHOpt finds a valid star power path where star power was written.
- **AC14 (*A1*).** Blind paired playtest: on 10–15 songs, Aaron plays the generated and the community Expert chart in random order with labels hidden, and rates both on the chart-quality rubric (sync, completeness, lane/kit mapping, pattern feel, playability, 1–5). 2–3 deliberately damaged charts are mixed in as checks. The report gives the generated-minus-community gap per item with its interval. No pass threshold is set before the first run; the result decides at Checkpoint 3 whether M3 ships as is.
- **AC15 (*A1*, redesigned *A2*).** Draft usefulness, as matched pairs: 5 songs (1 unscored warm-up, then 2 pairs matched on tempo, density and genre). In each pair one song is finished from our draft and the other charted from scratch, counterbalanced (pair 1 draft first, pair 2 scratch first). Instrument: drums for one pair, guitar for the other; Expert only; a 60–90 s span per song. Aaron logs minutes with a stopwatch log; `t2 chart diff` counts edits by type (added, deleted, moved, re-laned, sustain changed) against the saved draft. A week later the finished charts are rated blind on the rubric. The report gives the time ratio and edit rate per pair, and says whether they agree; no significance claim.
- **AC16 (*A2*).** Review flags ship as on only if, on the dev set, the share of errors inside flagged spans is at least 1.5 times the base error rate (lift ≥1.5) at the shipped threshold, with the bootstrap interval of lift above 1. Error is defined against gate-passed charts before flags are looked at (missed, extra or wrong-lane notes in 2-bar spans); thresholds are chosen leave-one-song-out. Otherwise flags are shown as experimental. AC15's edits re-check them on real use. Signals: STRUM's model probabilities (F2.2), separated-stem energy and drop-outs, agreement between two detector backends, tempo disagreement, and density outliers against the priors, combined by a small logistic model fitted on the dev set.

### M4: Desktop app

- **F4.1** Rebrand StemKit as Transcriber 2.0 (name, icons, app id, data folder), so it can sit side by side with an installed StemKit.
- **F4.2** Library view: songs, their stage status, re-run a stage.
- **F4.3** Song view: StemKit's synced stem player plus a timeline under each stem showing beats, chords, notes or drum hits, and a confidence heat-map.
- **F4.4** Export buttons: open the piano score, open the CH folder, open in Moonscraper.
- **F4.5** Settings: separation model per stem, detector per stem, GPU/CPU, output folders.
- **F4.6** Batch queue for overnight runs: resumable after a restart, one job on the GPU at a time. *A2:* the machine-level scheduler is `nightq` (its own small project, `~/Projects/nightq/SPEC.md`); the app's queue adds `t2` jobs to it rather than running a second scheduler.
- **F4.7** First-run setup downloads STRUM checkpoints and the separation models with progress (StemKit's setup screen).

Acceptance criteria:
- **AC11.** A fresh Windows install via the built installer reaches a finished song with no manual Python or MSVC steps.
- **AC12.** Telemetry is off and the auto-updater is disabled or pointed at this fork; nothing calls StemKit's servers.

---

## 3. Commands

App (Node 24, from the repo root):

```bash
npm install
npm run dev          # Electron app with hot reload
npm run typecheck
npm test             # Node unit tests
npm run dist:win     # Windows installer
```

Engine (Python 3.12, `uv`, from `engine/`):

```bash
uv sync                                   # env with CUDA torch
uv run t2 run <url|file|stems-dir> --out <dir> [--stages ...] [--only drums,keys]
uv run t2 bench separation --refs <dir>   # M1 F1.1
uv run t2 bench piano-stem --refs <dir>   # M1 F1.2
uv run t2 bench charts --gt <charts-dir>  # M3 F3.4
uv run t2 models fetch                    # download STRUM checkpoints and separation models
uv run pytest                             # unit tests
uv run pytest -m integration              # real-audio tests (slow; needs models)
```

`t2` is the engine's single CLI. The app runs the same commands as a sidecar and reads the JSON-lines output.

---

## 4. Project structure

```
transcriber-2/
  SPEC.md                 this file
  src/                    Electron app (from StemKit): main/, preload/, renderer/, shared/
  engine/                 Python engine (new), uv project
    pyproject.toml
    t2/
      cli.py              `t2` entry point, JSON-lines emit
      jobs.py             stage runner + cache
      schema/             analysis.json schema + validators
      ingest/             sources, stems-in, tabs/MIDI/chart inputs
      separate/           model registry (wraps StemKit's separate.py / roformer.py)
      analysis/           song-level detectors (from v1)
      transcribe/         per-stem adapters (STRUM, v1 piano)
      notation/           piano outputs (from v1)
      charts/             CH writer, reducer, lint, song.ini, naming (STRUM export + CH tools)
      eval/               harness + benches (from v1, + chart metrics)
      online/             lyrics, Chorus Encore, song ID (from v1 + CH tools)
    tests/                unit/ and integration/
  vendor/strum/           STRUM source at a pinned commit (git subtree), untouched
  python/                 StemKit's original scripts; to be moved into engine/separate in M2
  docs/adr/               architecture decisions
  tasks/                  plan.md, todo.md
```

Rules:
- STRUM stays unmodified under `vendor/strum/`. Changes go in adapters in `engine/t2/transcribe/`, so upstream updates can be pulled.
- StemKit's `src/` changes stay small and contained, so `git fetch upstream` merges remain practical through M4.
- Copied v1 code keeps a header comment naming its v1 source path and commit `bc9f954`.

---

## 5. Testing strategy

- **Unit (pytest, Node test).** Pure logic: schema validation, cache keys, tempo-map maths, the chart writer, lane mapping, the difficulty reducer, lint rules, and `song.ini`/naming rules. Fast; no models.
- **Integration (`-m integration`).** Real models on short real clips (10–30 s) for every stage. Keep v1's lesson: **green unit tests twice certified invented APIs, so a stage is not done until it has run on real audio.**
- **Benchmarks.** These are the acceptance gates: `t2 bench separation`, `piano-stem` and `charts`. They write a JSON + markdown report and keep the last good result as a baseline; a drop beyond tolerance fails.
- **Measurement sanity.** Before trusting a new metric, run it on a case with a known answer (ground truth against itself, a shifted copy, an empty prediction).
- **Evaluation rules (*A1*), for every benchmark:**
  - **No fitted parameter on test notes.** Anything tuned (offset, thresholds, smoothing, priors) is tuned on a dev set; scores on the scored notes use fixed values.
  - **Dev and locked sets.** Each benchmark has a dev set to iterate on and a locked final set, frozen before the first scored run and scored once per milestone. Every locked-set run is logged with date, commit and purpose in its report.
  - **Truth is vetted.** Community charts pass the chart-quality gate; stems used as separation truth are checked for bleed and silence; songs in STRUM's training data are excluded from any comparison with STRUM.
  - **Inputs are checked.** A run is scored only if the input contains the instrument being scored (non-silent stem or summed mix that includes it). A lone `song.*` beside instrument stems is refused or summed.
  - **Numbers come with intervals** and per-song values; a decision rule is written before the run, as in `SPEC-piano-testset.md` §7.
  - **Metrics are tested by mutation**, not only by self/shift/shuffle: inject shift, drift, deleted sections, lane swaps and random edits, and show the metric moves the right way.
    - *A2:* one suite, `tests/unit/test_metric_mutations.py`, with expectations written before it is run, on synthetic charts and on gate-passed real charts (local fixtures from the gitignored manifest): shift 15–150 ms (flat inside the tolerance then a cliff; the searched-offset score stays flat, which shows what the search hides), linear drift 0.5–2%, jitter σ 10–50 ms, delete k% (recall ≈ 1−k), insert k% (precision ≈ 1/(1+k)), lane swap k% (lane metrics fall, onset F1 unchanged), vocal octave shift (COnP falls, octave-folded unchanged), sustains trimmed to 0, identity, empty and other-song cases, and invariance to note order, `.chart` vs `.mid` and trimmed leading silence. Monotonic non-increase across doses is asserted.
  - **Regression rule (*A2*).** A noise floor comes from 5 repeat runs of the unchanged pipeline on the dev set (fixed seeds, deterministic flags), redone when drivers, models or hardware change. A change is a **regression** only if all three hold: the paired-bootstrap 95% interval of the mean per-song change is below 0; the mean drop exceeds max(2 × noise floor, 1 point); and at least 70% of songs move the same way. Between the noise floor and the minimum detectable effect (≈ 2.8 × SD of paired differences / √n) the result is **inconclusive**, logged with per-song differences, never "no change". The baseline file holds per-song scores, commit and provenance, and changes only with `--accept-baseline`.
  - **Reports state provenance:** commit, model checkpoints and hashes, separation model, and inputs per song.
- **Playtest checklist** (manual, M3+). The song loads and audio plays on every stem; sync looks right on the highway; there are no impossible chords at Expert; drum lanes feel right on 3 known songs; Moonscraper opens the chart.
- **App.** Keep StemKit's smoke tests and CI workflows (Windows/macOS/Linux); add a Windows smoke run of the engine on a 10 s clip.

Test media: commit no copyrighted audio. Fixtures are synthesized clips or references to local files listed in a gitignored manifest (v1's tiered-fixture pattern).

---

## 6. Code style

- **Python:** 3.12, type hints on public functions, `ruff` format + lint, dataclasses for schema objects, no global state; every stage is a function `inputs → outputs` with an explicit cache key.
- **TypeScript:** follow StemKit's existing style (React + Tailwind, strict TS); no new UI framework.
- Errors: each stage raises one error type with a message saying what failed and how to fix it (v1's `StageError` pattern).
- Docstrings say *why*, cite the ADR or AC they serve, and record measured findings, as in v1.
- One commit per task, conventional commit messages, finding written into `tasks/plan.md`.

---

## 7. Boundaries

**Always:**
- Separate stems before transcribing; never feed a full mix to an instrument-specific model in the default path.
- Cache every expensive output (stems, transcriptions, downloads) so a re-score never re-runs it.
- Report verified and unverified results separately; a criterion that can't be measured is reported as blocked.
- Run one GPU-heavy job at a time.
- Keep `upstream` (StemKit) mergeable and STRUM unmodified under `vendor/`. *A2:* runtime wrappers in our adapters (the viterbi loader, `strum_probe`) are allowed; each is documented, versioned in the adapter's cache key, and falls back to STRUM's unwrapped behaviour if STRUM's code changes shape.

**Ask Aaron first:**
- Downloads over 10 GB (e.g. full Slakh2100, other large datasets).
- Adding a dependency with a GPL or unclear licence to the engine (e.g. `midi-ch` is GPL-3.0).
- Pushing to GitHub, creating releases, or merging PRs.
- Changing the UI framework, or the architecture decisions in §8.
- Deleting or rewriting v1 repositories.

**Never:**
- Write into the live Clone Hero library (`M:\_organized\...`) or Clone Hero's settings.
- Upload audio anywhere. Online lookups send artist/title/duration or a fingerprint only, as in v1.
- Commit audio, model checkpoints, or secrets. The fork is public.
- Leave StemKit's telemetry ping or updater pointed at upstream servers.
- Weaken or delete a test or benchmark to make a criterion pass.

---

## 8. Architecture decisions (to become ADRs)

| # | Decision | Reason |
|---|---|---|
| ADR-001 | Fork StemKit as the base | Installer, Python bootstrap, ingest, separation and player already work on Windows |
| ADR-002 | Adopt STRUM as the chart engine via adapters; vendor it unmodified | Covers all five instruments with published benchmarks; MIT declared |
| ADR-003 | One `analysis.json` per song feeds every output | Piano and chart outputs stay consistent; stages are cacheable and re-runnable |
| ADR-004 | Engine is a Python CLI emitting JSON lines; the app is a thin client | Keeps the engine testable headless and reuses StemKit's protocol |
| ADR-005 | Copy v1 modules in rather than import v1 | v1 pins Python 3.12 + a patched `vamp` wheel; 2.0 needs to own and simplify these |
| ADR-006 | Charts are drafts for Moonscraper, with review flags | Honest bar: STRUM's own guitar F1 is 65% |
| ADR-007 | Separation model chosen per stem by M1's measurements | No assumption that one model wins every stem |

---

## 9. Out of scope (v1 of the spec)

- Library management inside the engine: naming, video download, offsets, metadata, dedupe. The existing CH library tool does these after the handoff. *A3 (2026-12-10):* the app calls that tool for them (`SPEC-suite.md`).
- Training new models. STRUM's training scripts stay available, but retraining is a later decision.
- Distribution to other people, signing or notarisation.
- macOS/Linux builds beyond keeping StemKit's CI green.
- Real-time or live-input transcription.

---

## 10. Open questions (resolve at the named checkpoint)

1. **Chords on Windows without MSVC (M2).** v1's main chord detector, Chordino, needs a patched `vamp` wheel built with MSVC, which conflicts with AC11. Options: ship a prebuilt wheel, use v1's chroma backup as the default, or try a learned chord model. Decide with M1/M2 numbers.
2. **GPU memory (M1).** Do Roformer, `htdemucs_6s`, STRUM's 6-model drum ensemble and Whisper each fit in 6 GB when run one after another? Is CPU fallback per stage acceptable for the ones that don't?
3. **Piano stem quality (M1).** `htdemucs_6s` is known to be weak on piano. If no model gives a usable piano stem, the piano path may need "other" plus filtering, or v1's full-mix path kept as a fallback.
4. **Reference charts (M3).** Using community charts from Chorus Encore as ground truth is for personal scoring only; how many and which songs.
5. **Difficulty reducer (M3).** STRUM's built-in reducer or EasyChartGenerator: pick by playtest.
6. **Telemetry/updater (M4).** Delete both modules or leave them stubbed (StemKit has `telemetry.ts` and `updater.ts`).
7. **Python runtime (M4).** StemKit bootstraps any Python ≥3.9; 2.0 needs 3.12 for v1 code and ≥3.11 for STRUM. Pin 3.12 in the bootstrap.
8. **Clone Hero hit window (M3, *A1*).** The ±50/±25 ms tolerances should bracket the game's real hit window; check the current value before T20a fixes the protocol.
9. **STRUM as a dependency (M3, *A1*).** STRUM has had no commits since 2026-05-10 and its lane-accuracy and reducer fixes were closed unmerged. Keep the detector interface swappable; decide at Checkpoint 3 whether to try a replacement lane model (for example a MuScriptor-encoder head, arXiv 2610.14955; MuScriptor weights are CC BY-NC, fine for personal use).
10. **`scan-chart` licence (M3, *A1*).** *Resolved A2:* MIT. Added as an npm dev dependency and called from Python as an external tool.
11. **Clone Hero vocals (M3, *A2*).** Whether Clone Hero scores vocals, and its pitch window, is unverified (YARG Expert is ±0.8 semitone). Vocals are not gated, so this only changes what the report compares against.
