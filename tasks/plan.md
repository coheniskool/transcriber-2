# Transcriber 2.0: Implementation plan

Version 5 · 2026-12-01 · Status: **Stage 2 tasks done; Checkpoint 2 open. Stage 2F (R1–R27) repairs the evaluation before Checkpoint 2 closes.** v5 adds spec amendment A2 (`docs/reports/gap-proposals-2026-11-30.md` and Aaron's answers of 2026-12-01): R23 STRUM confidence probe, R24 nightq overnight queue (own project), R25 noise floor and regression baseline, R26 `t2 chart diff`, R27 vocals/keys/sustain readers; A2 notes on R4, R5, S4c, T17f, T18 and T20e. **Priority: drums and guitar first** (Aaron plays both in Clone Hero); vocals are generated and measured, never gated. v4 folds in `tasks/plan-checkpoint2-followups.md` and spec amendment A1 (`docs/reports/design-review-2026-11-30.md`): fixed-offset scoring, lane metrics, intervals, dev/locked sets, a chart-quality gate, a real-release arm, scan-chart, star power, a blind playtest and a draft-usefulness trial.

Covers both specs:
- `SPEC.md` (Transcriber 2.0, approved 2026-11-08);
- `SPEC-chart-style.md` (chart style analysis, approved 2026-11-08).

Includes the 5 accepted plan-review fixes (f1–f5, marked inline), the dataset research (`docs/datasets.md`), and Aaron's answers below.

## How to read this plan

- **Stages run in order**, and each ends at a **checkpoint** where Aaron reviews before the next stage starts. Inside a stage, tasks in the same **wave** can run in parallel; a later wave needs the earlier ones.
- **Every task lists:** what it needs, the recommended model and effort level, its size, what to build, when it is done, and how to verify it.
- **Model and effort**, matched to risk, not size:

| Model | Effort | Use for |
|---|---|---|
| **Opus 5.5** | high / xhigh | Measurement design, benchmarks that decide the project, schema and architecture, adapting STRUM's monolith, rule mining |
| **Sonnet 5.5** | medium | Normal feature work with a clear spec and tests |
| **Haiku 5.5** | low | Mechanical work: setup, renames, wiring, file moves |

- **Sizes:** S ≤ half a day, M ≈ 1 day, L ≈ 2–3 days.
- **Split tasks (2026-11-11):** per `~/.claude/rules/opus-task-splitting.md`, an Opus task keeps only its design step on Opus and hands the mechanical work to Sonnet (medium) or Haiku (low). A task shown as `T10a…T10d` is one task: **a dependency on the parent (`T10`) means every sub-task is done.** Each sub-task is one commit, and `∥` marks sub-tasks that can run at the same time.
- **Rules for every task:**
  - one local commit on `t2/build`, never pushed;
  - the finding goes into this file under the task;
  - the box in `todo.md` gets ticked;
  - a stage is only done when it has run on real audio, not only on mocks.

## Decisions already taken (2026-11-08)

| Topic | Decision |
|---|---|
| Base | StemKit fork `coheniskool/transcriber-2`; STRUM vendored unmodified; v1 code copied in with source headers |
| Data | `F:\transcriber-2\` holds models, datasets and caches (`T2_DATA`); code stays on C:; `M:\` is read-only |
| Git | Local commits only on `t2/build`; Aaron pushes |
| Python | 3.12 for the engine; app bootstrap moves from 3.11.10 to 3.12 in T23 |
| M1 truth | Slakh (synthetic) for the main numbers, confirmed on real recordings (Tier C + CH-library stems); synthetic and real reported separately |
| STRUM stems (f1) | STRUM's instruments keep STRUM's separation (`htdemucs_6s`; `htdemucs_ft` for drums) unless a downstream F1 test beats it |
| STRUM install (f3) | Not pip-installed; loaded from `vendor/strum` by one loader module |
| Chart tiers | Tier 1 = exact Harmonix / Neversoft / Rock Band DLC; Tier 2 = RBN, C3, CSC, edited officials; Fortnite and GH Live excluded |

## Facts found while reading code

- STRUM's runtime is one 2,242-line class (`scripts/batch_pipeline.py`); the adapters call its `transcribe_*` methods.
- STRUM's only installable package is named `src`, and `batch_pipeline.py` edits `sys.path` itself.
- STRUM's checkpoints (~1.8 GB, MIT) are on HF `opria123/strum`.
- STRUM's published accuracy is "in-envelope" (drum-stem RMS ≥ 0.018, n=29) (f2).
- StemKit's `python/separate.py` and `roformer.py` already emit JSON lines and download their own weights.
- v1's Tier C labels are on branch `claude/hand-label-tier-c-excerpts-43c403`; their audio location is unknown.
- The CH library on `M:\_Organized` has about:
  - 7,978 `song.ini`, 5,398 `notes.mid` and 13,624 stem audio files;
  - Tier 1 ≈ 1,900 Harmonix + ≈187 Neversoft charts.
- Some library charts belong to the wrong song (vault note `project_clonehero_chart_pipeline`) (f4).
- STRUM's `transcribe_drums` needs a `tempo_bpm` and takes a `phase_offset_ms`, which STRUM gets from its own audio analysis. T10 therefore needs a tempo source before T9/T13 exist; T10a decides it (found 2026-11-11).

---

## Stage map

```
STAGE 0  Setup ─────────────────────────────────────────────── T0
STAGE 1  M1: do stems help?   W1 T1 → W2 T2 T3 T4 T4b → W3 T5 → W4 T6 → W5 T7      ══ CHECKPOINT 1
STAGE 2  M2: shared engine    W1 T8 → W2 T9 T10 T14 → W3 T11 T13 → W4 T12 → W5 T15
STAGE 2F Evaluation repair    W1 R1 R2 R3 R7 R8 R16 R17 R19 R21a R23 R24 R26 → W2 R4 → W3 R5 R9 R27 → W4 R6 R10 R12 R14 R18
                              → W5 R11 R20 R25 → W6 R13 R21 → W7 R15 R22 → (R28a R28b only if R22 triggers them)  ══ CHECKPOINT 2
STAGE 2.5 Chart style         (S1–S3 may start after T8, in parallel with Stage 2)
                              W1 S1 → W2 S2 → W3 S3 → W4 S4 S5 S7 → W5 S6 → W6 S8   ══ CHECKPOINT 2.5
STAGE 3  M3: outputs          W1 T16 T17 → W2 T18 T20a-c → W3 T19 T20e → W4 T20d → W5 T21  ══ CHECKPOINT 3
STAGE 4  M4: desktop app      W1 T22 → W2 T23 → W3 T24 → W4 T25 T26 T27 → W5 T28   ══ CHECKPOINT 4
```

Cross-stage links:
- T4b (library index) feeds T5, S1, T15 and T20.
- T8 (event model and `analysis.json`) feeds S2.
- S4 (rules + priors) feeds T17 and T19.
- S5 (human ceiling) feeds T20.
- S7 (learned reducer) feeds T18.
- T10c's onset-F1 module (tolerance and global offset search) feeds T11, S5, S6c, S7c and T20, so it is built once. **v4:** R5 extends that same module with the A1 metric set (fixed offset, tolerances, lane metrics, intervals); every later user takes R5's version.
- R13 (vetted, frozen dev and locked sets) feeds S4–S7, T20 and R22. Only gate-passed charts are truth from then on.
- R7 (scan-chart) feeds R11 (gate hygiene) and T19 (lint).
- T17b and T17c need only S2 and T8, so they could start before Checkpoint 2.5. As written they wait for it; pulling them forward is Aaron's call.

---

## STAGE 0: Setup

### T0 Branch, check for existing work, commit the specs
- **Needs:** nothing · **Model:** Haiku 5.5 · **Effort:** low · **Size:** S
- **Build:**
  - Create `t2/build` in `~/Projects/transcriber-2`.
  - Re-check for existing work: `git branch -a`, `gh pr list --state all` on the fork, and `F:\` / `M:\` for prior datasets or STRUM runs.
  - Commit `SPEC.md`, `SPEC-chart-style.md`, `docs/datasets.md` and `tasks/`.
  - Add `.gitignore` entries for audio, checkpoints and `F:` caches.
- **Done when:** the branch exists with one docs commit, and the existing-work findings are written under this task.
- **Verify:** `git log --oneline -1` and `git status` are clean.
- **Findings (done 2026-11-08):**
  - **Fork:** branches are `main` only (plus `t2/build`); no PRs on `coheniskool/transcriber-2`.
  - **Upstream StemKit open PRs relevant to 2.0:**
    - **#32 "feat: add MIDI export via audio-to-note transcription"**: Basic Pitch ONNX per stem, +285 lines across `python/midi.py`, `pipeline.ts`, `StemLane.tsx`, `env.ts`. Use it as a reference for T24/T26 (per-stem export UI, on-demand dependency install).
    - **#51** (A-B loop, metronome beat tracking) and **#44** (count-in metronome): a possible practice-UI reference for T25.
    - Not merged; nothing pulled in.
  - **Drives:** no Slakh, MUSDB, E-GMD, STRUM output or `transcriber` folder on `F:`. `F:\accuracy-output` holds v1's ASAP/MAESTRO runs only. `F:\maestro`, `F:\asap`, `F:\svsep` exist (v1 data).
  - **.gitignore:** now blocks audio, model weights, parquet and dataset folders; no tracked file was affected.

---

## STAGE 1: Do stems improve accuracy? (M1, headless)

### Wave 1

#### T1 Engine skeleton and `t2 doctor`
- **Needs:** T0 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** S
- **Build:**
  - The `engine/` uv project (Python 3.12, CUDA torch).
  - `t2/cli.py` with `emit()` JSON lines (from StemKit `separate.py`) and `t2/config.py` reading `T2_DATA` (default `F:\transcriber-2`).
  - `t2 doctor` reports GPU name/VRAM, torch CUDA, ffmpeg, free space on `T2_DATA`, and the Python version.
- **Done when:** `uv run t2 doctor` shows the RTX 3060 on this laptop, and `uv run pytest` passes.
- **Verify:** a test parses every output line as JSON; one real run.
- **Findings (T1, 2026-11-08):**
  - Torch index: explicit uv index `pytorch-cu128` (https://download.pytorch.org/whl/cu128); resolved `torch 2.11.0+cu128` for Python 3.12.10 on Windows. cu126 not needed.
  - GPU seen: NVIDIA GeForce RTX 3060 Laptop GPU, 6.0 GB VRAM, CUDA available (torch.version.cuda 12.8). 6 GB is tight for large separation models; plan chunking.
  - ffmpeg: found on PATH, 8.1 (Gyan full build, WinGet). A second yt-dlp ffmpeg build is also installed; PATH order picks the Gyan one.
  - T2_DATA `F:\transcriber-2` does not exist yet (doctor reports it, creates nothing). F: has 258 GB free.
  - Surprise: torch warns "Failed to initialize NumPy" on stderr without numpy, so numpy is an explicit dependency.
  - Ruff config here flags blind `except Exception`; doctor keeps them on purpose (marked noqa) so it never crashes.

### Wave 2 (parallel)

#### T2 Vendor STRUM and fetch models
- **Needs:** T1 · **Model:** Opus 5.5 · **Effort:** high · **Size:** M · *(STRUM's monolith and path handling are easy to get subtly wrong)*
- **Build:**
  - STRUM at 9f420cb under `vendor/strum` (git subtree, unmodified).
  - `t2/transcribe/strum_loader.py` puts `vendor/strum` and `vendor/strum/scripts` on `sys.path` only when a STRUM adapter runs (f3).
  - The engine's `pyproject.toml` lists STRUM's runtime dependencies, without `wandb`.
  - `t2 models fetch` downloads the HF checkpoints and the Demucs/Roformer weights to `T2_DATA\models`, verifies sizes/hashes, and resumes.
- **Done when:**
  - a second fetch downloads nothing;
  - the loader imports `batch_pipeline`;
  - there is no top-level `src` package in the env;
  - the drum ensemble loads on CUDA, with peak VRAM logged.
- **Verify:** an integration test loads the drum models and reports VRAM.

#### T3 Separation stage with model registry
- **Needs:** T1 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:**
  - `t2/separate/` wraps StemKit's `separate.py`/`roformer.py`. Models: `htdemucs`, `htdemucs_ft`, `htdemucs_6s`, Mel-Band Roformer.
  - `t2 separate <file> --model X` caches by (audio hash, model, settings) and logs runtime and peak VRAM.
- **Done when:** all 4 models separate one real 4-minute song on the 3060, and a re-run hits the cache in under 5 s.
- **Verify:** an integration test on a 20 s real clip per model; VRAM table logged.

#### T4 Reference sets: Slakh and Tier C
- **Needs:** T1 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:**
  - BabySlakh into `T2_DATA\datasets`, size-checked first.
  - **First**, print its track count, the tracks with piano in a band context, and its sample rate (f5).
  - If there are fewer than 10 usable tracks, or the audio isn't 44.1 kHz, pull a piano subset of Slakh2100-redux (avoid `omitted/`). **Ask Aaron if it is over 10 GB.**
  - Loader yielding (mix, stems, per-instrument MIDI).
  - Copy v1's tiered fixture loader and Tier C labels from the Tier C branch; resolve audio via `HAND_LABELLED_AUDIO_HOME`.
- **Done when:** ≥10 Slakh songs with piano in a band at 44.1 kHz, and ≥1 Tier C song with audio. If the Tier C audio is not found, **stop and ask Aaron**.
- **Verify:** a unit test on a fake tree; integration counts; v1's no-vendored-audio test carried over.

#### T4b Index the local Clone Hero library
- **Needs:** T1 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:**
  - `t2 data index-ch M:\_Organized` reads the library only. Per song it records: chart format, instruments, difficulties, stem files, duration, artist, `charter`/`icon` (colour tags stripped).
  - An audio-match check (offset-finder confidence) runs on each song; `[dupN]` and `_Organized_needs_review` are skipped (f4).
  - Output: `T2_DATA\datasets\ch-index.parquet`, with splits that keep every version of a song together and no artist in two splits.
- **Done when:**
  - counts per instrument for songs with separate stems and a matching chart;
  - a frozen test set of ≥30 songs;
  - a real-recording separation subset (songs with drums + bass + guitar + vocals stems) listed.
- **Verify:** a unit test on a fake library; 5 songs spot-checked in Moonscraper.

### Wave 3

#### T5 `t2 bench separation`
- **Needs:** T3, T4, T4b · **Model:** Opus 5.5 · **Effort:** high · **Size:** M · *(this result steers the project)*
- **Build:**
  - SDR per stem per model on Slakh **and** on T4b's real subset (mix = sum of the song's own stems), reported separately.
  - For piano/keys, SDR (with T6's F1) picks the model. For STRUM's instruments, SDR is informational only (f1).
  - Sanity checks: a reference against itself hits the ceiling, silence hits the floor; the bench refuses to report if they fail.
- **Done when:** a JSON + markdown table of model × stem × source type, with runtime and VRAM.

### Wave 4

#### T6 `t2 bench piano-stem`
- **Needs:** T5 · **Model:** Opus 5.5 · **Effort:** high · **Size:** M
- **Build:**
  - Copy v1's piano detector (`analysis/piano.py` and its `util/` dependencies) and note metrics (`eval/mir.py`, `metrics.py`).
  - Score piano note F1 (onset and onset+offset) on the mix vs the best piano/keys stem.
  - Sanity check: the ground-truth piano rendered alone scores near the ceiling.
- **Done when:** per-song F1 for mix vs stem on ≥10 songs, with synthetic and real results reported separately.
- **Verify:** one result spot-checked by hand in a MIDI viewer.

### Wave 5

#### T7 M1 report and ADR-007
- **Needs:** T2, T5, T6 · **Model:** Opus 5.5 · **Effort:** high · **Size:** S
- **Build:** `docs/reports/m1-stems.md` and `docs/adr/007-separation-per-stem.md`. The report covers:
  - the piano/keys model choice, with STRUM's setup confirmed for its own instruments;
  - VRAM against the 6 GB limit;
  - whether piano stems are usable;
  - what wasn't measured;
  - verified and unverified results in separate sections.
- **Done when:** the report answers "do stems improve piano accuracy?" on synthetic and real songs.

**═══ CHECKPOINT 1:** Aaron reviews the M1 report. If stems don't help, he decides whether 2.0 continues as designed.

#### T7b Real-piano stems test (`SPEC-piano-testset.md`)
- **Needs:** CP1 (Aaron chose option 2, 2026-11-10) · **Model:** Opus 5.5 · **Effort:** high · **Size:** M (about 1 day, plus an 8 h unattended run)
- **Build:** `engine/t2/data/{maestro,backing}.py`, `engine/t2/bench/piano_mix.py`, tests; run `t2 bench piano-mix`; write the addendum to `docs/reports/m1-stems.md`.
- **Done when:** the report states the decision-rule result on 150 test-split MAESTRO excerpts at 3 levels, plus the real-mix cross-check, with verified and unverified results separate.
- **Verify:** unit tests green, every real-audio check passes, a 10-excerpt smoke run read before the full run. ADR-007 piano row changes only with Aaron's OK.
- **Runs before T8** (T8 is not blocked by it technically; Aaron asked for it first).


---

## STAGE 2: Shared engine (M2)

### Wave 1

#### T8 `analysis.json` schema, event model and job runner
Split into five sub-tasks (2026-11-11) so only the design step needs Opus. **T8 as a dependency means T8a–T8e all done**; every later task that lists T8 waits for T8e. One commit per sub-task.

Order: T8a ∥ T8c → T8b ∥ T8d → T8e.

##### T8a Schema v1 and shared event model
- **Needs:** CP1 · **Model:** Opus 5.5 · **Effort:** xhigh · **Size:** M · *(every later task reads this schema; only design step kept on Opus)*
- **Build:**
  - Dataclasses for:
    - song-level fields;
    - per-stem note events and drum hits;
    - lyrics;
    - per-span confidence;
    - the detector named on every field.
  - A shared note **event model**, also used by the chart parser (S2) and the chart writer (T17).
  - Schema version field and a short ADR.
- **Done when:** the dataclasses import, and the ADR lists each field with its consumer task.
- **Findings (T8a, 2026-11-11):**
  - Built `engine/t2/schema/{events,analysis}.py`, `docs/adr/008-analysis-schema-v1.md` (Proposed until T8e), and 7 unit tests (`test_schema_model.py`).
  - One event model for detector output and charts: a `Track` with `difficulty=None` is "what was heard"; a `Chart` holds one `Track` per part × difficulty. Drums use `DrumHit` (STRUM shape), everything else `Note` (pitch and/or lane).
  - Every detected field is `Detected[T]` (detector, status, value, error/remedy, checks). This one envelope covers F2.3, AC7, T15 overrides and T8d's all-`pending` skeleton.
  - Stems are keyed by the part they feed (keys ← `htdemucs` `other`, per ADR-007), and parts separately, so vocals can carry `harm1..3`.
  - `.chart` lane numbers are used as lane values; raw flags and resolved meaning (`Note.kind`, `DrumHit.cymbal`) are both kept for S2's lossless rule.
  - Added `TempoMap.seconds_at/tick_at` as the one tick conversion S2 and T17 must share, and `field_types()` to resolve `Detected[T]` for T8b.
  - Not done: serialisation, JSON Schema and validator (T8b). No pydantic or jsonschema in the env yet; T8b may add `jsonschema` (MIT).

##### T8b JSON Schema, validator and fixture
- **Needs:** T8a · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** S
- **Build:** JSON Schema export from the dataclasses, a `validate` function, round-trip tests, and a hand-built fixture `analysis.json`.
- **Done when:** the fixture validates, a corrupted copy is rejected, and round-trip is lossless.
- **Findings (T8b, 2026-11-11):** see `tasks/findings/T8b.md`.
  - `engine/t2/schema/io.py`: `to_dict`/`from_dict`, `json_schema()` (draft 2020-12, generated from the dataclasses, strict), `validate(data) -> list[str]` (version major, then structure, then semantic rules, each error prefixed with its JSON path), atomic `dump`, validating `load`, `SchemaError`; `t2 schema export`.
  - Committed `analysis.schema.json` (a test fails if it drifts from the dataclasses) and fixtures `minimal.json` (every type) and `skeleton.json` (all `pending`).
  - 36 tests: both fixtures validate, 20 corrupted copies are rejected with their path, `load → dump → load` is equal and the second dump is byte-identical. Coordinator re-checked after merge: 249 unit tests pass.
  - Added `jsonschema` (MIT). No schema defects found; dataclasses unchanged.
  - Not done: no `default`s in the schema, placeholder `$id`, a track's contents are not checked against its part (ADR-008 states no such rule).

##### T8c Stage runner and cache keys
- **Needs:** CP1 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** S · *(independent of the schema; runs alongside T8a)*
- **Build:** a stage interface and runner. Cache key = (audio hash, stage, settings, version). Per-stage timing.
- **Done when:** a stage re-run with the same inputs is a cache hit, and changing a setting invalidates only that stage and later ones.
- **Findings (T8c, 2026-11-11):** see `tasks/findings/T8c.md`.
  - `engine/t2/jobs.py`: `Stage(name, version, run, settings, deps)`, `run_stages(stages, audio_path, cache_root, force=)` → `RunRecord` of `StageRecord(stage, key, status, hit, seconds, error, remedy, outputs)`; 12 unit tests.
  - Key = sha256 of (audio hash, stage, canonical settings, version, upstream keys), so a changed setting misses only that stage and later ones. `StageError` → failed, not cached; dependants skipped; independent stages still run.
  - Real check: a two-stage pipeline on a synthesised 1 s WAV re-ran as 2 hits in about 2 ms.
  - Not done: the runner emits its own final `done` line (T8d decides), a cache hit does not re-check files inside the entry, no `stem` messages, stages run serially, `separate/cache.py` keeps its own layout.

##### T8d `t2 run` wiring
- **Needs:** T8a, T8c · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** S
- **Build:** `t2 run <file> --out <dir>`: ingest → separate (per T7) → `analysis.json` skeleton with detector fields empty.
- **Done when:** one real song produces a skeleton that passes T8b's validator.
- **Findings (T8d, 2026-11-11):** see `tasks/findings/T8d.md`.
  - `engine/t2/pipeline.py` + `t2 run <file> --out <dir> [--force STAGE]`: stages ingest → one separation stage per ADR-007 model (`htdemucs_ft` drums+bass, `htdemucs_6s` guitar, `melband_roformer` vocals, `htdemucs` `other` → keys) → `analysis.json` skeleton. Stems are hardlinked or copied to `<out>/stems/{drums,bass,guitar,keys,vocals}.flac`. A failed model leaves its stems `failed` and the rest `ok`. 8 unit tests, no GPU.
  - Real song: `A Day To Remember - Best Of Me` (207.9 s, single `song.opus`). Run 1: 117 s wall, cold. Run 2: 1 s wall, all 5 stages cache hits. Peak VRAM 2057 MB (`htdemucs_ft`), below ADR-007's 4.3 GB; the measurement methods probably differ (not checked).
  - At merge, the coordinator switched `write_analysis` to T8b's `io.dump` (it now validates before writing) and resolved a `cli.py` conflict (both subcommands kept). T8d's real `analysis.json` validates with 0 errors. 257 unit tests pass.
  - App protocol: one `stem` line per stem, then one final `done` with `command="run"`, `status` complete/partial, `failed_stems` and the `analysis` path (the runner's own `done` is turned off here).
  - Not done: YouTube and stems-folder ingest (T14); title/artist from `song.ini` (untagged opus gives null); `--force separate.X` still hits the separation cache under `T2_DATA\songs\<sha>`; a file deleted inside a complete cache entry raises instead of being recorded as failed.

##### T8e Real-song check and timing
- **Needs:** T8b, T8d · **Model:** Haiku 5.5 · **Effort:** low · **Size:** S
- **Build:** run one real song through `t2 run`, validate the output, re-run and time it.
- **Done when:** one real song validates, and a re-run finishes in under 30 s (AC6).
- **Findings (T8e, 2026-11-11):** **PASS** on both criteria; see `tasks/findings/T8e.md`.
  - Song: `Wolfmother - Back Round` (240.3 s, single `song.opus`, test split), output `F:\transcriber-2\out\t8e\wolfmother-back-round\`.
  - Run 1 (cold): 124.2 s wall, status complete, 5/5 stems `ok`, peak VRAM 2216 MB. Run 2: **1.02 s wall** including `uv run` start-up, all 5 stages cache hits (AC6 < 30 s).
  - `analysis.json` validates with 0 errors after both runs (re-checked by the coordinator). 257 unit tests pass.
  - Not measured: stem quality by ear; AC5 (≤15 min with every detector) waits for T12. Run 2's `peak_vram_mb` is carried from the cached run, since no separation ran.
- **T8 summary:** schema v1 (ADR-008), stage runner, validator and `t2 run` skeleton done on two real songs. ADR-008 accepted by Aaron on 2026-11-11.
- **T8 follow-up fixes (2026-11-11, Aaron: "fix the problems and open items"):**
  - `--force separate.X` now re-separates: `StageContext.refresh` is True for stages named in `force` and reaches `runner.separate_file(refresh=True)`, which skips the `T2_DATA\songs` lookup and overwrites that entry. Stages re-run only because an upstream stage was forced (`--force ingest`) still reuse it. Real check on Wolfmother: `separate.htdemucs` ran on CUDA (9.1 s, 1077 MB), the other stages stayed hits.
  - A file deleted or truncated inside a complete cache entry is now a cache miss: manifests record `files` (name -> bytes) and `lookup` checks them, so the stage re-runs instead of raising `FileNotFoundError`. Older manifests without `files` are trusted. Real check: deleted `keys.flac` from the `separate.htdemucs` entry, re-run completed; next re-run all hits in 0.92 s.
  - VRAM checked, no discrepancy: T5 and `t2 run` both use `torch.cuda.max_memory_allocated`. ADR-007's 4.3 GB is T5's maximum, from a 10-minute song; T5's `htdemucs_ft` median is 2,344 MB, which matches 2,057 MB (208 s) and 2,216 MB (240 s) here. Peak grows with song length.
  - 262 unit tests pass (5 new).

### Wave 2 (parallel)

#### T9 Song-level detectors and chord ADR
- **Needs:** T8 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:**
  - Copy v1's tuning, `beat-this` rhythm, key and chroma chords (chroma is the default).
  - Try Chordino only if a prebuilt `vamp` wheel installs without MSVC; record the result in an ADR (open question 1).
- **Done when:** these fields are filled for 3 real songs, and v1's unit tests for these modules pass in the new home.
- **Findings (T9, 2026-11-11):** **Done.** Stages `detect.tuning`, `detect.key`, `detect.rhythm` (beat-this, CUDA under the GPU lock) and `detect.chords` (chroma); tuning, key and chords filled and valid for Wolfmother, A Day To Remember, Foo Fighters (about 18–20 s per song); v1's 302 tests pass in `t2/detect`. **Open for Checkpoint 2:** ADR-009 **Proposed** (chroma default, Chordino optional because `vamp` has no Windows cp312 wheel); v1's chroma defaults gave 0 chords on real mixes, so the stage uses no-chord prior 0.60 / self-transition 0.55; root agreement with Chordino 51–67% on the mix vs 61–73% on stems (stems would make chords depend on separation: Aaron's call); key confidence low on Everlong (drop D). beat-this beats are in the `detect.rhythm` stage outputs (`song.beats_from_outputs()`), not yet in `analysis.json` (T13c). See `tasks/findings/T9.md`.

#### T10 Drums via STRUM adapter
Split into four sub-tasks (2026-11-11) so only the mapping design needs Opus. **T10 as a dependency means T10a–T10d all done.** One commit per sub-task.

Order: T10a ∥ T10b ∥ T10c → T10d. T10b and T10c need only this interface, not T10a's finished mapping:

`transcribe_drums(stem: Path, *, tempo_bpm: float, phase_offset_ms: float, device: str) -> DrumResult(hits: list[DrumHit], device_used: str, peak_vram_mb: float | None, seconds: float)`, with `DrumHit` from `t2.schema.events`. T10a may change it only by editing this line and telling the coordinator.

##### T10a STRUM drum adapter and mapping
- **Needs:** T8, T2 · **Model:** Opus 5.5 · **Effort:** high · **Size:** M · *(adapting STRUM's monolith; the mapping decides what every later drum number means)*
- **Build:**
  - `engine/t2/transcribe/strum_drums.py` calls STRUM's `transcribe_drums` on the `htdemucs_ft` drum stem through `strum_loader`.
  - Decide where `tempo_bpm` and `phase_offset_ms` come from. STRUM needs a tempo and takes a phase offset, and T9/T13 do not exist yet. Recommended: STRUM's own audio analysis, logged in the result; T13 reconciles it later.
  - Map STRUM's lanes, cymbal/tom markers, velocity and confidence onto `DrumHit`. Anything dropped is listed with the reason.
  - Peak VRAM and the CPU fallback.
- **Done when:** one real song gives drum hits, and every STRUM drum lane is either mapped or listed as dropped.
- **Findings (T10a, 2026-11-11):** **Done.** Wolfmother - Back Round: 1,731 hits, all 5 STRUM lanes mapped, none dropped; CUDA peak 1,088 MB; `t2 run` end to end validates. Tempo source = STRUM's own mix analysis; hits in audio seconds; drumsep off (assets missing); velocity, tick and per-hit confidence dropped (STRUM has none). See `tasks/findings/T10a.md`.

##### T10b Drum stage wiring
- **Needs:** T8 (interface above) · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** S
- **Build:** a `detect.drums` stage in `t2 run` (a T8c `Stage`), cached on (stem, settings, version). It writes the drums field as `Detected` with the detector named. A failure is recorded as `failed` with its remedy, and the other stages still finish. Tests use a fake adapter, no GPU.
- **Done when:** `t2 run` with the fake adapter fills the drums field and the output validates; an injected failure leaves the other stages intact.
- **Findings (T10b, 2026-11-11):** **Done.** `detect.drums` stage with injectable adapter and tempo source; fake-adapter tests fill and validate, injected failure is isolated. The default-tempo test was replaced in T10a once the default became real STRUM.

##### T10c Onset-F1 module and drum score against T4b charts
- **Needs:** T8 (interface above), T4b · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** S
- **Build:**
  - `engine/t2/bench/onset_f1.py`: onset F1 per lane, ±100 ms tolerance, global offset search (STRUM's `eval_benchmark.py` method), reusing `eval/metrics.py` where it fits. T11, S5, S6c and T20 reuse it, so it is built once.
  - A drum scorer that reads the reference drums from a T4b audio-matched chart with `data/chartio.py` (S2's parser does not exist yet).
- **Done when:** a chart scored against itself gives 100%, the same chart shifted by 40 ms recovers the shift and scores 100%, and a shuffled chart scores near the floor.
- **Findings (T10c, 2026-11-11):** **Done.** `t2.bench.onset_f1` + `t2.bench.drum_score` + `t2 bench drums`; self 100%, 40 ms shift recovered at 100%, shuffled floor about 0.20–0.34. See `tasks/findings/T10c.md`.

##### T10d Real-song drum check
- **Needs:** T10a, T10b, T10c · **Model:** Haiku 5.5 · **Effort:** low · **Size:** S
- **Build:** run 3 real songs through the drums stage and record peak VRAM per song against the 6 GB limit, plus any CPU fallback. Score 5 T4b songs with T10c. Write the table into `tasks/findings/T10d.md`.
- **Done when:** drum hits for 3 real songs with peak VRAM within 6 GB (CPU fallback recorded otherwise), and drum F1 for 5 songs logged.
- **Findings (T10d, 2026-11-13):** **Criteria met, result poor.** 5 real songs gave 252-2,676 drum hits, run peak VRAM 1.8-2.8 GB, no CPU fallback. Drum F1 on 5 songs is 0.01-0.17, below T10c's shuffled floor (0.20-0.34); kick and snare 0.000 on 4 of 5; offsets up to +200 ms (edge of search window). Cause not found (alignment, scorer or drumless inputs). Def Leppard has no mix file; 3 Doors Down substituted. **Open for Checkpoint 2.** See `tasks/findings/T10d.md`.

#### T14 Inputs, failure isolation, runtime
- **Needs:** T8 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:**
  - YouTube via yt-dlp (StemKit's approach) and a pre-split stems folder as inputs.
  - A failing detector is recorded and the other stems still finish (AC7).
  - Timings per stage.
- **Done when:** an injected failure leaves the other outputs intact. AC5 (≤15 min for a 4-minute song, VRAM reported) is re-checked after T12.
- **Findings (T14, 2026-11-11):** **Done.** YouTube input (yt-dlp, Unlicense; CC test video, 11 s download) and stems-folder input (name matching, `drums_1..4` summed, `rhythm` as bass only when no `bass` file) both run on real material and validate. Any stage exception is now recorded as failed with a remedy (AC7); an injected corrupt `guitar.ogg` left the other four stems and stages intact. Schema gaps noted, no dataclass changed: `Source` has no uploader/video id (uploader goes in `artist`). AC5 not re-checked (after T12). At merge the coordinator moved the unit-test detector fakes to a shared `conftest.py` (T14's stems test ran real STRUM otherwise). See `tasks/findings/T14.md`.

### Wave 3 (parallel)

#### T11 Guitar and bass via STRUM
- **Needs:** T10 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:** the same adapter pattern on `htdemucs_6s` stems; `STRUM_*_BACKEND` exposed as a setting.
- **Done when:** guitar and bass notes for 3 real songs; F1 logged on 5 T4b songs with T10c's module.
- **Findings (T11, 2026-11-11):** **Done.** `detect.strum_tempo` (STRUM mix tempo, once per song; drums now read it), `detect.guitar` / `detect.bass` fill `parts.guitar` / `parts.bass`; notes in audio seconds. Vendored STRUM never ran its learned fret mapper (`viterbi_fret_decode.py` is a shim pasted over the real decoder: SyntaxError, silent rule-mapper fallback); the adapter loads the real decoder without touching `vendor/`. 6 real songs validate (guitar ~10 s, bass ~4 s, peak 0.4-0.8 GB). F1 on 5 T4b songs (stems summed into a mix: only 2 Tier 1 test songs ship a single mix): guitar lane 0.40 / onset 0.67, bass lane 0.26 / onset 0.74. Merge: `uv sync` drops the hand-installed `vamp` wheel (tuning fails until reinstalled). See `tasks/findings/T11.md`.

#### T13 Tempo map and sections
Split into four sub-tasks (2026-11-11). **T13 as a dependency means T13a–T13d all done.** One commit per sub-task.

Order: T13a ∥ T13b → T13c → T13d.

##### T13a Tempo reconciliation and disagreement rule
- **Needs:** T9, T10 · **Model:** Opus 5.5 · **Effort:** high · **Size:** M · *(the disagreement rule decides what gets flagged for review)*
- **Build:**
  - `reconcile_tempo(strum_grid, beat_this) -> (TempoMap, list[Span])`: STRUM's grid-aligned BPM/phase cross-checked against `beat-this`.
  - Fix the disagreement thresholds (BPM, phase in ms, tempo changes, time signatures) and how a disagreement becomes a low-confidence `Span`.
  - A short ADR. Unit tests on hand-built agreeing and disagreeing inputs.
- **Done when:** the function and ADR exist, and the tests show the flag fires on disagreement and stays quiet on agreement.
- **Findings (T13a, 2026-11-11):** **Done.** `t2.tempo.reconcile.reconcile_tempo` returns `Reconciled(tempo_map, review, confidence, stats)` (schema `ReviewSpan`, not `Span`). Map keeps STRUM's tempo; beat-this checks it; flags `tempo_disagreement` + kind (bpm, phase, octave, meter). ADR-010 **Proposed** for Checkpoint 2; thresholds not yet tried on real songs (T13d). 17 unit tests. See `tasks/findings/T13a.md`.

##### T13b Sections adapter
- **Needs:** T10 (adapter pattern) · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** S
- **Build:** STRUM's section classifier (`section_router.py` and its call in `batch_pipeline`) through `strum_loader`, mapped to schema `Section` with confidence, on T10a's pattern.
- **Done when:** sections for one real song validate against the schema.
- **Findings (T13b, 2026-11-11):** **Done.** `t2.transcribe.strum_sections.detect_sections(mix, *, tempo_bpm, ...)`; Wolfmother's 7 sections validate. STRUM's `section_classifier` labels playing style per second, not song parts, so the adapter uses `ChartEnhancer.detect_song_sections` (librosa heuristic, CPU, no confidence). Labels match the chart poorly (STRUM: 4 verses where the chart has verse/prechorus/chorus): treat sections as low-trust. Coordinator fix at merge: `strum_loader` pre-empts STRUM's import-time `logging.basicConfig(INFO)`. See `tasks/findings/T13b.md`.

##### T13c Wire tempo map and sections into `analysis.json`
- **Needs:** T13a, T13b · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** S
- **Build:** a stage that fills the tempo map, time signatures and sections. A synthetic click track with a known tempo change (rendered locally, no vendored audio) and one without, as fixtures.
- **Done when:** the flag fires on the tempo-change fixture and stays quiet on the other; the output validates.
- **Findings (T13c, 2026-11-13):** **Done.** Stages `detect.tempo` (reconcile STRUM grid + beat-this, fills tempo/time signatures/review spans) and `detect.sections`. Flag fires on the click-track tempo change, quiet on the constant one; 683 unit tests pass (11 new). Wolfmother validates; flag fires on 5 spans (grids drift 75-140 ms). Gaps: `Provenance` has no second-detector slot. See `tasks/findings/T13c.md`.

##### T13d Real-song tempo check
- **Needs:** T13c · **Model:** Haiku 5.5 · **Effort:** low · **Size:** S
- **Build:** run 3 real songs, plus one T4b song whose chart has tempo changes (pick from the index). Record the tempo map, sections and flagged spans in `tasks/findings/T13d.md`.
- **Done when:** the tempo map and sections are in `analysis.json` for 3 real songs, and the result of the flag on the tempo-change song is recorded.
- **Findings (T13d, 2026-11-13):** **Done.** Wolfmother, Garbage, No Doubt validate with tempo map and sections. Against chart beats, beat-this is right where it disagrees with STRUM (2-16 ms vs STRUM 35-52 ms off on Kings and Queens). Garbage map is half-time (80 vs chart 160): flagged as octave. Kings and Queens: both detectors same wrong octave, so octave rule quiet; the 332-338 s tempo burst is not flagged. No Doubt bpm/phase flags look like noise. Thresholds untouched: **Aaron's call at Checkpoint 2 (ADR-010).** See `tasks/findings/T13d.md`.

### Wave 4

#### T12 Vocals and keys
- **Needs:** T11 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:**
  - Vocals: STRUM's Whisper + pYIN path; lyrics text from v1's LRCLIB lookup first (only artist/title/duration leave the PC).
  - Keys: v1's piano detector on the keys stem, with STRUM's keys charter as the alternative for lanes.
- **Done when:** vocal notes with lyric words, and keys notes, for 3 real songs. AC5 is re-checked end to end here.
- **Findings (T12, 2026-11-13):** **Done.** `detect.vocals` (faster-whisper + pYIN, LRCLIB lyrics first) and `detect.keys`; 3 real songs validate (vocals 328-411 notes with lyric words, keys 270-2,521). **AC5 met:** 4-minute song cold in 312 s (limit 900 s), peak VRAM 2,238 MB. Gaps: Whisper dropped the first words on one run; keys on Frank Turner is guitar bleed in the `other` stem; keyboard check off by default; no F1 for vocals/keys. 741 unit tests pass. See `tasks/findings/T12.md`.

### Wave 5

#### T15 Tab, MIDI and reference-chart overrides
- **Needs:** T12, T4b · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:**
  - Guitar Pro/MIDI parsing (licence-checked library).
  - A CH chart folder as reference: CH tools parser, Chorus Encore client, alignment with the offset finder.
  - An override replaces or checks a stem's output, and is labelled as the source.
- **Done when:** a song with a known-good chart gets its drum lane from the chart, aligned within 20 ms.
- **Findings (T15, 2026-11-13):** **Done.** PyGuitarPro 0.11 (LGPL-3.0, .gp3-.gp5 only) and mido (MIT); `--reference-chart` / `--override-parts` label the lane `source: reference`. Drum lane from the chart aligned within 20 ms on 3 real songs (offsets +8.5 to +12.1 ms, residual medians 2.7-9.0 ms). `min_ncc` 0.08 to 0.25 and `min_ratio` 1.25 to 1.05 recalibrated on real data. **T10d's drum F1 explained:** the CH `song.ogg` has no drums, so the drum stem was noise; with drums in the audio STRUM scores lane F1 0.73 / 0.89 / 0.82. Not done: no real GP/MIDI tab file, Chorus Encore never called live, guitar/bass check mode not run on real output, T10d's songs not re-run with real drums. 764 unit tests pass. See `tasks/findings/T15.md`.

---

## STAGE 2F: Evaluation repair (v4, 2026-11-30)

Why: T10d and the Kings and Queens tempo run used drumless audio; every score so far uses an offset fitted on the scored notes, unvetted charts as truth, summed stems instead of real releases, n=4–5 with no intervals, and onset F1 only. Detail for R1, R2, R6, R8–R13, R15–R22 is in `tasks/plan-checkpoint2-followups.md` (§A–§D); the rules are SPEC.md §5 "Evaluation rules" and F3.4.

Rules for this stage: no scored run before R5 exists, except R6's repair check; nothing is tuned on the locked set; Aaron's inputs (audio files, tab files, ratings) are asked for once, in one batch, when R9 is done.

### Wave 1 (parallel, no decisions needed)

#### R1 Input guard
- **Needs:** — · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** S
- **Build:** follow-ups §A "Input guard": `t2 run` and every bench refuse or sum a lone `song.*` that has instrument stems beside it; summed mixes include every `drums_N` and leave out `crowd`/`preview`; the scored instrument must be non-silent in the input; drum-stem RMS logged with STRUM's envelope screen.
- **Done when:** tests cover the lone-backing case, the summed case and a silent-stem case, and a real folder like T10d's is refused or summed.

#### R2 Audit earlier inputs
- **Needs:** — · **Model:** Haiku 5.5 · **Effort:** low · **Size:** S
- **Build:** for T11, T12, T14 and T13d, record which audio each run received and whether the scored instrument was in it. Mark each earlier finding valid or invalid in this file.
- **Done when:** a table in `tasks/findings/R2.md`.

#### R3 Read the evaluation papers
- **Needs:** — · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** S
- **Build:** read ChartGenEval (2607.12857, and its repo), An et al. (2610.14955), audio2chart (2511.03337) and STRUM (2605.12135, §evaluation). One page each: metrics they use, what transfers to 5-fret/drums/vocals, licences of code.
- **Done when:** `tasks/findings/R3.md` exists. Feeds R4, S6b and S7a.

#### R7 scan-chart
- **Needs:** — · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** S
- **Build:** check the licence; wrap it (vendored, external Node call, or ported checks, in that order of preference) as `t2.charts.scan`; map its issue codes to severities.
- **Done when:** it runs on 5 Tier 1 charts and on one deliberately broken chart, and the issues it finds are listed.

#### R8 STRUM leakage screen
- **Needs:** — · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** S
- **Build:** follow-ups §B "B-leak": work out what `vendor/strum/paper/holdout_inventory.json` and `holdout_check.txt` list; match the library index against STRUM's training sources by artist/title and audio fingerprint; tag each song `in-strum-train`, `strum-holdout` or `unknown`.
- **Done when:** counts per tag, and the method's known misses stated.

#### R16 Tab/MIDI known-answer tests
- **Needs:** — · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** S
- **Build:** follow-ups §C1: Slakh songs as override inputs per part, then with injected offset and tempo stretch.
- **Done when:** each case aligns or refuses clearly.

#### R17 Require a track choice
- **Needs:** — · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** S
- **Build:** follow-ups §C2: when more than one track qualifies, match by name or program, or require `--track`.
- **Done when:** a full-band file no longer maps one track to several parts.

#### R19 Tempo snapping check
- **Needs:** — · **Model:** Haiku 5.5 · **Effort:** low · **Size:** S
- **Build:** follow-ups §D "D-check": confirm whether drums, vocals and keys adapters return unsnapped audio-time onsets, as guitar/bass do.
- **Done when:** answer per adapter in `tasks/findings/R19.md`.

#### R21a Tempo halve/double override (D5; v5 tempo amendment, 2026-12-01)
- **Needs:** — · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** S
- **Build:** follow-ups §D D5 as a standalone task: a CLI override (`--tempo-scale 0.5|2`, per song, optionally per section) that halves or doubles the tempo map and re-grids the notes, plus a recorded `source: override` on the tempo field. No dependency on R19/R20; it is the escape hatch for octave errors whatever R20 decides.
- **Done when:** unit tests (map scaling, note re-gridding, sections) pass; on one real song a single ×2 doubles every tempo event's BPM and moves each note to the expected tick (same seconds, twice the beats), and ×2 then ×0.5 gives back the original chart (the round trip alone would pass a no-op).

#### R23 STRUM confidence probe (v5, A2; Aaron: "build the patch")
- **Needs:** — · **Model:** Sonnet 5.5 (built 2026-12-01 in the A2 session) · **Effort:** medium · **Size:** M
- **Build:** `t2.transcribe.strum_probe`: runtime wrappers, active only during our adapter's call, that record the probabilities STRUM's models already compute, with `vendor/` untouched (SPEC F2.2, §7):
  - drums: V14 onset peak height (`detect_onsets_v14`'s `find_peaks` input) and the final per-class probabilities `build_chart` receives; a hit's confidence is the onset height times the probability of its lane's class; hits with no captured onset within 25 ms are `source=rule`;
  - guitar/bass hybrid: the onset CRNN's peak height (`GuitarNeuralCharter.peak_pick` input) and basic-pitch amplitude;
  - if a wrapped function is missing or changes signature, the adapter runs unwrapped, confidence stays None, and a warning says why.
  - `ADAPTER_VERSION` bumped in both adapters.
- **Done when:** unit tests cover matching, rule-added hits and the fallback; one real song per adapter has confidence on ≥90% of model hits, and outputs other than confidence are byte-identical to the unwrapped run.

#### R24 nightq overnight queue (v5, A2; own project)
- **Needs:** — · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:** `~/Projects/nightq` per its `SPEC.md` and `tasks/plan.md`: job files, one-at-a-time runner with GPU/AC/disk guards, crash recovery, morning report, Windows scheduled task. Transcriber 2.0 is its first user (R25, T20c, R15 runs).
- **Done when:** nightq's AC1–AC5 pass on this laptop.

#### R26 `t2 chart diff` (v5, A2)
- **Needs:** — · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** S
- **Build:** compare two charts of the same song (draft vs finished) per instrument and difficulty; count edits by type: added, deleted, moved (same lane, onset moved ≤1 beat), re-laned, sustain changed; report edits ÷ final notes (HTER-style) and the spans edited, as JSON and markdown. `.chart` and `.mid` both.
- **Done when:** tests on synthetic edit sets recover the edit counts exactly; one real chart against a hand-edited copy matches a manual count.

### Wave 2

#### R4 Evaluation protocol v2 (design)
- **Needs:** R3 · **Model:** Opus 5.5 · **Effort:** high · **Size:** S · *(every later number depends on it)*
- **Build:** `tasks/findings/R4.md`, fixing before any scored run:
  - the independent offset estimate (which signal, which aligner, fallback when alignment fails) and the edge flag;
  - tolerances ±100/±50/±25 ms and timing error (after checking the CH hit window, SPEC §10.8);
  - lane metrics per instrument: per-lane F1, lane accuracy, fret-direction and chord agreement, drum tom/cymbal;
  - sustain agreement, vocals pitch and lyric timing;
  - bootstrap over songs (resamples, seed), and how a "drop beyond noise" is decided for regression baselines;
  - the dev/locked split policy and the locked-run log format;
  - metric mutation tests (shift, drift, deleted section, lane swap, random add/delete) and the expected direction of each;
  - report provenance fields;
  - which metrics are gates now and which are only reported (SPEC AC9: no lane gate before a baseline exists).
  - **v5 (A2):** adopt SPEC F3.4's A2 sustain, vocals and keys metrics and §5's regression rule and mutation table as written; R4 only fixes parameters left open there (bootstrap resamples, seed, the canonicalisation code path) and states drums and guitar as the first-reported instruments.
- **Done when:** the note is written and the report table layout is fixed.

#### R16b Aligner fixes from R16 (added 2026-12-01; parallel to R4)
- **Needs:** R16 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** S
- **Why:** `tasks/findings/R16.md` findings 2–4. The T15 aligner refuses 7 of 79 unmodified Slakh stems (9%; 4 drums) because periodic parts give a second correlation peak at a beat multiple (`peak_ratio` 1.00–1.05 < 1.05), and parts under 96 hits skip the drift check (`window_spread_s = None`), which let Track00015 guitar at x1.002 pass as tight.
- **Build (test-first, Prove-It):**
  - ambiguous peaks: accept when `peak_ratio` is below threshold only if the peaks-method and xcorr offsets agree within 20 ms and the match rate is high; otherwise refuse with "ambiguous between beat multiples" instead of "no clear correlation peak". Track00019 bass (-228 ms) must stay refused.
  - sparse parts: below 96 hits use fewer windows (4, then 2) or compare first vs last quarter, so drift is tested on every part with ≥ ~16 hits; below that, flag "too few hits to test drift".
  - refusal text says "tab and recording differ in tempo" when ncc is near zero on a part with many hits.
  - do not move the T15 thresholds that were calibrated on real songs without re-running the T15 real-song cases.
- **Done when:** the R16 Slakh bench (`python -m t2.bench.slakh_override`) shows ≤1 false refusal on unmodified stems, 0 WRONG, the Track00015 stretch refused or flagged, Track00019 bass still refused, and T15's real-song tests still pass; results appended to `tasks/findings/R16b.md`. R5 and R18 wait for it.

### Wave 3

#### R5 Evaluation v2 implementation
- **Needs:** R4, R16b (the offset estimate uses the aligner) · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:** extend `t2.bench.onset_f1` / `drum_score` per R4; mutation tests for every metric; provenance in every report; locked-run log.
  - **v5 (A2):** the mutation suite is `tests/unit/test_metric_mutations.py` with SPEC §5's table (expectations written first); the regression rule and baseline file (`--accept-baseline`) live here; vocals/keys/sustain metrics come from R27's readers.
- **Done when:** self = perfect on all metrics, each mutation moves its metric the expected way, and T11's cached outputs re-score without re-running detectors.

#### R27 Vocals, keys and sustain readers and metrics (v5, A2)
- **Needs:** R4 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M · *(parallel to R5; R5 wires them into the bench)*
- **Build:** `chart_ref.py` reads PART VOCALS (notes, lyric events with markup, phrases 105/106, pitchless `#`/`^`) and PART KEYS; metric functions for SPEC F3.4's A2 vocals set (COnP, octave-folded COnP, COn, pitchless agreement, phrase F1, word onset error), keys (the guitar set), and sustains (sustain-vs-tap F1; canonicalised length within one 1/16 step; IoU).
- **Done when:** each metric passes the identity, empty and mutation cases in R5's suite, and 3 real Tier 1 charts with vocals parse with lyric counts matching the file.

#### R9 Chart-quality gate spec and rubric
- **Needs:** R4 · **Model:** Opus 5.5 · **Effort:** high · **Size:** M
- **Build:** a short `SPEC-chart-gate.md` from follow-ups §B3 (leakage, sync/drift, phantom notes, missing parts, drum lane plausibility, hygiene via R7, Aaron's rating), the rating rubric (shared with SPEC AC14), the mutation set, and the calibration protocol (thresholds on one half of ratings, tested on the other). Then one batched request to Aaron: songs to rate, ≥5 real-release audio files for songs with good charts, and 3 tab/MIDI files.
- **Done when:** Aaron approves the spec.

### Wave 4 (parallel)

#### R6 Drum repair run and tempo rerun
- **Needs:** R1, R5 · **Model:** Haiku 5.5 · **Effort:** low · **Size:** S
- **Build:** follow-ups §A3: Set 1 (T10d's five plus "Foolin'") with correct summed audio, both arms (mix→separation→STRUM, chart stems→STRUM); Kings and Queens tempo with its drums. Report with R5's metrics. Diagnostic only, not a headline.
- **Done when:** `tasks/findings/R6.md`, controls first, and T10d/T13d findings annotated as superseded.

#### R10 Gate metrics design
- **Needs:** R9 · **Model:** Opus 5.5 · **Effort:** high · **Size:** S
- **Build:** exact definitions and initial thresholds for each automated gate check, using no detector under test.
- **Done when:** `tasks/findings/R10.md`.

#### R12 Rating sheet, then Aaron rates
- **Needs:** R9 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** S, plus Aaron's time
- **Build:** a blind rating sheet for about 20 songs, drums first, damaged charts mixed in, tier and scores hidden.
- **Aaron's reply, part B (`tasks/findings/R9-aaron-reply.md`, 2026-12-05):** draw from his **38 kept songs** (25 of the C list, 5 played-and-qualifying, 8 played-artist under 4 min), not the original 30. Regular 4-lane kit (four pads, kick pedal), no cymbal pads, so the kit-mapping anchor must not ask him to judge cymbal-vs-tom lanes. 2x kick off. Daytime only (say so on the sheet; no other time limit). Keep the seeded selection (damaged charts and the repeat) over the 38, fix the code order **before** selecting, ratings blind to the charter. **Selection bias:** 13 of the 38 were chosen by Aaron for familiarity, not random; record this in R12's findings.
- **Done when:** Aaron's ratings are in `T2_DATA` and summarised in `tasks/findings/R12.md`.

#### R14 Real-release arm
- **Needs:** R5, Aaron's audio files · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** S
- **Build:** for ≥5 songs Aaron supplies (owned files or YouTube via T14), align each to its chart with the T15 aligner, check alignment by ear on 3, and register them as a real-release test arm. Never commit or upload the audio.
- **Aaron's reply, part C (`tasks/findings/R9-aaron-reply.md`, 2026-12-05):** "youtube ok all 8". He owns no release files, so pull the official uploads for all 8 rows via the existing YouTube path (T14). YouTube uploads may be a different master or edit, so the length and alignment checks decide which rows count; AC9 still needs at least 5 to pass. The Dire Straits row (row 5) must match the 5:41 chart cut. Official channel uploads only; record each URL and its length in `tasks/findings/R14.md`; keep the audio on F: and never commit it. R14 stays blocked on R13; this only removes the input blocker.
- **Done when:** the arm is in the index with alignment offsets and a drift check.

#### R18 Real tab/MIDI files
- **Needs:** R16, R16b, R17, Aaron's files · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** S
- **Build:** follow-ups §C3.
- **Aaron's reply, part D (`tasks/findings/R9-aaron-reply.md`, 2026-12-05):** the originals (Wolfmother, No Doubt) do not work and paid Guitar Pro sources are ruled out. Use `F:\transcriber-2\inputs\r18-tabs\Led Zeppelin - Black Dog.mid` (D1 tempo drift; 150 BPM, 38 time-signature changes, drums/bass/2 guitars plus a decoy 'Vocal' track on a distortion-guitar program) and `...\Led Zeppelin - Gallows Pole.mid` (D3 full band and track picking; 84 BPM; decoy tracks Bagpipe, Pad, mandolin, banjo, fiddle). D2 repeat signs: no free source and MIDI cannot carry repeats, so it is an **untested gap**, covered only by synthetic tests and never to be claimed as tested on real files. Both MIDIs are fan transcriptions on a fixed grid, so R18 judges alignment, not note accuracy against them. Files stay on F:, never committed.
- **Done when (amended):** results for the 2 real files plus the D2 gap recorded in `tasks/findings/R18.md`.
- **Done when:** results for 3 real files in `tasks/findings/R18.md`.

### Wave 5 (parallel)

#### R25 Noise floor and regression baseline (v5, A2)
- **Needs:** R5, R24, R13's dev set (or R6's Set 1 until R13 exists) · **Model:** Haiku 5.5 (queue and run) then Sonnet 5.5 (report) · **Effort:** low / medium · **Size:** S, ≈6–10 GPU hours overnight
- **Build:** queue 5 repeat runs of the unchanged pipeline on the dev set through nightq (fixed seeds, deterministic flags, cached separation reused only where the repeat is meant to exclude it, and say which); compute the per-metric noise floor and the MDE per SPEC §5; write the first baseline file.
- **Done when:** `tasks/findings/R25.md` gives the noise floor and MDE per instrument and metric (drums and guitar first), and a deliberately degraded run is classed as a regression by the rule.

#### R11 Gate implementation
- **Needs:** R10, R7, R8 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:** `t2 data gate` per R10, per song and per instrument, with mutation tests that show which damage each check catches.
- **Done when:** mutation results table, and the gate runs over the T4b test set.

#### R20 Tempo design
- **Needs:** R19, R6 · **Model:** Opus 5.5 · **Effort:** high · **Size:** M
- **Build:** follow-ups §D: D1 (beat-this map, smoothed), D3 (per-section refit), D4 (backbeat quarter-note inference: designed here, built in R21 only if R20 finds octave errors on more than one song), and the measurement (beats within 35 ms, worst 10 s window, octave, flag precision/recall) on ≥8 songs. D5 moved to R21a. D6 (tempo map from a supplied reference) is the fallback: checked 2026-12-01, T15 reads a reference chart's tempo map only to place its notes in seconds (`overrides/chart_ref.py`) and records a tab's `tempo_bpm` as metadata (`overrides/apply.py`); it does **not** replace the song's tempo map. R20 designs that replacement (incl. how it aligns via the T15 aligner). D2 dropped (D7 covers it).
  - **Drum snapping (R19, added 2026-12-01):** STRUM snaps drum hits to the 32nd grid of its own tempo (~90% on-grid), unlike guitar, bass, vocals and keys. Any tempo-map change (D1, D3, D6, R21a's halve/double) must therefore re-run or re-snap drums at the new tempo, not only re-stamp ticks. R20 decides which (re-run STRUM drums with the new tempo, or re-snap stored hits) and the cost, and the measurement includes drum grid fit after a map change.
- **Done when:** `tasks/findings/R20.md`, including the D4 build/no-build call with the octave-error count and the drum re-snap decision.

### Wave 6

#### R13 Calibrate gate, freeze sets
- **Ratings are sampled (Aaron, 2026-12-10):** they did not play songs through and missed all three damaged charts, so "trust yes" means the sampled parts looked right. If the gate rejects a real chart Aaron trusted, list it for Aaron to play in full before counting it against the gate. Note: `T2_DATA/ratings/r12/r12-rating-method-note.md`. R05 and R06 sync and trust were revised on Aaron's word (own calibration).
- **Needs:** R11, R12 · **Model:** Opus 5.5 · **Effort:** high · **Size:** S
- **Build:** set thresholds on half of Aaron's ratings, test on the other half; run the gate; score a sample of rejects to size the selection bias; freeze **dev** and **locked** sets per benchmark (drums, guitar, bass, vocals, keys, tempo, reducer), artist-disjoint and with STRUM-train songs excluded from any STRUM comparison.
- **Selection bias (from R12, 2026-12-05):** 13 of Aaron's 38 rated-pool songs were chosen for familiarity, not drawn at random (familiar songs are likely better charted); record this in R13's findings and account for it when sizing the bias from rejects.
- **Done when:** `tasks/findings/R13.md` with set manifests (song IDs only) and the gate's agreement with ratings on the held-back half.

#### R21 Tempo implementation
- **Needs:** R20, R21a (shares its re-gridding) · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:** R20's chosen options with tests; D4 only if R20 calls for it; D6, the tempo map taken from a supplied MIDI/tab/reference chart (`--reference-tempo`), labelled `source: reference`. D5 is R21a.
- **Done when:** tests pass and the dev songs run.
- **Split (boss ruling 2026-12-03, from `tasks/findings/R20.md` §7):** R21b D1 beat map + D4a level/fold (backbeat inference D4b dropped; review flag only); R21c D3 section refit; R21d D6 `--reference-tempo` + `TempoMap.origin_s`; R21e drum onsets persisted (detect.drums v5; ticks written only at chart-writing time, no re-snap); R21f `t2 bench tempo`; R21g GPU backfill via nightq; R21h dev tempo run and threshold tuning. R21b to R21f run in parallel; R21g goes on nightq after the R6 mix-fix and R25 repeats so it does not compete for the GPU.
- **R21d done-when additionally:** the schema version is bumped, the JSON Schema is re-exported, and a test shows a tempo map with no `origin_s` still loads.
- **D3 (R21c) NOT ADOPTED (boss, 2026-12-04):** on the dev songs it scored hit35 0.308 (R21h): it labels the wrong 16th as the beat and no threshold fixes it. Code default stays off; not rescued in R21i.
- **R21i (added 2026-12-04, boss):** fix D1's fit on dev songs only, with a baseline arm (raw beat-this + D4a level choice and fold, no D1 fit); plausibility clamp (no window tempo outside 0.5x-2x the song's duration-weighted median, nothing under 40 or over 300 BPM; one rule, not per song). If the baseline matches or beats fixed D1, the finding is 'drop the D1 fit'. Done when: octave fixes hold on Blink-182, Kings and Queens, Garbage; hit35 >= raw beat-this minus MDE; K&Q wrong-rate windows reported before/after; zero implausible tempi on the 17 arms; suite and ruff clean. Thresholds dev-tuned, re-confirm on R13; code defaults unchanged until R22.
- **R21h / threshold rule:** every R20 and R21h threshold is dev-tuned and must be re-confirmed on R13's locked set before R22 decides. A miss there is reported as a finding; do not re-tune on the locked set.

### Wave 7 (parallel)

#### R15 Headline instrument run
- **Needs:** R13, R14, R6 · **Model:** Haiku 5.5 (run) then Sonnet 5.5 (report) · **Effort:** low / medium · **Size:** S
- **Build:** follow-ups §A4, widened: drums, guitar and bass on the locked set with R5's metrics, both arms (summed stems, real releases), in- and out-of-envelope split, intervals; compare to STRUM per SPEC AC9.
- **Done when:** `tasks/findings/R15.md`, logged as one locked-set run.

#### R22 Tempo run and ADR-010
- **Needs:** R21, R13 · **Model:** Haiku 5.5 (run) then Opus 5.5 (decision) · **Effort:** low / high · **Size:** S
- **Build:** measure current STRUM map, D1 and D3 on the locked tempo set; update ADR-010.
- **R22 inputs from R21i/R21j (boss, 2026-12-04; do not fix before R22):** (1) worst10 is recall-only (a double-rate candidate scores 1.00): add a precision-aware variant to the tempo bench for R22; (2) on Kings and Queens beat-this has a half-beat shift (194-203 s) and is absent in the 6-12 s intro, which the baseline does not correct; (3) `clamp_beats` keeps the earlier beat of each 0.08 s double-fire pair, costing hits there. Also: the baseline emits beats, not tempo events, so R22 decides how to derive events for `detect.tempo`.
- **Threshold rule (boss, 2026-12-03):** all R20/R21h thresholds are dev-tuned. Re-confirm them on R13's locked set before deciding; report a miss as a finding and do not re-tune on the locked set.
- **Done when:** ADR-010 states the choice with numbers, and whether R28 is triggered (different methods win on different songs or sections).

#### R28a / R28b Section-wise tempo arbitration (D7, conditional)
- **Runs only if** R22 shows different methods winning on different songs or sections. Otherwise skipped, and ADR-010 says so.
- **R28a design:** Opus 5.5 / high / S. Grade STRUM, D1, D3 and D6 section by section with a judge independent of every candidate's own evidence (e.g. drum-stem onsets a candidate did not fit to); join the winners under beat-continuity constraints; flag weak spans for review.
- **R28b build and test:** Sonnet 5.5 / medium / M. Implement R28a; tune on the dev tempo set only.
- **Done when:** kept only if it beats the best single method on locked songs it was not tuned on (with intervals); otherwise dropped and recorded in ADR-010.

**═══ CHECKPOINT 2:** Aaron reviews `analysis.json` for 3 songs (one per input type), the timings, the chord ADR (ADR-009), R15's instrument report, R22's tempo decision (ADR-010) and the gate's results (R13).

---

## STAGE 2.5: Chart style analysis (`SPEC-chart-style.md`)

S1–S3 need only T4b and T8, so they may start in parallel with Stage 2 Waves 2–5. S4 onward waits for Checkpoint 2.

**v4 (A1):** S4–S7 use only charts that passed R13's gate (AC-S13), score with R5's metric set (AC-S15), report intervals, and tune only on dev splits. S3 may extract features for every chart; the gate filters afterwards.

### Wave 1

#### S1 Tiers and gold set
- **Needs:** T4b · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** S
- **Build:**
  - `engine/t2/style/tiers.yaml`. Tier 1 = exact `harmonix`/`neversoft` after stripping colour tags, or Rock Band DLC icons. Tier 2 = rbn/ccc/csc, C3, `edited-official`.
  - Exclusions: Fortnite, GH Live, STRUM output.
  - `t2 style index`: dedupe songs across versions, cap 10 per artist, splits that keep versions together.
- **Done when:** counts per tier × instrument × difficulty, plus excluded songs with reasons; the AC-S11 test passes.

### Wave 2

#### S2 Chart parser to the shared event model
Split into four sub-tasks (2026-11-11). **S2 as a dependency means S2a–S2d all done.** One commit per sub-task.

Order: S2a ∥ S2c → S2b → S2d.

##### S2a Encoding map and instrument-note decoder
- **Needs:** S1, T8 · **Model:** Opus 5.5 · **Effort:** high · **Size:** M · *(lossless parsing is decided by this table; every later chart number depends on it)*
- **Build:**
  - A written table in `docs/` mapping every Clone Hero / Rock Band encoding to the event model, in both formats: forced HOPO/strum, tap, open, sustains, pro drum cymbal/tom markers, disco flip, star power, solo.
  - Raw flags and resolved meaning are both kept (ADR-008).
  - A `.mid` decoder for the guitar, bass, drums and keys note tracks on that table. Reuses STRUM's parsers and the CH tools parser where they fit (licence checked).
- **Done when:** the table exists and the `.mid` decoder passes fixtures for every flag in it.

##### S2b `.chart` reader
- **Needs:** S2a · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:** the `.chart` text reader on S2a's table (note, special and event lines, sections, resolution), producing the same events as the `.mid` decoder.
- **Done when:** fixtures cover every flag, and one song written in both formats parses to the same events wherever the format allows.

##### S2c `.mid` meta, vocals and sections
- **Needs:** T8 (runs alongside S2a, separate module) · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:** tempo, time signatures, section events, text events, vocals with lyrics and harmonies (HARM1–3), into the event model.
- **Done when:** fixtures cover each of those event types.

##### S2d Cross-check on Tier 1 songs
- **Needs:** S2b, S2c · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** S
- **Build:** parse 20 Tier 1 songs and compare event counts per type with a second parser (STRUM's or the CH tools parser). List every mismatch.
- **Done when:** counts agree on all 20, or each mismatch is explained in `tasks/findings/S2d.md`.

### Wave 3

#### S3 Feature extraction
- **Needs:** S2 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** L
- **Build:** the §3 features per instrument × difficulty, plus the §3.6 chart-vs-audio features on songs with stems, written to `T2_DATA\style\features.parquet`.
- **Done when:** the known-answer checks pass (self-distance 0, doubled density doubles), and all Tier 1 songs have features.

### Wave 4 (parallel; needs CP2)

#### S4 Mine rules, guidelines, priors and profiles
Split into four sub-tasks (2026-11-11). **S4 as a dependency means S4a–S4d all done.** One commit per sub-task.

Order: S4a → S4b ∥ S4c → S4d.

##### S4a Rule schema and published-rule catalogue
- **Needs:** S3, CP2 · **Model:** Opus 5.5 · **Effort:** xhigh · **Size:** M · *(sets what every generated chart must obey)*
- **Build:**
  - Fetch and **read** the C3/RBN authoring docs and the CH format docs first, then STRUM's `c3_rules.py` and `chart_postprocess.py` claims.
  - The rule record (id, instrument, difficulty, check expression, threshold, severity, source, support, examples) as a schema with a validator.
  - Each published rule as a machine-checkable entry that cites its source passage.
  - Candidate templates for mining from spec §3, and the conditioning bins for priors (tempo, genre, stem activity).
- **Done when:** the published-rule YAML loads, every entry cites a source, the schema test passes, and the bins are written down.

##### S4b Mining engine
- **Needs:** S4a · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:** for each published rule and candidate template, compliance per tier, era and difficulty on S3's features, with the artist cap and S1's splits. Classify by the §4 table (rule ≥97% and every era with ≥30 charts; guideline 80–97%; prior otherwise). Attach support numbers and 2–3 example songs with timestamps.
- **v4 (A1):** classification uses the amended §4 table: opportunity counts, Wilson lower bound, and per-lineage (Harmonix, Neversoft) mining; one-lineage patterns are recorded as lineage conventions; too few opportunities gives "insufficient data" (AC-S14).
- **Done when:** a re-run gives identical output, a synthetic feature set at 100% and 90% compliance classifies correctly, a synthetic rule at 97% with only 30 opportunities is *not* classed as a rule, and the AC-S11 test passes on the mining input.

##### S4c Priors and charter profiles
- **Needs:** S4a · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:** conditional priors into `priors.json` on S4a's bins (pooled Tier 1 is the default; slices with too few songs fall back to it and say so). Profiles for charters with ≥30 charts, with the 5 features that most separate them (AC-S7).
  - **v5 (A2) gameplay prior** for T17f, per instrument: star power phrases per minute, phrase length in beats, gap between phrases, share starting on a downbeat, share ending on a sustain; drum fill length, spacing and gap after the preceding phrase; section count and minimum section length; Big Rock Ending frequency.
- **Done when:** `priors.json` and the profiles are written, and a thin slice falls back to the pooled prior with a note.

##### S4d Conflicts and rule review
- **Needs:** S4b · **Model:** Opus 5.5 · **Effort:** xhigh · **Size:** M · *(deciding what counts as a conflict is judgement; Aaron decides each one)*
- **Build:** compare the mined patterns with the published rules and write `docs/chart-style-conflicts.md` with evidence and example charts. Nothing is resolved without Aaron (AC-S8). Read the top mined rules against known CH conventions.
- **Done when:** the conflicts file and the complete rules YAML exist, and each rule has support numbers and real examples.

#### S5 Human agreement ceiling
- **Needs:** S3, CP2 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:** match songs with ≥2 charters (fingerprint/duration, artist/title) and score chart against chart with the onset-F1 metric (T10c's module; T20 reuses it). **v4:** R5's full metric set, both charts gate-passed, `edited-official` copies excluded, intervals reported (AC-S15).
- **Done when:** the ceiling per instrument at Expert from ≥10 songs (AC-S9), or blocked with the count found.

#### S7 Learned difficulty reducer
Split into four sub-tasks (2026-11-11). **S7 as a dependency means S7a–S7d all done.** One commit per sub-task.

Order: S7a ∥ S7b ∥ S7c → S7d. S7b and S7c need only the interface `reduce(expert: Chart, to: Difficulty) -> Chart`, which S7a may change by editing this line.

##### S7a Reducer design
- **Needs:** S3, CP2 · **Model:** Opus 5.5 · **Effort:** high · **Size:** M · *(what is learned and how it is scored decides whether AC-S10 means anything)*
- **Build:** a design note in `tasks/findings/S7a.md`:
  - rule set or small model;
  - features (beat strength, duration, pitch extremes, chord collapse, grid coarsening, per spec §3.1);
  - training target and note-level agreement metric against the human lower difficulty;
  - the held-out protocol on S1's splits.
  - **v4 (A1):** "better" means a bootstrap interval of the difference that excludes zero; density, chord rate and hand-movement ranges per difficulty and tempo (AC-S10); uses R3's notes on ChartGenEval and An et al.
- **Done when:** the design and the interface are fixed and written.

##### S7b Reduction dataset
- **Needs:** S2, S1 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:** Expert→Hard→Medium→Easy pairs from Tier 1 chart sets through S2's parser, split by S1 (versions together, artist cap). A test for AC-S11.
- **Done when:** the dataset and counts per instrument and step exist, and the split test passes.

##### S7c Baseline reducers and agreement metric
- **Needs:** S2 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:** STRUM's reducer and EasyChartGenerator (licence checked) behind the interface, and the agreement metric from S7a's note once it lands (until then, a note-level F1 on T10c's module). Baseline scores on held-out songs.
- **Done when:** baseline numbers per instrument and step are in `tasks/findings/S7c.md`.

##### S7d Fit, compare, verdict
- **Needs:** S7a, S7b, S7c · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:** implement and fit S7a's design on S7b's data, and score it against S7c's baselines on held-out songs. If it misses after one tuning round, stop and report instead of tuning on; a redesign goes back to Opus.
- **Done when:** AC-S10 holds, or the better existing reducer stays the default, with numbers either way.

### Wave 5

#### S6 Validate rules and priors
Split into four sub-tasks (2026-11-11). **S6 as a dependency means S6a–S6d all done.** One commit per sub-task.

Order: S6a ∥ S6b → S6c → S6d. S6c also needs S5, because AC-S6 scores STRUM charts with the onset-F1 metric (T10c's module, used by S5).

##### S6a Held-out compliance and false positives
- **Needs:** S4 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** S
- **Build:** each mined rule's compliance on the test split against train (AC-S2, within 3 points) and the lint false-positive rate on Tier 1 test charts (AC-S3, ≤3% per rule, errors on 0). Rules that fail are demoted, with the reason recorded in the YAML.
- **Done when:** a table of rule × (train, test, false positives) exists, and the demotions are in the YAML.

##### S6b Mutation specs and style distance
- **Needs:** S4 · **Model:** Opus 5.5 · **Effort:** high · **Size:** S · *(the distance decides whether the priors "work"; fixed before any result is seen)*
- **Build:**
  - For every lint rule, one deliberately broken chart it must catch (e.g. a G+O chord at Medium, a 3-hand drum hit), as a spec file.
  - The style distance for AC-S6: which distance, which weights, over density, chord rate, grid and sustain distributions.
  - **v4 (A1):** the song-specificity test (own song vs other songs of similar tempo and genre) and the diversity check (self-BLEU-style n-gram similarity), using R3's ChartGenEval notes; scan-chart's checks (R7) join the mutation spec.
- **Done when:** the mutation spec and the distance definition are committed, a chart against itself gives distance 0, and a "generic" chart (the same pattern pasted on every song) fails the specificity test.

##### S6c Mutation harness and priors effect
- **Needs:** S6b, S5 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:** the mutation harness on S6b's spec (AC-S4). Post-process STRUM charts with the priors on ≥10 test songs and score style distance and onset F1 against the official charts, raw vs with priors (AC-S6).
- **Done when:** every rule catches its mutation, and the AC-S6 numbers are in `tasks/findings/S6c.md`.

##### S6d Full validation run
- **Needs:** S6a, S6c · **Model:** Haiku 5.5 · **Effort:** low · **Size:** S
- **Build:** run S6a and S6c once end to end and write a pass/fail table for AC-S2, AC-S3, AC-S4 and AC-S6 into `tasks/findings/S6d.md`. Failing rules are demoted by the thresholds already recorded; no new judgement.
- **Done when:** all four criteria pass, or each failing rule is demoted with its reason.

### Wave 6

#### S8 Style guide and report
- **Needs:** S5, S6, S7 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:** `docs/chart-style-guide.md` (5 instruments × 4 difficulties; numbers, source and a real example per rule) and the final conflicts report.
- **Done when:** AC-S5 and AC-S7 hold, and 5 random rules are spot-checked in Moonscraper.

**═══ CHECKPOINT 2.5:** Aaron reviews the style guide and decides every conflict.

---

## STAGE 3: Outputs (M3)

### Wave 1 (parallel)

#### T16 Piano output
- **Needs:** CP2 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:** copy v1's notation chain (quantize, hands, spelling, musicxml, leadsheet, roll, render, chord chart), reading `analysis.json`.
- **Done when:** one real song produces all piano outputs, and notation lint is at least as good as v1 on the same song.

#### T17 Clone Hero chart writer, Expert
Split into five sub-tasks (2026-11-11), six since v4. **T17 as a dependency means T17a–T17f all done.** One commit per sub-task.

Order: T17a ∥ T17b ∥ T17c → T17d → T17f → T17e. T17b and T17c need only S2 and T8, so they could start before Checkpoint 2.5; as written they wait for it, and pulling them forward is Aaron's call.

##### T17a Guitar mapping and builder interface
- **Needs:** CP2.5 (S4's priors) · **Model:** Opus 5.5 · **Effort:** high · **Size:** M · *(the pitch-to-fret and priors policy is the heart of the writer)*
- **Build:**
  - `analysis.json` guitar notes to an Expert `Chart`: pitch-to-fret contour using S4's priors, chord shapes, HOPO and sustain policy per CH docs and the `song.ini` settings (`hopo_frequency`, `eighthnote_hopo`).
  - How a prior yields to playability, and where review flags attach.
  - The builder interface every instrument follows; a short ADR on where Clone Hero differs from Rock Band.
- **Done when:** one real song gives a guitar `Chart` with no error from S4's published rules, and the interface is written.

##### T17b `notes.mid` serialiser
- **Needs:** S2, T8 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:** a `Chart` to `notes.mid` per the CH format docs: track names, ticks, tempo and time signatures, sections, star power, pro drum markers, forced/tap/open, sustains.
- **Done when:** 20 Tier 1 charts parsed by S2, written by T17b and parsed again give equal events.

##### T17c `song.ini` and stem export
- **Needs:** T8 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** S
- **Build:** the `song.ini` writer (metadata, delay, HOPO settings) and stem export to `.ogg` with Clone Hero names via ffmpeg (from `chart_rename.py`); album art when available.
- **Done when:** a folder built from one real song passes the CH tools parser, with every stem present and the same duration as the source.

##### T17d Bass, drums, keys and vocals builders
- **Needs:** T17a, T17b · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:** the other four instruments on T17a's interface: bass as the guitar variant, drums from STRUM's lanes with pro markers, keys folded to 5 lanes by S4's priors, vocals with lyrics.
- **Done when:** one real song has all five instruments as `Chart`s and is written by T17b.

##### T17f Gameplay structure (v4, A1; rewritten v5, A2)
- **Needs:** T17d, S4 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:** the `gameplay` stage of SPEC F3.2 (A2), **replacing STRUM's `chart_enhancer` star power and fills** (its fills sit inside star power phrases):
  - star power by dynamic programming over bar-line and section-start candidates to meet S4c's gameplay prior; guitar/bass prefer phrases ending on a sustain;
  - drum fills only after the meter could reach 50%, one measure, in gaps free of star power, rolls and solos, ending on a strong-beat hit;
  - sections from `analysis.json` (STRUM's detector stays an input), minimum length from the prior;
  - Big Rock Endings off unless the setting is on;
  - encoding 116 / 120–124 / `[section ...]` / `[end]`; CHOpt and scan-chart run on the result.
- **Done when:** a real song has sections, star power on every instrument and drum fills; scan-chart reports no gameplay errors; CHOpt finds a valid path (AC13); phrase and fill statistics sit inside the Tier 1 10th–90th percentile; no fill touches a star power phrase (test).

##### T17e Real-song folder check
- **Needs:** T17b, T17c, T17d, T17f · **Model:** Haiku 5.5 · **Effort:** low · **Size:** S
- **Build:** write one real song's full folder, run the CH tools parser and the CH library tool's dry-run on it, and record the result in `tasks/findings/T17e.md`.
- **Done when:** the folder parses with no errors. **Whole-task done when:** Aaron loads it in Clone Hero with audio on every stem and HOPOs/sustains behaving as `song.ini` says (AC8, AC-S12), checked at Checkpoint 3.

### Wave 2 (parallel)

#### T18 Difficulties and review flags
- **Needs:** T17, S7 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:** Hard/Medium/Easy from S7's chosen reducer; low-confidence spans written to `review.json`, plus MIDI text events if Moonscraper shows them. **v4:** each flag carries its reason and score, so T20e can measure flag precision and recall.
- **v5 (A2):** span confidence from R23's model probabilities plus stem energy and drop-outs, two-backend agreement, tempo disagreement and density outliers, combined by a small logistic model fitted on the dev set; threshold leave-one-song-out; error defined before flags are looked at (SPEC AC16). Split: **T18a** flag design (Opus 5.5 / high, S) → **T18b** implementation and calibration report (Sonnet 5.5 / medium, M).
- **Done when:** all 4 difficulties play, the flags are visible, and AC16 is reported: lift ≥1.5 with its interval above 1 ships flags as on; otherwise they ship as experimental and the numbers say why.

#### T20 `t2 bench charts`
Split into three sub-tasks (2026-11-11), five since v4. **T20 as a dependency means T20a–T20e all done.** One commit per sub-task.

Order: T20a → T20b → T20c; T20e after T18; T20d after T18 and T19 (it plays finished, linted charts).

##### T20a Bench protocol
- **Needs:** S5, T4b · **Model:** Opus 5.5 · **Effort:** high · **Size:** S · *(measurement design: what counts as a fair comparison with STRUM's numbers)*
- **Build:** a protocol note in `tasks/findings/T20a.md`:
  - song selection (audio-matched T4b charts only, f4);
  - STRUM's envelope screen and how in- and out-of-envelope songs are split (f2);
  - tolerance and offset search from T10c's module;
  - what prints next to F1 (S5's human ceiling, S6b's style distance) and what counts as a shortfall against STRUM's published numbers (AC9);
  - the sanity checks.
  - **v4 (A1):** starts from R4's protocol and R13's locked sets rather than re-deciding them; adds keys and vocals metrics, the real-release arm (R14), and AC13's scan-chart/CHOpt check. The STRUM comparison keeps STRUM's method and says so; the headline is the fixed-offset score with its interval.
- **Done when:** the protocol and the report table layout are fixed.

##### T20b `t2 bench charts` implementation
- **Needs:** T17, T20a · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:** the command per T20a, with per-song results cached. Sanity checks gate the report: a chart against itself scores 100%, a shifted copy recovers the shift, a shuffled copy sits near the floor.
- **Done when:** it runs on 3 songs and refuses to report if a sanity check fails.

##### T20c Full bench run
- **Needs:** T20b · **Model:** Haiku 5.5 · **Effort:** low · **Size:** S
- **Build:** run ≥10 songs per instrument unattended (cached and resumable), write the table, and compare the in-envelope group with STRUM's published numbers.
- **v4:** on the locked set, both arms, logged as one locked-set run; this becomes the regression baseline.
- **Done when:** ≥10 songs per instrument are scored, and the in-envelope group is compared with STRUM's numbers (AC9), shortfalls included.

##### T20d Blind paired playtest (v4, A1)
- **Needs:** T18, T19 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** S, plus Aaron's time
- **Build:** for 10–15 locked-set songs, a randomised, label-hidden pair of song folders (generated vs community Expert, plus one lower difficulty on 3 songs), 2–3 damaged charts as checks, and the R9 rubric sheet. After Aaron plays: the gap per rubric item with a bootstrap interval.
- **Done when:** AC14's table is in `tasks/findings/T20d.md` and the damaged charts were rated lowest (else the ratings are flagged as unreliable).

##### T20e Draft usefulness trial (v4, A1; redesigned v5, A2)
- **Needs:** T18, R26 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** S, plus Aaron's time (≈2–4 h, approved 2026-12-01)
- **Build:** per SPEC AC15 (A2): pick 1 warm-up and 2 matched pairs (tempo, density, genre) from the dev set; pair 1 drums, pair 2 guitar; counterbalanced order; a 60–90 s span each; a stopwatch log sheet; save each draft before Aaron starts. Afterwards `t2 chart diff` counts edits by type; flags are scored against real edits (lift and capture curve); a week later Aaron rates the finished charts blind on the rubric.
- **Done when:** per-pair time ratio and edit rate, flag scores and blind ratings are in `tasks/findings/T20e.md`, with no significance claim.

### Wave 3

#### T19 Chart lint
- **Needs:** T18, S6 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** S
- **Build:** `t2 lint` runs S4's validated rules and R7's scan-chart checks on every generated chart and writes counts to the chart report (AC13).
- **Done when:** lint runs inside `t2 run`, and S6's mutation tests pass through `t2 lint`.

### Wave 4

#### T21 Handoff and M3 report
- **Needs:** T16, T19, T20 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** S
- **Build:** song folders written to the draft folder, default `F:\transcriber-2\drafts` (`SPEC-suite.md`); `docs/reports/m3-outputs.md` with AC8–AC10 and AC13–AC15, the ceiling, style distance, intervals, the locked-run log, provenance and playtest notes. Verified and not-yet-measured results in separate sections.
- **Done when:** the CH library tool's dry-run scan of the output folder shows no errors.

**═══ CHECKPOINT 3:** Aaron playtests 3 songs and reviews the M3 report, including the blind playtest (T20d) and draft-usefulness trial (T20e). Decides SPEC §10.9 (keep STRUM's lane model or try a replacement).

---

## STAGE 4: Desktop app (M4)

### Wave 1

#### T22 Rebrand, telemetry and updater off
- **Needs:** CP3 · **Model:** Haiku 5.5 · **Effort:** low · **Size:** S
- **Build:** new name, app id, icons and data folder (side by side with StemKit). Remove `telemetry.ts`'s ping and disable `updater.ts`.
- **Done when:** `npm run dev` shows "Transcriber 2.0", and network logging shows no StemKit hosts (AC12).

### Wave 2

#### T23 Python 3.12 bootstrap and model setup
- **Needs:** T22 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:** pin python-build-standalone to 3.12 in `env.ts`; install the engine and the vendored STRUM into the app venv; first-run setup runs `t2 models fetch` with progress.
- **Done when:** a fresh data folder reaches "ready" with no manual steps.

### Wave 3

#### T24 App runs the engine
Split into four sub-tasks (2026-11-11). **T24 as a dependency means T24a–T24d all done.** One commit per sub-task.

Order: T24a → T24b ∥ T24c → T24d. T24c runs against a recorded JSON-lines fixture, so it does not wait for T24b.

##### T24a Engine contract and job lifecycle
- **Needs:** T23 · **Model:** Opus 5.5 · **Effort:** high · **Size:** M · *(replaces StemKit's 809-line pipeline orchestration)*
- **Build:**
  - TypeScript types for the JSON lines (`progress`, `stem`, `done`, `error`, as `t2 run` emits them), the job lifecycle (spawn, cancel, crash, one GPU job), and the stage status model.
  - How a per-stage re-run maps to `t2 run --force STAGE`; what, if anything, is kept from StemKit's `pipeline.ts`.
  - A short ADR, and a JSON-lines fixture recorded from a real `t2 run`.
  - *Suite (2026-12-10, `SPEC-suite.md` §2):* the contract also covers the video downloader: a first line stating the protocol version, plus `plan` and `question` lines.
- **Done when:** the types, ADR and fixture are committed.

##### T24b Main-process runner
- **Needs:** T24a · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:** spawn `t2 run`, parse its lines into T24a's typed events, cancel, and handle crashes. Tests use a fake `t2`.
- **Done when:** the tests pass and the runner replays T24a's fixture to the end.

##### T24c Processing UI and library view
- **Needs:** T24a · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:** the processing UI and library view (stage status, per-stage re-run, paste a YouTube link or pick a file), driven by T24a's types and fixture.
- **Done when:** the UI shows the fixture's stages through to done, and the re-run button emits the right `--force` stage.

##### T24d Real-run check
- **Needs:** T24b, T24c · **Model:** Haiku 5.5 · **Effort:** low · **Size:** S
- **Build:** in `npm run dev`, paste a YouTube link and check the stems play and `analysis.json` validates. If the agent cannot drive the window, Aaron does the click-through. Record the result in `tasks/findings/T24d.md`.
- **Done when:** a pasted YouTube link produces playable stems and a valid `analysis.json`.

### Wave 4 (parallel)

#### T25 Song view timelines
- **Needs:** T24 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** L
- **Build:** beats, chords, notes and drum hits plus a confidence heat-map under each stem lane, synced to the player clock.
- **Done when:** timelines scroll in sync for one song.

#### T26 Export buttons and settings
- **Needs:** T24 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:** open score / CH folder / Moonscraper; settings for model and detector per stem, GPU/CPU, and output folders.
- **Done when:** each button works, and a settings change re-runs only the affected stages.

#### T27 Batch queue
- **Needs:** T24 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:** an overnight queue, resumable after restart, one GPU job at a time.
- **Done when:** a 3-song queue survives a restart midway and completes.

### Wave 5

#### T28 Fresh-install test
- **Needs:** T25, T26, T27 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** S
- **Build:** `npm run dist:win`, installed on a clean Windows user profile.
- **Done when:** AC11 (song finished with no manual Python/MSVC steps) and AC12 hold.

**═══ CHECKPOINT 4:** Aaron installs and uses it.

---

## Model load

| Model | Tasks | Count |
|---|---|---|
| Opus 5.5 | T2 T5 T6 T7 T7b T8a T10a T13a S2a S4a S4d S6b S7a T17a T20a T24a · v4: R4 R9 R10 R13 R20 (and R22's decision) · v5: T18a · tempo: R28a (conditional) | 23 |
| Sonnet 5.5 | T1 T3 T4 T4b T8b T8c T8d T9 T10b T10c T11 T12 T13b T13c T14 T15 T16 T18 T19 T21 T23 T25 T26 T27 T28 S1 S2b S2c S2d S3 S4b S4c S5 S6a S6c S7b S7c S7d S8 T17b T17c T17d T20b T24b T24c · v4: R1 R3 R5 R7 R8 R11 R12 R14 R16 R17 R18 R21 T17f T20d T20e (and R15's report) · v5: R23 R24 R26 R27 T18b (and R25's report) · tempo: R21a R28b (conditional) | 68 |
| Haiku 5.5 | T0 T8e T10d T13d S6d T17e T20c T22 T24d · v4: R2 R6 R19 (and R15, R22 runs) · v5: R25 run | 12 |

v4 adds 22 R tasks and 3 Stage 3 sub-tasks. The new Opus tasks are all measurement design or calibration; their mechanical halves are separate Sonnet/Haiku tasks.

The nine open Opus tasks became 10 design sub-tasks (T10a, T13a, S2a, S4a, S4d, S6b, S7a, T17a, T20a, T24a); the other 26 sub-tasks moved to Sonnet or Haiku. T7b is listed now (it was missing from the earlier table).

## Risks

| Risk | Impact | Mitigation |
|---|---|---|
| Stems don't improve piano accuracy | 2.0's premise fails | M1 measures it first; Checkpoint 1 decides |
| Models exceed 6 GB VRAM together | Slow or failing runs | One model at a time; CPU fallback per stage; VRAM logged from T2 |
| STRUM's monolith resists per-stem calls | Adapter work balloons | Call its methods as-is; fall back to running `batch_pipeline` per song and parsing its MIDI |
| Tier C audio missing | No real-song check from v1 labels | T4 stops and asks; the CH-library real subset (T4b) still covers real recordings |
| Too few multi-charter songs | No human ceiling | S5 reports blocked with counts; T20 reports without a ceiling |
| Mined rules contradict published ones | Wrong charts | Published rules win; conflicts go to Aaron (CP2.5) |
| C: fills up | Builds fail | All heavy data on `F:\transcriber-2` |
| Chordino needs MSVC | Breaks AC11 | Chroma default; Chordino optional (T9 ADR) |
| Scores inflated by the searched offset (v4) | Accuracy overstated; bad detectors look acceptable | Fixed independent offset as headline (R4, R5); searched offset reported only |
| Community charts wrong or simplified (v4) | Scores and mined rules reflect chart error | Chart-quality gate (R9–R13), mutation-tested, calibrated on Aaron's ratings |
| Test songs in STRUM's training data (v4) | STRUM comparison inflated | R8 screen; excluded from STRUM comparisons |
| Summed stems flatter the detectors (v4) | Real-world quality overstated | Real-release arm (R14) is the headline |
| Repeated looks at the test set (v4) | Overfitting to the test set | Dev/locked sets, locked-run log (R4, R13) |
| STRUM unmaintained since 2026-05 (v4) | Lane accuracy stuck near 0.2; patches needed | Swappable detector interface; decision at Checkpoint 3 (SPEC §10.9) |
| Aaron's time for ratings, audio and playtests (v4) | Stage 2F and T20d/e stall | One batched request after R9; ratings capped at about 20 songs, playtest at 15 |
| Onset metric says nothing about feel (v4) | A "passing" chart that plays badly | Blind playtest (T20d) and draft-usefulness trial (T20e) |

### Boss rulings on R12/R13 (2026-12-05)
- rubric-v1-4pad accepted: pool its four unchanged items with rubric-v1 data; never pool the kit-mapping item.
- Five-lane charts: split on `five_lane` in R13; report gate agreement with and without the 6 five-lane plays. If Aaron writes `kit` on a play, exclude that play's Playability and Kit-mapping from calibration; Sync and Completeness still count.
- Selection bias toward Aaron's own picks goes in R13 limitations; no other action.
- R18b (tempo-following alignment for user tabs): NOT started; waiting on Aaron's answer relayed by boss (now vs at CP2).

### R18b: tempo-following alignment of user tabs (Aaron-approved 2026-12-05)
Aaron's constraint (verbatim): "keep in mind, the midi or sheet music as written wont ever really match the studio recording timing exactly. The expression of music as played technically can be captured and written, but it is simply not done. It is up to the artist to extend or shorten notes by feel and emotion. So the sheet music or midi will be good for measuring intervals and baseline comparasins, but we shouldnt try to draw tempo comparisons for the entire song or match notes based on strict timing"
- A tab supplies content only: which notes, order, pitch/interval, local rhythm ratios within a phrase. Never absolute timing.
- Timing comes from audio: detected onsets and the R21 beat map. Notes are placed on audio onsets, never moved onto the tab grid.
- Alignment: tolerant, local, monotonic sequence alignment (DTW or HMM over tab events vs audio onset/chroma), no global tempo fit. Do not reject a file for constant-vs-varying tempo.
- Metrics: sequence agreement (order, pitch/lane after warping), interval agreement, section coverage. Timing error diagnostic only; no whole-song tempo comparison or strict-ms note matching as quality measures.
- Refusal rule only for a genuinely different song/arrangement (design decides).
- Test on Black Dog, Gallows Pole + synthetic rubato/stretch. Dev data only. Stops at CP2.
- Split: R18b-design (Opus high), R18b-build + R18b-fix (Sonnet medium, parallel after design), R18b-run (Haiku run).

### R13 limitations additions from R18b (boss 2026-12-06)
Tab interval agreement unmeasured (needs pitched source, CP2); part-level accept/refuse gap thin (0.008 excess, 0.07 kappa), single-part files risky, re-confirm on more songs; Gallows Pole tail and late drum entry on Aaron's optional by-ear list.

### R13 limitations additions from R18c (boss 2026-12-06)
- Gallows Pole g2 is a second steel guitar, not a true decoy; scoring like the real part is expected; it is refused only by the null margin.
- Library charts against their own stems are refused for Viva la Vida, Bat Country and Pearl Jam: a recall gap for the follow aligner.
- The Black Dog drum chart control moved -0.028 with the silence trim (still accepted).

---

## STAGE 5: Suite (video downloader in the app)

Spec: `SPEC-suite.md` (approved 2026-12-10). Phase P0 is inside T24a and P1 is Stage 4; this stage is P2-P4. "downloader" means the `clonehero-video-downloader` repo.

Order: U1 → U2a → U2b → U3 → U4, with U5 in parallel; then U6 (after U1, parallel to U2a-U4) → U7 → U8; then U9 → U14 in sequence (shared `suite_job.py`).

Risks: a library write that cannot be undone (U2a first, test library until 5b); YouTube blocking downloads (cookies file); the two Python environments drifting from the contract (shared fixtures).

#### U1 Downloader job skeleton with read-only `report`
- **Needs:** T24a CP4 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:** `suite_job.py report` speaks the T24a protocol and never reads the keyboard.
- **Done when:**
  - Output validates against the T24a contract: `pytest tests/test_suite_protocol.py`
  - Completes with stdin closed (same test)
- **Files:** downloader: `suite_job.py`, `suite_protocol.py`, `tests/test_suite_protocol.py`

#### U2a Record moves and new folders in backups
- **Needs:** U1 · **Model:** Opus 5.5 · **Effort:** high · **Size:** M
- **Build:** Riskiest piece first. `backup_tools.py` records only single-file `create` and `modify`; add folder move and folder create to the manifest.
- **Done when:**
  - A move and a new folder are logged before they happen, including when interrupted: `pytest tests/test_suite_manifest.py`
- **Files:** downloader: `backup_tools.py`, `tests/test_suite_manifest.py`

#### U2b Undo moves and new folders
- **Needs:** U2a · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:** `restore_backup.py` reverses the U2a records.
- **Done when:**
  - Apply then undo leaves a sample library byte-identical: `pytest tests/test_suite_undo.py`
  - An interrupted apply can be undone (same test)
- **Files:** downloader: `restore_backup.py`, `tests/test_suite_undo.py`

#### U3 `file-song`: draft into library
- **Needs:** U2b · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:** Checks files and `song.ini` (scan-chart is run by the app, U7), previews, copies on apply. Same artist and name raises a `question`; never overwrites.
- **Done when:**
  - Preview changes no file (hash compare): `pytest tests/test_suite_file_song.py`
  - Unready or duplicate folders are refused or asked (same test)
- **Files:** downloader: `suite_file.py`, `suite_job.py`, test

#### U4 `add-video` for chosen folders
- **Needs:** U3 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:** Reuses `tools/run_library.py`'s search, screen, download and offset steps. Uncertain match raises a `question`. Each app job has its own limit of 50 downloads; it does not use `run_library`'s saved lifetime budget.
- **Done when:**
  - `pytest tests/test_suite_add_video.py` passes with fake search and download, including a 51st video added by a later job
  - One real song in `M:\_Organized\Test` gets a synced video (record in the task)
- **Files:** downloader: `suite_video.py`, `suite_job.py`, test

**CHECKPOINT 5a:** Aaron reviews the downloader's filing and video results on the test library.

#### U5 Compare the two offset implementations
- **Needs:** CP4 · **Model:** Opus 5.5 · **Effort:** high · **Size:** S
- **Build:** Parallel with U1-U4. Decide whether the engine copy and the downloader's do the same job.
- **Done when:**
  - Both run on the same song set and the differences are written to `tasks/findings/U5.md`
- **Files:** engine and downloader, read-only; `tasks/findings/U5.md`

#### U6 App runs downloader jobs, with settings
- **Needs:** T24b U1 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:** Settings: library, draft folder (`F:\transcriber-2\drafts`), downloader folder, ffmpeg, yt-dlp, cookies file. Library defaults to `M:\_Organized\Test`.
- **Done when:**
  - A fake downloader covers done, crash, cancel and unknown version: `node --test --experimental-strip-types src/main/downloader.test.ts`
  - `npm run typecheck` passes
  - `npm test` runs the new test
- **Files:** app: `src/main/downloader.ts`, `src/main/settings.ts`, `src/shared/types.ts`, test, `package.json` (add the new test to the `test` script)

#### U7 Finish button and question review list
- **Needs:** U3 U4 U6 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:** Finish runs `tools/scan` (scan-chart) and stops on failure, previews the filing, applies on confirm, then starts the video search. Questions are listed and answered as a follow-up job.
- **Done when:**
  - `npm run typecheck` passes
  - In `npm run dev`, Finish on a fixture draft shows the preview and writes only after confirm
- **Files:** app: renderer components, `src/main/index.ts`

#### U8 End-to-end check (S1)
- **Needs:** U7 · **Model:** Haiku 5.5 · **Effort:** low · **Size:** S
- **Build:** YouTube link to draft, Moonscraper edit, Finish, play in Clone Hero. Needs Aaron.
- **Done when:**
  - Aaron confirms audio on all stems and synced video; recorded in `tasks/findings/U8.md`
- **Files:** `tasks/findings/U8.md`

**CHECKPOINT 5b:** Aaron decides whether the app may write to `M:\_Organized\Songs`.

#### U9 `resync` and `screen` actions
- **Needs:** U8 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** S
- **Build:** Wraps the existing `run_library.py` phases.
- **Done when:**
  - Preview writes nothing and apply is undoable: `pytest tests/test_suite_resync.py`
- **Files:** downloader: `suite_video.py`, test

#### U10 `fix-names` with preview and undo
- **Needs:** U9 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:** Renames and `_needs_review` moves go through the U2a backups.
- **Done when:**
  - Preview changes nothing; apply then undo is byte-identical: `pytest tests/test_suite_fix_names.py`
- **Files:** downloader: `suite_names.py`, test

#### U11 `metadata` with preview and undo
- **Needs:** U10 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** S
- **Build:** `song.ini` fills are backed up before writing.
- **Done when:**
  - Apply then undo is byte-identical: `pytest tests/test_suite_metadata.py`
- **Files:** downloader: `suite_metadata.py`, test

#### U12 `duplicates` with preview and undo
- **Needs:** U11 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:** Moves to `_duplicates_review` go through the U2a backups; nothing is deleted.
- **Done when:**
  - Apply then undo is byte-identical: `pytest tests/test_suite_duplicates.py`
- **Files:** downloader: `suite_dupes.py`, test

#### U13 Unplayable-video cleanup with preview and undo
- **Needs:** U12 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** S
- **Build:** The startup scan deletes non-VP8 WebM files today; from the app it must preview and back up first.
- **Done when:**
  - Preview deletes nothing; apply then undo restores the file: `pytest tests/test_suite_cleanup.py`
- **Files:** downloader: `suite_cleanup.py`, test

#### U14 App library screens and undo
- **Needs:** U13 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:** One screen to pick an action, review the preview, confirm and undo.
- **Done when:**
  - Each action runs against the fake downloader: `node --test --experimental-strip-types src/main/downloader.test.ts`
  - `npm run typecheck` passes
- **Files:** app: renderer components

**CHECKPOINT 5c:** Aaron runs each library action once.
