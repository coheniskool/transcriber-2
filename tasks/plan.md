# Transcriber 2.0: Implementation plan

Version 2 · 2026-11-08 · Status: **approved specs, nothing built yet**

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

---

## Stage map

```
STAGE 0  Setup ─────────────────────────────────────────────── T0
STAGE 1  M1: do stems help?   W1 T1 → W2 T2 T3 T4 T4b → W3 T5 → W4 T6 → W5 T7      ══ CHECKPOINT 1
STAGE 2  M2: shared engine    W1 T8 → W2 T9 T10 T14 → W3 T11 T13 → W4 T12 → W5 T15  ══ CHECKPOINT 2
STAGE 2.5 Chart style         (S1–S3 may start after T8, in parallel with Stage 2)
                              W1 S1 → W2 S2 → W3 S3 → W4 S4 S5 S7 → W5 S6 → W6 S8   ══ CHECKPOINT 2.5
STAGE 3  M3: outputs          W1 T16 T17 → W2 T18 T20 → W3 T19 → W4 T21            ══ CHECKPOINT 3
STAGE 4  M4: desktop app      W1 T22 → W2 T23 → W3 T24 → W4 T25 T26 T27 → W5 T28   ══ CHECKPOINT 4
```

Cross-stage links:
- T4b (library index) feeds T5, S1, T15 and T20.
- T8 (event model and `analysis.json`) feeds S2.
- S4 (rules + priors) feeds T17 and T19.
- S5 (human ceiling) feeds T20.
- S7 (learned reducer) feeds T18.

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

#### T10 Drums via STRUM adapter
- **Needs:** T8, T2 · **Model:** Opus 5.5 · **Effort:** high · **Size:** M
- **Build:** `strum_drums.py` runs STRUM's drum transcription on the `htdemucs_ft` drum stem and maps the result to schema drum hits (lane, time, velocity, confidence).
- **Done when:** drum hits for 3 real songs, with peak VRAM within 6 GB (CPU fallback recorded otherwise). Drum F1 against T4b charts is logged on 5 songs.

#### T14 Inputs, failure isolation, runtime
- **Needs:** T8 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:**
  - YouTube via yt-dlp (StemKit's approach) and a pre-split stems folder as inputs.
  - A failing detector is recorded and the other stems still finish (AC7).
  - Timings per stage.
- **Done when:** an injected failure leaves the other outputs intact. AC5 (≤15 min for a 4-minute song, VRAM reported) is re-checked after T12.

### Wave 3 (parallel)

#### T11 Guitar and bass via STRUM
- **Needs:** T10 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:** the same adapter pattern on `htdemucs_6s` stems; `STRUM_*_BACKEND` exposed as a setting.
- **Done when:** guitar and bass notes for 3 real songs; F1 logged on 5 T4b songs.

#### T13 Tempo map and sections
- **Needs:** T9, T10 · **Model:** Opus 5.5 · **Effort:** high · **Size:** M
- **Build:**
  - STRUM's grid-aligned BPM/phase, cross-checked against `beat-this`.
  - Disagreement becomes a low-confidence span.
  - Sections from STRUM's section classifier.
- **Done when:** the tempo map and sections are in `analysis.json`, and the flag fires on a song with a known tempo change.

### Wave 4

#### T12 Vocals and keys
- **Needs:** T11 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:**
  - Vocals: STRUM's Whisper + pYIN path; lyrics text from v1's LRCLIB lookup first (only artist/title/duration leave the PC).
  - Keys: v1's piano detector on the keys stem, with STRUM's keys charter as the alternative for lanes.
- **Done when:** vocal notes with lyric words, and keys notes, for 3 real songs. AC5 is re-checked end to end here.

### Wave 5

#### T15 Tab, MIDI and reference-chart overrides
- **Needs:** T12, T4b · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:**
  - Guitar Pro/MIDI parsing (licence-checked library).
  - A CH chart folder as reference: CH tools parser, Chorus Encore client, alignment with the offset finder.
  - An override replaces or checks a stem's output, and is labelled as the source.
- **Done when:** a song with a known-good chart gets its drum lane from the chart, aligned within 20 ms.

**═══ CHECKPOINT 2:** Aaron reviews `analysis.json` for 3 songs (one per input type), the timings, and the chord ADR.

---

## STAGE 2.5: Chart style analysis (`SPEC-chart-style.md`)

S1–S3 need only T4b and T8, so they may start in parallel with Stage 2 Waves 2–5. S4 onward waits for Checkpoint 2.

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
- **Needs:** S1, T8 · **Model:** Opus 5.5 · **Effort:** high · **Size:** L · *(lossless parsing of two formats with many flags)*
- **Build:** `.chart` and `.mid` into T8's event model, keeping the encoding flags: notes, chords, sustains, HOPO/tap/open, star power, sections, tempo/TS, pro drum markers, vocals and harmonies. Reuses STRUM's parsers and the CH tools parser.
- **Done when:** fixtures cover every event type, and 20 Tier 1 songs parse with event counts matching a second parser.

### Wave 3

#### S3 Feature extraction
- **Needs:** S2 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** L
- **Build:** the §3 features per instrument × difficulty, plus the §3.6 chart-vs-audio features on songs with stems, written to `T2_DATA\style\features.parquet`.
- **Done when:** the known-answer checks pass (self-distance 0, doubled density doubles), and all Tier 1 songs have features.

### Wave 4 (parallel; needs CP2)

#### S4 Mine rules, guidelines, priors and profiles
- **Needs:** S3, CP2 · **Model:** Opus 5.5 · **Effort:** xhigh · **Size:** L · *(sets what every generated chart must obey)*
- **Build:**
  - Fetch and **read** the C3/RBN authoring docs and the CH format docs first.
  - Mine against the §4 thresholds; write conflicts.
  - Conditional priors by tempo, genre and stem activity; charter profiles for ≥30-chart charters.
- **Done when:** rules YAML, `priors.json`, profiles and `docs/chart-style-conflicts.md` exist; each rule has support numbers and real examples.

#### S5 Human agreement ceiling
- **Needs:** S3, CP2 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:** match songs with ≥2 charters (fingerprint/duration, artist/title) and score chart against chart with T20's metric. Builds the metric first if T20 isn't done; T20 reuses it.
- **Done when:** the ceiling per instrument at Expert from ≥10 songs (AC-S9), or blocked with the count found.

#### S7 Learned difficulty reducer
- **Needs:** S3, CP2 · **Model:** Opus 5.5 · **Effort:** high · **Size:** L
- **Build:** learn Expert→Hard→Medium→Easy from Tier 1 chart sets, and compare with STRUM's reducer and EasyChartGenerator on held-out songs.
- **Done when:** AC-S10 holds, or the better existing reducer stays the default, with numbers.

### Wave 5

#### S6 Validate rules and priors
- **Needs:** S4 · **Model:** Opus 5.5 · **Effort:** high · **Size:** M
- **Build:** held-out compliance (AC-S2), lint false positives on Tier 1 test charts (AC-S3), mutation tests (AC-S4), and the priors' effect on STRUM charts (AC-S6).
- **Done when:** all pass, or failing rules are demoted with the reason recorded.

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
- **Needs:** CP2.5 · **Model:** Opus 5.5 · **Effort:** high · **Size:** L
- **Build:**
  - Write from `analysis.json` to `notes.mid`, applying S4's priors and Clone Hero's conventions (HOPO settings and sustains per the CH format docs).
  - `song.ini`, plus stems as `.ogg` named per CH rules (from `chart_rename.py`).
- **Done when:** one real song loads and plays in Clone Hero with audio on every stem, and HOPOs/sustains behave as `song.ini` says (AC8, AC-S12).

### Wave 2 (parallel)

#### T18 Difficulties and review flags
- **Needs:** T17, S7 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** M
- **Build:** Hard/Medium/Easy from S7's chosen reducer; low-confidence spans written to `review.json`, plus MIDI text events if Moonscraper shows them.
- **Done when:** all 4 difficulties play, and the flags are visible.

#### T20 `t2 bench charts`
- **Needs:** T17, T4b, S5 · **Model:** Opus 5.5 · **Effort:** high · **Size:** M
- **Build:**
  - Onset F1 per instrument at Expert, ±100 ms with global offset search.
  - Ground truth comes from T4b's audio-matched charts (f4).
  - STRUM's envelope screen applies, with in- and out-of-envelope songs reported separately (f2).
  - S5's human ceiling and S4's style distance are reported next to F1.
  - Sanity check: a chart against itself scores 100%.
- **Done when:** ≥10 songs per instrument; the in-envelope group is compared with STRUM's published numbers (AC9).

### Wave 3

#### T19 Chart lint
- **Needs:** T18, S6 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** S
- **Build:** `t2 lint` runs S4's validated rules on every generated chart and writes counts to the chart report.
- **Done when:** lint runs inside `t2 run`, and S6's mutation tests pass through `t2 lint`.

### Wave 4

#### T21 Handoff and M3 report
- **Needs:** T16, T19, T20 · **Model:** Sonnet 5.5 · **Effort:** medium · **Size:** S
- **Build:** song folders written to `T2_DATA\out\clonehero\`; `docs/reports/m3-outputs.md` with AC8–AC10, the ceiling, style distance and playtest notes.
- **Done when:** the CH library tool's dry-run scan of the output folder shows no errors.

**═══ CHECKPOINT 3:** Aaron playtests 3 songs and reviews the M3 report.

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
- **Needs:** T23 · **Model:** Opus 5.5 · **Effort:** high · **Size:** L · *(replaces StemKit's 809-line pipeline orchestration)*
- **Build:** the main process spawns `t2 run` and streams JSON lines into the processing UI. Library view with stage status and per-stage re-run.
- **Done when:** a YouTube link pasted in the app produces playable stems and `analysis.json`.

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
| Opus 5.5 | T2 T5 T6 T7 T8a T10 T13 T17 T20 T24 S2 S4 S6 S7 | 14 |
| Sonnet 5.5 | T1 T3 T4 T4b T8b T8c T8d T9 T11 T12 T14 T15 T16 T18 T19 T21 T23 T25 T26 T27 T28 S1 S3 S5 S8 | 25 |
| Haiku 5.5 | T0 T8e T22 | 3 |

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
