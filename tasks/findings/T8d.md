# T8d findings: `t2 run`

## Built
- `engine/t2/pipeline.py`: T8c stages `ingest` and `separate.<model>` (one per model in ADR-007: `htdemucs_ft` -> drums, bass; `htdemucs_6s` -> guitar; `melband_roformer` -> vocals; `htdemucs` `other` -> keys), `assemble()` (builds the `AnalysisFile` skeleton), `write_analysis()` (atomic `json.dumps(dataclasses.asdict(af), indent=2)`; swap for `t2.schema.io.dump` at merge), `run_song()` (entry point).
- `t2 run <file> --out <dir> [--force STAGE ...]` in `engine/t2/cli.py`. Valid stages: `ingest`, `separate.htdemucs_ft`, `separate.htdemucs_6s`, `separate.melband_roformer`, `separate.htdemucs`.
- `engine/tests/unit/test_run_pipeline.py`: 8 tests (shape, protocol lines, all-hit second run, deleted stem restored from cache, one model failing, missing file, unknown `--force`, CLI). Whole unit suite: 221 passed; `ruff check` and `ruff format --check` clean.
- Song folder layout: `<out>/source.<ext>`, `<out>/stems/{drums,bass,guitar,keys,vocals}.flac`, `<out>/analysis.json`, `<out>/.cache/` (T8c cache). Stems and source are hardlinked when on one volume, else copied; the stage keeps its stems in its own cache entry so a cache hit still restores a complete folder.
- Small edits outside the new module (needed for one unambiguous final line): `separate.runner.separate_file(..., announce=True)` (False suppresses its `stem` and `done` lines) and `jobs.run_stages(..., emit_done=True)` (False suppresses the runner's `done`). Defaults keep old behaviour; existing tests unchanged.

## Protocol decision
`t2 run` emits `progress`/`info`/`error` lines as before, then one `stem` line per stem available (`name` is the part name, e.g. `keys`, plus `path`, `model`, `cached`), then exactly one `done` with `command="run"`, `analysis` (path), `status` (`complete` or `partial`), `failed_stems`, `seconds`, and per-stage summary. The app should key on `type == "done" and command == "run"`. Exit code 0 whenever `analysis.json` was written (including partial, AC7); 1 for missing/unreadable input. tqdm progress bars from the separation backends still go to stderr.

## Real run
- Song: `M:\_Organized\Songs\A Day To Remember - Best Of Me\song.opus` (207.9 s, 48 kHz stereo; the folder has one mix and no stems; read only).
- Command: `cd engine; uv run t2 run "M:/_Organized/Songs/A Day To Remember - Best Of Me/song.opus" --out F:/transcriber-2/out/t8d/adtr-best-of-me`
- Output: `F:\transcriber-2\out\t8d\adtr-best-of-me\` (not committed).
- Run 1 (cold, includes torch import and model loads): 117 s wall (115.6 s in-process). Stages: ingest 0.16 s, htdemucs_ft 50.2 s, htdemucs_6s 17.3 s, melband_roformer 32.3 s, htdemucs 15.6 s. 0 cache hits.
- Run 2: 1 s wall (0.09 s in-process), 5 of 5 stage cache hits, no model loaded (AC6 groundwork: far under 30 s).
- Peak VRAM per model (from `separate` logs): htdemucs_ft 2057 MB, htdemucs_6s 1215 MB, melband_roformer 1178 MB, htdemucs 1006 MB; `RunInfo.peak_vram_mb` = 2057 (the max). Run 2's file keeps these numbers because they are stored in the stage cache. (ADR-007 quotes 4.3 GB for htdemucs_ft; this run measured 2.06 GB of allocated PyTorch memory, which excludes the CUDA context and cache.)
- Check: `json.load` succeeds; all 5 stems `ok` with existing relative POSIX paths; every song and part field `pending`, `value=None`. T8b's validator is not on this branch; the coordinator should validate at merge.

## Surprises
- `t2` has no `__version__`; `RunInfo.engine_version` and `Provenance.version` use `importlib.metadata.version("t2")` ("0.1.0").
- The song file is `song.opus`, not `.ogg`; soundfile reads it (probe works without ffprobe).
- `title`/`artist` are `None` for this file: the opus has no tags (the CH `song.ini` has them, but ingest only reads audio tags).
- The `done` lines of the runner and `separate_file` made the final line ambiguous; solved with the two opt-out flags above.

## Not done
- No YouTube or stems-folder ingest (T14); no tags from CH `song.ini`.
- `--force separate.X` re-runs the stage but `separate_file` still hits its own stems cache under `T2_DATA\songs\<sha>`; to redo the separation itself, delete that folder.
- A T8c cache hit does not re-check files inside the entry (T8c limitation); a missing stem file would raise at copy time, not be reported as `failed`.
- `source.*` is copied/linked as-is, not decoded to FLAC.
- No `sha256`-based check that `<out>/stems` files match when the cache entry is rebuilt, beyond size+hash on conflict.
