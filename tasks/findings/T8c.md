# T8c findings: stage runner and cache keys

Built `engine/t2/jobs.py` and `engine/tests/unit/test_jobs.py` (12 tests, all green; whole unit suite 206 passed, ruff clean).

## Public API (for T8d)
- `Stage(name, version, run, settings={}, deps=())`: `run(ctx, inputs) -> dict` (JSON-serialisable). `inputs[dep]` is that upstream stage's output dict.
- `StageContext(audio_path, audio_hash, entry_dir)`: a stage may write files into `ctx.entry_dir` and name them (relative) in its output dict.
- `run_stages(stages, audio_path, cache_root, *, force=(), audio_hash=None) -> RunRecord`. T8d passes `cache_root = <out dir>/.cache`; entries live at `<cache_root>/<stage>/<key>/` with `manifest.json` written last (atomic).
- `RunRecord.stages`: list of `StageRecord(stage, key, status ok|failed|skipped, hit, seconds, error, remedy, outputs)`; `.get(name)`, `.seconds` (total), `.to_dict()` (no outputs) for T8e's AC6 check.
- `cache_key`, `canonical_json`, `lookup`, `order_stages` are exposed for tests/tools.
- Emits via `emit()`: `progress` (stage, pct) before each non-skipped stage, `info` (status cache_hit/ran/skipped, seconds), `error` (stage, message, remedy), final `done` (per-stage summary).

## Behaviour
- Key = sha256 of canonical JSON of [audio hash, stage name, settings, version, sorted upstream keys]. Upstream chaining gives "change a setting -> that stage and later miss, earlier hit".
- `force=[names]` re-runs those and everything downstream, overwriting their entries.
- `StageError` -> failed (message/remedy recorded, entry folder removed, nothing cached); dependants skipped; independent stages still run. Other exceptions propagate (they are bugs).
- Unknown deps, duplicate names, cycles, unknown `force` names raise `ValueError`.

## Surprises / not done
- `emit(type="done")` is emitted by the runner at the end of every run; T8d may want its own final `done` with the output path instead, so decide there whether to keep or drop this one.
- Stage outputs are only validated as JSON-serialisable; file outputs in the entry folder are not checked on a hit (the manifest is the completeness marker). A deleted file inside a complete entry would not be noticed.
- The spec's `stem` message type is not emitted; separation wiring (T8d) can emit it from inside its stage.
- Stages run serially; no parallelism of independent branches (not needed yet).
- The existing stems cache (`separate/cache.py`) is untouched and has its own layout; T8d decides whether the separate stage wraps it.
- Real check: the synthesised 1 s WAV two-stage test re-runs as 2 hits in about 2 ms total.
