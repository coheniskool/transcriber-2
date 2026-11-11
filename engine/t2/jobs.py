"""Stage runner with content-addressed cache keys.

Why: SPEC F2.1 says every stage caches its output in the song's folder and is skipped on
re-run unless its inputs or settings changed; AC6 needs a re-run with unchanged inputs to
finish in under 30 s because every stage hits cache; SPEC section 6 asks for "every stage is
a function inputs -> outputs with an explicit cache key".

Cache layout: `<cache_root>/<stage>/<key>/` holds the stage's files (anything it writes into
`ctx.entry_dir`) plus `manifest.json`, written last and atomically, so a half-written entry is
never a hit. Stage outputs are a JSON-serialisable dict; the runner stores it in the manifest.
Large artefacts (audio, MIDI) go in files inside `ctx.entry_dir`, and the output dict names
them by relative path.

Cache key = sha256 of (audio sha256, stage name, canonical-JSON settings, stage version, and
the keys of the upstream stages). Chaining upstream keys is what makes a changed setting
invalidate that stage and everything after it, while earlier stages keep their key and hit.

Failure isolation (AC7, T14): a stage that raises is recorded as failed with its error and remedy
(`StageError` supplies both; any other exception gets a generic remedy), its dependants are
skipped, independent stages still run, and failures are never cached.
"""

import hashlib
import json
import shutil
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from t2.emit import emit
from t2.separate.cache import audio_sha256
from t2.util.errors import StageError

MANIFEST = "manifest.json"

Outputs = dict[str, Any]


@dataclass(frozen=True)
class StageContext:
    """What a stage may see: the audio, its hash, and a folder it may write files into.

    `refresh` is True when the stage was named in `force`. A stage that keeps its own cache
    outside `cache_root` (separation's stems cache under `T2_DATA/songs`) must then recompute
    instead of reusing it. Stages re-run only because an upstream stage was forced get False:
    their inputs changed, not their own cached work.
    """

    audio_path: Path
    audio_hash: str
    entry_dir: Path
    refresh: bool = False
    #: Cache-entry folder of each upstream stage (name -> folder), so a stage can open files its
    #: dependency left there (e.g. a separated stem).
    dep_dirs: dict[str, Path] = field(default_factory=dict)


@dataclass(frozen=True)
class Stage:
    """One pipeline step: a function from upstream outputs to JSON-serialisable outputs.

    Bump `version` to invalidate the stage (and everything downstream) after a code change.
    `run(ctx, inputs)` receives `inputs[upstream_name]` for each name in `deps`.
    """

    name: str
    version: str
    run: Callable[[StageContext, dict[str, Outputs]], Outputs]
    settings: dict[str, Any] = field(default_factory=dict)
    deps: tuple[str, ...] = ()


@dataclass
class StageRecord:
    """Per-stage result. `status` is ok | failed | skipped; `seconds` is wall time (AC6)."""

    stage: str
    key: str
    status: str
    hit: bool = False
    seconds: float = 0.0
    error: str = ""
    remedy: str = ""
    outputs: Outputs | None = None


@dataclass
class RunRecord:
    """Result of one `run_stages` call, in execution order."""

    audio_hash: str
    stages: list[StageRecord] = field(default_factory=list)
    seconds: float = 0.0

    def get(self, name: str) -> StageRecord:
        """The record for one stage."""
        return next(r for r in self.stages if r.stage == name)

    def to_dict(self) -> dict[str, Any]:
        """Plain-dict form, minus the outputs, for logging or analysis.json."""
        d = asdict(self)
        for s in d["stages"]:
            s.pop("outputs")
        return d


def canonical_json(obj: Any) -> str:
    """Stable JSON text: sorted keys, no whitespace, so equal settings hash equally."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def cache_key(audio_hash: str, stage: Stage, upstream_keys: Iterable[str]) -> str:
    """Hex sha256 over (audio hash, stage name, settings, version, upstream keys)."""
    payload = canonical_json(
        [audio_hash, stage.name, stage.settings, stage.version, sorted(upstream_keys)]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def entry_dir(cache_root: Path, stage_name: str, key: str) -> Path:
    """Folder of one cache entry."""
    return cache_root / stage_name / key


def lookup(folder: Path, key: str) -> Outputs | None:
    """Outputs from a complete entry, else None.

    Complete means: manifest present, key matches, and every file the stage left in the entry
    (`files`, name -> size in bytes) is still there at that size. A deleted or truncated file
    makes the entry a miss, so the stage re-runs instead of handing out a path to nothing.
    Manifests written before `files` existed are trusted as they are.
    """
    try:
        manifest = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(manifest, dict) or manifest.get("key") != key:
        return None
    files = manifest.get("files", {})
    if not isinstance(files, dict) or not all(_size(folder / n) == z for n, z in files.items()):
        return None
    outputs = manifest.get("outputs")
    return outputs if isinstance(outputs, dict) else None


def _size(path: Path) -> int | None:
    try:
        return path.stat().st_size if path.is_file() else None
    except OSError:
        return None


def _entry_files(folder: Path) -> dict[str, int]:
    """Every file a stage wrote into its entry (POSIX relative path -> size), manifest excluded."""
    return {
        p.relative_to(folder).as_posix(): p.stat().st_size
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p.name not in (MANIFEST, MANIFEST + ".tmp")
    }


def _write_manifest(folder: Path, manifest: dict[str, Any]) -> None:
    """Write the manifest atomically; its presence marks the entry complete."""
    tmp = folder / (MANIFEST + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp.replace(folder / MANIFEST)


def _failure(stage: str, e: Exception) -> tuple[str, str]:
    """(message, remedy) recorded for a failed stage: a `StageError` carries its own, anything else
    is an unexpected error that still must not stop the other stages (AC7)."""
    if isinstance(e, StageError):
        return e.message, e.remedy
    return (
        f"unexpected {type(e).__name__}: {str(e)[:300]}",
        f"re-run with `--force {stage}`; if it repeats, report it with this message",
    )


def order_stages(stages: list[Stage]) -> list[Stage]:
    """Dependency order (stable for ties). Raises ValueError on unknown deps, dups or cycles."""
    by_name: dict[str, Stage] = {}
    for s in stages:
        if s.name in by_name:
            raise ValueError(f"duplicate stage name: {s.name}")
        by_name[s.name] = s
    for s in stages:
        for d in s.deps:
            if d not in by_name:
                raise ValueError(f"stage {s.name} depends on unknown stage {d}")
    done: list[Stage] = []
    seen: set[str] = set()
    pending = list(stages)
    while pending:
        ready = [s for s in pending if all(d in seen for d in s.deps)]
        if not ready:
            raise ValueError("dependency cycle among: " + ", ".join(s.name for s in pending))
        for s in ready:
            done.append(s)
            seen.add(s.name)
            pending.remove(s)
    return done


def run_stages(
    stages: list[Stage],
    audio_path: Path,
    cache_root: Path,
    *,
    force: Iterable[str] = (),
    audio_hash: str | None = None,
    emit_done: bool = True,
) -> RunRecord:
    """Run stages in dependency order, using the per-song cache under `cache_root`.

    `force` names stages to re-run; they and everything downstream skip the cache (and
    overwrite their entries). Emits `progress` per stage and an `info` line per cache hit.
    `emit_done=False` leaves the final `done` line to the caller (`t2 run`). Never raises for a failing stage; see `RunRecord` for the outcome (AC7).
    """
    t_run = time.perf_counter()
    ordered = order_stages(stages)
    ahash = audio_hash or audio_sha256(audio_path)
    record = RunRecord(audio_hash=ahash)
    forced = set(force)
    unknown = forced - {s.name for s in ordered}
    if unknown:
        raise ValueError(f"force names unknown stage(s): {sorted(unknown)}")

    keys: dict[str, str] = {}
    outputs: dict[str, Outputs] = {}
    bad: set[str] = set()  # failed or skipped
    redo: set[str] = set(forced)  # forced, or downstream of a forced stage
    total = len(ordered)

    for i, stage in enumerate(ordered):
        key = cache_key(ahash, stage, (keys[d] for d in stage.deps))
        keys[stage.name] = key
        if any(d in redo for d in stage.deps):
            redo.add(stage.name)
        pct = round(100 * i / total)
        blocked = [d for d in stage.deps if d in bad]
        if blocked:
            bad.add(stage.name)
            msg = f"skipped: upstream {', '.join(blocked)} did not complete"
            record.stages.append(StageRecord(stage.name, key, "skipped", error=msg))
            emit(type="info", stage=stage.name, status="skipped", message=msg)
            continue

        emit(type="progress", stage=stage.name, pct=pct, message=f"{stage.name} starting")
        t0 = time.perf_counter()
        folder = entry_dir(cache_root, stage.name, key)
        cached = None if stage.name in redo else lookup(folder, key)
        if cached is not None:
            outputs[stage.name] = cached
            secs = time.perf_counter() - t0
            record.stages.append(StageRecord(stage.name, key, "ok", True, secs, outputs=cached))
            emit(type="info", stage=stage.name, status="cache_hit", seconds=round(secs, 3))
            continue

        if folder.exists():  # half-written or forced: start clean
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
        ctx = StageContext(
            audio_path,
            ahash,
            folder,
            refresh=stage.name in forced,
            dep_dirs={d: entry_dir(cache_root, d, keys[d]) for d in stage.deps},
        )
        try:
            out = stage.run(ctx, {d: outputs[d] for d in stage.deps})
            json.dumps(out)  # fail before the manifest, never after
        except Exception as e:  # noqa: BLE001 - AC7: any failing stage is recorded, never fatal
            message, remedy = _failure(stage.name, e)
            shutil.rmtree(folder, ignore_errors=True)  # never cache a failure
            bad.add(stage.name)
            secs = time.perf_counter() - t0
            record.stages.append(
                StageRecord(stage.name, key, "failed", False, secs, message, remedy)
            )
            emit(type="error", stage=stage.name, message=message, remedy=remedy)
            continue
        manifest = {
            "key": key,
            "stage": stage.name,
            "version": stage.version,
            "settings": stage.settings,
            "audio_sha256": ahash,
            "outputs": out,
            "files": _entry_files(folder),
        }
        _write_manifest(folder, manifest)
        outputs[stage.name] = out
        secs = time.perf_counter() - t0
        record.stages.append(StageRecord(stage.name, key, "ok", False, secs, outputs=out))
        emit(type="info", stage=stage.name, status="ran", seconds=round(secs, 3))

    record.seconds = time.perf_counter() - t_run
    if not emit_done:
        return record
    summary = [
        {"stage": r.stage, "status": r.status, "hit": r.hit, "seconds": round(r.seconds, 3)}
        for r in record.stages
    ]
    emit(type="done", stages=summary)
    return record
