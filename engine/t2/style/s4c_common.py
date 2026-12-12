"""S4c: what the three passes share (gold-set rows and a resumable per-song pool)."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from t2 import config

_TAG = re.compile(r"<[^>]*>")


def clean(text: Any) -> str:
    """Strip colour tags, lower-case, trim."""
    return _TAG.sub("", str(text or "")).strip().lower()


def gold_songs(
    gold_path: Path | None = None, index_path: Path | None = None, *, tiers: Sequence[int] = (1, 2)
) -> list[dict[str, Any]]:
    """Gold-set songs with their index path, genre and stem files (all splits; callers filter)."""
    import pandas as pd

    gold_path = gold_path or config.data_root() / "style" / "gold-set.json"
    index_path = index_path or config.datasets_dir() / "ch-index.parquet"
    idx = pd.read_parquet(index_path).set_index("id")
    out = []
    for s in json.loads(Path(gold_path).read_text(encoding="utf-8")):
        if s["tier"] not in tiers or s["id"] not in idx.index:
            continue
        r = idx.loc[s["id"]]
        out.append(
            {
                "id": s["id"],
                "tier": int(s["tier"]),
                "split": s["split"],
                "charter": clean(s["charter"]),
                "genre": clean(r["genre"]),
                "path": str(r["path"]),
                "chart_format": str(r["chart_format"]),
                "stem_files": str(r["stem_files"]),
            }
        )
    return out


def read_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    """Records by `id`; a line cut off by a killed run is ignored."""
    done: dict[str, dict[str, Any]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
                done[rec["id"]] = rec
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
    return done


def resumable_map(
    jobs: Sequence[Mapping[str, Any]],
    fn: Callable[[Mapping[str, Any]], dict[str, Any]],
    cache: Path,
    *,
    workers: int = 1,
    max_error_share: float = 0.02,
) -> list[dict[str, Any]]:
    """`fn` over `jobs`, one JSON line per song appended to `cache`; a rerun does only what is missing
    or errored. `fn` returns `{"id", ..., "error"?}`. RuntimeError when too many songs fail."""
    cache.parent.mkdir(parents=True, exist_ok=True)
    done = {i: r for i, r in read_jsonl(cache).items() if not r.get("error")}
    todo = [j for j in jobs if j["id"] not in done]
    print(f"{cache.name}: {len(jobs)} songs, {len(jobs) - len(todo)} cached", flush=True)
    if cache.exists() and cache.stat().st_size and not cache.read_bytes().endswith(b"\n"):
        with cache.open("a", encoding="utf-8") as fh:
            fh.write("\n")
    pool = ProcessPoolExecutor(workers) if workers > 1 and todo else None
    try:
        results = pool.map(fn, todo) if pool else map(fn, todo)
        with cache.open("a", encoding="utf-8") as fh:
            for n, res in enumerate(results, 1):
                fh.write(json.dumps(res) + "\n")
                fh.flush()
                done[res["id"]] = res
                if n % 100 == 0 or n == len(todo):
                    print(f"  {n}/{len(todo)}", flush=True)
    finally:
        if pool:
            pool.shutdown()
    out = [done[j["id"]] for j in jobs]
    errors = [r for r in out if r.get("error")]
    if errors and len(errors) > max_error_share * len(out):
        raise RuntimeError(
            f"{len(errors)} of {len(out)} songs failed, e.g. {errors[0]['id']}: {errors[0]['error']}"
        )
    print(f"{cache.name}: done, {len(errors)} errors", flush=True)
    return out
