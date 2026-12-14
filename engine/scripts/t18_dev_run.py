"""T18b: `t2 run` on the R13 dev songs of drums, guitar and bass (summed stems). GPU, through nightq.

Resumable: a song with a current-version, probed analysis.json is skipped, and `t2 run` keeps its stage
cache. `--shard I/N` takes every N-th song so each job stays short. Dev manifests only.

Usage (cwd = engine/): python scripts/t18_dev_run.py --shard 1/3 [--plan]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import r15_run

from t2.bench import sets
from t2.detect import drums, guitar_bass
from t2.review.common import PARTS, out_dir


def dev_ids(sets_dir: Path) -> list[str]:
    ids: set[str] = set()
    for p in PARTS:
        m = sets.load_manifest(sets_dir / f"{p}-dev.json")
        if m["set"] != "dev":
            raise ValueError(f"{p}: not a dev manifest")
        ids |= set(m["ids"])
    return sorted(ids)


def current(run_dir: Path) -> bool:
    """drums, guitar and bass are ok, from today's adapters, with a working confidence probe."""
    p = run_dir / "analysis.json"
    if not p.is_file():
        return False
    found = json.loads(p.read_text(encoding="utf-8"))["parts"]
    versions = {
        "drums": drums.ADAPTER_VERSION,
        "guitar": guitar_bass.ADAPTER_VERSION,
        "bass": guitar_bass.ADAPTER_VERSION,
    }
    for part, v in versions.items():
        d = found.get(part, {})
        s = d.get("by", {}).get("settings", {}).get("adapter", {})
        probe = s.get("confidence")
        if d.get("status") != "ok" or s.get("adapter_version") != v:
            return False
        if not probe or probe.get("problem"):
            return False
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--shard", default="1/1", help="I/N, 1-based")
    ap.add_argument("--sets", type=Path, default=r15_run.SETS)
    ap.add_argument("--out", type=Path, default=None, help="default <data>/out/t18/dev/summed")
    ap.add_argument("--plan", action="store_true", help="list the songs, run nothing")
    a = ap.parse_args(argv)
    i, n = (int(x) for x in a.shard.split("/"))
    if not 1 <= i <= n:
        ap.error("--shard I/N needs 1 <= I <= N")
    ids = dev_ids(a.sets)
    if len({sets.slug(x) for x in ids}) != len(ids):
        raise ValueError("two songs share a slug")
    ids = ids[i - 1 :: n]
    out = a.out or out_dir() / "dev" / "summed"
    charts = r15_run.chart_folders(set(ids))
    failed = []
    for k, song in enumerate(ids, 1):
        dst = out / sets.slug(song)
        tag = f"[{k}/{len(ids)}] {sets.slug(song)}"
        if current(dst):
            print(f"{tag}: done already", flush=True)
            continue
        if a.plan:
            print(f"{tag}: to run", flush=True)
            continue
        try:
            dst.mkdir(parents=True, exist_ok=True)
            rc = r15_run.t2_run(r15_run.summed_mix(Path(charts[song]["chart"]), dst), dst)
        except Exception as err:  # noqa: BLE001 - one song must not cost the rest of the night
            rc = f"{type(err).__name__}: {err}"
        if not current(dst):
            failed.append(f"{tag} rc={rc}")
        print(f"== {tag} rc={rc}", flush=True)
    for f in failed:
        print("FAILED", f, flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
