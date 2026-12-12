"""S7d step 1: run the chart gate (gate-v3) on the S7b train songs. CPU only, about 2 h, resumable.

The train ids come from the gold set (tier 1, split train) restricted to songs in S7b's dataset. They are
passed to `t2 data gate` in process, because about 1,274 ids overflow a Windows command line. Each
finished song is cached beside the CSV, so a rerun continues. Exits non-zero when coverage is short or
when more than 2 % of songs hit a gate exception (their cache entries are removed so a rerun retries).

    python scripts/s7d_gate.py [--workers 6] [--limit N] [--out CSV]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from t2 import config
from t2.gate import batch
from t2.gate.config import GATE_VERSION

MAX_EXCEPTION_SHARE = 0.02
MIN_COVERAGE = 0.98


def train_ids(reduction: Path, gold_path: Path) -> list[str]:
    aliases = json.loads((reduction / "aliases.json").read_text(encoding="utf-8"))
    gold = json.loads(gold_path.read_text(encoding="utf-8"))
    built = set(aliases.values())
    return sorted(
        s["id"] for s in gold if s["tier"] == 1 and s["split"] == "train" and s["id"] in built
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="S7d: gate the S7b train songs")
    style = config.data_root() / "style"
    ap.add_argument("--reduction", type=Path, default=style / "reduction")
    ap.add_argument("--gold", type=Path, default=style / "gold-set.json")
    ap.add_argument("--out", type=Path, default=config.out_dir() / "s7d" / "chart-gate-train.csv")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None, help="first N songs only (smoke runs)")
    a = ap.parse_args(argv)

    ids = train_ids(a.reduction, a.gold)[: a.limit]
    if not ids:
        print("no train ids", file=sys.stderr)
        return 1
    batch.run_cli(
        argparse.Namespace(
            split="train", ids=ids, limit=None, seed=20261201, workers=a.workers, out=str(a.out),
            cache=None, resume=True, thresholds=None, ratings=None, charters=None,
        )
    )  # fmt: skip
    with a.out.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    covered = {r["id"] for r in rows}
    broken = sorted({r["id"] for r in rows if "gate_exception" in r["untestable"]})
    meta = {
        "gate_version": GATE_VERSION,
        "songs_asked": len(ids),
        "songs_with_rows": len(covered),
        "gate_exceptions": len(broken),
        "limit": a.limit,
    }
    a.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta))
    if len(broken) > MAX_EXCEPTION_SHARE * len(ids):
        cache = a.out.with_suffix("").parent / (a.out.stem + "-cache")
        for song_id in broken:
            (cache / batch._cache_name(song_id)).unlink(missing_ok=True)
        print(f"{len(broken)} gate exceptions; cache removed, rerun to retry", file=sys.stderr)
        return 1
    if len(covered) < MIN_COVERAGE * len(ids):
        print(f"gate covered only {len(covered)} of {len(ids)} songs", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
