"""S4b: run the chart-quality gate (AC-S13) over the gold set's train split, which mining reads.

Resumable (the gate's per-song cache). `--tier 1` gates Tier 1 only, so the run splits over two night windows;
a later run without it reads those songs from the cache and writes the full CSV. Exits non-zero when songs crash the gate or get no row, so a queued job fails loudly.
Never touches the locked sets: they hold test-split songs only, and this selects train.

    python scripts/s4b_gate.py [--tier 1] [--limit N] [--workers 2] [--out DIR/chart-gate-train.csv]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys

from t2 import config
from t2.gate import batch


def train_ids(gold: list[dict], limit: int | None, tier: int | None = None) -> list[str]:
    """Train-split gold song ids (of one `tier`); `limit` takes a few from each tier (smoke runs)."""
    train = sorted(
        (s for s in gold if s["split"] == "train" and tier in (None, s["tier"])),
        key=lambda s: (s["tier"], s["id"]),
    )
    if limit:
        tiers = sorted({s["tier"] for s in train})
        train = [
            s
            for t in tiers
            for s in [x for x in train if x["tier"] == t][: max(1, limit // len(tiers))]
        ]
    return [s["id"] for s in train]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--tier", type=int, choices=(1, 2))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    root = config.data_root()
    out = args.out or str(root / "style" / "mining" / "chart-gate-train.csv")
    gold = json.loads((root / "style" / "gold-set.json").read_text(encoding="utf-8"))
    ids = train_ids(gold, args.limit, args.tier)
    batch.run_cli(
        argparse.Namespace(
            split="train", ids=ids, limit=None, seed=20261201, out=out, cache=None, resume=True,
            thresholds=None, ratings=None, charters=None, workers=args.workers,
        )
    )  # fmt: skip
    with open(out, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    got = {r["id"] for r in rows}
    crashed = [r for r in rows if "gate_exception" in str(r)]
    missing = [i for i in ids if i not in got]
    print(
        f"gate: {len(got)}/{len(ids)} songs, {len(crashed)} crashed, {len(missing)} without a row"
    )
    if len(crashed) > max(2, len(ids) // 100):
        # drop the crashed songs' cache so a rerun retries them
        for r in crashed:
            (
                batch.Path(out).parent
                / (batch.Path(out).stem + "-cache")
                / batch._cache_name(r["id"])
            ).unlink(missing_ok=True)
        print(f"too many crashes, e.g. {crashed[0]}", file=sys.stderr)
        return 1
    if missing:  # mining refuses these (AC-S13), so fail here rather than in the next job
        print(f"songs without a gate row, e.g. {missing[:3]}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
