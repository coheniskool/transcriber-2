"""S4c driver: `activity`, `gameplay`, `build` (all CPU, all resumable; see reports/s4c.md).

    python scripts/s4c_run.py activity --workers 4    # stem activity of Tier 1 train songs
    python scripts/s4c_run.py gameplay --workers 4    # star power, fills, sections, BRE of the same songs
    python scripts/s4c_run.py build                   # priors.json and profiles.json

`build` reads the chart-quality gate (AC-S13) that S4b's `s4b_gate.py` wrote for the whole train split;
S4c never runs a gate of its own. Outputs go to `--out` (default T2_DATA/style/s4c). `--limit N` is for
smoke runs.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from t2 import config
from t2.style import bins, gameplay, priors, stem_activity
from t2.style.s4c_common import gold_songs, read_jsonl, resumable_map


def _train(tiers=(1, 2), limit: int | None = None) -> list[dict]:
    songs = [s for s in gold_songs(tiers=tiers) if s["split"] == "train"]
    songs.sort(key=lambda s: s["id"])
    if limit:  # smoke: spread over the alphabet
        songs = songs[:: max(1, len(songs) // limit)][:limit]
    return songs


def _tables():
    import pandas as pd

    style = config.data_root() / "style"
    return (
        pd.read_parquet(style / "features.parquet"),
        pd.read_parquet(style / "features-sections.parquet"),
    )


def cmd_activity(args: argparse.Namespace) -> int:
    features, sections = _tables()
    jobs = stem_activity.build_jobs(_train(tiers=(1,), limit=args.limit), features, sections)
    resumable_map(
        jobs, stem_activity.process_song, args.out / "activity.jsonl", workers=args.workers
    )
    return 0


def cmd_gameplay(args: argparse.Namespace) -> int:
    jobs = _train(tiers=(1,), limit=args.limit)
    resumable_map(jobs, gameplay.process_song, args.out / "gameplay.jsonl", workers=args.workers)
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    features, sections = _tables()
    songs = gold_songs()
    train = _train()
    activity = read_jsonl(args.out / "activity.jsonl")
    play = read_jsonl(args.out / "gameplay.jsonl")
    gate = None
    if not args.no_gate:
        path = args.gate or config.data_root() / "style" / "mining" / "chart-gate-train.csv"
        if not path.is_file():
            raise FileNotFoundError(f"no gate CSV at {path}; S4b's scripts/s4b_gate.py writes it")
        gate = priors.load_gate(path)
    if not args.partial:
        for name, have, want in (
            ("activity", set(activity), {s["id"] for s in train if s["tier"] == 1}),
            ("gameplay", set(play), {s["id"] for s in train if s["tier"] == 1}),
            ("gate", set(gate.id) if gate is not None else None, {s["id"] for s in train}),
        ):
            if have is not None and len(want & have) < 0.98 * len(want):
                raise RuntimeError(
                    f"{name} covers {len(want & have)} of {len(want)} train songs; "
                    f"run that step first (or pass --partial for a preview)"
                )
    result = priors.build_priors(features, sections, songs, activity, play, gate, bins.load_bins())
    profiles = priors.build_profiles(features, songs, gate)
    priors.write_json(result, args.out / "priors.json")
    priors.write_json(profiles, args.out / "profiles.json")
    slices = [
        v
        for part in result["parts"].values()
        for entry in part.values()
        for v in entry["slices"].values()
    ]
    print(f"priors: {result['n_songs']} tier 1 train songs, parts {sorted(result['parts'])}")
    print(f"slices: {len(slices)}, of which {sum('fallback' in v for v in slices)} fall back")
    print(f"stem activity counts: {result['stem_activity_counts']}")
    for name, p in profiles["charters"].items():
        top = ", ".join(f"{t['feature']} {t['delta']:+.2f}" for t in p["top_features"])
        print(f"profile {name} ({p['charts']} charts, {p['train_charts_used']} used): {top}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, func in (
        ("activity", cmd_activity),
        ("gameplay", cmd_gameplay),
        ("build", cmd_build),
    ):
        p = sub.add_parser(name)
        p.set_defaults(func=func)
        p.add_argument("--out", type=Path, default=config.data_root() / "style" / "s4c")
        if name != "build":
            p.add_argument("--workers", type=int, default=4)
            p.add_argument("--limit", type=int)
        else:
            p.add_argument(
                "--gate", type=Path, help="default: S4b's style/mining/chart-gate-train.csv"
            )
            p.add_argument("--no-gate", action="store_true", help="ungated preview (AC-S13)")
            p.add_argument("--partial", action="store_true", help="allow incomplete inputs")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
