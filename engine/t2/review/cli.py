"""`t2 review labels|calibrate` (T18a section 7). Imports are lazy: labels must not load feature code."""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path
from typing import Any

SETS = Path(r"F:\transcriber-2\sets\r13")
ENGINE = Path(__file__).resolve().parents[2]


def register(sub: Any) -> None:
    p = sub.add_parser("review", help="review-flag calibration (T18, dev sets only)")
    cs = p.add_subparsers(dest="review_command", required=True)
    for name, func in (("labels", _labels), ("calibrate", _calibrate)):
        c = cs.add_parser(name)
        c.add_argument("--part", choices=["drums", "guitar", "bass"], action="append")
        c.add_argument("--runs", type=Path, help="dev runs (default <data>/out/t18/dev/summed)")
        c.set_defaults(func=func)
        if name == "labels":
            c.add_argument("--sets", type=Path, default=SETS)
        else:
            c.add_argument("--priors", type=Path)
            c.add_argument("--model", type=Path)
            report = ENGINE.parent / "tasks" / "findings" / "T18b.md"
            c.add_argument("--report", type=Path, default=report)


def _runs(args: Namespace) -> Path:
    from t2.review.common import out_dir

    return args.runs or out_dir() / "dev" / "summed"


def _labels(args: Namespace) -> int:
    from t2.review.common import PARTS
    from t2.review.labels import run_labels

    for part in args.part or PARTS:
        r = run_labels(part, args.sets, _runs(args))
        n = len(r["files"])
        print(f"{part}: {n} songs, dropped {r['dropped']}, labels sha256 {r['sha256']}")
    return 0


def _calibrate(args: Namespace) -> int:
    from t2.review.calibrate import run_calibrate
    from t2.review.common import PARTS
    from t2.review.model import MODEL_PATH
    from t2.review.product import default_priors

    results = run_calibrate(
        args.part or PARTS,
        _runs(args),
        args.priors or default_priors(),
        args.model or MODEL_PATH,
        args.report,
    )
    for part, r in results.items():
        print(f"{part}: {r['status']} {r['heldout']}")
    return 0
