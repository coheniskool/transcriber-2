"""`t2 separate` subcommand."""

import argparse
from pathlib import Path

from t2.emit import emit
from t2.separate.registry import DEMUCS, REGISTRY


def add_parser(sub: argparse._SubParsersAction) -> None:
    """Register `separate` on the main parser's subcommands."""
    p = sub.add_parser("separate", help="split an audio file into stems (cached per song)")
    p.add_argument("audio", type=Path)
    p.add_argument("--model", required=True, choices=sorted(REGISTRY))
    p.add_argument("--out", type=Path, default=None, help="also copy the stems here")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--shifts", type=int, default=None, help="demucs random shifts (default 1)")
    p.add_argument("--overlap", type=float, default=None, help="demucs overlap (default 0.25)")
    p.set_defaults(func=run)


def run(args: argparse.Namespace) -> int:
    """Run the separation; failures become an error line and exit code 1."""
    from t2.separate.runner import separate_file

    if not args.audio.is_file():
        emit(type="error", message=f"audio file not found: {args.audio}")
        return 1
    overrides = {"shifts": args.shifts, "overlap": args.overlap}
    if REGISTRY[args.model].kind != DEMUCS and any(v is not None for v in overrides.values()):
        emit(type="error", message=f"--shifts/--overlap do not apply to {args.model}")
        return 1
    try:
        separate_file(args.audio, args.model, overrides, args.out, args.device)
    except Exception as e:  # noqa: BLE001 - protocol: report, never traceback
        emit(type="error", message=f"{type(e).__name__}: {str(e)[:400]}")
        return 1
    return 0
