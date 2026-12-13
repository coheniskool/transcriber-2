r"""`t2 piano`: the piano outputs from an existing analysis.json (T16).

t2 piano --analysis out\<song>\analysis.json --out out\<song>\piano
"""

import argparse
from pathlib import Path

from t2.emit import emit


def _run(args: argparse.Namespace) -> int:
    from t2.notation.piano import render_piano
    from t2.schema import io
    from t2.util.errors import StageError

    out = args.out or args.analysis.parent / "piano"
    try:
        result = render_piano(io.load(args.analysis), out, simplify=args.simplify, title=args.title)
    except StageError as e:
        raise SystemExit(str(e)) from e
    for tier, reason in result.skipped.items():
        emit(type="info", check="piano_skipped", tier=tier, message=reason)
    emit(type="info", check="piano_lint", dropped_notes=result.dropped_notes, **result.lint)
    emit(type="done", command="piano", out=str(out), files=[p.name for p in result.written])
    return 1 if result.skipped else 0


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("piano", help="sheet music, lead sheet, chord chart and roll (keys part)")
    p.add_argument("--analysis", type=Path, required=True)
    p.add_argument("--out", type=Path, default=None, help="default: <analysis folder>/piano")
    p.add_argument("--simplify", type=int, choices=[1, 2, 3], default=2)
    p.add_argument("--title", default=None, help="default: the song title in analysis.json")
    p.set_defaults(func=_run)
