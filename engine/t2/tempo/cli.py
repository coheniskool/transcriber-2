"""`t2 tempo-scale`: halve or double the tempo map of an existing analysis.json (R21a, follow-ups D5).

    t2 tempo-scale --analysis out\\song\analysis.json --tempo-scale 2
    t2 tempo-scale --analysis ... --section "Chorus=0.5" --section "62.5-90=2"

`--tempo-scale` scales the whole song. `--section SPEC=FACTOR` scales one stretch: SPEC is a section name
from `song.sections` or a `START-END` range in seconds (`END` may be empty for "to the end"). Whole-song
and per-section scales cannot be combined. The tempo field gets `source: override`.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from t2.emit import emit
from t2.tempo import scale

_RANGE = re.compile(r"^\s*([0-9.]+)\s*-\s*([0-9.]*)\s*$")


def parse_section(spec: str, sections: list) -> scale.ScaleRange:
    """`NAME=F` or `START-END=F` to a `ScaleRange`."""
    if "=" not in spec:
        raise SystemExit(f"--section wants SPEC=FACTOR, got {spec!r}")
    what, _, fac = spec.rpartition("=")
    try:
        factor = scale.check_factor(float(fac))
    except ValueError as e:
        raise SystemExit(f"--section {spec!r}: {e}") from e
    m = _RANGE.match(what)
    if m:
        return scale.ScaleRange(
            float(m.group(1)), float(m.group(2)) if m.group(2) else None, factor
        )
    try:
        start, end = scale.resolve_section(sections, what)
    except ValueError as e:
        raise SystemExit(f"--section {spec!r}: {e}") from e
    return scale.ScaleRange(start, end, factor)


def _apply(args: argparse.Namespace) -> int:
    from t2.pipeline import engine_version, write_analysis
    from t2.schema import io

    if args.tempo_scale is None and not args.section:
        raise SystemExit("give --tempo-scale or at least one --section")
    if args.tempo_scale is not None and args.section:
        raise SystemExit("--tempo-scale (whole song) and --section cannot be combined")
    af = io.load(args.analysis)
    sections = af.song.sections.value or []
    ranges = [parse_section(s, sections) for s in args.section]
    try:
        info = scale.scale_analysis(af, args.tempo_scale, ranges, version=engine_version())
    except ValueError as e:
        raise SystemExit(str(e)) from e
    emit(type="info", check="tempo_scale", **info)
    if not args.dry_run:
        write_analysis(af, args.out or args.analysis)
        emit(type="done", command="tempo-scale", analysis=str(args.out or args.analysis))
    return 0


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("tempo-scale", help="halve or double the tempo map (octave-error override)")
    p.add_argument("--analysis", type=Path, required=True)
    p.add_argument("--tempo-scale", type=float, choices=[0.5, 2.0], default=None)
    p.add_argument("--section", action="append", default=[], metavar="SPEC=FACTOR")
    p.add_argument("--out", type=Path, default=None, help="default: overwrite --analysis")
    p.add_argument("--dry-run", action="store_true", help="report only, write nothing")
    p.set_defaults(func=_apply)
