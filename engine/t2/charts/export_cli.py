"""`t2 export <run-out> <folder>`: the CLI for `t2.charts.song_folder` (T17c). Imported lazily."""

import argparse
from pathlib import Path
from typing import Any

from t2.emit import emit


def register(sub: Any) -> None:
    p = sub.add_parser("export", help="write a Clone Hero song folder (song.ini, .ogg stems, art)")
    p.add_argument("run_out", type=Path, help="a `t2 run` output folder")
    p.add_argument("dest", type=Path, help="song folder to write")
    p.add_argument("--delay-ms", type=int, default=0)
    p.add_argument("--hopo-frequency", type=int, default=None, help="HOPO threshold in ticks")
    p.add_argument(
        "--eighthnote-hopo", action="store_true", default=None, help="eighth-note HOPO flag"
    )
    p.add_argument("--album-art", type=Path, default=None, help="png or jpg")
    p.set_defaults(func=_cmd)


def _cmd(args: argparse.Namespace) -> int:
    from t2.charts.song_folder import write_song_folder
    from t2.util.errors import StageError

    try:
        r = write_song_folder(
            args.run_out,
            args.dest,
            delay_ms=args.delay_ms,
            hopo_frequency=args.hopo_frequency,
            eighthnote_hopo=args.eighthnote_hopo,
            album_art=args.album_art,
        )
    except (StageError, OSError, ValueError) as e:
        emit(type="error", message=str(e))
        return 1
    for note in r.notes:
        emit(type="info", stage="export", message=note)
    emit(
        type="done",
        command="export",
        path=str(r.folder),
        audio={a.name: round(a.duration, 3) for a in r.audio},
        album_art=r.album_art,
    )
    return 0
