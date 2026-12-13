"""S6a: compliance on held-out Tier 1 songs (AC-S2) and lint false positives (AC-S3). CPU only.

Run after `t2 style mine`. Gates the test songs, counts them and writes the table, the demotions and the demoted
rule copies to `<data>/style/s6a/` (see `t2/style/holdout.py`). Resumable. R13 locked songs are excluded.

    python scripts/s6a_run.py [--workers 2] [--mining DIR] [--out DIR]
    smoke: --split val --limit 6 --mining DIR --out DIR
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from t2.style import holdout


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mining", type=Path, help="default: T2_DATA/style/mining")
    ap.add_argument("--out", type=Path, help="default: T2_DATA/style/s6a")
    ap.add_argument("--split", choices=("test", "val", "train"), default="test")
    ap.add_argument("--limit", type=int, help="smoke run on a seeded sample of this many songs")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    holdout.run(**vars(ap.parse_args(argv)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
