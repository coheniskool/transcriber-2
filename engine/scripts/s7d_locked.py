"""S7d step 3: the locked comparison, run once, after the dev results have been reviewed. NOT part of the
queued chain.

DECISION RULE (written before any locked number was seen; S7a sections 5, 6 and 8, margin approved
2026-12-12). Each cell (part x target difficulty: drums, guitar, bass, keys x hard, medium, easy) is
decided on its own, on the direct rows `reduce(human Expert, t)`:

  learned  if (a) the mean per-song difference learned - STRUM in lane-correct gem F1 at 25 ms (offset 0)
              has a 95 % bootstrap interval (B = 10000, seed 20261201) with its lower bound above 0, and
           (b) for each of density, chord rate and hand movement, the paired difference (reduced in-band
              rate - human in-band rate, same songs, train p10-p90 bands) has a 95 % lower bound >= -0.10;
  strum    otherwise, including every cell with fewer than 8 scored songs.

`learned - identity`, hop rows and all secondary metrics are reported and decide nothing. Twelve cells at
95 % leave room for about one false win by chance. A second run is reported as a second look and cannot
change a verdict.

    python scripts/s7d_locked.py [--reducer-dir DIR] [--out DIR] [--second-look]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from t2 import config
from t2.bench import sets
from t2.style import reducer as R
from t2.style import reducer_eval as E
from t2.style import reducer_train as T
from t2.style.reduction_dataset import alias


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="S7d: locked comparison and verdict")
    ap.add_argument("--reducer-dir", type=Path, default=R.reducer_dir())
    ap.add_argument(
        "--manifest", type=Path, default=config.data_root() / "sets" / "r13" / "reducer-locked.json"
    )
    ap.add_argument("--index", type=Path, default=config.datasets_dir() / "ch-index.parquet")
    ap.add_argument("--out", type=Path, default=config.out_dir() / "s7d" / "locked")
    ap.add_argument("--limit", type=int, default=None, help="smoke runs on a dev manifest only")
    ap.add_argument("--second-look", action="store_true")
    a = ap.parse_args(argv)

    man = json.loads((a.reducer_dir / "manifest.json").read_text(encoding="utf-8"))
    if not man.get("frozen") or not (a.reducer_dir / "s7d-dev.json").is_file():
        raise SystemExit("tune on dev first (s7d_train_dev.py): the settings are not frozen")
    manifest = sets.load_manifest(a.manifest)
    if a.limit and manifest["set"] == "locked":
        raise SystemExit("--limit is for smoke runs on a dev manifest, not the locked set")
    first = a.out / "s7d-verdict.json"
    if first.is_file() and not a.second_look:
        raise SystemExit(f"{first} exists: the locked set is scored once (--second-look to report)")
    name = "s7d-second-look" if first.is_file() else "s7d-verdict"

    ids = {p: sorted(manifest["ids_by_instrument"][p])[: a.limit] for p in R.MODEL_PARTS}
    charts = T.load_charts([i for v in ids.values() for i in v], a.index)
    bundle = R.Bundle(a.reducer_dir)
    tri = json.loads((a.reducer_dir / "trigrams.json").read_text(encoding="utf-8"))
    seen = {f"{p}-{t}": {tuple(x) for x in v} for p, d in tri.items() for t, v in d.items()}
    rows = []
    for part in R.MODEL_PARTS:
        T._log(f"score {manifest['set']} {part}: {len(ids[part])} songs")
        for i in ids[part]:
            rows += E.score_song(alias(i), charts[i], part, bundle, seen=seen)
    cells = E.summarise(rows)

    # locked songs whose artist has no training song (reported only)
    index = pd.read_parquet(a.index, columns=["id", "artist_parts"]).set_index("id")
    artists = lambda i: set(index.loc[i, "artist_parts"])
    train = json.loads((a.reducer_dir / "train-ids.json").read_text(encoding="utf-8"))
    trained = set().union(*(artists(i) for i in train))
    fresh = {alias(i) for i in charts if not artists(i) & trained}
    subgroup = E.summarise([r for r in rows if r["song"] in fresh])

    wins = [c for c in cells if c.get("verdict") == "learned"]
    best = max(wins, key=lambda c: c["vs_strum"]["mean"], default=None)
    decisions = E.decisions(cells)
    a.out.mkdir(parents=True, exist_ok=True)
    T._write_json(
        a.out / f"{name}.json",
        {
            "set": manifest["set"],
            "rule": __doc__,
            "manifest_sha256": manifest["sha256"],
            "manifests": man["manifests"],
            "gate_versions": {
                "train": man["gate_version"],
                "frozen_sets": manifest.get("gate_version"),
            },
            "reducer": R.reducer_info(bundle),
            "decisions": decisions,
            "t20d_cell": best and {"part": best["part"], "difficulty": best["difficulty"]},
            "cells": cells,
            "new_artist_cells": [c for c in subgroup if c["methods"]["identity"]["f1"]["n"] >= 8],
            "outside_band": E.outside_band(rows),
            "rows": rows,
        },
    )
    (a.out / f"{name}.md").write_text(E.table(cells), encoding="utf-8")
    if name == "s7d-verdict":
        T._write_json(a.out / "reducer_default.json", decisions)
    print((a.out / f"{name}.md").read_text(encoding="utf-8"))
    print("decisions:", json.dumps(decisions))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
