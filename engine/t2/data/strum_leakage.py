"""R8: tag every library song by whether STRUM could have trained on it.

Why: a comparison with STRUM is unfair on songs it trained on. STRUM's own
files tell us two things (all under ``vendor/strum``, read only):

* ``paper/holdout_inventory.json`` lists the 1,196 song folders of the held-out
  pool (songs left out of the drum training manifest). Each row carries
  ``artist_in_train`` (the artist has other songs in training).
* ``configs/guitar_v1_manifest.json`` lists the 4,089 songs the guitar model
  used, with a ``train``/``val``/``test`` split.

The drum training manifest itself is not vendored, so "in training" for drums is
inferred: a song that is in the guitar manifest but not in the held-out pool.
Matching is by normalised artist/title (``chartio`` rules) over every possible
" - " split of STRUM's "Artist - Title" folder names. No audio fingerprint is
used: STRUM's audio is not on this machine.

Tags: ``in-strum-train``, ``strum-holdout``, ``unknown`` (unknown = matched
nothing; it can still be a training song that the name match missed).
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path, PurePosixPath

from t2 import config
from t2.data import chartio

TAGS = ("in-strum-train", "strum-holdout", "unknown")
FIELDS = ("id", "tag", "basis", "artist_in_strum_train", "drum_pool", "guitar_split")
DEFAULT_NAME = "strum-leakage.csv"
_STRUM_DIR = Path(__file__).resolve().parents[3] / "vendor" / "strum"


def _alnum(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s)


def match_key(artist: str, title: str) -> str:
    """Separator-free key from normalised artist and title."""
    return _alnum(chartio.norm_artist(artist)) + "|" + _alnum(chartio.norm_title(title))


def name_keys(name: str) -> set[str]:
    """Keys for a STRUM "Artist - Title" folder name, one per possible split point."""
    parts = name.split(" - ")
    return {match_key(" - ".join(parts[:i]), " - ".join(parts[i:])) for i in range(1, len(parts))}


def load_strum_sources(strum_dir: Path = _STRUM_DIR) -> dict:
    """Read STRUM's lists into key -> info maps."""
    inv = json.loads((strum_dir / "paper/holdout_inventory.json").read_text(encoding="utf-8"))
    gm = json.loads((strum_dir / "configs/guitar_v1_manifest.json").read_text(encoding="utf-8"))
    pool: dict[str, bool] = {}  # key -> artist_in_train
    artists: set[str] = set()
    for r in inv:
        for k in name_keys(r["name"]):
            pool[k] = bool(r["artist_in_train"])
            if r["artist_in_train"]:
                artists.add(k.split("|")[0])
    guitar: dict[str, str] = {}  # key -> split
    for s in gm["songs"]:
        name = PurePosixPath(s["song_dir"]).name
        for k in name_keys(name):
            guitar[k] = s["split"]
            artists.add(k.split("|")[0])
    return {"pool": pool, "guitar": guitar, "artists": artists}


def tag_song(artist: str, title: str, src: dict) -> dict:
    """Tag one song. Returns tag, basis and the evidence fields."""
    key = match_key(artist, title)
    in_pool = key in src["pool"]
    gsplit = src["guitar"].get(key, "")
    if gsplit in ("train", "val"):
        tag, basis = "in-strum-train", "guitar-manifest-train"
    elif gsplit == "test" and not in_pool:
        tag, basis = "in-strum-train", "guitar-manifest-test-not-in-pool"
    elif in_pool:
        tag, basis = "strum-holdout", "holdout-inventory"
    else:
        tag, basis = "unknown", "no-match"
    return {
        "tag": tag,
        "basis": basis,
        "artist_in_strum_train": key.split("|")[0] in src["artists"],
        "drum_pool": in_pool,
        "guitar_split": gsplit,
    }


def tag_library(rows, src: dict | None = None) -> list[dict]:
    """Tag ``rows`` (dicts with id, artist, title); returns one record per row."""
    src = src or load_strum_sources()
    return [{"id": r["id"], **tag_song(r["artist"], r["title"], src)} for r in rows]


def write_tags(records: list[dict], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in records:
            w.writerow({k: r[k] for k in FIELDS})
    return path


def default_path() -> Path:
    return config.datasets_dir() / DEFAULT_NAME


def load_records(path: Path | None = None) -> list[dict]:
    p = path or default_path()
    with p.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if r["tag"] not in TAGS:
            raise ValueError(f"bad tag {r['tag']!r} for {r['id']!r} in {p}")
    return rows


def load_tags(path: Path | None = None) -> dict[str, str]:
    """Song id -> tag. Callers treat ids missing from the file as ``unknown``."""
    return {r["id"]: r["tag"] for r in load_records(path)}


def tag_of(song_id: str, tags: dict[str, str]) -> str:
    return tags.get(song_id, "unknown")


def main(argv: list[str] | None = None) -> int:
    import argparse

    import pandas as pd

    ap = argparse.ArgumentParser(description="R8: tag the CH library for STRUM leakage")
    ap.add_argument("--index", type=Path, default=config.datasets_dir() / "ch-index.parquet")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    df = pd.read_parquet(a.index, columns=["id", "artist", "title"])
    recs = tag_library(df.to_dict("records"))
    out = write_tags(recs, a.out or default_path())
    print(out)
    print(dict(Counter(r["tag"] for r in recs)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
