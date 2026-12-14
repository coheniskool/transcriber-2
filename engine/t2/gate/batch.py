"""`t2 data gate`: run the gate over a set of songs and write `chart-gate.csv` (CPU only).

One row per (song id, instrument). Songs run in parallel worker processes; each finished song is cached as a
small JSON file next to the output so an interrupted run resumes (`--resume`, on by default).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from t2 import config
from t2.gate.config import GATE_VERSION, Thresholds, load_thresholds
from t2.gate.hygiene import load_charter_list
from t2.gate.runner import (
    FRET_INSTRUMENTS,
    ROW_FIELDS,
    gate_instrument,
    load_ratings,
    make_row,
)

DEFAULT_OUT = "chart-gate.csv"


def instruments_of(song: dict) -> list[str]:
    """Instruments with an Expert chart, in gate order."""
    out = []
    for inst in ("drums", *FRET_INSTRUMENTS):
        if "X" in str(song.get(f"diffs_{inst}") or "") and int(song.get(f"notes_{inst}") or 0) > 0:
            out.append(inst)
    return out


def _scan(folder: Path):
    from t2.charts.scan import ScanError, scan_chart_folder

    try:
        return scan_chart_folder(folder), None
    except ScanError as e:
        return None, str(e)


def gate_song(
    song: dict,
    thr: Thresholds,
    tags: dict[str, dict],
    ratings: dict,
    charters: set[str],
    instruments: list[str] | None = None,
) -> list[dict]:
    tag = tags.get(song["id"], {"tag": "unknown", "basis": "not_in_r8"})
    insts = instruments or instruments_of(song)
    scan, scan_error = (None, None)
    if song.get("match_pass") and insts:
        scan, scan_error = _scan(Path(song["path"]))
    rows = []
    for inst in insts:
        rows.append(
            gate_instrument(
                song, inst, thr, tag=tag, scan=scan, scan_error=scan_error,
                rating=ratings.get((song["id"], inst)), charters=charters,
            )
        )  # fmt: skip
    if str(song.get("diffs_vocals") or "") and song.get("match_pass"):
        rows.append(_vocals_row(song, thr, tag, scan, scan_error, ratings))
    if not rows:  # nothing to gate (e.g. an unreadable notes.mid): say so, so the song is not silently missing
        rows.append(
            make_row(song, "all", "untestable", [], ["no_gated_chart"], None, tag=tag, thr=thr,
                     rating=None, error=str(song.get("chart_error") or "")[:200])
        )  # fmt: skip
    return rows


def _vocals_row(song, thr, tag, scan, scan_error, ratings) -> dict:
    """Vocals gate nothing (F3.7): leakage tag and folder-level hygiene only."""
    from t2.gate.status import detail  # noqa: F401 - kept with the other status helpers

    fails, unt = [], []
    if scan is None:
        unt = ["scan_unavailable"] if scan_error else []
    else:
        fails = [
            f"scan_error:{i.code}"
            for i in scan.issues
            if (i.severity == "error" or i.code == "invalidChord")
            and not (i.code == "invalidChart" and "is not named" in (i.description or ""))  # stray extra file
            and (i.code in ("noChart", "invalidChart", "badChart") or (i.instrument or "") == "vocals")
        ]
    status = "rejected" if fails else ("untestable" if unt else "screened")
    return make_row(
        song, "vocals", status, sorted(set(fails)), unt, None, tag=tag, thr=thr,
        rating=ratings.get((song["id"], "vocals")),
    )  # fmt: skip


_STATE: dict = {}


def _init(thr_path, rating_path, charter_path, cache_dir):
    _STATE["thr"] = load_thresholds(Path(thr_path) if thr_path else None)
    _STATE["ratings"] = load_ratings(Path(rating_path) if rating_path else None)
    _STATE["charters"] = load_charter_list(Path(charter_path) if charter_path else None)
    _STATE["tags"] = _load_tags()
    _STATE["cache"] = Path(cache_dir)


def _load_tags() -> dict[str, dict]:
    from t2.data import strum_leakage

    try:
        return {r["id"]: r for r in strum_leakage.load_records()}
    except OSError:
        return {}


def _cache_name(song_id: str) -> str:
    import hashlib

    return hashlib.sha1(song_id.encode()).hexdigest()[:16] + ".json"


def _work(song: dict) -> list[dict]:
    cache = _STATE["cache"] / _cache_name(song["id"])
    thr: Thresholds = _STATE["thr"]
    if cache.exists():
        got = json.loads(cache.read_text(encoding="utf-8"))
        # rows=[] was written before the no_gated_chart row existed: recompute it
        if got.get("sha") == thr.sha256 and got.get("rows"):
            return got["rows"]
    try:
        rows = gate_song(song, thr, _STATE["tags"], _STATE["ratings"], _STATE["charters"])
    except Exception as e:  # noqa: BLE001 - one bad song must not stop the run
        tag = _STATE["tags"].get(song["id"], {})
        rows = [
            make_row(song, "all", "untestable", [], ["gate_exception"], None, tag=tag, thr=thr,
                     rating=None, error=repr(e)[:200])
        ]  # fmt: skip
    cache.write_text(json.dumps({"sha": thr.sha256, "rows": rows}, default=str), encoding="utf-8")
    return rows


def select_songs(
    split: str, ids: list[str] | None, limit: int | None, seed: int
) -> list[dict]:
    import pandas as pd

    d = pd.read_parquet(config.datasets_dir() / "ch-index.parquet")
    if ids:
        d = d[d.id.isin(ids)]
    elif split == "test_frozen":
        d = d[d.test_frozen.astype(bool)]
    elif split != "all":
        d = d[d.split == split]
    d = d.sort_values("id").reset_index(drop=True)
    if limit and limit < len(d):
        d = d.iloc[np.random.default_rng(seed).permutation(len(d))[:limit]].sort_values("id")
    return [
        {k: (v.item() if isinstance(v, np.generic) else v) for k, v in r.items()}
        for r in d.to_dict("records")
    ]


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ROW_FIELDS)
        w.writeheader()
        w.writerows(rows)


def summary(rows: list[dict]) -> dict:
    by: dict[str, Counter] = {}
    for r in rows:
        by.setdefault(r["instrument"], Counter())[r["status"]] += 1
    reasons = Counter()
    for r in rows:
        for c in str(r["fails"]).split(";"):
            if c:
                reasons[c.split("[")[0]] += 1
    return {"gate_version": GATE_VERSION, "status_by_instrument": {k: dict(v) for k, v in by.items()},
            "fail_reasons": dict(reasons.most_common())}  # fmt: skip


def run_cli(args: argparse.Namespace) -> int:
    songs = select_songs(args.split, args.ids, args.limit, args.seed)
    out = Path(args.out) if args.out else config.datasets_dir() / DEFAULT_OUT
    cache = Path(args.cache) if args.cache else out.with_suffix("").parent / (out.stem + "-cache")
    cache.mkdir(parents=True, exist_ok=True)
    if not args.resume:
        for f in cache.glob("*.json"):
            f.unlink()
    ratings = args.ratings or str(config.data_root() / "ratings")
    charters = args.charters or str(config.datasets_dir() / "autogen-charters.txt")
    init = (args.thresholds, ratings, charters, str(cache))
    print(f"gate {GATE_VERSION}: {len(songs)} songs, {args.workers} workers -> {out}", file=sys.stderr)
    rows: list[dict] = []
    with Pool(args.workers, initializer=_init, initargs=init) as pool:
        for i, got in enumerate(pool.imap(_work, songs, chunksize=1), 1):
            rows += got
            if i % 10 == 0 or i == len(songs):
                print(f"  {i}/{len(songs)} songs", file=sys.stderr, flush=True)
    write_csv(rows, out)
    s = summary(rows)
    (out.parent / (out.stem + "-summary.json")).write_text(json.dumps(s, indent=1), encoding="utf-8")
    print(json.dumps(s, indent=1))
    return 0


def register(sub) -> None:
    data_p = sub.choices.get("data") or sub.add_parser("data", help="dataset tools")
    ds = getattr(data_p, "_t2_sub", None)
    if ds is None:
        ds = data_p.add_subparsers(dest="data_command", required=True)
    p = ds.add_parser("gate", help="chart-quality gate over a set of songs (gate-v3, CPU only)")
    p.add_argument("--split", default="test_frozen", help="test_frozen (default), train, val, test, all")
    p.add_argument("--ids", nargs="+", help="specific ch-index ids (overrides --split)")
    p.add_argument("--limit", type=int, help="seeded sample of this many songs")
    p.add_argument("--seed", type=int, default=20261201)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    p.add_argument("--out", help=f"default: datasets/{DEFAULT_OUT}")
    p.add_argument("--cache", help="per-song result cache folder (default beside --out)")
    p.add_argument("--no-resume", dest="resume", action="store_false")
    p.add_argument("--thresholds", help="thresholds JSON (default: data/gate_thresholds_v3.json)")
    p.add_argument("--ratings", help="rating CSV file or folder (default T2_DATA/ratings)")
    p.add_argument("--charters", help="autogen charter list (default datasets/autogen-charters.txt)")
    p.set_defaults(func=run_cli)
