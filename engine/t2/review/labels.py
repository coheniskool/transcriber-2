"""Error labels per 2-bar window (T18a section 3). Frozen: run and hashed before any feature or score.

This module must not import `t2.review.features` or `t2.review.model`.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

from t2 import config
from t2.bench import sets
from t2.bench.canon import Gem, canonicalise
from t2.bench.onset_f1 import match_pairs
from t2.review.common import (
    PARTS,
    Window,
    build_expert,
    make_windows,
    out_dir,
    sha256_path,
    window_of,
)

TOL_S = 0.050
KINDS = ("correct", "wrong_lane", "missed", "extra")


def match_gems(ref: Sequence[Gem], pred: Sequence[Gem], tol_s: float = TOL_S) -> list[tuple]:
    """`(kind, time)` per error or match, both sides on one clock. Time is the reference's, except for
    `extra` (the prediction's). Lane-aware first, then lane-agnostic among the leftovers."""
    ref = sorted(ref, key=lambda g: (g.time, g.lane))
    pred = sorted(pred, key=lambda g: (g.time, g.lane))
    out: list[tuple] = []
    used_r: set[int] = set()
    used_p: set[int] = set()

    def take(ri: list[int], pi: list[int], kind: str) -> None:
        pairs = match_pairs([ref[i].time for i in ri], [pred[i].time for i in pi], tol_s)
        for a, b, _ in pairs:
            used_r.add(ri[a])
            used_p.add(pi[b])
            out.append((kind, ref[ri[a]].time))

    for lane in sorted({g.lane for g in ref}):
        take(
            [i for i, g in enumerate(ref) if g.lane == lane],
            [i for i, g in enumerate(pred) if g.lane == lane],
            "correct",
        )
    take(
        [i for i in range(len(ref)) if i not in used_r],
        [i for i in range(len(pred)) if i not in used_p],
        "wrong_lane",
    )
    out += [("missed", g.time) for i, g in enumerate(ref) if i not in used_r]
    out += [("extra", g.time) for i, g in enumerate(pred) if i not in used_p]
    return out


def window_labels(
    windows: Sequence[Window], ref: Sequence[Gem], pred: Sequence[Gem], offset_s: float
) -> list[dict]:
    """Counts per window. `ref` is in chart seconds, `pred` and the windows in audio seconds;
    audio = chart + `offset_s`."""
    moved = [Gem(g.time - offset_s, g.lane, g.cymbal) for g in pred]
    rows = [dict.fromkeys(KINDS, 0) for _ in windows]
    for kind, t in match_gems(ref, moved):
        rows[window_of(list(windows), t + offset_s)][kind] += 1
    out = []
    for w, r in zip(windows, rows, strict=True):
        errors = r["missed"] + r["extra"] + r["wrong_lane"]
        out.append(
            {
                "start_tick": w.start_tick,
                "end_tick": w.end_tick,
                **r,
                "errors": errors,
                "opps": r["correct"] + errors,
            }
        )
    return out


def combined_sha(files: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def chart_dirs(ids) -> dict[str, Path]:
    import pandas as pd

    d = pd.read_parquet(config.datasets_dir() / "ch-index.parquet").set_index("id")
    return {i: Path(str(d.loc[i, "path"])) for i in ids}


def label_song(run_dir: Path, chart_dir: Path, part: str, cache) -> dict:
    """One song and part: build the chart, get eval-v2's offset, count errors per window."""
    from t2.bench.eval_run import song_offset
    from t2.overrides.chart_ref import read_chart_part
    from t2.schema import io

    refs = {}
    for p in PARTS:
        try:
            refs[p] = canonicalise(read_chart_part(chart_dir, p, raw_sustains=True).track)
        except (FileNotFoundError, ValueError):
            continue
    if part not in refs or not refs[part].gems:
        return {"dropped": "no reference gems"}
    mix = run_dir / "mix.flac"
    rec = song_offset(chart_dir, refs, mix if mix.is_file() else None, cache, "summed")
    if rec.a is None:
        return {"dropped": "offset unavailable", "reasons": rec.reasons}
    analysis = io.load(run_dir / "analysis.json")
    det = analysis.parts.get(part)
    if det is None or det.status != "ok":
        return {"dropped": "detector not ok"}
    chart, _ = build_expert(analysis)
    track = chart.track(part, "expert")
    pred = canonicalise(track, side="prediction").gems if track else []
    windows = make_windows(chart, analysis.source.duration)
    return {
        "offset_s": rec.a,
        "analysis_sha256": sha256_path(run_dir / "analysis.json"),
        "windows": window_labels(windows, refs[part].gems, pred, rec.a),
    }


def run_labels(part: str, sets_dir: Path, runs: Path, out: Path | None = None) -> dict:
    """Label every dev song of `part`; write one JSON per song and the hashed record."""
    from t2.bench.offsets import OffsetCache

    if part not in PARTS:
        raise ValueError(f"no labels for part {part!r}")
    out = out or out_dir()
    manifest = sets.load_manifest(sets_dir / f"{part}-dev.json")
    if manifest["set"] != "dev":
        raise ValueError("T18 uses dev sets only")
    dirs = chart_dirs(manifest["ids"])
    cache = OffsetCache(out / "offsets.jsonl")
    folder = out / "labels" / part
    folder.mkdir(parents=True, exist_ok=True)
    files, dropped = {}, {}
    for song in manifest["ids"]:
        run_dir = runs / sets.slug(song)
        if not (run_dir / "analysis.json").is_file():
            raise FileNotFoundError(f"no dev run for {song}: {run_dir}")
        got = label_song(run_dir, dirs[song], part, cache)
        if "dropped" in got:
            dropped[song] = got["dropped"]
            continue
        p = folder / f"{sets.slug(song)}.json"
        p.write_text(json.dumps({"song": song, "part": part, **got}), encoding="utf-8")
        files[sets.slug(song)] = sha256_path(p)
    record = {
        "part": part,
        "dev_manifest_sha256": manifest["sha256"],
        "files": files,
        "dropped": dropped,
        "sha256": combined_sha(files),
    }
    (out / "labels" / f"{part}.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    return record


def load_labels(part: str, out: Path) -> tuple[dict, dict[str, dict]]:
    """The record and the per-song labels; refuses anything that changed since it was hashed."""
    record = json.loads((out / "labels" / f"{part}.json").read_text(encoding="utf-8"))
    songs = {}
    for slug, sha in record["files"].items():
        p = out / "labels" / part / f"{slug}.json"
        if sha256_path(p) != sha:
            raise ValueError(f"{p} changed after labels were hashed")
        songs[slug] = json.loads(p.read_text(encoding="utf-8"))
    if combined_sha(record["files"]) != record["sha256"]:
        raise ValueError(f"{part}: label record does not match its sha256")
    return record, songs
