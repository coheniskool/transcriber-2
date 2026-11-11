"""Backing tracks for the real-piano stems test (T7b): CH songs with no keys, summed from own stems.

Why: the mix needs a band with no piano in it, so any piano the transcriber finds comes from the
MAESTRO excerpt. Eligible songs have separately recorded stems, no keys stem and no keys part in the
chart. The CH `crowd` and `preview` files are left out, as in the other benches.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from t2.bench import separation as sep
from t2.data.maestro import EXCERPT_S, SR, START_MIN_S, TAIL_S, decode_excerpt

MAX_USES = 8  # one song backs at most this many excerpts
MIN_DBFS = -50.0  # an excerpt quieter than this (mean power) is treated as silence and redrawn


@dataclass(frozen=True)
class BackingSong:
    song_id: str
    path: str
    duration_s: float
    stem_files: dict[str, list[str]]  # CH stem key -> filenames (crowd/preview removed)


def _has_keys(row) -> bool:
    inst = {str(i).lower() for i in row["instruments"]}
    stems = {str(s).lower() for s in row["stems"]}
    return bool(inst & {"keys", "pro_keys"}) or "keys" in stems or int(row["notes_keys"] or 0) > 0


def eligible_songs(
    index_path: Path, min_duration_s: float = EXCERPT_S + TAIL_S
) -> list[BackingSong]:
    """CH songs usable as backing, sorted by id. Needs separate stems, no keys of any kind."""
    import pandas as pd

    from t2.data.chartio import find_stems

    df = pd.read_parquet(index_path)
    out = []
    for _, row in df.sort_values("id").iterrows():
        if not row["has_separate_stems"] or row["excluded_reason"] or row["dup"]:
            continue
        if _has_keys(row) or float(row["duration_s"]) < min_duration_s:
            continue
        files = {
            k: v
            for k, v in find_stems(Path(row["path"])).items()
            if k in sep.CH_STEM and k != "keys"
        }
        if not files or "song" not in files and len(files) < 2:
            continue
        out.append(BackingSong(row["id"], row["path"], float(row["duration_s"]), files))
    return out


def draw_backing(
    songs: list[BackingSong],
    rng: random.Random,
    uses: Counter,
    banned: set[str] | None = None,
) -> tuple[BackingSong, float]:
    """Seeded draw of (song, start) among songs under the reuse cap and not banned."""
    pool = [s for s in songs if uses[s.song_id] < MAX_USES and s.song_id not in (banned or set())]
    if not pool:
        raise RuntimeError("no eligible backing song left under the reuse cap")
    song = pool[rng.randrange(len(pool))]
    hi = song.duration_s - TAIL_S
    return song, round(rng.uniform(START_MIN_S, max(START_MIN_S, hi)), 2)


def load_backing(song: BackingSong, start: float, length: float = EXCERPT_S) -> np.ndarray:
    """(2, n) float32 at SR: the song's own stems summed over the excerpt (no keys stem exists)."""
    parts = []
    for names in song.stem_files.values():
        for name in names:
            parts.append(decode_excerpt(Path(song.path) / name, start, length))
    return sep.sum_padded(parts)


def mean_power_dbfs(audio: np.ndarray) -> float:
    p = float(np.mean(np.square(audio, dtype=np.float64)))
    return -200.0 if p <= 0 else 10 * float(np.log10(p))


def is_audible(audio: np.ndarray) -> bool:
    return mean_power_dbfs(audio) > MIN_DBFS


__all__ = ["SR", "BackingSong", "draw_backing", "eligible_songs", "is_audible", "load_backing"]
