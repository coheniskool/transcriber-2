"""Frozen dev and locked song sets per benchmark (R4 section 6.1, applied by R13).

A manifest is song IDs only plus how they were chosen, with the sha256 of its canonical body. Manifests live in
`T2_DATA/sets/` (IDs carry titles); the repo keeps their hashes in `tasks/findings/R13.md`. Truth comes only from
charts the gate passed (`verified` or `screened`, SPEC-chart-gate.md section 3.8).

The tempo classes follow R20 section 4 (locked tempo set): drift (chart tempo range >= 5 % with no discrete
change), real change (a run of >= 4 bars >= 5 % off the median), half-time-feel candidate (quarter-note rate
<= 95 BPM with a busy 8th-note kit), steady control.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np

BENCHMARKS = ("drums", "guitar", "bass", "vocals", "keys", "tempo", "reducer")
PASSING = ("verified", "screened")


# ── Manifests ────────────────────────────────────────────────────────────────────────────────────


def _body(m: Mapping) -> dict:
    return {k: v for k, v in m.items() if k != "sha256"}


def slug(song_id: str) -> str:
    """Folder name for one song's run outputs: `Songs/A - B (x)` -> `a-b-x`."""
    return re.sub(r"[^a-z0-9]+", "-", song_id.split("/", 1)[-1].lower()).strip("-")[:60]


def manifest_sha(m: Mapping) -> str:
    return hashlib.sha256(
        json.dumps(_body(m), sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def manifest(benchmark: str, set_name: str, ids: Iterable[str], **meta) -> dict:
    """`set_name` is dev or locked. IDs are sorted so the hash does not depend on draw order."""
    if benchmark not in BENCHMARKS or set_name not in ("dev", "locked"):
        raise ValueError(f"unknown benchmark/set {benchmark}/{set_name}")
    ids = sorted(set(ids))
    m = {"benchmark": benchmark, "set": set_name, "n": len(ids), "ids": ids, **meta}
    m["sha256"] = manifest_sha(m)
    return m


def write_manifest(m: Mapping, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    p = Path(folder) / f"{m['benchmark']}-{m['set']}.json"
    if p.exists():
        old = json.loads(p.read_text(encoding="utf-8"))
        if old.get("sha256") != m["sha256"]:
            raise FileExistsError(f"{p} is frozen with a different body; refusing to overwrite")
    p.write_text(json.dumps(m, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return p


def load_manifest(path: Path) -> dict:
    m = json.loads(Path(path).read_text(encoding="utf-8"))
    if manifest_sha(m) != m.get("sha256"):
        raise ValueError(f"{path}: body does not match its sha256 (edited after freezing?)")
    return m


# ── Selection helpers ────────────────────────────────────────────────────────────────────────────


def passing(rows: Iterable[Mapping], instrument: str) -> set[str]:
    """IDs whose gate row for `instrument` passed."""
    return {r["id"] for r in rows if r["instrument"] == instrument and r["status"] in PASSING}


def seeded_order(ids: Iterable[str], seed: int) -> list[str]:
    s = sorted(set(ids))
    return [s[i] for i in np.random.default_rng(seed).permutation(len(s))]


def one_per_artist(ids: Iterable[str], artist_of: Callable[[str], Sequence[str]], seed: int,
                   taken: Iterable[str] = ()) -> list[str]:  # fmt: skip
    """Seeded order, keeping the first song of each artist; `taken` artists are skipped (artist parts)."""
    used = {a for a in taken}
    out = []
    for i in seeded_order(ids, seed):
        parts = set(artist_of(i))
        if parts & used:
            continue
        used |= parts
        out.append(i)
    return out


def artist_overlap(
    a: Iterable[str], b: Iterable[str], artist_of: Callable[[str], Sequence[str]]
) -> list[str]:
    """IDs of `b` sharing an artist part with any ID of `a` (dev and locked must be artist-disjoint)."""
    pa = {p for i in a for p in artist_of(i)}
    return sorted(i for i in b if set(artist_of(i)) & pa)


# ── Tempo classes (R20 section 4) ────────────────────────────────────────────────────────────────


def tempo_profile(changes: Sequence[tuple[float, float]], end_s: float, *, start_s: float = 0.0,
                  beats_per_bar: int = 4) -> dict:  # fmt: skip
    """Duration-weighted median BPM, spread and the longest off-median run of a chart tempo map.

    `changes` = (chart seconds, BPM), sorted; each holds until the next. Only [start_s, end_s] counts (the
    charted span). `off_beats` is the longest run of consecutive segments >= 5 % off the median on the same
    side, in beats; `range_pct` is the p2-p98 spread over duration."""
    ch = sorted((t, b) for t, b in changes if b > 0)
    segs = []
    for k, (t, b) in enumerate(ch):
        t1 = ch[k + 1][0] if k + 1 < len(ch) else end_s
        lo, hi = max(t, start_s), min(t1, end_s)
        if hi > lo:
            segs.append((lo, hi, b))
    if not segs:
        return {"median_bpm": None, "range_pct": 0.0, "off_beats": 0.0, "n_changes": len(ch)}
    dur = np.array([h - lo for lo, h, _ in segs])
    bpm = np.array([b for _, _, b in segs])
    order = np.argsort(bpm)
    cum = np.cumsum(dur[order]) / dur.sum()

    def wq(q):
        return float(bpm[order][np.searchsorted(cum, q)])

    med = wq(0.5)
    rng_pct = (wq(0.98) - wq(0.02)) / med * 100
    best = run = 0.0
    side = 0
    for lo, h, b in segs:
        s = 0 if abs(b / med - 1) < 0.05 else (1 if b > med else -1)
        run = run + (h - lo) * b / 60 if s and s == side else ((h - lo) * b / 60 if s else 0.0)
        side = s
        best = max(best, run)
    return {"median_bpm": round(med, 2), "range_pct": round(rng_pct, 2), "off_beats": round(best, 1),
            "n_changes": len(ch), "bars_off": round(best / beats_per_bar, 1)}  # fmt: skip


def tempo_class(profile: Mapping, drum_events_per_beat: float | None) -> str | None:
    """One class per song, in priority order: change, drift, halftime, steady; None if it fits none."""
    if profile.get("median_bpm") is None:
        return None
    if profile["off_beats"] >= 16:  # >= 4 bars of 4/4 off the median
        return "change"
    if profile["range_pct"] >= 5.0:
        return "drift"
    if profile["median_bpm"] <= 95 and (drum_events_per_beat or 0) >= 1.6:
        return "halftime"
    if profile["range_pct"] < 1.0:
        return "steady"
    return None


TEMPO_CLASSES = ("change", "drift", "halftime", "steady")
