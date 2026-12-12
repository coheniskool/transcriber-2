"""S4a: conditioning bins for priors (tempo, genre, stem activity), as written in `bins.yaml`.

S4c conditions priors on these (SPEC-chart-style 4.2.4); a slice with fewer than `min_songs` songs falls back
to the pooled Tier 1 prior. This module only reads the file, checks it, and maps a value to its bin.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

BINS_PATH = Path(__file__).with_name("bins.yaml")
DIMENSIONS = ("tempo", "genre", "stem_activity")


def _edge_problems(name: str, edges: Sequence[float], labels: Sequence[str]) -> list[str]:
    errs = []
    if list(edges) != sorted(set(edges)):
        errs.append(f"{name}: edges must be strictly increasing")
    if len(labels) != len(edges) + 1 or len(set(labels)) != len(labels):
        errs.append(f"{name}: need len(edges) + 1 distinct labels")
    return errs


def validate_bins(data: Any) -> list[str]:
    """Every problem with a bins file (as loaded from YAML)."""
    if not isinstance(data, Mapping) or data.get("version") != 1:
        return ["bins: not a version 1 mapping"]
    errs = []
    if not isinstance(data.get("min_songs"), int) or data["min_songs"] < 1:
        errs.append("bins: min_songs must be a positive integer")
    dims = data.get("dimensions") or {}
    missing = [d for d in DIMENSIONS if d not in dims]
    if missing:
        return errs + [f"bins: missing dimensions {missing}"]
    for d in DIMENSIONS:
        if not str(dims[d].get("measure", "")).strip():
            errs.append(f"{d}: no measure written down")
    t = dims["tempo"]
    errs += _edge_problems("tempo", t.get("edges", []), t.get("labels", []))
    if set(map(str, t.get("edges", []))) != set(map(str, (t.get("anchors") or {}))):
        errs.append("tempo: every edge needs an anchor (why it is there)")
    g = dims["genre"]
    fams = g.get("families") or {}
    if sorted(g.get("order") or []) != sorted(fams):
        errs.append("genre: order must list every family once")
    if any(not kws for kws in fams.values()):
        errs.append("genre: a family has no keywords")
    if not g.get("unmatched") or g["unmatched"] in fams:
        errs.append("genre: unmatched label missing or clashes with a family")
    s = dims["stem_activity"]
    errs += _edge_problems(
        "stem_activity", s.get("activity_edges", []), s.get("activity_labels", [])
    )
    errs += _edge_problems(
        "stem_activity energy", s.get("energy_edges", []), s.get("energy_labels", [])
    )
    return errs


def load_bins(path: Path | None = None) -> dict[str, Any]:
    """Read and check bins.yaml; ValueError lists every problem."""
    data = yaml.safe_load(Path(path or BINS_PATH).read_text(encoding="utf-8"))
    errs = validate_bins(data)
    if errs:
        raise ValueError("; ".join(errs))
    return data


def _bin(value: float | None, edges: Sequence[float], labels: Sequence[str], missing: str) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return missing
    return labels[bisect.bisect_right(list(edges), value)]


def tempo_bin(bpm: float | None, bins: Mapping[str, Any]) -> str:
    """Tempo bin label ([lo, hi) bins); 'unknown' for a missing tempo."""
    t = bins["dimensions"]["tempo"]
    return _bin(bpm, t["edges"], t["labels"], "unknown")


def genre_family(genre: str | None, bins: Mapping[str, Any]) -> str:
    """Genre family: the first family in `order` with a keyword inside the lower-cased genre."""
    g = bins["dimensions"]["genre"]
    text = (genre or "").strip().lower()
    for fam in g["order"]:
        if text and any(kw in text for kw in g["families"][fam]):
            return fam
    return g["unmatched"]


def activity_bin(active_share: float | None, bins: Mapping[str, Any]) -> str:
    """Stem activity bin; the `no_stem` label when there is no stem."""
    s = bins["dimensions"]["stem_activity"]
    return _bin(active_share, s["activity_edges"], s["activity_labels"], s["no_stem"])


def energy_bin(section_energy_db: float | None, bins: Mapping[str, Any]) -> str:
    """Section energy bin; the `no_stem` label when there is no stem."""
    s = bins["dimensions"]["stem_activity"]
    return _bin(section_energy_db, s["energy_edges"], s["energy_labels"], s["no_stem"])
