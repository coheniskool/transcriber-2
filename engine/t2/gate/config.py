"""Gate thresholds file (R10 section 4): loaded as a plain dict, hashed for every output row."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

GATE_VERSION = "gate-v1.1"
DEFAULT_THRESHOLDS = Path(__file__).resolve().parent.parent / "data" / "gate_thresholds_v1.1.json"


class Thresholds:
    """`values` is the parsed JSON; `sha256` is the hash of the file bytes (or of the canonical dump
    when built from a dict, e.g. a test that overrides one value)."""

    def __init__(self, values: dict, sha256: str):
        self.values = values
        self.sha256 = sha256

    def __getitem__(self, key: str) -> dict:
        return self.values[key]

    def with_override(self, section: str, key: str, value) -> Thresholds:
        v = copy.deepcopy(self.values)
        v[section][key] = value
        blob = json.dumps(v, sort_keys=True).encode()
        return Thresholds(v, hashlib.sha256(blob).hexdigest())


def load_thresholds(path: Path | None = None) -> Thresholds:
    p = Path(path) if path else DEFAULT_THRESHOLDS
    raw = p.read_bytes()
    return Thresholds(json.loads(raw), hashlib.sha256(raw).hexdigest())


def per_kind(table: dict, kind: str):
    """A threshold that differs by instrument kind: `{"drums": x, "fret": y}`."""
    return table[kind]
