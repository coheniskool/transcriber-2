"""R13 set manifests and tempo classes (t2.bench.sets)."""

from __future__ import annotations

import json

import pytest

from t2.bench import sets


def test_manifest_hash_ignores_order_and_detects_edits(tmp_path):
    a = sets.manifest("drums", "locked", ["Songs/b", "Songs/a"], seed=1)
    b = sets.manifest("drums", "locked", ["Songs/a", "Songs/b", "Songs/a"], seed=1)
    assert a["sha256"] == b["sha256"] and a["ids"] == ["Songs/a", "Songs/b"] and a["n"] == 2
    p = sets.write_manifest(a, tmp_path)
    assert sets.load_manifest(p)["ids"] == a["ids"]
    sets.write_manifest(a, tmp_path)  # same body: fine
    with pytest.raises(FileExistsError):
        sets.write_manifest(sets.manifest("drums", "locked", ["Songs/c"], seed=1), tmp_path)
    m = json.loads(p.read_text(encoding="utf-8"))
    m["ids"].append("Songs/z")
    p.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(ValueError):
        sets.load_manifest(p)
    with pytest.raises(ValueError):
        sets.manifest("piano", "locked", [])


def test_passing_and_artist_rules():
    rows = [{"id": "a", "instrument": "drums", "status": "screened"},
            {"id": "b", "instrument": "drums", "status": "rejected"},
            {"id": "c", "instrument": "drums", "status": "verified"},
            {"id": "a", "instrument": "bass", "status": "untestable"}]  # fmt: skip
    assert sets.passing(rows, "drums") == {"a", "c"} and sets.passing(rows, "bass") == set()
    art = {"x1": ["x"], "x2": ["x"], "y1": ["y"], "xy": ["x", "z"], "z1": ["z"]}.__getitem__
    picked = sets.one_per_artist(["x1", "x2", "y1", "z1"], art, seed=3)
    assert len(picked) == 3 and picked == sets.one_per_artist(["z1", "y1", "x2", "x1"], art, seed=3)
    assert sets.one_per_artist(["x1", "y1"], art, seed=3, taken=["x"]) == ["y1"]
    assert sets.artist_overlap(["x1"], ["x2", "y1", "xy"], art) == ["x2", "xy"]


def test_tempo_classes():
    steady = sets.tempo_profile([(0, 120.0)], 200)
    assert steady["range_pct"] == 0 and sets.tempo_class(steady, 2.0) == "steady"
    # a 20 s stretch (40 beats at 120) 10 % faster: a real change
    change = sets.tempo_profile([(0, 120.0), (100, 132.0), (120, 120.0)], 240)
    assert change["off_beats"] >= 16 and sets.tempo_class(change, 2.0) == "change"
    # many small moves around 100 BPM, none held for 4 bars off the median: drift
    drift = sets.tempo_profile([(i * 5.0, 97.0 + (i % 7)) for i in range(40)], 200)
    assert (
        drift["range_pct"] >= 5
        and drift["off_beats"] < 16
        and sets.tempo_class(drift, 1.0) == "drift"
    )
    slow = sets.tempo_profile([(0, 80.0)], 200)
    assert sets.tempo_class(slow, 2.5) == "halftime" and sets.tempo_class(slow, 1.0) == "steady"
    # only the charted span counts
    assert sets.tempo_profile([(0, 60.0), (10, 120.0)], 200, start_s=10)["range_pct"] == 0
    assert sets.tempo_class(sets.tempo_profile([], 10), 1.0) is None
