"""R21h additions to `t2 bench tempo`: beatmap path, refit wiring, reference control, v5 drum block."""

from __future__ import annotations

import json

import numpy as np

from t2.bench import tempo_bench as tb
from t2.bench import tempo_metrics as M
from t2.schema.events import Beat


def test_beatmap_path_runs_on_synthetic_beats_with_a_double_stretch():
    """The `beatmap` path was never executed before R21h: build_map -> map_beat_lines -> metrics."""
    truth, beats = [], []
    t = 0.0
    while t < 120:
        truth.append(t)
        beats += [t, t + 0.25] if 30 <= t < 60 else [t]  # beat-this at double rate for 30 s
        t += 0.5
    bl = [Beat(time=b, downbeat=(i % 4 == 0)) for i, b in enumerate(sorted(beats))]
    lines, review, why, bm = tb._beatmap_lines(bl, 120.0, 120.0)
    assert why is None and bm is not None
    m = M.beat_metrics(np.asarray(lines), np.asarray(truth), 1.0, 118.0)
    assert m["octave"] == "ok" and m["hit35"] > 0.95 and m["prec35"] > 0.95
    assert any("switch" in r["flags"] for r in review)


def test_refit_lines_blocked_without_a_map(tmp_path):
    lines, review, why = tb._refit_lines(None, {}, tmp_path, 10.0, None)
    assert lines is None and review == [] and "beatmap" in why


def test_reference_is_a_method_and_scores_one_against_itself():
    assert "reference" in tb.METHODS
    ref = np.arange(0.0, 60.0, 0.5)
    m = M.beat_metrics(ref.copy(), ref, 0.0, 59.0)
    assert m["hit35"] == 1.0 and m["prec35"] == 1.0 and m["octave"] == "ok"


def test_drums_v5_block_scores_both_times_and_blocks_when_missing(tmp_path):
    grid = np.arange(0.0, 20.0, 0.5)
    hits = [{"time": float(t), "strum_time": float(t) + 0.02, "confidence": 0.9} for t in grid[:20]]
    hits.append({"time": 11.0, "strum_time": 11.0, "confidence": None})
    p = tmp_path / "s-stems" / "drums-v5.json"
    p.parent.mkdir()
    p.write_text(json.dumps({"hits": hits}))
    out: dict = {}
    tb._drums_v5(out, p, grid[:20], {"strum": grid})
    v = out["drums_v5"]
    assert v["n_hits"] == 21 and v["n_onset_backed"] == 20
    assert v["f1_50_time"] >= v["f1_50_strum_time"]
    assert v["mae_ms_time"] < v["mae_ms_strum_time"]
    out2: dict = {}
    tb._drums_v5(out2, tmp_path / "missing.json", grid, {})
    assert "blocked" in out2["drums_v5"]
