"""R21i: baseline (level choice + fold, no fit), plausibility rule, and the implausible-tempo metric."""

import numpy as np

from t2.bench import tempo_metrics as M
from t2.schema.events import Beat
from t2.tempo import beatmap as bm


def _grid(n: int = 120, ibi: float = 0.5) -> list[Beat]:
    return [Beat(time=round(k * ibi, 6), downbeat=(k % 4 == 0)) for k in range(n)]


def test_plausible_range_rule() -> None:
    assert bm.plausible_range(120.0) == (60.0, 240.0)
    assert bm.plausible_range(60.0) == (40.0, 120.0)  # floor 40
    assert bm.plausible_range(200.0) == (100.0, 300.0)  # ceiling 300


def test_baseline_is_fold_only_and_default_settings_unchanged() -> None:
    beats = _grid()
    folded, level, dropped, inserted = bm.baseline(beats)
    assert [b.time for b in folded] == [b.time for b in beats]
    assert (dropped, inserted) == (0, 0)
    assert round(level.bpm) == 120
    assert not hasattr(bm.DEFAULT, "clamp")


def test_baseline_folds_a_double_rate_stretch() -> None:
    beats = [Beat(time=k * 0.5) for k in range(40)]  # 120 BPM
    beats += [Beat(time=20.0 + k * 0.25) for k in range(80)]  # 20-40 s at double rate
    beats += [Beat(time=40.0 + k * 0.5) for k in range(40)]
    folded, level, dropped, _ = bm.baseline(beats)
    assert round(level.bpm) == 120
    assert dropped > 30
    ibis = np.diff([b.time for b in folded])
    assert ibis.max() < 0.75 and ibis.min() > 0.4


def test_clamp_leaves_clean_beats_alone() -> None:
    kept, dropped, filled = bm.clamp_beats(_grid())
    assert (dropped, filled) == (0, 0)
    assert len(kept) == 120


def test_clamp_drops_double_fire_and_fills_missed_beats() -> None:
    beats = _grid()
    beats.insert(41, Beat(time=beats[40].time + 0.08))  # double-fire
    del beats[70:73]  # three missed beats: a 2.0 s gap at 120 BPM
    kept, dropped, filled = bm.clamp_beats(beats)
    assert dropped == 1
    assert filled == 3
    ibis = np.diff([b.time for b in kept])
    assert ibis.max() < 0.55 and ibis.min() > 0.45


def test_implausible_metric_counts_what_the_clamp_removes() -> None:
    beats = _grid()
    beats.insert(41, Beat(time=beats[40].time + 0.08))
    raw = np.array([b.time for b in sorted(beats, key=lambda b: b.time)])
    kept = np.array([b.time for b in bm.clamp_beats(beats)[0]])
    assert M.implausible(raw, 0.0, 59.0)["intervals"] >= 1
    assert M.implausible(kept, 0.0, 59.0)["intervals"] == 0
    assert M.implausible(kept, 0.0, 59.0)["windows"] == 0


def test_implausible_metric_counts_wild_tempo_events() -> None:
    lines = np.arange(0, 60, 0.5)
    got = M.implausible(lines, 0.0, 59.0, tempos=[120.0, 7.0, 33.0, 41.0, 120.0])
    assert got["events"] == 3  # 7, 33 and 41 are under half of 120
