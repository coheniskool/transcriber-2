"""R21j: the fold keeps phase through a double-rate stretch even when beat-this skips a beat in it."""

import numpy as np
import pytest

from t2.schema.events import Beat
from t2.tempo import beatmap as bm


def _song(missing: tuple[float, ...] = (), jitter: float = 0.0) -> list[Beat]:
    """120 BPM; 20-40 s the tracker runs at double rate (on-beats and half-beats); `missing` times removed."""
    rng = np.random.default_rng(0)
    times = [k * 0.5 for k in range(40)]  # 0-19.5 s
    times += [20.0 + k * 0.25 for k in range(80)]  # 20-39.75 s at double rate
    times += [40.0 + k * 0.5 for k in range(40)]
    times = [t for t in times if not any(abs(t - m) < 1e-6 for m in missing)]
    return [Beat(time=round(t + float(rng.normal(0, jitter)), 6)) for t in times]


def _off_grid_ms(beats: list[Beat], lo: float, hi: float) -> np.ndarray:
    t = np.array([b.time for b in beats if lo <= b.time < hi])
    return np.abs(t - np.round(t / 0.5) * 0.5) * 1000


@pytest.mark.parametrize(
    "missing",
    [
        pytest.param(
            (30.25,), id="missed half-beat"
        ),  # a half-beat missing flips strict alternation
        pytest.param((30.5,), id="missed on-beat"),
        pytest.param((25.25, 30.0, 33.75, 37.5), id="several"),
    ],
)
def test_fold_stays_on_the_beat_after_a_skipped_beat(missing: tuple[float, ...]) -> None:
    folded, level, dropped, _ = bm.baseline(_song(missing, jitter=0.008))
    assert abs(level.bpm - 120) < 2
    assert dropped > 30
    # every kept beat in the switched stretch sits on a 0.5 s grid line, not halfway between two
    assert _off_grid_ms(folded, 20.5, 39.5).max() < 60


def test_fold_without_skips_is_unchanged() -> None:
    folded, _, dropped, _ = bm.baseline(_song())
    assert _off_grid_ms(folded, 0.0, 60.0).max() < 1
    ibis = np.diff([b.time for b in folded])
    assert ibis.max() < 0.51 and ibis.min() > 0.49
    assert dropped == 40
