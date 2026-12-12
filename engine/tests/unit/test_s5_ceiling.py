"""S5: the artist cap and the per-song report on synthetic pairs (no library, no gate)."""

import importlib.util
from pathlib import Path

import pytest

_P = Path(__file__).resolve().parents[2] / "scripts" / "s5_ceiling.py"
_spec = importlib.util.spec_from_file_location("s5_ceiling", _P)
s5 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s5)


def test_artist_cap_keeps_at_most_cap_per_artist_deterministically():
    songs = [{"artist": "A", "song_key": f"a|{i}"} for i in range(15)] + [
        {"artist": "B", "song_key": "b|1"}
    ]
    got = s5._cap_artists(songs, 10)
    assert sum(s["artist"] == "A" for s in got) == 10
    assert sum(s["artist"] == "B" for s in got) == 1
    assert got == s5._cap_artists(list(reversed(songs)), 10)


def test_identical_charts_score_one():
    from t2.bench.canon import Gem, from_gems
    from t2.bench.eval_v2 import score_part

    gems = [Gem(0.5 * i + 0.01 * (i % 3), i % 5) for i in range(1, 60)]
    res = score_part(from_gems("drums", gems), from_gems("drums", gems), 0.0)
    assert s5._metric(res, "f1_50") == pytest.approx(1.0)
    assert s5._metric(res, "lane_f1_50") == pytest.approx(1.0)
    assert s5._metric(res, "median_abs_ms") == pytest.approx(0.0)
