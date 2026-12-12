"""S7d: known-answer tests of the metric, ranges, bands, statistics and the decision rule (S7a 5, 8)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from t2.schema import Note, Track
from t2.style import baselines as b
from t2.style import reducer_eval as E


def _track(gems: list[tuple[float, int]], part: str = "guitar") -> Track:
    notes = [
        Note(onset=t, offset=t, lane=ln, tick=round(t * 384), tick_end=round(t * 384))
        for t, ln in gems
    ]
    return Track(part=part, difficulty="expert", notes=notes)  # type: ignore[arg-type]


def _aperiodic(n: int = 200, seed: int = 1) -> list[tuple[float, int]]:
    rng = np.random.default_rng(seed)
    t = np.cumsum(rng.uniform(0.15, 0.6, size=n))
    return [(float(x), int(ln)) for x, ln in zip(t, rng.integers(0, 4, size=n), strict=True)]


def test_identical_tracks_score_one():
    t = _track(_aperiodic())
    m = E.agreement(t, t)
    for k in ("f1", "precision", "recall", "onset_f1", "onset_f1_50", "lane_f1_50"):
        assert m[k] == 1.0
    assert all(v == 1.0 for v in m["per_lane"].values())


@pytest.mark.parametrize("pct", [10, 30, 50])
def test_deleting_gems_lowers_recall_only(pct):
    gems = _aperiodic()
    drop = set(np.random.default_rng(pct).choice(len(gems), len(gems) * pct // 100, replace=False))
    m = E.agreement(_track(gems), _track([g for i, g in enumerate(gems) if i not in drop]))
    assert m["recall"] == pytest.approx(1 - pct / 100, abs=1 / len(gems))
    assert m["precision"] == 1.0


@pytest.mark.parametrize("pct", [10, 30, 50])
def test_moving_gems_a_lane_keeps_onset_score(pct):
    gems = _aperiodic()
    move = set(np.random.default_rng(pct).choice(len(gems), len(gems) * pct // 100, replace=False))
    moved = [(t, ln + 1 if i in move else ln) for i, (t, ln) in enumerate(gems)]
    m = E.agreement(_track(gems), _track(moved))
    assert m["f1"] == pytest.approx(1 - pct / 100, abs=1 / len(gems))
    assert m["onset_f1"] == 1.0


def test_shift_by_a_32nd_scores_near_zero():
    gems = _aperiodic()
    m = E.agreement(_track(gems), _track([(t + 0.0625, ln) for t, ln in gems]))
    assert m["f1"] < 0.1


def test_gem_order_does_not_matter():
    t = _track(_aperiodic())
    shuffled = replace(t, notes=[t.notes[i] for i in np.random.default_rng(0).permutation(200)])
    assert E.agreement(t, shuffled)["f1"] == 1.0
    assert E.agreement(shuffled, t)["f1"] == 1.0


def test_empty_prediction_scores_zero_and_metric_plugs_into_s7c():
    t = _track(_aperiodic(20))
    assert E.agreement(t, _track([]))["f1"] == 0.0
    from t2.schema import Chart, TempoMap

    low = replace(t, difficulty="hard")
    chart = Chart(tempo=TempoMap(resolution=192), tracks=[t, low])
    rows = b.evaluate_chart(chart, metric=E.agreement)
    assert rows and all("f1" in r for r in rows)
    assert b.aggregate(rows)


def test_range_values_known_answers():
    # one 2-note chord, a repeat of it, then a single: one lane-set change over 4 s
    rows = [
        [0, 0, 0, "s"],
        [0, 0, 1, "s"],
        [192, 192, 0, "s"],
        [192, 192, 1, "s"],
        [384, 384, 2, "s"],
    ]
    v = E.values_from_rows("guitar", rows, 4.0)
    assert v == {"density": 0.75, "chord_rate": pytest.approx(2 / 3), "hand_movement": 0.25}
    doubled = rows + [[r[0] + 96, r[0] + 96, r[2], r[3]] for r in rows]
    assert E.values_from_rows("guitar", doubled, 4.0)["density"] == 2 * v["density"]
    assert E.chart_values(_track([(0.0, 0), (0.5, 1)]), 2.0)["density"] == 1.0


def test_drum_hand_movement_ignores_kick_and_double_kick():
    rows = [
        [0, 1, None, []],
        [96, 0, None, []],
        [192, 1, None, []],
        [288, 0, None, ["double_kick"]],
        [384, 2, True, []],
    ]
    v = E.values_from_rows("drums", rows, 2.0)
    assert v["hand_movement"] == 0.5  # snare, (kick ignored), snare, yellow: one change
    assert v["density"] == 2.0  # the double-kick onset is not counted


def test_bands_merge_small_tempo_bins():
    def sample(bpm, n):
        return [
            (bpm, {"density": i / n, "chord_rate": 0.1, "hand_movement": 1.0}) for i in range(n)
        ]

    out = E.build_bands({"guitar": {"hard": sample(90, 5) + sample(120, 40) + sample(160, 50)}})
    cell = out["bands"]["guitar"]["hard"]
    assert cell["slow"] == cell["mid"] != cell["fast"]
    assert out["merged"] == [{"part": "guitar", "difficulty": "hard", "bins": ["slow", "mid"]}]
    assert out["counts"]["guitar-hard-slow"] == 5
    assert E.in_band({"density": 99, "chord_rate": 0.1, "hand_movement": 1.0}, cell["fast"]) == {
        "density": False,
        "chord_rate": True,
        "hand_movement": True,
    }


def _rows(method: str, f1: list[float], inside: list[bool] | None = None) -> list[dict]:
    out = []
    for i, v in enumerate(f1):
        ok = True if inside is None else inside[i]
        out.append(
            {
                "song": f"s{i:02}", "part": "guitar", "difficulty": "hard", "kind": "direct",
                "method": method, "f1": v, "tp": 1, "fp": 0, "fn": 0,
                "in_band": dict.fromkeys(E.FEATURES, ok),
                "human_in_band": dict.fromkeys(E.FEATURES, True),
            }
        )  # fmt: skip
    return out


def test_decision_rule():
    base = [0.5 + 0.01 * (i % 3) for i in range(20)]
    better = [v + 0.1 for v in base]
    win = E.summarise(_rows("learned", better) + _rows("strum", base))[0]
    assert win["verdict"] == "learned" and win["vs_strum"]["lo"] > 0
    # no gain: strum stays
    assert E.summarise(_rows("learned", base) + _rows("strum", base))[0]["verdict"] == "strum"
    # a gain with charts outside the ranges: strum stays
    out = [i % 2 == 0 for i in range(20)]
    bad = E.summarise(_rows("learned", better, out) + _rows("strum", base))[0]
    assert bad["verdict"] == "strum" and not bad["methods"]["learned"]["bands"]["pass"]
    # under 8 songs there is no interval, so no win
    assert (
        E.summarise(_rows("learned", better[:5]) + _rows("strum", base[:5]))[0]["verdict"]
        == "strum"
    )
    assert E.decisions([win])["guitar"]["hard"] == "learned"
    assert E.decisions([win])["keys"]["easy"] == "strum"
    assert "guitar | hard | direct | 20" in E.table([win])


def test_unseen_trigrams():
    seen = set(E.trigrams([1, 2, 4, 1]))
    assert E.unseen_share([1, 2, 4, 1], seen) == 0.0
    assert E.unseen_share([4, 4, 4], seen) == 1.0
    assert E.unseen_share([1, 2], seen) is None
