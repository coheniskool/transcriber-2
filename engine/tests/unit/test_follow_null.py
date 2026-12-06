"""R18b-null: the null alignments and the accept rule that compares the real kappa with them."""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf
from test_follow_merge_api import SR, _analysis, _drum_audio, _refusal_case, _world, _write_midi
from test_overrides_apply import make_analysis  # noqa: F401  (fixture helpers used by _analysis)

from t2.overrides import cli as override_cli
from t2.overrides.apply import OverrideSpec, apply_overrides
from t2.overrides.follow.api import decide, match_chunked
from t2.overrides.follow.dtw import Warp
from t2.overrides.follow.events import AudioEvent, TabEvent
from t2.overrides.follow.metrics import NullStats, audio_kappa, null_stats
from t2.overrides.follow.null import KINDS, permute_events, shift_audio, shuffle_events
from t2.overrides.follow.settings import FollowSettings

S = FollowSettings()


# -- the pieces ----------------------------------------------------------------------------------


def test_permute_drum_lanes_is_a_derangement_and_keeps_the_timing():
    ev = [TabEvent(i, i * 0.5, i * 0.5, lanes=(i % 3,), cymbal=(None,)) for i in range(30)]
    out = permute_events(ev, "drums", np.random.default_rng(0))
    assert [e.score_s for e in out] == [e.score_s for e in ev]
    assert all(a.lanes != b.lanes for a, b in zip(ev, out, strict=True))
    # one lane maps to one lane: still a relabelling, not a reshuffle
    pairs = {(a.lanes[0], b.lanes[0]) for a, b in zip(ev, out, strict=True)}
    assert len(pairs) == 3


def test_permute_single_lane_drums_uses_the_other_known_lanes():
    ev = [TabEvent(i, i * 0.5, i * 0.5, lanes=(0,)) for i in range(5)]
    out = permute_events(ev, "drums", np.random.default_rng(1))
    assert all(e.lanes != (0,) for e in out)


def test_permute_pitched_changes_every_pitch_class_and_keeps_the_octave():
    ev = [TabEvent(i, i * 0.5, i * 0.5 + 0.4, pitches=(40 + i % 5, 52 + i % 5)) for i in range(20)]
    out = permute_events(ev, "bass", np.random.default_rng(2))
    for a, b in zip(ev, out, strict=True):
        assert all(x % 12 != y % 12 and x // 12 == y // 12 for x, y in zip(a.pitches, b.pitches))


def test_shuffle_keeps_times_and_the_lane_mix_but_not_the_sequence():
    rng = np.random.default_rng(9)
    ev = [
        TabEvent(i, i * 0.5, i * 0.5, lanes=(int(x),)) for i, x in enumerate(rng.integers(0, 3, 60))
    ]
    out = shuffle_events(ev, np.random.default_rng(4))
    assert [e.score_s for e in out] == [e.score_s for e in ev]
    assert sorted(e.lanes for e in out) == sorted(e.lanes for e in ev)
    assert [e.lanes for e in out] != [e.lanes for e in ev]


def test_permutation_is_deterministic_in_the_seed():
    ev = [TabEvent(i, i * 0.5, i * 0.5, lanes=(i % 3,)) for i in range(30)]
    a = permute_events(ev, "drums", np.random.default_rng((0, 4)))
    b = permute_events(ev, "drums", np.random.default_rng((0, 4)))
    assert a == b


def test_shift_audio_is_circular_sorted_and_rolls_the_evidence_with_it():
    fps = S.fps
    ev = np.zeros((3, 1000))
    ev[0, 100] = 1.0
    aud = [AudioEvent(i, 100 / fps * (i + 1), "onset") for i in range(3)]
    got, ev2 = shift_audio(aud, ev, fps, np.random.default_rng(3))
    t = [a.time_s for a in got]
    assert t == sorted(t) and [a.index for a in got] == [0, 1, 2]
    assert all(0 <= x < 1000 / fps for x in t)
    assert int(np.argmax(ev2[0])) != 100 and ev2.sum() == ev.sum()
    shift = (int(np.argmax(ev2[0])) - 100) / fps
    assert any(abs((x - 100 / fps - shift) % (1000 / fps)) < 1e-6 for x in t)


def test_null_stats_z_and_excess():
    n = null_stats(0.6, np.array([0.1, 0.2, 0.3, 0.2, 0.2]), S)
    assert n.k == 5 and n.mean == pytest.approx(0.2)
    assert n.excess == pytest.approx(0.6 - n.p95) and n.z > 3
    # the binding kind is the one with the highest 95th percentile
    two = null_stats(0.6, {"a": np.array([0.1, 0.1, 0.2]), "b": np.array([0.3, 0.4, 0.5])}, S)
    assert two.kind == "b" and two.p95 == pytest.approx(0.49) and set(two.by_kind) == {"a", "b"}
    flat = null_stats(0.5, np.array([0.2, 0.2, 0.2]), S)  # zero spread: floored, z stays finite
    assert flat.z == pytest.approx(0.3 / S.null_min_std)


def test_audio_kappa_is_the_part_metrics_kappa():
    from t2.overrides.follow.metrics import part_metrics

    t = np.arange(0, 60, 0.25)
    rng = np.random.default_rng(0)
    lanes = rng.choice([0, 1, 2], len(t))
    tab = [
        TabEvent(i, float(x), float(x), lanes=(int(ln),)) for i, (x, ln) in enumerate(zip(t, lanes))
    ]
    audio = [AudioEvent(i, float(x) + 2.0, "onset") for i, x in enumerate(t)]
    warp = Warp(np.array([0.0, 100.0]), np.array([2.0, 102.0]))
    ev = np.zeros((3, int(110 * S.fps)))
    for x, ln in zip(t, lanes):
        ev[ln, round((x + 2.0) * S.fps)] = 1.0
    m = match_chunked(tab, audio, warp, ev, "drums", S)
    full = part_metrics(tab, audio, m, ev, "drums", S)
    assert audio_kappa(tab, audio, m, ev, "drums", S) == pytest.approx(full.kappa)
    assert full.kappa > 0.9 and full.null is None  # the nulls are attached by follow_tab, not here


# -- the rule ------------------------------------------------------------------------------------


def _ns(real, p95, z=3.0):
    return NullStats(20, real, p95 - 0.1, 0.05, p95, z, real - p95)


def test_decide_without_nulls_is_the_old_rule():
    ok, _, per, _ = decide({"drums": 0.5}, {"drums": 100}, S)
    assert ok and per["drums"][0]


def test_decide_refuses_a_part_that_does_not_beat_its_null_by_the_margin():
    n = {"drums": _ns(0.60, 0.58, z=0.4), "bass": _ns(0.60, 0.30, z=5.0)}
    ok, _, per, _ = decide(
        {"drums": 0.6, "bass": 0.6}, {"drums": 100, "bass": 100}, S, n, _ns(0.6, 0.3)
    )
    assert ok and not per["drums"][0] and "null" in per["drums"][1] and "z 0.4" in per["drums"][1]
    assert per["bass"][0] and "z 5.0" in per["bass"][1]


def test_decide_refuses_the_song_when_the_song_mean_does_not_beat_the_null():
    n = {"drums": _ns(0.6, 0.35)}  # the part alone would pass
    ok, why, per, _ = decide({"drums": 0.6}, {"drums": 100}, S, n, _ns(0.6, 0.59, z=0.2))
    assert not ok and "chance alignments" in why and not any(a for a, _ in per.values())


def test_margin_edge():
    just = S.null_margin
    ok, _, _, _ = decide(
        {"d": 0.6}, {"d": 100}, S, {"d": _ns(0.6, 0.6 - just)}, _ns(0.6, 0.6 - just)
    )
    assert ok
    ok, _, _, _ = decide(
        {"d": 0.6}, {"d": 100}, S, {"d": _ns(0.6, 0.6 - just + 0.01)}, _ns(0.6, 0.6 - just + 0.01)
    )
    assert not ok


# -- controls (synthetic drums through apply_overrides) ------------------------------------------


def _follow(tmp_path, tab_world, audio_world, audio_lanes=None, noise=False, settings=None):
    score, lanes, _ = tab_world
    _, alanes, audio = audio_world
    mid = tmp_path / "tab.mid"
    _write_midi(mid, score, lanes)
    af, song = _analysis(tmp_path, audio, alanes, audio)
    if noise:
        rng = np.random.default_rng(5)
        y = (rng.standard_normal(int((audio[-1] + 2) * SR)) * 0.2).astype(np.float32)
    else:
        y = _drum_audio(audio, alanes if audio_lanes is None else audio_lanes, float(audio[-1]) + 1)
    sf.write(str(song / "stems" / "drums.flac"), y, SR)
    spec = OverrideSpec("drums", "tab", mid, follow=settings)
    (rep,) = apply_overrides(af, song, [spec])
    return rep


def test_rubato_tab_is_accepted_and_reports_its_null(tmp_path):
    w = _world(1)
    rep = _follow(tmp_path, w, w)
    assert rep.applied, rep.reason
    n = rep.align["null"]
    assert (
        n["k"] == S.null_k
        and set(n["by_kind"]) == set(KINDS)
        and rep.align["kappa"] - n["p95"] >= S.null_margin
        and n["z"] > 2
    )
    assert rep.align["song_null"]["z"] > 2
    line = override_cli.report_line(rep)
    assert line["null_z"] == n["z"] and line["song_null_z"] == rep.align["song_null"]["z"]


def test_shuffled_sequence_tab_is_refused_because_of_the_shuffle_null(tmp_path):
    """The tab keeps the real timing and lane mix, only the order of the lanes is lost (what another
    song's tab looks like to a drum stem): relabelling alone would not catch it."""
    score, lanes, audio = _world(1)
    shuffled = np.random.default_rng(8).permutation(lanes)
    rep = _follow(tmp_path, (score, shuffled, audio), (score, lanes, audio))
    assert not rep.applied and "detector output kept" in rep.reason
    assert set(rep.align["null"]["by_kind"]) == set(KINDS)


def test_pure_noise_is_refused(tmp_path):
    w = _world(1)
    rep = _follow(tmp_path, w, w, noise=True)
    assert not rep.applied and "detector output kept" in rep.reason
    assert rep.align["null"]["excess"] < S.null_margin


def test_a_different_songs_tab_is_refused(tmp_path):
    rep = _follow(tmp_path, _world(2), _world(1))  # tab of one song, recording of another
    assert not rep.applied and "detector output kept" in rep.reason


def test_lane_permuted_tab_is_refused_with_its_null_in_the_report(tmp_path):
    _, lanes, _ = _world()
    af, song, mid = _refusal_case(tmp_path, (lanes + 1) % 3)
    (rep,) = apply_overrides(af, song, [OverrideSpec("drums", "tab", mid)])
    assert not rep.applied and rep.align["null"]["excess"] < S.null_margin


def test_null_verdict_is_deterministic(tmp_path):
    w = _world(1)
    got = []
    for q in range(2):
        d = tmp_path / str(q)
        d.mkdir()
        got.append(_follow(d, w, w, noise=True).align["null"])
    assert got[0] == got[1]


def test_coarse_only_null_keeps_the_verdict_of_the_full_null(tmp_path):
    w = _world(1)
    full = FollowSettings(null_coarse_only=False)
    for q, (kw, want) in enumerate([({}, True), ({"noise": True}, False)]):
        d = tmp_path / str(q)
        d.mkdir()
        assert _follow(d, w, w, settings=full, **kw).applied is want
