"""R21b: D1 beat map, D4a level choice and fold, the `tempo_level` flag and `reconcile.check_map`.

All inputs are synthetic beat lists (no audio): a steady click, a level switch, a tempo change.
"""

import random
from itertools import pairwise

import pytest

from t2.detect import tempo_map
from t2.schema.events import Beat, TempoChange, TempoMap
from t2.tempo import beatmap, reconcile
from t2.util.errors import StageError


def make_beats(
    stretches: list[tuple[float, float, float]], *, jitter_ms: float = 4.0, seed: int = 1
) -> list[Beat]:
    """Beats for (start s, end s, bpm) stretches; a downbeat on every 4th beat of the stretch."""
    rng = random.Random(seed)
    out: list[Beat] = []
    for start, end, bpm in stretches:
        t, k = start, 0
        while t < end - 1e-9:
            out.append(Beat(time=t + rng.gauss(0, jitter_ms / 1000.0), downbeat=k % 4 == 0))
            t += 60.0 / bpm
            k += 1
    return out


def spaced(beats: list[Beat]) -> list[float]:
    return [b.time - a.time for a, b in pairwise(beats)]


# -- level -------------------------------------------------------------------------------------


def test_steady_has_no_switch():
    lv = beatmap.choose_level(make_beats([(0, 60, 120)]))
    assert lv.switches == []
    assert lv.share == pytest.approx(1.0)
    assert lv.bpm == pytest.approx(120, rel=0.01)


def test_double_stretch_is_found_and_folded():
    beats = make_beats([(0, 20, 120), (20, 40, 240), (40, 60, 120)])
    lv = beatmap.choose_level(beats)
    assert lv.bpm == pytest.approx(120, rel=0.02)
    assert len(lv.switches) == 1
    sp = lv.switches[0]
    assert sp.factor == 2.0
    assert sp.start == pytest.approx(20, abs=1.0)
    assert sp.end == pytest.approx(40, abs=1.0)
    folded, dropped, inserted = beatmap.fold_beats(beats, lv)
    assert inserted == 0 and dropped >= 35
    ibis = spaced(folded)
    assert all(0.4 < x < 0.6 for x in ibis)  # one level, no jump at the seams


def test_fold_keeps_phase_continuous():
    beats = make_beats([(0, 20, 120), (20, 40, 240), (40, 60, 120)], jitter_ms=0.0)
    lv = beatmap.choose_level(beats)
    folded, _, _ = beatmap.fold_beats(beats, lv)
    # the kept beats stay on the 0.5 s grid anchored at t=0
    assert all(abs(b.time / 0.5 - round(b.time / 0.5)) < 1e-6 for b in folded)


def test_half_stretch_gets_midpoints():
    beats = make_beats([(0, 30, 120), (30, 50, 60), (50, 80, 120)])
    lv = beatmap.choose_level(beats)
    assert [s.factor for s in lv.switches] == [0.5]
    folded, dropped, inserted = beatmap.fold_beats(beats, lv)
    assert dropped == 0 and inserted >= 15
    assert all(b.confidence is None for b in folded if b not in beats)
    assert all(0.4 < x < 0.6 for x in spaced(folded))


def test_short_switch_is_left_alone():
    beats = make_beats([(0, 30, 120), (30, 31.5, 240), (31.5, 60, 120)])
    assert beatmap.choose_level(beats).switches == []


def test_dominant_level_is_duration_weighted():
    # 60% of the time at 120 BPM but 40% at 240 BPM: beat count says 240, duration says 120
    beats = make_beats([(0, 30, 120), (30, 50, 240)])
    assert sum(b.time >= 30 for b in beats) > sum(b.time < 30 for b in beats)
    lv = beatmap.choose_level(beats)
    assert lv.bpm == pytest.approx(120, rel=0.02)
    assert lv.share == pytest.approx(0.6, abs=0.1)


# -- fit ---------------------------------------------------------------------------------------


def test_steady_is_one_segment():
    beats = make_beats([(0.3, 60, 120)])
    bm = beatmap.build_map(beats)
    assert len(bm.tempo_map.tempos) == 1
    assert bm.tempo_map.tempos[0].bpm == pytest.approx(120, rel=0.002)
    assert bm.tempo_map.tempos[0].time == pytest.approx(0.3, abs=0.02)
    assert bm.max_err_ms <= 20.0
    assert bm.review == []
    assert bm.tempo_map.time_signatures[0].numerator == 4


def test_tempo_change_makes_a_knot_at_the_downbeat():
    beats = make_beats([(0, 32, 120), (32, 62, 140)])  # 32 s = 64 beats = bar 16 boundary
    bm = beatmap.build_map(beats)
    tempos = bm.tempo_map.tempos
    assert len(tempos) >= 2
    assert tempos[0].bpm == pytest.approx(120, rel=0.01)
    assert tempos[-1].bpm == pytest.approx(140, rel=0.01)
    assert any(abs(c.time - 32.0) < 0.05 for c in tempos)
    assert bm.max_err_ms <= 20.0


def test_map_is_anchored_not_drifting():
    # a slow drift 100 -> 110 BPM: the lines never stray far from the beats
    beats = []
    t, bpm, k = 0.0, 100.0, 0
    while t < 120:
        beats.append(Beat(time=t, downbeat=k % 4 == 0))
        t += 60.0 / bpm
        bpm += 0.05
        k += 1
    bm = beatmap.build_map(beats)
    assert len(bm.tempo_map.tempos) > 2
    lines = beatmap.map_beat_lines(bm.tempo_map, beats[-1].time)
    for b in beats:
        assert min(abs(b.time - x) for x in lines) < 0.03


def test_section_smoothing_knots_only_at_sections():
    from t2.schema.events import Section

    beats = make_beats([(0, 30, 120), (30, 60, 130)])
    bm = beatmap.build_map(
        beats,
        sections=[Section(start=0.0, name="A"), Section(start=30.0, name="B")],
        settings=beatmap.MapSettings(smooth="section"),
    )
    assert len(bm.tempo_map.tempos) == 2
    assert bm.tempo_map.tempos[1].time == pytest.approx(30, abs=0.1)


def test_fit_map_needs_two_beats():
    with pytest.raises(ValueError):
        beatmap.fit_map([Beat(time=1.0)])


# -- map_beat_lines ----------------------------------------------------------------------------


def test_map_beat_lines_sub_and_changes():
    tm = TempoMap(tempos=[TempoChange(1.0, 120.0), TempoChange(3.0, 60.0)])
    lines = beatmap.map_beat_lines(tm, 5.0)
    assert lines[:3] == [0.0, 0.5, 1.0]  # extends back to 0 at the first tempo
    assert 2.5 in lines and 3.0 in lines and 4.0 in lines and 5.0 in lines
    assert lines.count(3.0) == 1
    assert len(beatmap.map_beat_lines(tm, 5.0, sub=2)) > len(lines)


# -- flags -------------------------------------------------------------------------------------


def flags(review):
    return [(r.flags[0], r.flags[1]) for r in review]


def test_switch_flag_per_folded_span():
    beats = make_beats([(0, 25, 120), (25, 35, 240), (35, 60, 120)])
    bm = beatmap.build_map(beats)
    sw = [r for r in bm.review if r.flags == (beatmap.LEVEL_FLAG, "switch")]
    assert len(sw) == 1
    assert sw[0].start == pytest.approx(25, abs=1.0)
    assert sw[0].score == pytest.approx(1 - 10 / 60, abs=0.05)
    assert not any(r.flags[1] == "ambiguous" for r in bm.review)  # share 0.83 >= 0.75


def test_ambiguous_flag_when_share_is_low():
    beats = make_beats([(0, 30, 120), (30, 50, 240)])
    bm = beatmap.build_map(beats)
    assert (beatmap.LEVEL_FLAG, "ambiguous") in flags(bm.review)
    assert (beatmap.LEVEL_FLAG, "switch") in flags(bm.review)


def test_ambiguous_flag_when_strum_is_off_by_an_octave():
    beats = make_beats([(0, 60, 120)])
    strum = reconcile.StrumGrid(tempo_bpm=60.0)
    bm = beatmap.build_map(beats, strum=strum)
    assert [r.flags for r in bm.review] == [(beatmap.LEVEL_FLAG, "ambiguous")]
    assert beatmap.build_map(beats, strum=reconcile.StrumGrid(tempo_bpm=120.0)).review == []


# -- reconcile.check_map -----------------------------------------------------------------------


def test_check_map_agrees_with_a_matching_strum_grid():
    beats = make_beats([(0.1, 60, 120)])
    tm = beatmap.build_map(beats).tempo_map
    assert reconcile.check_map(tm, reconcile.StrumGrid(120.0, 100.0)) == []


def test_check_map_flags_tempo_disagreement():
    beats = make_beats([(0.1, 30, 120), (30, 60, 140)])
    tm = beatmap.build_map(beats).tempo_map
    review = reconcile.check_map(tm, reconcile.StrumGrid(120.0, 100.0))
    assert review
    assert all(r.flags[0] == reconcile.FLAG for r in review)
    assert any(r.start >= 28 for r in review if "bpm" in r.flags or "phase" in r.flags)


def test_check_map_octave():
    tm = beatmap.build_map(make_beats([(0.1, 60, 120)])).tempo_map
    review = reconcile.check_map(tm, reconcile.StrumGrid(60.0, 100.0))
    assert (reconcile.FLAG, "octave") in [r.flags[:2] for r in review]


def test_check_map_empty_map():
    assert reconcile.check_map(TempoMap(), reconcile.StrumGrid(120.0)) == []


# -- stage -------------------------------------------------------------------------------------


def run_stage(method: str):
    beats = make_beats([(0.1, 20, 120), (20, 40, 240), (40, 60, 120)])
    inputs = {
        "ingest": {"duration": 60.0},
        "detect.strum_tempo": {"tempo_bpm": 120.0, "phase_offset_ms": 100.0},
        "detect.rhythm": {
            "beats": [{"time": b.time, "downbeat": b.downbeat, "confidence": None} for b in beats]
        },
    }
    stage = tempo_map.tempo_stage(method)
    return stage, stage.run(None, inputs)  # type: ignore[arg-type]


def test_stage_beatmap_outputs_and_provenance():
    stage, out = run_stage("beatmap")
    assert stage.version == "3" and stage.settings["method"] == "beatmap"
    assert out["method"] == "beatmap" and out["level"]["switches"]
    assert any(r["flags"][0] == "tempo_level" for r in out["review"])
    tm = tempo_map.tempo_map_from_dict(out["tempo_map"])
    assert tm.tempos and tm.beats


def test_stage_strum_shape_unchanged_when_selected():
    stage, out = run_stage("strum")
    assert out["method"] == "strum" and out["level"] is None
    assert stage.settings["method"] == "strum"
    assert tempo_map.tempo_stage().settings["method"] == "baseline_clamp"


def test_stage_rejects_unbuilt_and_unknown_methods():
    with pytest.raises(StageError):
        tempo_map.tempo_stage("refit")
    with pytest.raises(ValueError):
        tempo_map.tempo_stage("nope")
