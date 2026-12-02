"""S7c: STRUM baseline reducers behind reduce(expert, to), and the note-level agreement metric."""

from __future__ import annotations

import itertools

import pytest

from t2.schema import Chart, DrumHit, Note, NoteFlag, TempoMap, Track
from t2.style import baselines as b

RES = 192


def _chart(*tracks: Track) -> Chart:
    return Chart(tempo=TempoMap(resolution=RES), tracks=list(tracks), format="mid")


def _note(tick: int, lane: int, sus_ticks: int = 0) -> Note:
    t = tick / (RES * 2)  # 120 bpm: 0.5 s per beat
    return Note(
        onset=t,
        offset=t + sus_ticks / (RES * 2),
        lane=lane,
        tick=tick,
        tick_end=tick + sus_ticks,
    )


def _hit(t: float, lane: int, vel: int = 100, flags=()) -> DrumHit:
    return DrumHit(time=t, lane=lane, velocity=vel, flags=tuple(flags), tick=round(t * RES * 2))


def _fret_expert(n_beats: int = 64) -> Track:
    """Chords on beats, singles on off-beats, so every rule has something to bite on."""
    notes = []
    for i in range(n_beats * 2):
        tick = i * RES // 2
        notes.append(_note(tick, i % 5))
        if i % 4 == 0:
            notes += [_note(tick, (i + 1) % 5), _note(tick, (i + 2) % 5), _note(tick, (i + 3) % 5)]
    return Track(part="guitar", difficulty="expert", notes=sorted(notes, key=lambda n: n.tick))


def test_reduce_returns_requested_difficulty_only_for_charted_parts():
    chart = _chart(_fret_expert(), Track(part="vocals", difficulty="expert"))
    out = b.reduce(chart, "medium")
    assert [(t.part, t.difficulty) for t in out.tracks] == [("guitar", "medium")]
    assert out.tempo is chart.tempo


def test_reduce_rejects_expert_target():
    with pytest.raises(ValueError):
        b.reduce(_chart(_fret_expert()), "expert")


def test_fret_density_falls_with_difficulty_and_is_deterministic():
    chart = _chart(_fret_expert())
    n = {d: len(b.reduce(chart, d).tracks[0].notes) for d in ("hard", "medium", "easy")}
    assert len(chart.tracks[0].notes) > n["hard"] > n["medium"] > n["easy"] > 0
    assert [x.tick for x in b.reduce(chart, "hard").tracks[0].notes] == [
        x.tick for x in b.reduce(chart, "hard").tracks[0].notes
    ]


def test_fret_chord_and_lane_limits():
    chart = _chart(_fret_expert())

    def per_tick(diff):
        d: dict[int, list[int]] = {}
        for n in b.reduce(chart, diff).tracks[0].notes:
            d.setdefault(n.tick, []).append(n.lane)
        return d

    assert max(len(v) for v in per_tick("hard").values()) <= 2
    assert max(len(v) for v in per_tick("medium").values()) == 1
    easy = per_tick("easy")
    assert max(len(v) for v in easy.values()) == 1
    assert max(x for v in easy.values() for x in v) <= 2


def test_reduced_notes_are_a_subset_of_source_ticks():
    src = _fret_expert()
    ticks = {n.tick for n in src.notes}
    for d in ("hard", "medium", "easy"):
        assert {n.tick for n in b.reduce(_chart(src), d).tracks[0].notes} <= ticks


def test_drum_rules_follow_strum():
    hits = [_hit(1.0, 1, vel=30)]  # ghost snare
    hits += [_hit(2.0, 0), _hit(2.04, 0)]  # kick doubled inside 80 ms
    hits += [_hit(3.0 + 0.1 * i, 2) for i in range(8)]  # fast hi-hat
    hits += [_hit(5.0, 3, vel=70), _hit(5.2, 4, vel=90)]  # quiet tom, loud tom
    hits += [_hit(6.0, 0), _hit(6.0, 1)]  # simultaneous kick and snare
    exp = Track(part="drums", difficulty="expert", hits=sorted(hits, key=lambda h: h.time))
    hard = b.reduce(_chart(exp), "hard").tracks[0].hits
    assert all(not (h.lane == 1 and h.time == 1.0) for h in hard)  # ghost gone
    assert sum(h.lane == 0 and h.time < 2.5 for h in hard) == 1  # fast repeat gone
    med = b.reduce(_chart(exp), "medium").tracks[0].hits
    assert [h.lane for h in med if h.time == 5.0 or h.time == 5.2] == [4]  # only the loud tom
    easy = b.reduce(_chart(exp), "easy").tracks[0].hits
    assert {h.lane for h in easy} <= {0, 1}
    assert all(h.cymbal is False for h in easy)
    times = [h.time for h in easy]
    assert all(b2 - a >= 0.15 - 1e-9 for a, b2 in itertools.pairwise(times))
    assert len(hard) >= len(med) >= len(easy)


def test_drum_velocity_defaults_from_flags_when_missing():
    g = DrumHit(time=1.0, lane=1, velocity=None, flags=(NoteFlag.GHOST,))
    k = DrumHit(time=2.0, lane=0, velocity=None)
    exp = Track(part="drums", difficulty="expert", hits=[g, k])
    out = b.reduce(_chart(exp), "hard").tracks[0].hits
    assert [h.lane for h in out] == [0]


def test_reduce_track_hop_applies_to_any_source_difficulty():
    src = _fret_expert()
    src.difficulty = "hard"
    out = b.reduce_track(src, "medium", RES)
    assert out.difficulty == "medium"
    assert max(len({n.tick for n in out.notes}) for _ in [0]) > 0
    assert len(out.notes) < len(src.notes)


def test_agreement_perfect_and_empty():
    t = _fret_expert()
    r = b.note_f1(t, t)
    assert r["f1"] == 1.0 and r["onset_f1"] == 1.0 and r["n_ref"] == r["n_pred"] == len(t.notes)
    empty = Track(part="guitar", difficulty="easy")
    r0 = b.note_f1(t, empty)
    assert r0["f1"] == 0.0 and r0["recall"] == 0.0


def test_agreement_counts_lane_mismatch_but_not_onset():
    ref = Track(part="guitar", difficulty="hard", notes=[_note(0, 0), _note(192, 1)])
    pred = Track(part="guitar", difficulty="hard", notes=[_note(0, 0), _note(192, 2)])
    r = b.note_f1(ref, pred)
    assert r["tp"] == 1 and r["fp"] == 1 and r["fn"] == 1
    assert r["onset_f1"] == 1.0


def test_agreement_tolerance_and_drums():
    ref = Track(part="drums", difficulty="hard", hits=[_hit(1.0, 0), _hit(2.0, 1)])
    near = Track(part="drums", difficulty="hard", hits=[_hit(1.02, 0), _hit(2.2, 1)])
    r = b.note_f1(ref, near, tolerance_s=0.03)
    assert r["tp"] == 1 and r["fp"] == 1 and r["fn"] == 1


def test_evaluate_chart_rows_and_aggregate():
    exp = _fret_expert()
    hard = b.reduce_track(exp, "hard", RES)  # pretend human hard is the reduced chart
    med = b.reduce_track(hard, "medium", RES)
    chart = _chart(exp, hard, med)
    rows = b.evaluate_chart(chart)
    keys = {(r["part"], r["step"], r["method"]) for r in rows}
    assert ("guitar", "expert>hard", "strum") in keys
    assert ("guitar", "hard>medium", "strum") in keys
    assert ("guitar", "expert>medium", "strum-direct") in keys
    assert ("guitar", "expert>hard", "identity") in keys
    assert not any(r["step"].endswith(">easy") for r in rows)  # no easy track, no row
    h = next(
        r for r in rows if (r["part"], r["step"], r["method"]) == ("guitar", "expert>hard", "strum")
    )
    assert h["f1"] == 1.0  # human target equals the reduction here
    agg = b.aggregate(rows + rows, n_boot=50, seed=1)
    a = next(
        x
        for x in agg
        if x["part"] == "guitar" and x["step"] == "expert>hard" and x["method"] == "strum"
    )
    assert a["songs"] == 2 and a["micro_f1"] == 1.0 and a["ci_low"] <= a["mean_f1"] <= a["ci_high"]


def test_metric_is_swappable():
    exp = _fret_expert()
    hard = b.reduce_track(exp, "hard", RES)
    rows = b.evaluate_chart(
        _chart(exp, hard),
        metric=lambda ref, pred: {"f1": 0.5, "tp": 1, "fp": 1, "fn": 1, "n_ref": 2, "n_pred": 2},
    )
    assert all(r["f1"] == 0.5 for r in rows)
