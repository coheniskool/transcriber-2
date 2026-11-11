"""T13a: STRUM grid vs beat-this reconciliation on synthetic beat lists (no audio, no models)."""

import random

import pytest

from t2.schema.events import Beat
from t2.tempo import reconcile as rc

PHASE_MS = 100.0


def clicks(bpm: float, start: float, end: float, *, bar: int = 4, shift: float = 0.0) -> list[Beat]:
    """Beats every 60/bpm s from `start` to `end`, a downbeat every `bar` beats."""
    out, k, period = [], 0, 60.0 / bpm
    while start + k * period <= end + 1e-9:
        out.append(Beat(time=round(start + k * period + shift, 6), downbeat=k % bar == 0))
        k += 1
    return out


def grid(bpm=120.0, phase=PHASE_MS, events=()):
    return rc.StrumGrid(tempo_bpm=bpm, phase_offset_ms=phase, tempo_events=tuple(events))


def kinds(r: rc.Reconciled) -> list[tuple[str, ...]]:
    return [s.flags for s in r.review]


def test_agreeing_grids_raise_nothing():
    beats = clicks(120, 0.1, 60.0)
    r = rc.reconcile_tempo(grid(), beats, duration=60.0)
    assert r.review == [] and r.confidence == 1.0
    assert [(t.time, t.bpm) for t in r.tempo_map.tempos] == [(0.1, 120.0)]
    assert [(s.time, s.numerator, s.denominator) for s in r.tempo_map.time_signatures] == [
        (0.1, 4, 4)
    ]
    assert r.tempo_map.beats == beats
    assert r.stats["level"] == 1.0 and r.stats["windows_disagreeing"] == 0


def test_tracker_jitter_within_window_is_agreement():
    rnd = random.Random(7)
    beats = [Beat(b.time + rnd.uniform(-0.02, 0.02), b.downbeat) for b in clicks(120, 0.1, 60.0)]
    r = rc.reconcile_tempo(grid(), beats)
    assert r.review == [] and r.confidence == 1.0


def test_constant_phase_offset_is_one_phase_span():
    beats = clicks(120, 0.1, 60.0, shift=0.12)
    r = rc.reconcile_tempo(grid(), beats)
    assert kinds(r) == [("tempo_disagreement", "phase")]
    s = r.review[0]
    assert s.target == "song.tempo" and s.detector == rc.DETECTOR
    assert s.start == pytest.approx(0.22) and s.end == pytest.approx(beats[-1].time, abs=1e-3)
    assert s.score == 0.0 and r.confidence == 0.0


def test_tempo_change_strum_missed_is_a_bpm_span_from_the_change():
    beats = clicks(120, 0.1, 30.1) + clicks(130, 30.1, 60.0)[1:]
    r = rc.reconcile_tempo(grid(), beats)
    assert len(r.review) == 1
    s = r.review[0]
    assert (
        "bpm" in s.flags
        and 26.0 <= s.start <= 31.0
        and s.end == pytest.approx(beats[-1].time, abs=1e-3)
    )
    assert "beat-this 130.0 BPM vs grid 120.0" in s.message


def test_tempo_change_strum_has_agrees_and_is_in_the_map():
    beats = clicks(120, 0.1, 30.1) + clicks(130, 30.1, 60.0)[1:]
    r = rc.reconcile_tempo(grid(events=[(0.0, 120.0), (30.05, 130.0)]), beats)
    assert r.review == []
    assert [(t.time, t.bpm) for t in r.tempo_map.tempos] == [(0.1, 120.0), (30.05, 130.0)]


@pytest.mark.parametrize(("bt_bpm", "level"), [(240.0, 2.0), (60.0, 0.5)])
def test_double_and_half_time_raise_one_octave_span(bt_bpm, level):
    beats = clicks(bt_bpm, 0.1, 60.0)
    r = rc.reconcile_tempo(grid(), beats)
    assert r.stats["level"] == level
    assert kinds(r) == [("tempo_disagreement", "octave")]
    assert r.review[0].start == pytest.approx(0.1) and r.review[0].end == pytest.approx(
        beats[-1].time, abs=1e-3
    )
    assert r.confidence == 1.0  # aligned at the finer level
    assert r.tempo_map.tempos[0].bpm == 120.0  # STRUM's tempo is kept


def _with_bars(beats: list[Beat], lengths: list[int]) -> list[Beat]:
    """Re-mark downbeats so bars have the given lengths (the rest stay 4)."""
    i = 0
    marks = set()
    for n in lengths:
        marks.add(i)
        i += n
    while i < len(beats):
        marks.add(i)
        i += 4
    return [Beat(b.time, k in marks) for k, b in enumerate(beats)]


def test_three_four_run_becomes_time_signature_and_meter_span():
    lengths = [4] * 10 + [3] * 8 + [4] * 4
    beats = _with_bars(clicks(120, 0.1, 60.0), lengths)
    r = rc.reconcile_tempo(grid(), beats)
    t34 = beats[40].time  # first 3-beat bar starts after 10 bars of 4
    t44 = beats[40 + 24].time
    sigs = [(s.time, s.numerator) for s in r.tempo_map.time_signatures]
    assert sigs == [(0.1, 4), (pytest.approx(t34), 3), (pytest.approx(t44), 4)]
    assert kinds(r) == [("tempo_disagreement", "meter")]
    assert r.review[0].start == pytest.approx(t34) and r.review[0].end == pytest.approx(t44)


def test_short_odd_bar_is_ignored():
    beats = _with_bars(clicks(120, 0.1, 60.0), [4] * 5 + [2] + [4] * 4)
    r = rc.reconcile_tempo(grid(), beats)
    assert len(r.tempo_map.time_signatures) == 1 and r.review == []


def test_single_window_fill_is_not_flagged():
    beats = clicks(120, 0.1, 60.0)
    beats = [
        Beat(b.time + (0.15 if 18 <= k <= 21 else 0.0), b.downbeat) for k, b in enumerate(beats)
    ]
    r = rc.reconcile_tempo(grid(), beats)
    assert r.review == [] and r.stats["windows_disagreeing"] == 1
    assert r.confidence < 1.0


def test_no_beat_this_beats_keeps_strum_map():
    r = rc.reconcile_tempo(
        {"tempo_bpm": 163.76, "phase_offset_ms": 66.96, "tempo_events": [[0.0, 163.76]]}, []
    )
    assert r.review == [] and r.confidence is None
    assert [(t.time, t.bpm) for t in r.tempo_map.tempos] == [(0.067, 163.76)]
    assert r.tempo_map.beats == [] and "not cross-checked" in r.stats["note"]


def test_windows_across_a_long_gap_are_not_judged():
    full = clicks(120, 0.1, 60.0)
    gapped = [b for b in full if not 20.0 < b.time < 32.0]
    # Misalign the two beats either side of the gap: only windows spanning the gap would see them.
    r = rc.reconcile_tempo(grid(), gapped)
    assert r.review == []
    assert r.stats["windows"] < rc.reconcile_tempo(grid(), full).stats["windows"]


def test_grid_lines_follow_tempo_events_and_extend_back_to_zero():
    lines = rc.grid_lines(grid(events=[(0.0, 120.0), (2.05, 60.0)]), 5.0)
    assert lines[:5] == [0.1, 0.6, 1.1, 1.6, 2.1]
    assert lines[5:] == [3.1, 4.1]
    assert rc.grid_lines(grid(phase=1100.0), 1.0) == [0.1, 0.6]


def test_beats_from_times_marks_downbeats():
    beats = rc.beats_from_times([0.5, 1.0, 1.5, 2.0], [0.5004, 2.0])
    assert [b.downbeat for b in beats] == [True, False, False, True]


def test_strum_grid_from_drum_stage_outputs():
    g = rc.StrumGrid.from_dict(
        {"tempo_bpm": 128, "phase_offset_ms": 12, "tempo_events": [(10, 130), (0, 128)]}
    )
    assert g.segments() == [(0.0, 128.0), (10.0, 130.0)] and g.bpm_at(11) == 130.0


@pytest.mark.parametrize(("bar", "numerator"), [(8, 4), (4, 2)])
def test_double_time_bars_are_counted_in_strum_beats(bar, numerator):
    r = rc.reconcile_tempo(grid(), clicks(240, 0.1, 60.0, bar=bar))
    assert [s.numerator for s in r.tempo_map.time_signatures] == [numerator]
    assert kinds(r) == [("tempo_disagreement", "octave")]
