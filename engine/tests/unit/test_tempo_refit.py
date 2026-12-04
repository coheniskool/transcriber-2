"""Tests for D3 per-section tempo refit on synthetic onset envelopes (R21c)."""

import numpy as np

from t2.schema.events import Beat, Section, TempoChange, TempoMap
from t2.tempo.refit import RefitSettings, refit_sections


def _onsets(segments, seed=0, density=0.7):
    """16th-note onsets for [(t0, t1, bpm, phase)] segments; each grid point kept with `density`."""
    rng = np.random.default_rng(seed)
    out = []
    for t0, t1, bpm, phase in segments:
        step = 60.0 / bpm / 4
        t = phase
        while t < t1:
            if t >= t0 and rng.random() < density:
                out.append(t + rng.normal(0, 0.004))
            t += step
    return np.array(sorted(out))


def _start(bpm):
    return TempoMap(tempos=[TempoChange(time=0.0, bpm=bpm)], beats=[Beat(time=0.0, downbeat=True)])


def test_recovers_drifted_tempo_and_phase():
    on = _onsets([(0, 40, 120.0, 0.13)])
    tm, fits, flags = refit_sections(on, [Section(0.0, "all")], _start(123.0))
    assert len(fits) == 1
    assert abs(fits[0].bpm - 120.0) < 0.3
    step = 0.125  # onsets fix the phase only modulo a 16th
    off = (fits[0].phase_s - 0.13 + step / 2) % step - step / 2
    assert abs(off) < 0.015
    assert fits[0].score - fits[0].control > 0.5
    assert not flags
    assert abs(tm.tempos[0].bpm - fits[0].bpm) < 1e-9


def test_section_change_gets_own_bpm():
    # Section 2 is faster; its grid continues from a section-1 beat so the seam stays small.
    p1 = 60.0 / 120.0
    seam_t = 0.1 + 80 * p1
    on = _onsets([(0, seam_t, 120.0, 0.1), (seam_t, seam_t + 40, 125.0, seam_t)], seed=1)
    secs = [Section(0.0, "A"), Section(seam_t, "B")]
    tm, fits, flags = refit_sections(on, secs, _start(122.5))
    assert len(fits) == 2 and len(tm.tempos) == 2
    assert abs(fits[0].bpm - 120.0) < 0.5
    assert abs(fits[1].bpm - 125.0) < 0.5
    assert fits[1].seam_jump_ms <= RefitSettings().max_seam_jump_ms + 1e-6
    assert not flags


def test_sparse_section_inherits_neighbour():
    on = _onsets([(0, 30, 120.0, 0.0)], seed=2)
    secs = [Section(0.0, "A"), Section(20.0, "B"), Section(29.9, "tiny")]
    _, fits, _ = refit_sections(on, secs, _start(120.0), settings=RefitSettings(min_onsets=16))
    assert len(fits) == 2
    assert fits[-1].end >= on[-1]


def test_no_sections_whole_song_fit():
    on = _onsets([(0, 20, 100.0, 0.05)], seed=3)
    _, fits, _ = refit_sections(on, [], _start(101.0))
    assert len(fits) == 1 and abs(fits[0].bpm - 100.0) < 0.3


def test_random_onsets_flagged_as_phase():
    rng = np.random.default_rng(4)
    on = np.sort(rng.uniform(0, 30, 400))
    _, fits, flags = refit_sections(on, [Section(0.0, "all")], _start(120.0))
    assert fits and flags
    assert flags[0].flags == ("tempo_disagreement", "phase")


def test_too_few_onsets_returns_start_map():
    start = _start(120.0)
    tm, fits, flags = refit_sections(np.array([0.1, 0.6]), [], start)
    assert tm is start and fits == [] and len(flags) == 1
