"""R18b-build-c: event matching and metrics of the tempo-following aligner (synthetic, CPU only)."""

from __future__ import annotations

import numpy as np
import pytest

from t2.overrides.follow.dtw import Warp
from t2.overrides.follow.events import AudioEvent, TabEvent
from t2.overrides.follow.match import Match, match_events
from t2.overrides.follow.metrics import part_metrics
from t2.overrides.follow.settings import FollowSettings
from t2.schema.events import DrumHit, Note, Track

S = FollowSettings()
FPS = S.fps


def _pitched_evidence(onsets: list[tuple[float, int]], dur: float) -> np.ndarray:
    """Log-CQT-shaped evidence (72, n): pitch class `c` is lit for 8 frames from each onset."""
    n = int(dur * FPS) + 20
    ev = np.zeros((72, n))
    for t, c in onsets:
        i = round(t * FPS)
        ev[(c % 12) :: 12, i : i + 8] = 1.0
    return ev


def _drum_evidence(onsets: list[tuple[float, int]], dur: float) -> np.ndarray:
    """Band-flux evidence (3, n): band `b` fires at each onset."""
    ev = np.zeros((3, int(dur * FPS) + 20))
    for t, b in onsets:
        ev[b, round(t * FPS)] = 1.0
    return ev


def _tab(times, pitches=None, lanes=None) -> list[TabEvent]:
    out = []
    for i, t in enumerate(times):
        if lanes is not None:
            out.append(TabEvent(i, t, t, lanes=(lanes[i],)))
        else:
            out.append(TabEvent(i, t, t + 0.2, pitches=(pitches[i],)))
    return out


def _audio(times) -> list[AudioEvent]:
    return [AudioEvent(i, float(t), "onset") for i, t in enumerate(times)]


def _identity(offset: float = 0.0, ratio: float = 1.0) -> Warp:
    t = np.array([0.0, 1000.0])
    return Warp(tab_s=t, audio_s=t * ratio + offset)


# -- matching -----------------------------------------------------------------------------


def test_places_on_audio_time_not_tab_time():
    tab_t = np.arange(0, 8, 0.5)
    # audio is the tab stretched x1.2 and shifted, with a little jitter: tempo differs from the tab's
    rng = np.random.default_rng(1)
    aud_t = tab_t * 1.2 + 3.0 + rng.uniform(-0.01, 0.01, len(tab_t))
    cls = [0, 4, 7, 2] * 4
    ev = _pitched_evidence(list(zip(aud_t, cls, strict=True)), 20)
    ms = match_events(_tab(tab_t, cls), _audio(aud_t), _identity(3.0, 1.2), ev, "bass", S)
    assert all(m.audio_index == i for i, m in enumerate(ms))
    assert [m.placed_s for m in ms] == pytest.approx(list(aud_t))
    assert not np.allclose([m.placed_s for m in ms], tab_t)  # never at the tab's own time


def test_follows_nonconstant_tempo():
    tab_t = np.arange(0, 12, 0.5)
    true_map = lambda t: t + 0.8 * np.sin(t / 3.0)
    aud_t = true_map(tab_t)
    cls = [0, 3, 5, 7] * 6
    warp = Warp(tab_s=np.linspace(0, 12, 400), audio_s=true_map(np.linspace(0, 12, 400)))
    ev = _pitched_evidence(list(zip(aud_t, cls, strict=True)), 20)
    ms = match_events(_tab(tab_t, cls), _audio(aud_t), warp, ev, "bass", S)
    assert sum(m.audio_index == i for i, m in enumerate(ms)) == len(tab_t)


def test_monotonic_and_one_to_one():
    aud_t = [1.0, 1.5, 2.0, 2.5]
    tab_t = [1.0, 1.02, 1.5, 2.0, 2.5]  # two tab events fight over the first onset
    cls = [0, 0, 4, 7, 2]
    ev = _pitched_evidence(list(zip(aud_t, [0, 4, 7, 2], strict=True)), 5)
    ms = match_events(_tab(tab_t, cls), _audio(aud_t), _identity(), ev, "bass", S)
    got = [m.audio_index for m in ms if m.audio_index is not None]
    assert len(got) == len(set(got))
    assert got == sorted(got)
    assert sum(m.audio_index is None for m in ms) == 1


def test_event_without_onset_in_window_is_unmatched():
    aud_t = [1.0, 2.0, 4.0]  # nothing near 3.0
    tab_t = [1.0, 2.0, 3.0, 4.0]
    cls = [0, 4, 7, 2]
    ev = _pitched_evidence([(1.0, 0), (2.0, 4), (4.0, 2)], 6)
    ms = match_events(_tab(tab_t, cls), _audio(aud_t), _identity(), ev, "bass", S)
    assert [m.audio_index for m in ms] == [0, 1, None, 2]
    assert ms[2].placed_s is None and ms[2].predicted_s == pytest.approx(3.0)


def test_content_breaks_a_timing_tie():
    # one tab event predicted at 2.0; onsets at +-0.05 s, only the late one has the right pitch
    ev = _pitched_evidence([(1.95, 5), (2.05, 0)], 4)
    ms = match_events(_tab([2.0], [0]), _audio([1.95, 2.05]), _identity(), ev, "bass", S)
    assert ms[0].audio_index == 1
    ev2 = _pitched_evidence([(1.95, 0), (2.05, 5)], 4)
    ms2 = match_events(_tab([2.0], [0]), _audio([1.95, 2.05]), _identity(), ev2, "bass", S)
    assert ms2[0].audio_index == 0


def test_drum_content_uses_bands():
    # kick (band 0) vs snare (band 1) onsets at the same distance; the kick event picks the kick onset
    ev = _drum_evidence([(1.96, 1), (2.04, 0)], 4)
    ms = match_events(_tab([2.0], lanes=[0]), _audio([1.96, 2.04]), _identity(), ev, "drums", S)
    assert ms[0].audio_index == 1


def test_empty_inputs():
    ev = _pitched_evidence([], 2)
    assert match_events([], _audio([1.0]), _identity(), ev, "bass", S) == []
    ms = match_events(_tab([1.0], [0]), [], _identity(), ev, "bass", S)
    assert ms[0].audio_index is None


# -- metrics ------------------------------------------------------------------------------


def _matches(n: int, placed: dict[int, float]) -> list[Match]:
    """Event i -> audio index i at time placed[i], or unmatched."""
    return [
        Match(
            i,
            i if i in placed else None,
            placed.get(i, float(i)),
            placed.get(i),
            1.0 if i in placed else 0.0,
        )
        for i in range(n)
    ]


def _fixture_pitched():
    """10 events at 0.5 s spacing; the audio class equals the tab pitch class except at events 2 and 5."""
    times = [0.5 * k for k in range(10)]
    tab_pitch = [48 + (k % 5) for k in range(10)]
    aud_class = [p % 12 for p in tab_pitch]
    aud_class[2] = (aud_class[2] + 6) % 12
    aud_class[5] = (aud_class[5] + 6) % 12
    ev = _pitched_evidence(list(zip(times, aud_class, strict=True)), 8)
    return times, tab_pitch, ev


def test_placement_agreement_sequence_and_kappa_hand_computed():
    times, pitch, ev = _fixture_pitched()
    tab = _tab(times, pitch)
    audio = _audio(times)
    matches = _matches(10, {i: times[i] for i in range(8)})  # events 8 and 9 unmatched
    pm = part_metrics(tab, audio, matches, ev, "bass", S)
    assert pm.events == 10
    assert pm.placement == pytest.approx(0.8)
    assert pm.agreement["audio"] == pytest.approx(6 / 8)  # events 2 and 5 disagree
    assert pm.sequence_agreement["audio"] == pytest.approx(6 / 10)
    assert 0.0 <= pm.chance <= 1.0
    assert pm.kappa == pytest.approx((0.75 - pm.chance) / (1 - pm.chance))
    assert set(pm.agreement) == {"audio"}


def test_chance_is_deterministic():
    times, pitch, ev = _fixture_pitched()
    args = (_tab(times, pitch), _audio(times), _matches(10, {0: 0.0}), ev, "bass", S)
    assert part_metrics(*args).chance == part_metrics(*args).chance


def test_kappa_is_low_for_wrong_content():
    times, pitch, _ = _fixture_pitched()
    wrong = _pitched_evidence(
        [
            (t, (p + 3) % 12 if (p + 3) % 12 != p % 12 else 0)
            for t, p in zip(times, pitch, strict=True)
        ],
        8,
    )
    pm = part_metrics(
        _tab(times, pitch), _audio(times), _matches(10, dict(enumerate(times))), wrong, "bass", S
    )
    assert pm.agreement["audio"] == 0.0
    assert pm.kappa <= 0.0


def test_detector_and_chart_sources_and_interval_agreement():
    times, pitch, ev = _fixture_pitched()
    # detector agrees on every pitch except event 3 (one octave-and-a-bit off: class differs)
    det_pitch = list(pitch)
    det_pitch[3] += 1
    det = Track(
        part="bass",
        notes=[
            Note(onset=t, offset=t + 0.2, pitch=p) for t, p in zip(times, det_pitch, strict=True)
        ],
    )
    placed = {i: times[i] for i in range(10)}
    pm = part_metrics(
        _tab(times, pitch), _audio(times), _matches(10, placed), ev, "bass", S, detector=det
    )
    assert pm.agreement["detector"] == pytest.approx(9 / 10)
    assert pm.sequence_agreement["detector"] == pytest.approx(9 / 10)
    # tab steps: +1 x4 then -4, repeating. Detector differs on steps 2->3 and 3->4 (pairs 2 and 3).
    assert pm.interval_pairs == 9
    assert pm.interval_exact == pytest.approx(7 / 9)
    assert pm.interval_mod12 == pytest.approx(7 / 9)
    both = part_metrics(
        _tab(times, pitch), _audio(times), _matches(10, placed), ev, "bass", S, reference=det
    )
    assert "chart" in both.agreement and "detector" not in both.agreement


def test_no_interval_without_pitch_source_and_none_for_drums():
    times, pitch, ev = _fixture_pitched()
    pm = part_metrics(
        _tab(times, pitch), _audio(times), _matches(10, dict(enumerate(times))), ev, "bass", S
    )
    assert pm.interval_exact is None and pm.interval_mod12 is None and pm.interval_pairs == 0
    dt = [0.5 * k for k in range(8)]
    lanes = [0, 1] * 4
    dev = _drum_evidence([(t, ln) for t, ln in zip(dt, lanes, strict=True)], 6)
    ref = Track(
        part="drums", hits=[DrumHit(time=t, lane=ln) for t, ln in zip(dt, lanes, strict=True)]
    )
    pd = part_metrics(
        _tab(dt, lanes=lanes),
        _audio(dt),
        _matches(8, dict(enumerate(dt))),
        dev,
        "drums",
        S,
        reference=ref,
    )
    assert pd.interval_exact is None
    assert pd.agreement["audio"] == 1.0 and pd.agreement["chart"] == 1.0


def test_drum_lane_agreement_requires_every_lane():
    t = [1.0]
    tab = [TabEvent(0, 1.0, 1.0, lanes=(0, 1))]
    ev = _drum_evidence([(1.0, 0)], 3)
    ref = Track(part="drums", hits=[DrumHit(time=1.01, lane=0)])  # snare missing
    pm = part_metrics(tab, _audio(t), _matches(1, {0: 1.0}), ev, "drums", S, reference=ref)
    assert pm.agreement["chart"] == 0.0
    ref2 = Track(part="drums", hits=[DrumHit(time=1.01, lane=0), DrumHit(time=0.99, lane=1)])
    pm2 = part_metrics(tab, _audio(t), _matches(1, {0: 1.0}), ev, "drums", S, reference=ref2)
    assert pm2.agreement["chart"] == 1.0


def test_rhythm_ratio_agreement():
    tab_t = [0.0, 1.0, 2.0, 4.0]  # IOIs 1, 1, 2 -> ratios 1, 0.5
    aud_t = [0.0, 1.0, 2.0, 2.5]  # IOIs 1, 1, 0.5 -> ratios 1, 2
    ev = _pitched_evidence([(t, 0) for t in aud_t], 6)
    pm = part_metrics(
        _tab(tab_t, [48] * 4), _audio(aud_t), _matches(4, dict(enumerate(aud_t))), ev, "bass", S
    )
    assert pm.rhythm_ratio == pytest.approx(0.5)
    # a uniformly slower recording keeps every ratio
    slow = [1.3 * t + 2 for t in tab_t]
    ev2 = _pitched_evidence([(t, 0) for t in slow], 12)
    pm2 = part_metrics(
        _tab(tab_t, [48] * 4), _audio(slow), _matches(4, dict(enumerate(slow))), ev2, "bass", S
    )
    assert pm2.rhythm_ratio == 1.0


def test_section_coverage_and_audio_only_spans():
    times = [float(k) for k in range(10)]
    ev = _pitched_evidence([(t, 0) for t in times] + [(15.0, 0), (40.0, 0)], 45)
    tab = _tab(times, [48] * 10)
    audio = _audio(times + [15.0, 40.0])
    placed = {0: 0.0, 1: 1.0, 2: 2.0, 3: 3.0, 4: 4.0, 5: 5.0}  # second section: 1 of 5 placed
    sections = [(0.0, 5.0, "verse"), (5.0, 10.0, "chorus")]
    pm = part_metrics(tab, audio, _matches(10, placed), ev, "bass", S, sections=sections)
    assert [(x.label, x.events, x.covered) for x in pm.sections] == [
        ("verse", 5, True),
        ("chorus", 5, False),
    ]
    assert pm.sections[0].placement == 1.0 and pm.sections[1].placement == pytest.approx(0.2)
    assert pm.section_coverage == pytest.approx(0.5)
    # last placed at 5.0, audio events at 15 and 40: the 5 -> 40 stretch is audio-only (>= 8 s)
    assert pm.audio_only_spans == [(5.0, 40.0)]


def test_small_sections_do_not_count():
    times = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    ev = _pitched_evidence([(t, 0) for t in times], 9)
    sections = [(0.0, 4.0, "a"), (4.0, 7.0, "b")]  # b has 3 events
    pm = part_metrics(
        _tab(times, [48] * 7),
        _audio(times),
        _matches(7, dict(enumerate(times))),
        ev,
        "bass",
        S,
        sections=sections,
    )
    assert pm.section_coverage == 1.0 and pm.sections[1].covered is False


def test_diagnostics_only_and_no_tempo_or_ms_fields():
    times, pitch, ev = _fixture_pitched()
    warp = Warp(tab_s=np.linspace(0, 20, 50), audio_s=np.linspace(0, 20, 50))
    pm = part_metrics(
        _tab(times, pitch),
        _audio(times),
        _matches(10, dict(enumerate(times))),
        ev,
        "bass",
        S,
        warp=warp,
    )
    assert pm.diagnostics["median_abs_placed_minus_predicted_s"] == pytest.approx(0.0)
    assert pm.diagnostics["pinned_share"] == 0.0
    assert pm.diagnostics["local_ratio_min_med_max"] == pytest.approx([1.0, 1.0, 1.0])
    banned = {"tempo", "bpm", "offset", "f1", "drift", "hit_rate"}
    names = set(pm.__dataclass_fields__) | set(pm.diagnostics)
    assert not any(b in n for n in names for b in banned)


def test_empty_part():
    ev = _pitched_evidence([], 2)
    pm = part_metrics([], [], [], ev, "bass", S)
    assert pm.events == 0 and pm.placement == 0.0 and pm.kappa == 0.0 and pm.sections == []


def test_a_pitchless_detector_is_not_a_content_source():
    """5-fret gems carry no pitch: a detector made of them says nothing, so it must not read as 0% agreement
    (which made every section of a pitched part uncovered, R18b-run)."""
    times, pitch, ev = _fixture_pitched()
    gems = Track(part="bass", notes=[Note(onset=t, offset=t + 0.2, lane=1) for t in times])
    placed = {i: times[i] for i in range(10)}
    pm = part_metrics(
        _tab(times, pitch), _audio(times), _matches(10, placed), ev, "bass", S, detector=gems
    )
    assert "detector" not in pm.agreement and "detector" not in pm.sequence_agreement
    assert pm.interval_pairs == 0 and pm.interval_exact is None
