"""T10a: STRUM drum adapter mapping, model checks and fallback logic (no GPU, no STRUM models)."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from t2.schema.events import DRUM_BLUE, DRUM_GREEN_4LANE, DRUM_YELLOW, KICK, SNARE
from t2.transcribe import strum_drums as sd
from t2.transcribe import strum_probe


def _h(ms, lane, cym=False):
    return SimpleNamespace(time_ms=ms, tick=0, lane=lane, is_cymbal=cym, velocity=100)


def test_every_strum_lane_is_mapped():
    strum = [
        _h(0, 0),
        _h(10, 1),
        _h(20, 2, True),
        _h(30, 2),
        _h(40, 3, True),
        _h(50, 3),
        _h(60, 4, True),
        _h(70, 4),
    ]
    hits, dropped = sd.map_hits(strum, shift_back_ms=0.0)
    assert dropped == {}
    assert [(h.lane, h.cymbal) for h in hits] == [
        (KICK, None),
        (SNARE, None),
        (DRUM_YELLOW, True),
        (DRUM_YELLOW, False),
        (DRUM_BLUE, True),
        (DRUM_BLUE, False),
        (DRUM_GREEN_4LANE, True),
        (DRUM_GREEN_4LANE, False),
    ]
    assert all(h.velocity is None and h.confidence is None and h.tick is None for h in hits)


def test_shift_back_restores_audio_time_and_sorts():
    hits, _ = sd.map_hits([_h(500.0, 1), _h(100.0, 0)], shift_back_ms=12.5)
    assert [h.time for h in hits] == [0.1125, 0.5125]


def test_unknown_lane_is_counted_not_kept():
    hits, dropped = sd.map_hits([_h(0, 0), _h(5, 7)], shift_back_ms=0)
    assert len(hits) == 1 and dropped == {"unknown_lane_7": 1}


@pytest.mark.parametrize(
    ("bpm", "phase", "expected"),
    [
        (120.0, 0.0, 0.0),
        (120.0, 62.5, 0.0),
        (120.0, 70.0, 7.5),
        (120.0, 400.0, 25.0),
        (100.0, 10.0, 10.0),
    ],
)
def test_grid_phase_keeps_the_same_32nd_grid(bpm, phase, expected):
    grid = 60_000.0 / bpm / 8
    p = sd.grid_phase_ms(bpm, phase)
    assert p == pytest.approx(expected)
    assert 0 <= p < grid
    assert ((phase - p) / grid) == pytest.approx(round((phase - p) / grid))


def _dm(names=sd.EXPECTED_ENSEMBLE, phase3=True, tom=True, mc=True):
    v14 = SimpleNamespace(multiclass_onset_detector=object()) if mc else SimpleNamespace()
    return {
        "v14": v14,
        "ensemble": [{"name": n} for n in names],
        "phase3": object() if phase3 else None,
        "tom_refinement": object() if tom else None,
    }


def test_check_models_accepts_full_set():
    s = sd._check_models(_dm())
    assert s["ensemble"] == list(sd.EXPECTED_ENSEMBLE) and s["phase3"] and s["v14_mc_head"]


@pytest.mark.parametrize("dm", [{}, _dm(names=("V2", "V6")), _dm(phase3=False), _dm(mc=False)])
def test_check_models_rejects_silent_load_failures(dm):
    with pytest.raises(sd.DrumTranscriptionError) as e:
        sd._check_models(dm)
    assert e.value.remedy


_TRACE = strum_probe.Trace(
    onset_times_s=np.array([1.0075]),
    onset_height=np.array([0.8]),
    class_times_s=np.array([1.0075]),
    class_probs=np.array([[0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.9, 0.0]]),
    class_to_lane={
        0: (0, False),
        1: (1, False),
        2: (2, True),
        3: (2, False),
        4: (3, True),
        5: (3, False),
        6: (4, True),
        7: (4, False),
    },
)


def _chart(*hits):
    return SimpleNamespace(hits=list(hits))


def test_transcribe_maps_and_records_settings(monkeypatch, tmp_path):
    stem = tmp_path / "drums.flac"
    stem.write_bytes(b"x")
    calls = []

    def fake(stem_, bpm, phase, device):
        calls.append((bpm, phase, device))
        return (
            _chart(_h(1000.0, 0), _h(1000.0, 4, True)),
            ["w1"],
            None,
            1234.0,
            {"ensemble": ["V2"]},
            _TRACE,
        )

    monkeypatch.setattr(sd, "_run_once", fake)
    r = sd.transcribe_drums(stem, tempo_bpm=120.0, phase_offset_ms=70.0, device="cuda")
    assert calls == [(120.0, pytest.approx(7.5), "cuda")]
    assert [h.time for h in r.hits] == [1.0075, 1.0075]
    assert r.device_used == "cuda" and r.peak_vram_mb == 1234.0 and r.fallback is None
    assert r.warnings == ["w1"]
    assert r.settings["drumsep"] is False and r.settings["phase_offset_ms"] == 70.0
    # R23: kick = height 0.8 x kick prob 0.5; crash (lane 4 cymbal) = 0.8 x crash prob 0.9
    assert [h.confidence for h in r.hits] == [pytest.approx(0.4), pytest.approx(0.72)]
    assert r.settings["confidence"]["coverage"] == 1.0
    assert r.settings["adapter_version"] == "3"
    assert r.strum_times == [1.0075, 1.0075] and r.stats["rule_added"] == 0


def test_cuda_oom_falls_back_to_cpu_once(monkeypatch, tmp_path):
    stem = tmp_path / "drums.flac"
    stem.write_bytes(b"x")
    devices = []

    def fake(stem_, bpm, phase, device):
        devices.append(device)
        if device == "cuda":
            return (
                None,
                ["Drums transcription failed: CUDA out of memory. Tried to allocate"],
                None,
                5900.0,
                {},
                strum_probe.Trace(),
            )
        return _chart(_h(0.0, 1)), [], None, None, {}, strum_probe.Trace()

    monkeypatch.setattr(sd, "_run_once", fake)
    monkeypatch.setattr(sd, "release_models", lambda: None)
    r = sd.transcribe_drums(stem, tempo_bpm=100.0, phase_offset_ms=0.0, device="cuda")
    assert devices == ["cuda", "cpu"]
    assert r.device_used == "cpu" and "out of memory" in r.fallback
    assert len(r.hits) == 1


def test_non_oom_failure_raises_with_remedy(monkeypatch, tmp_path):
    stem = tmp_path / "drums.flac"
    stem.write_bytes(b"x")
    monkeypatch.setattr(
        sd,
        "_run_once",
        lambda *a: (
            None,
            ["Drums transcription failed: bad file"],
            None,
            None,
            {},
            strum_probe.Trace(),
        ),
    )
    with pytest.raises(sd.DrumTranscriptionError) as e:
        sd.transcribe_drums(stem, tempo_bpm=100.0, phase_offset_ms=0.0, device="cpu")
    assert "bad file" in str(e.value) and e.value.remedy


def test_missing_stem_raises():
    with pytest.raises(sd.DrumTranscriptionError):
        sd.transcribe_drums(Path("nope.flac"), tempo_bpm=100.0, phase_offset_ms=0.0, device="cpu")


# -- R21e: onset time, strum_time, rule-added share --------------------------------------------------


def test_onset_replaces_time_and_strum_time_is_kept():
    import numpy as np

    from t2.transcribe import strum_probe as sp

    strum = [_h(1000.0, 0), _h(2000.0, 1), _h(3000.0, 2, True)]
    trace = sp.Trace(
        onset_times_s=np.array([0.987, 2.012]),
        onset_height=np.array([0.9, 0.8]),
        class_times_s=np.array([0.987, 2.012]),
        class_probs=np.array([[0.9, 0.0], [0.0, 0.8]]),
        class_to_lane={0: (0, False), 1: (1, False)},
    )
    conf = sd.hit_confidences(strum, 0.0, trace, 120.0)
    assert conf[2] is None  # no onset near 3.0 s: rule-added
    onsets = sd.hit_onsets(strum, 0.0, trace, 120.0, conf)
    assert onsets == [0.987, 2.012, None]
    hits, strum_times, _ = sd.map_hits_v5(strum, 0.0, conf, onsets)
    assert [h.time for h in hits] == [0.987, 2.012, 3.0]
    assert strum_times == [1.0, 2.0, 3.0]
    stats = sd.onset_stats(hits, strum_times, sum(o is not None for o in onsets))
    assert stats["rule_added"] == 1 and stats["onset_timed"] == 2
    assert stats["rule_added_share"] == round(1 / 3, 4)


def test_failed_probe_keeps_strum_time_for_every_hit():
    from t2.transcribe import strum_probe as sp

    strum = [_h(1000.0, 0)]
    trace = sp.Trace(problem="probe unavailable")
    conf = sd.hit_confidences(strum, 0.0, trace, 120.0)
    onsets = sd.hit_onsets(strum, 0.0, trace, 120.0, conf)
    hits, strum_times, _ = sd.map_hits_v5(strum, 0.0, conf, onsets)
    assert onsets == [None] and hits[0].time == strum_times[0] == 1.0
