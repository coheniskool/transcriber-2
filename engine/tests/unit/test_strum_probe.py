"""R23: the STRUM confidence probe records model outputs without changing STRUM's results."""

import sys
import types

import numpy as np
import pytest

from t2.transcribe import strum_probe as sp

# -- pure helpers ---------------------------------------------------------------------------------


def test_nearest_within_tolerance_and_unsorted_reference():
    ref = np.array([1.0, 0.5, 2.0])
    ix = sp.nearest([0.51, 1.04, 1.5, 2.02], ref, tol_s=0.03)
    assert ix.tolist() == [1, -1, -1, 2]


def test_nearest_empty_inputs():
    assert sp.nearest([0.1], np.zeros(0), 0.1).tolist() == [-1]
    assert sp.nearest([], np.array([1.0]), 0.1).tolist() == []


def test_peak_heights_takes_max_over_curves_and_window():
    frame = 0.01
    a = np.zeros(100)
    a[50] = 0.8
    b = np.zeros(100)
    b[52] = 0.9  # cymbal head, 2 frames later: inside the window
    h = sp.peak_heights([a, b], np.array([0.50, 0.80]), frame, frames=2)
    assert h.tolist() == [0.9, 0.0]


def test_drum_tolerance_is_half_a_32nd_plus_margin():
    assert sp.drum_tolerance_s(120) == pytest.approx(0.0625 / 2 + sp.DRUM_MARGIN_S)


def _trace():
    return sp.Trace(
        onset_times_s=np.array([1.0, 2.0]),
        onset_height=np.array([0.9, 0.5]),
        class_times_s=np.array([1.0, 2.0]),
        class_probs=np.array(
            #  kick snare hihat hitom ride lotom crash ftom
            [[0.8, 0.1, 0.7, 0.2, 0.0, 0.0, 0.1, 0.0], [0.1, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.4]]
        ),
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


def test_drum_confidence_is_height_times_lane_class_probability():
    hits = [(1.01, 0, False), (1.0, 2, True), (1.0, 2, False), (2.0, 4, False), (3.0, 1, False)]
    conf = sp.drum_confidences(hits, _trace(), tol_s=0.04)
    assert conf == [
        pytest.approx(0.72),
        pytest.approx(0.63),
        pytest.approx(0.18),
        pytest.approx(0.2),
        None,
    ]  # last: no onset there -> rule-added


def test_drum_onset_without_classification_is_rule_added():
    t = _trace()
    t.onset_times_s = np.array([1.0, 2.0, 5.0])
    t.onset_height = np.array([0.9, 0.5, 0.7])
    assert sp.drum_confidences([(5.0, 0, False)], t, 0.04) == [None]


def test_failed_probe_gives_none_never_a_number():
    t = sp.Trace(problem="drum probe unavailable: x")
    assert sp.drum_confidences([(1.0, 0, False)], t, 0.04) == [None]
    assert sp.note_confidences([1.0], t) == [None]


def test_note_confidence_and_coverage():
    t = sp.Trace(onset_times_s=np.array([0.5, 1.0]), onset_height=np.array([0.4, 0.95]))
    conf = sp.note_confidences([0.51, 1.0, 1.0, 3.0], t)
    assert conf == [0.4, 0.95, 0.95, None]
    assert sp.coverage(conf) == 0.75
    assert sp.coverage([]) == 0.0


# -- wrappers against fake STRUM modules ------------------------------------------------------------


@pytest.fixture
def fake_bih(monkeypatch):
    mod = types.ModuleType("batch_infer_hybrid")
    mod.V14_SR, mod.V14_HOP = 1000, 10  # 10 ms frames
    mod.CLASS_TO_LANE = {0: (0, False), 1: (1, False)}
    calls = {}

    def find_peaks(x, height=0.0, distance=1):
        x = np.asarray(x)
        return np.array(
            [
                i
                for i in range(1, x.size - 1)
                if x[i] >= height and x[i] >= x[i - 1] and x[i] >= x[i + 1]
            ]
        ), {}

    def detect_onsets_v14(model, path, device, onset_threshold=0.4):
        curve = np.zeros(300)
        curve[100], curve[200] = 0.9, 0.6
        peaks, _ = mod.find_peaks(curve, height=onset_threshold)
        return [p * 10.0 for p in peaks], np.zeros((len(peaks), 8)), None

    def build_chart(onset_times_ms, class_probs, valid_mask, tempo_events, **kw):
        calls["build"] = (list(onset_times_ms), class_probs)
        return "CHART"

    mod.find_peaks = find_peaks
    mod.detect_onsets_v14 = detect_onsets_v14
    mod.build_chart = build_chart
    monkeypatch.setitem(sys.modules, "batch_infer_hybrid", mod)
    return mod, calls


def _pipeline_call(mod):
    """What `BatchPipeline.transcribe_drums` does: look the functions up on the module at call time."""
    times, _, _ = mod.detect_onsets_v14(None, "x.wav", "cpu", onset_threshold=0.4)
    probs = np.array([[0.7, 0.1], [0.2, 0.9]])
    return mod.build_chart(times, probs, np.ones(2, bool), [])


def test_drum_probe_records_and_passes_through(fake_bih):
    mod, calls = fake_bih
    originals = (mod.detect_onsets_v14, mod.build_chart, mod.find_peaks)
    with sp.drum_probe() as trace:
        out = _pipeline_call(mod)
    assert out == "CHART"
    assert calls["build"][0] == [1000.0, 2000.0]  # arguments reached STRUM unchanged
    assert trace.ok and trace.problem is None
    assert trace.onset_times_s.tolist() == [1.0, 2.0]
    assert trace.onset_height.tolist() == [0.9, 0.6]
    assert trace.class_probs.shape == (2, 2)
    assert (mod.detect_onsets_v14, mod.build_chart, mod.find_peaks) == originals  # restored
    conf = sp.drum_confidences([(1.0, 0, False), (2.0, 1, False)], trace, 0.03)
    assert conf == [pytest.approx(0.63), pytest.approx(0.54)]


def test_drum_probe_restores_on_error(fake_bih):
    mod, _ = fake_bih
    original = mod.detect_onsets_v14
    with pytest.raises(RuntimeError), sp.drum_probe():
        raise RuntimeError("STRUM failed")
    assert mod.detect_onsets_v14 is original


def test_drum_probe_disables_itself_when_strum_changes_shape(monkeypatch):
    mod = types.ModuleType("batch_infer_hybrid")  # no detect_onsets_v14 at all
    monkeypatch.setitem(sys.modules, "batch_infer_hybrid", mod)
    with sp.drum_probe() as trace:
        pass
    assert not trace.ok and "unavailable" in trace.problem


def test_note_probe_records_onset_heights(monkeypatch):
    gn = types.ModuleType("src.inference.guitar_neural")

    class GuitarNeuralCharter:
        @staticmethod
        def peak_pick(probs, threshold, min_distance):
            return np.array(
                [
                    i
                    for i in range(1, len(probs) - 1)
                    if probs[i] >= threshold
                    and probs[i] >= probs[i - 1]
                    and probs[i] >= probs[i + 1]
                ]
            )

    gn.GuitarNeuralCharter = GuitarNeuralCharter
    hv = types.ModuleType("fake_hybrid")
    hv.pgw = types.SimpleNamespace(HOP_LENGTH=10, SAMPLE_RATE=1000)  # 10 ms frames
    monkeypatch.setitem(sys.modules, "src.inference.guitar_neural", gn)
    monkeypatch.setitem(sys.modules, "fake_hybrid", hv)
    monkeypatch.setenv("STRUM_GUITAR_LATENCY_MS", "20")  # STRUM adds 20 ms to peak times

    class Charter:
        def detect_onsets(self, audio, threshold=None, latency_offset_s=None):
            probs = np.zeros(200)
            probs[50], probs[120] = 0.8, 0.55
            peaks = GuitarNeuralCharter.peak_pick(probs, 0.5, 3)
            return peaks * 0.01 + 0.020

    Charter.__module__ = "fake_hybrid"
    ch = Charter()
    with sp.note_probe(ch) as trace:
        times = ch.detect_onsets(None)
    assert times.tolist() == pytest.approx([0.52, 1.22])
    assert trace.onset_height.tolist() == [0.8, 0.55]
    assert "detect_onsets" not in vars(ch)  # instance wrapper removed
    assert isinstance(GuitarNeuralCharter.__dict__["peak_pick"], staticmethod)
    assert sp.note_confidences([0.52, 1.22, 1.9], trace) == [0.8, 0.55, None]
