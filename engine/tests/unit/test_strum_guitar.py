"""T11: STRUM guitar/bass adapter mapping, backend handling and fallback logic (no GPU, no STRUM)."""

import contextlib
import importlib
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from t2.schema.events import BLUE, GREEN, ORANGE, RED, YELLOW
from t2.transcribe import strum_guitar as sg
from t2.transcribe import strum_probe

_REAL_CHECK = sg._check_checkpoints
_INSTALL = sg._install_viterbi


def _n(ms, fret, dur=100.0, **kw):
    return SimpleNamespace(time_ms=ms, fret=fret, duration_ms=dur, velocity=100, **kw)


def _c(ms, frets, dur=100.0):
    return SimpleNamespace(time_ms=ms, frets=frets, duration_ms=dur, velocity=100)


def _chart(notes=(), chords=()):
    return SimpleNamespace(notes=list(notes), chords=list(chords))


def test_frets_map_to_lanes_and_chords_expand():
    chart = _chart([_n(500.0, 0), _n(100.0, 4)], [_c(500.0, [1, 3]), _c(900.0, [2, 2, 1])])
    notes, dropped = sg.map_chart(chart, "hybrid")
    assert [(n.onset, n.lane) for n in notes] == [
        (0.1, ORANGE),
        (0.5, GREEN),
        (0.5, RED),
        (0.5, BLUE),
        (0.9, RED),
        (0.9, YELLOW),
    ]
    assert dropped == {"velocity": 4}


def test_unknown_fret_is_counted_not_kept():
    notes, dropped = sg.map_chart(_chart([_n(0.0, 7)], [_c(10.0, [9, 1])]), "hybrid")
    assert [n.lane for n in notes] == [RED]
    assert dropped["unknown_fret_7"] == 1 and dropped["unknown_fret_9"] == 1


def test_hybrid_sustain_only_when_it_is_real():
    notes, _ = sg.map_chart(_chart([_n(1000.0, 0, 100.0), _n(2000.0, 1, 650.0)]), "hybrid")
    assert (notes[0].onset, notes[0].offset) == (1.0, 1.0)  # the 100 ms placeholder is no sustain
    assert (notes[1].onset, notes[1].offset) == (2.0, 2.65)
    other, _ = sg.map_chart(_chart([_n(0.0, 0, 250.0), _n(1.0, 0, 100.0)]), "rule")
    assert other[0].offset == 0.25 and other[1].offset == other[1].onset


def test_pitch_and_hopo_only_when_strum_gives_them():
    notes, _ = sg.map_chart(
        _chart([_n(0.0, 0, midi_pitch=40.2, is_hopo=True), _n(1.0, 1, midi_pitch=None)]), "rule"
    )
    assert (notes[0].pitch, notes[0].kind) == (40, "hopo")
    assert (notes[1].pitch, notes[1].kind) == (None, None)
    assert all(n.confidence is None and n.velocity is None for n in notes)


def test_times_are_never_negative():
    notes, _ = sg.map_chart(_chart([_n(-5.0, 0)]), "hybrid")
    assert notes[0].onset == 0.0


def test_neural_and_unknown_backends_are_refused():
    with pytest.raises(sg.NoteTranscriptionError, match="guitar_v2_fret"):
        sg.check_backend("guitar", "neural")
    with pytest.raises(sg.NoteTranscriptionError, match="unknown"):
        sg.check_backend("bass", "magic")
    assert sg.check_backend("bass", "HYBRID") == "hybrid"


def test_default_backend_reads_the_environment(monkeypatch):
    monkeypatch.delenv("STRUM_GUITAR_BACKEND", raising=False)
    monkeypatch.setenv("STRUM_BASS_BACKEND", "BasicPitch")
    assert sg.default_backend("guitar") == "hybrid"
    assert sg.default_backend("bass") == "basicpitch"


def test_env_is_set_only_for_the_block(monkeypatch):
    monkeypatch.delenv("STRUM_GUITAR_BACKEND", raising=False)
    with sg._env("STRUM_GUITAR_BACKEND", "rule"):
        assert os.environ["STRUM_GUITAR_BACKEND"] == "rule"
    assert "STRUM_GUITAR_BACKEND" not in os.environ
    monkeypatch.setenv("STRUM_GUITAR_BACKEND", "hybrid")
    with sg._env("STRUM_GUITAR_BACKEND", "rule"):
        pass
    assert os.environ["STRUM_GUITAR_BACKEND"] == "hybrid"


def test_latency_is_set_for_the_strum_call_only(monkeypatch, stem):
    """The real `_run_once` with a fake pipeline: STRUM sees 8 ms whatever the environment says."""
    seen = []

    def call(path, bpm):
        seen.append(os.environ.get(sg.LATENCY_ENV))
        return _chart()

    pipe = SimpleNamespace(transcribe_guitar=call, transcribe_bass=call)
    monkeypatch.setattr(sg, "_gpu_lock", contextlib.nullcontext)
    monkeypatch.setattr(sg.strum_loader, "strum_workdir", contextlib.nullcontext)
    monkeypatch.setattr(sg, "_install_charter", lambda *a: None)
    monkeypatch.setattr(sg, "_pipeline", lambda device: pipe)
    monkeypatch.setattr(sg.strum_probe, "note_probe", lambda c: contextlib.nullcontext(_NT))
    monkeypatch.setitem(sg._CHARTERS, "cpu", None)
    monkeypatch.setenv(sg.LATENCY_ENV, "25")
    for part in ("guitar", "bass"):
        sg._run_once(part, stem, 100.0, "hybrid", "cpu", {"onset": "x"})
    assert seen == ["8", "8"] and os.environ[sg.LATENCY_ENV] == "25"


def test_vendor_adds_the_latency_to_peak_times(monkeypatch):
    """Sign check against the vendored detector itself: env value v gives peak time + v ms."""
    hv2 = sg._import_hybrid()
    gn = importlib.import_module("src.inference.guitar_neural")
    monkeypatch.setattr(hv2.pgw, "compute_log_mel", lambda audio: torch.zeros(4, 200))
    peak = staticmethod(lambda *a: np.array([100]))
    monkeypatch.setattr(gn.GuitarNeuralCharter, "peak_pick", peak)
    fake = SimpleNamespace(
        default_onset_thr=0.5,
        default_min_dist_frames=2,
        device="cpu",
        onset=lambda x: torch.zeros(1, 200),
    )
    peak_s = 100 * hv2.pgw.HOP_LENGTH / hv2.pgw.SAMPLE_RATE

    def onset():
        return float(hv2.GuitarHybridV2Charter.detect_onsets(fake, None)[0])

    monkeypatch.delenv(sg.LATENCY_ENV, raising=False)
    assert onset() - peak_s == pytest.approx(0.025)  # the vendor default
    with sg._env(sg.LATENCY_ENV, f"{sg.LATENCY_MS:g}"):
        assert onset() - peak_s == pytest.approx(0.008)


def test_latency_is_recorded_and_the_stage_version_follows(monkeypatch, stem):
    from t2.detect import guitar_bass

    monkeypatch.setattr(sg, "_run_once", lambda *a: (_chart(), [], None, None, _NT))
    hybrid = sg.transcribe_bass(stem, tempo_bpm=100.0, device="cpu")
    rule = sg.transcribe_bass(stem, tempo_bpm=100.0, backend="rule", device="cpu")
    assert hybrid.settings["latency_ms"] == 8.0 and rule.settings["latency_ms"] is None
    assert guitar_bass.ADAPTER_VERSION == sg.ADAPTER_VERSION  # the stage cache key
    assert guitar_bass.part_stage("bass").settings["adapter_version"] == sg.ADAPTER_VERSION


def test_missing_checkpoints_raise_with_remedy(monkeypatch, tmp_path):
    monkeypatch.setattr(sg.models, "checkpoints_dir", lambda: tmp_path)
    with pytest.raises(sg.NoteTranscriptionError) as e:
        _REAL_CHECK("hybrid")
    assert "t2 models fetch" in e.value.remedy
    assert _REAL_CHECK("rule") == {}


@pytest.fixture
def stem(tmp_path):
    p = tmp_path / "guitar.flac"
    p.write_bytes(b"x")
    return p


@pytest.fixture(autouse=True)
def no_checkpoint_check(monkeypatch):
    monkeypatch.setattr(
        sg, "_check_checkpoints", lambda backend: {"onset": "o"} if backend == "hybrid" else {}
    )
    monkeypatch.setattr(sg, "_install_viterbi", lambda: "below-shim")


_SHIM = '"""shim"""\nfrom __future__ import annotations\nimport nothing_here\n'
_REAL = '"""Viterbi decoder for fret-subset sequences."""\nfrom __future__ import annotations\n\n\ndef viterbi_decode(P, times=None):\n    return [(0,)]\n'


@pytest.fixture
def no_viterbi_module(monkeypatch):
    monkeypatch.delitem(__import__("sys").modules, sg.VITERBI_MODULE, raising=False)


def test_viterbi_below_the_shim_is_loaded(tmp_path, no_viterbi_module):
    import sys

    src = tmp_path / "viterbi_fret_decode.py"
    src.write_text(
        _SHIM + _REAL, encoding="utf-8"
    )  # two __future__ imports: a SyntaxError as a whole
    assert _INSTALL(src, tmp_path / "patched") == "below-shim"
    assert sys.modules[sg.VITERBI_MODULE].viterbi_decode(None) == [(0,)]
    assert (tmp_path / "patched" / "viterbi_fret_decode.py").read_text(encoding="utf-8") == _REAL


def test_viterbi_left_alone_when_the_file_compiles(tmp_path, no_viterbi_module):
    import sys

    src = tmp_path / "viterbi_fret_decode.py"
    src.write_text(_REAL, encoding="utf-8")
    assert _INSTALL(src, tmp_path / "patched") == "vendored"
    assert sg.VITERBI_MODULE not in sys.modules and not (tmp_path / "patched").exists()


def test_viterbi_unavailable_is_reported(tmp_path, no_viterbi_module):
    src = tmp_path / "viterbi_fret_decode.py"
    src.write_text(_SHIM + _SHIM, encoding="utf-8")
    assert _INSTALL(src, tmp_path / "patched").startswith("unavailable")
    assert _INSTALL(tmp_path / "missing.py", tmp_path / "patched").startswith("unavailable")


_NT = strum_probe.Trace(onset_times_s=np.array([1.01]), onset_height=np.array([0.9]))


def test_transcribe_maps_and_records_settings(monkeypatch, stem):
    seen = []

    def fake(part, stem_, bpm, backend, device, ckpts):
        seen.append((part, bpm, backend, device))
        return _chart([_n(1000.0, 2)]), ["w1"], None, 321.0, _NT

    monkeypatch.setattr(sg, "_run_once", fake)
    r = sg.transcribe_guitar(stem, tempo_bpm=120.0, backend="hybrid", device="cuda")
    assert seen == [("guitar", 120.0, "hybrid", "cuda")]
    assert [(n.onset, n.lane) for n in r.notes] == [(1.0, YELLOW)]
    assert r.device_used == "cuda" and r.peak_vram_mb == 321.0 and r.fallback is None
    assert r.settings["backend"] == "hybrid" and r.settings["fret_mapper"] == "learned"
    assert r.settings["viterbi"] == "below-shim"
    assert r.warnings == ["w1"] and r.dropped == {"velocity": 1}
    assert [n.confidence for n in r.notes] == [0.9]  # R23: onset peak height at 1.0 s
    assert r.settings["confidence"]["coverage"] == 1.0


def test_fret_mapper_fallback_is_reported(monkeypatch, stem):
    warn = "guitar learned fret mapper unavailable, falling back to rule mapper (no file)"
    monkeypatch.setattr(
        sg, "_run_once", lambda *a: (_chart([_n(0.0, 0)]), [warn], None, None, strum_probe.Trace())
    )
    r = sg.transcribe_guitar(stem, tempo_bpm=100.0, device="cpu")
    assert r.settings["fret_mapper"].startswith("rule")


def test_cuda_oom_falls_back_to_cpu_once(monkeypatch, stem):
    devices = []

    def fake(part, stem_, bpm, backend, device, ckpts):
        devices.append(device)
        if device == "cuda":
            return (
                None,
                ["Bass transcription failed: CUDA out of memory"],
                None,
                5900.0,
                strum_probe.Trace(),
            )
        return _chart([_n(0.0, 1)]), [], None, None, strum_probe.Trace()

    monkeypatch.setattr(sg, "_run_once", fake)
    monkeypatch.setattr(sg, "release_models", lambda: None)
    r = sg.transcribe_bass(stem, tempo_bpm=100.0, device="cuda")
    assert devices == ["cuda", "cpu"]
    assert r.device_used == "cpu" and "out of memory" in r.fallback and len(r.notes) == 1


def test_none_from_strum_raises_with_its_warning(monkeypatch, stem):
    monkeypatch.setattr(
        sg,
        "_run_once",
        lambda *a: (
            None,
            ["Guitar transcription failed: bad file"],
            None,
            None,
            strum_probe.Trace(),
        ),
    )
    with pytest.raises(sg.NoteTranscriptionError) as e:
        sg.transcribe_guitar(stem, tempo_bpm=100.0, device="cpu")
    assert "bad file" in str(e.value) and e.value.remedy


def test_empty_chart_is_ok_but_warned(monkeypatch, stem):
    monkeypatch.setattr(sg, "_run_once", lambda *a: (_chart(), [], None, None, strum_probe.Trace()))
    r = sg.transcribe_bass(stem, tempo_bpm=100.0, device="cpu")
    assert r.notes == [] and any("no notes" in w for w in r.warnings)


def test_missing_stem_raises():
    with pytest.raises(sg.NoteTranscriptionError):
        sg.transcribe_guitar(Path("nope.flac"), tempo_bpm=100.0, device="cpu")
