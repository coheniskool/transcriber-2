# Copied from piano-transcriber v1 (C:/Users/aaron/Projects/piano-transcriber @ bc9f954, tests/unit/test_chords_chordino.py).
# Changes: import paths (piano_transcriber.analysis -> t2.detect, util.errors -> t2.util.errors).
"""Tests for chord recognition via Chordino (T9)."""

import importlib.util
import sys
import types

import numpy as np
import pytest

from t2.detect.chords_chordino import (
    CHORDINO_OUTPUT,
    CHORDINO_PLUGIN,
    DEFAULT_CHORDINO_PARAMETERS,
    ChordinoParameters,
    ChordSegment,
    detect_chords_chordino,
    parse_chord_label,
)
from t2.util.errors import StageError


class _FakeTimestamp:
    """Mimics vampyhost.RealTime, which supports float()."""

    def __init__(self, seconds: float):
        self._seconds = seconds

    def __float__(self) -> float:
        return self._seconds


def _fake_vamp_module(events):
    # **kwargs so the stub keeps working now that detect_chords_chordino
    # passes `output=` and `parameters=` explicitly (D26, T69).
    return types.SimpleNamespace(process_audio=lambda audio, sr, plugin, **kwargs: iter(events))


class TestParseChordLabel:
    def test_no_chord_label_returns_none(self):
        assert parse_chord_label("N") is None

    def test_bare_root_is_major(self):
        assert parse_chord_label("C") == ("C", "maj")
        assert parse_chord_label("F#") == ("F#", "maj")

    def test_colon_style_harte_labels(self):
        """Literal examples from the task spec — tolerated even though the
        installed Chordino build emits compact labels instead (see below)."""
        assert parse_chord_label("Bb:maj7") == ("Bb", "maj7")
        assert parse_chord_label("F#:min") == ("F#", "min")

    def test_compact_labels_as_emitted_by_the_installed_chordino_build(self):
        assert parse_chord_label("Cm") == ("C", "min")
        assert parse_chord_label("C7") == ("C", "dom7")
        assert parse_chord_label("Bbmaj7") == ("Bb", "maj7")
        assert parse_chord_label("F#m") == ("F#", "min")
        assert parse_chord_label("Cdim") == ("C", "dim")
        assert parse_chord_label("Eaug") == ("E", "aug")
        assert parse_chord_label("Cm7b5") == ("C", "hdim7")

    def test_unknown_quality_passes_through_without_crashing(self):
        assert parse_chord_label("Cweird9") == ("C", "weird9")

    def test_unrecognized_label_raises_value_error(self):
        with pytest.raises(ValueError):
            parse_chord_label("not-a-chord")


class TestChordSegmentSymbol:
    def _seg(self, root: str, quality: str) -> ChordSegment:
        return ChordSegment(
            start=0.0, end=1.0, root=root, quality=quality, confidence=1.0, source="chordino"
        )

    def test_major_has_no_suffix(self):
        assert self._seg("C", "maj").symbol == "C"

    def test_minor_suffix(self):
        assert self._seg("C", "min").symbol == "Cm"

    def test_dominant_seventh_suffix(self):
        assert self._seg("C", "dom7").symbol == "C7"

    def test_major_seventh_suffix(self):
        assert self._seg("Bb", "maj7").symbol == "Bbmaj7"

    def test_unknown_quality_falls_back_to_raw_string(self):
        assert self._seg("C", "weird9").symbol == "Cweird9"


class TestDetectChordsChordino:
    def test_drops_no_chord_segments_and_pairs_boundaries(self, monkeypatch):
        events = [
            {"timestamp": _FakeTimestamp(0.0), "label": "N"},
            {"timestamp": _FakeTimestamp(0.5), "label": "C"},
            {"timestamp": _FakeTimestamp(1.5), "label": "Fmaj7"},
            {"timestamp": _FakeTimestamp(2.5), "label": "N"},
        ]
        monkeypatch.setitem(sys.modules, "vamp", _fake_vamp_module(events))

        segments = detect_chords_chordino(np.zeros(3 * 22050, dtype=np.float32), 22050)

        assert len(segments) == 2
        assert (segments[0].root, segments[0].quality) == ("C", "maj")
        assert segments[0].start == 0.5
        assert segments[0].end == 1.5
        assert (segments[1].root, segments[1].quality) == ("F", "maj7")
        assert segments[1].start == 1.5
        assert segments[1].end == 2.5
        assert all(s.source == "chordino" for s in segments)

    def test_last_segment_extends_to_audio_duration(self, monkeypatch):
        events = [{"timestamp": _FakeTimestamp(0.0), "label": "C"}]
        monkeypatch.setitem(sys.modules, "vamp", _fake_vamp_module(events))

        sr = 22050
        segments = detect_chords_chordino(np.zeros(int(2.0 * sr), dtype=np.float32), sr)

        assert segments[0].end == pytest.approx(2.0)

    def test_raises_stage_error_when_vamp_not_importable(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "vamp", None)

        with pytest.raises(StageError):
            detect_chords_chordino(np.zeros(1000, dtype=np.float32), 22050)

    def test_raises_stage_error_when_plugin_missing(self, monkeypatch):
        def raise_missing_plugin(audio, sr, plugin):
            raise TypeError(f"Failed to load plugin: {plugin}")

        monkeypatch.setitem(
            sys.modules, "vamp", types.SimpleNamespace(process_audio=raise_missing_plugin)
        )

        with pytest.raises(StageError):
            detect_chords_chordino(np.zeros(1000, dtype=np.float32), 22050)

    def test_raises_stage_error_when_no_events_produced(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "vamp", _fake_vamp_module([]))

        with pytest.raises(StageError):
            detect_chords_chordino(np.zeros(1000, dtype=np.float32), 22050)


@pytest.mark.skipif(
    importlib.util.find_spec("vamp") is None,
    reason="vamp/Chordino not installed; run scripts/build_vamp_wheel.py (see D22)",
)
@pytest.mark.environment  # runs the installed Chordino plugin (T70)
def test_detects_c_major_triad_on_real_chordino():
    """Real Chordino, no mocking — mirrors the T4 verification test."""
    sr = 22050
    duration = 2.0
    frame_length = int(sr * duration)

    def sine(freq_hz):
        t = np.arange(frame_length) / sr
        return 0.3 * np.sin(2 * np.pi * freq_hz * t).astype(np.float32)

    audio = (sine(261.63) + sine(329.63) + sine(392.0)).astype(np.float32)

    segments = detect_chords_chordino(audio, sr)

    assert segments
    assert any(s.root == "C" and s.quality == "maj" for s in segments)


class TestOutputIsBoundByName:
    """D26. Chordino registers four outputs and `simplechord` is ordinal 0
    *today*. Binding by ordinal means a plugin version that reorders or
    inserts an output changes what this module reads, silently and with no
    error -- the labels would simply come from somewhere else."""

    def capture_call(self, monkeypatch):
        """Run detection against a stub vamp module, returning the call kwargs."""
        captured = {}

        def fake_process_audio(audio, sr, plugin, **kwargs):
            captured["plugin"] = plugin
            captured.update(kwargs)
            return [{"timestamp": 0.0, "label": "C"}]

        stub = types.ModuleType("vamp")
        stub.process_audio = fake_process_audio
        monkeypatch.setitem(sys.modules, "vamp", stub)
        return captured

    def test_the_output_is_selected_by_name(self, monkeypatch):
        captured = self.capture_call(monkeypatch)

        detect_chords_chordino(np.zeros(1000, dtype=np.float32), 44100)

        assert captured["output"] == CHORDINO_OUTPUT == "simplechord"

    def test_the_plugin_is_named_explicitly(self, monkeypatch):
        captured = self.capture_call(monkeypatch)

        detect_chords_chordino(np.zeros(1000, dtype=np.float32), 44100)

        assert captured["plugin"] == CHORDINO_PLUGIN

    def test_parameters_are_passed_rather_than_left_to_the_plugin(self, monkeypatch):
        captured = self.capture_call(monkeypatch)

        detect_chords_chordino(np.zeros(1000, dtype=np.float32), 44100)

        assert captured["parameters"] == DEFAULT_CHORDINO_PARAMETERS.as_dict()

    def test_a_caller_can_override_any_parameter(self, monkeypatch):
        captured = self.capture_call(monkeypatch)
        swept = ChordinoParameters(boost_n=0.4, spectral_shape=0.85, rollon=1.5)

        detect_chords_chordino(np.zeros(1000, dtype=np.float32), 44100, parameters=swept)

        assert captured["parameters"]["boostn"] == pytest.approx(0.4)
        assert captured["parameters"]["s"] == pytest.approx(0.85)
        assert captured["parameters"]["rollon"] == pytest.approx(1.5)


class TestParametersUseThePluginsOwnIdentifiers:
    def test_every_key_is_a_real_chordino_parameter(self):
        """A typo here would be silently ignored by the plugin, leaving the
        sweep tuning nothing at all."""
        expected = {
            "useNNLS",
            "rollon",
            "tuningmode",
            "whitening",
            "s",
            "boostn",
            "usehartesyntax",
        }

        assert set(DEFAULT_CHORDINO_PARAMETERS.as_dict()) == expected

    def test_values_are_floats_as_the_vamp_api_requires(self):
        assert all(
            isinstance(v, float) for v in ChordinoParameters(use_nnls=True).as_dict().values()
        )

    def test_booleans_become_one_and_zero(self):
        on = ChordinoParameters(use_nnls=True, use_harte_syntax=True).as_dict()
        off = ChordinoParameters(use_nnls=False, use_harte_syntax=False).as_dict()

        assert (on["useNNLS"], on["usehartesyntax"]) == (1.0, 1.0)
        assert (off["useNNLS"], off["usehartesyntax"]) == (0.0, 0.0)

    def test_the_config_is_frozen_so_a_sweep_cannot_mutate_shared_state(self):
        import dataclasses

        with pytest.raises(dataclasses.FrozenInstanceError):
            DEFAULT_CHORDINO_PARAMETERS.boost_n = 0.9


@pytest.mark.skipif(
    importlib.util.find_spec("vampyhost") is None,
    reason="vamp/Chordino not installed; run scripts/build_vamp_wheel.py (D22)",
)
@pytest.mark.environment  # runs the installed Chordino plugin (T70)
class TestAgainstTheInstalledPlugin:
    """Asserted against the real plugin, not documentation. Our recorded
    defaults are only meaningful if they are the plugin's actual defaults."""

    def live_descriptors(self):
        import vampyhost as vh

        plugin = vh.load_plugin(CHORDINO_PLUGIN, 44100.0, vh.ADAPT_ALL)
        try:
            return {d["identifier"]: d for d in plugin.parameters}
        finally:
            plugin.unload()

    def test_our_recorded_defaults_are_the_plugins_defaults(self):
        live = self.live_descriptors()

        for identifier, value in DEFAULT_CHORDINO_PARAMETERS.as_dict().items():
            assert identifier in live, f"{identifier} is not a Chordino parameter"
            assert value == pytest.approx(live[identifier]["defaultValue"], abs=1e-6)

    def test_the_named_output_exists_on_the_installed_plugin(self):
        import vamp

        assert CHORDINO_OUTPUT in vamp.get_outputs_of(CHORDINO_PLUGIN)

    def test_every_parameter_is_within_the_plugins_declared_range(self):
        live = self.live_descriptors()

        for identifier, value in DEFAULT_CHORDINO_PARAMETERS.as_dict().items():
            descriptor = live[identifier]
            assert descriptor["minValue"] <= value <= descriptor["maxValue"]
