# Copied from piano-transcriber v1 (C:/Users/aaron/Projects/piano-transcriber @ 53bfcc8, tests/unit/test_roll.py).
# Changes: import paths (piano_transcriber -> t2).
"""Tests for piano roll PNG rendering (T14)."""

from pathlib import Path

import numpy as np
import pretty_midi
import pytest

from t2.notation.roll import render_piano_roll
from t2.util.errors import StageError


def _write_test_midi(path: Path, *, notes_data=None):
    """Helper to write a test MIDI file.

    Args:
        path: Destination.
        notes_data: List of (pitch, start, end, velocity) tuples. Defaults to a
            simple 4-note C major triad.
    """
    if notes_data is None:
        notes_data = [
            (60, 0.0, 1.0, 80),  # C
            (64, 1.0, 2.0, 80),  # E
            (67, 2.0, 3.0, 80),  # G
            (72, 3.0, 4.0, 80),  # C (higher)
        ]

    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=0)
    for pitch, start, end, velocity in notes_data:
        instrument.notes.append(
            pretty_midi.Note(velocity=velocity, pitch=pitch, start=start, end=end)
        )
    midi.instruments.append(instrument)
    midi.write(str(path))


class TestRenderPianoRoll:
    def test_renders_a_valid_png(self, tmp_path):
        midi_path = tmp_path / "test.mid"
        _write_test_midi(midi_path)
        png_path = tmp_path / "roll.png"
        downbeats = np.array([0.0, 1.0, 2.0, 3.0])

        result = render_piano_roll(midi_path, downbeats, png_path)

        assert result == png_path
        assert png_path.exists()
        assert png_path.stat().st_size > 0

    def test_creates_parent_directories(self, tmp_path):
        midi_path = tmp_path / "test.mid"
        _write_test_midi(midi_path)
        png_path = tmp_path / "nested" / "deep" / "roll.png"
        downbeats = np.array([0.0, 1.0])

        render_piano_roll(midi_path, downbeats, png_path)

        assert png_path.parent.exists()
        assert png_path.exists()

    def test_raises_on_missing_midi(self, tmp_path):
        midi_path = tmp_path / "nonexistent.mid"
        png_path = tmp_path / "roll.png"
        downbeats = np.array([0.0])

        with pytest.raises(StageError) as exc_info:
            render_piano_roll(midi_path, downbeats, png_path)

        assert exc_info.value.stage == "roll"

    def test_raises_on_empty_midi(self, tmp_path):
        midi_path = tmp_path / "empty.mid"
        midi = pretty_midi.PrettyMIDI()
        midi.instruments.append(pretty_midi.Instrument(program=0))
        midi.write(str(midi_path))

        png_path = tmp_path / "roll.png"
        downbeats = np.array([0.0])

        with pytest.raises(StageError) as exc_info:
            render_piano_roll(midi_path, downbeats, png_path)

        assert exc_info.value.stage == "roll"

    def test_ignores_drum_tracks(self, tmp_path):
        midi_path = tmp_path / "with_drums.mid"
        midi = pretty_midi.PrettyMIDI()

        # Drum track (should be ignored).
        drums = pretty_midi.Instrument(program=0, is_drum=True)
        drums.notes.append(pretty_midi.Note(velocity=100, pitch=36, start=0.0, end=0.5))
        midi.instruments.append(drums)

        # Piano track (should be rendered).
        piano = pretty_midi.Instrument(program=0)
        piano.notes.append(pretty_midi.Note(velocity=80, pitch=60, start=0.0, end=1.0))
        midi.instruments.append(piano)

        midi.write(str(midi_path))

        png_path = tmp_path / "roll.png"
        downbeats = np.array([0.0])

        render_piano_roll(midi_path, downbeats, png_path)

        assert png_path.exists()

    def test_handles_different_pitch_ranges(self, tmp_path):
        midi_path = tmp_path / "wide_range.mid"
        # Notes spanning 3+ octaves.
        _write_test_midi(
            midi_path,
            notes_data=[
                (36, 0.0, 1.0, 80),  # C1
                (60, 1.0, 2.0, 80),  # C4
                (84, 2.0, 3.0, 80),  # C6
            ],
        )
        png_path = tmp_path / "roll.png"
        downbeats = np.array([0.0, 1.0, 2.0, 3.0])

        render_piano_roll(midi_path, downbeats, png_path)

        assert png_path.exists()

    def test_handles_empty_downbeats(self, tmp_path):
        midi_path = tmp_path / "test.mid"
        _write_test_midi(midi_path)
        png_path = tmp_path / "roll.png"
        downbeats = np.array([])  # No gridlines.

        render_piano_roll(midi_path, downbeats, png_path)

        assert png_path.exists()

    def test_downbeats_past_duration_are_ignored(self, tmp_path):
        midi_path = tmp_path / "short.mid"
        # Notes only 2 seconds long.
        _write_test_midi(
            midi_path,
            notes_data=[(60, 0.0, 2.0, 80)],
        )
        png_path = tmp_path / "roll.png"
        # Downbeats include times beyond the MIDI duration.
        downbeats = np.array([0.0, 0.5, 1.0, 1.5, 5.0, 10.0])

        render_piano_roll(midi_path, downbeats, png_path)

        assert png_path.exists()
