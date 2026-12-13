# Copied from piano-transcriber v1 (C:/Users/aaron/Projects/piano-transcriber @ 53bfcc8, tests/unit/test_chart.py).
# Changes: import paths (piano_transcriber -> t2).
"""Tests for chord chart rendering and JSON round-trip (T11)."""

from pathlib import Path

import numpy as np
import pytest

from t2.detect.chords_chordino import ChordSegment
from t2.detect.key import KeyResult
from t2.detect.rhythm import RhythmAnalysis
from t2.notation.chart import (
    NO_CHORD_CELL,
    bar_spans,
    chords_from_json,
    chords_to_json,
    render_chord_chart,
    write_chord_outputs,
)

GOLDEN_CHART = Path(__file__).parent.parent / "fixtures" / "golden" / "notation_chords_chart.md"


def seg(start, end, root, quality, confidence=1.0, source="ensemble") -> ChordSegment:
    return ChordSegment(
        start=start, end=end, root=root, quality=quality, confidence=confidence, source=source
    )


class TestBarSpans:
    def test_splits_on_interior_downbeats(self):
        assert bar_spans(np.array([0.0, 2.0, 4.0]), 6.0) == [(0.0, 2.0), (2.0, 4.0), (4.0, 6.0)]

    def test_folds_a_pickup_before_the_first_downbeat_into_bar_one(self):
        """Content before downbeats[0] doesn't get its own row."""
        assert bar_spans(np.array([1.5, 3.5]), 5.5) == [(0.0, 1.5), (1.5, 3.5), (3.5, 5.5)]

    def test_no_downbeats_yields_a_single_bar(self):
        assert bar_spans(np.array([]), 4.0) == [(0.0, 4.0)]

    def test_zero_duration_yields_no_bars(self):
        assert bar_spans(np.array([0.0, 1.0]), 0.0) == []

    def test_ignores_downbeats_at_or_past_duration(self):
        assert bar_spans(np.array([2.0, 10.0]), 4.0) == [(0.0, 2.0), (2.0, 4.0)]

    def test_deduplicates_repeated_downbeat_times(self):
        assert bar_spans(np.array([2.0, 2.0, 4.0]), 6.0) == [(0.0, 2.0), (2.0, 4.0), (4.0, 6.0)]


class TestRenderChordChart:
    def test_matches_the_committed_golden_file(self):
        """Pinned so a change in chart formatting is a deliberate, reviewed diff."""
        chords = [
            seg(0.0, 2.0, "C", "maj", confidence=0.95),
            seg(2.0, 4.0, "F", "maj", confidence=0.92),
            seg(4.0, 6.0, "G", "maj", confidence=0.40),
            seg(6.0, 8.0, "C", "maj", confidence=0.97),
        ]
        key = KeyResult(tonic="C", mode="major", confidence=0.9)
        rhythm = RhythmAnalysis(
            beats=np.arange(0.0, 8.0, 0.5),
            downbeats=np.array([0.0, 2.0, 4.0, 6.0]),
            tempo=120.0,
            time_signature=(4, 4),
            confidence=0.95,
            source="beat-this",
        )

        rendered = render_chord_chart(
            chords, rhythm.downbeats, 8.0, title="test-song", key=key, rhythm=rhythm
        )

        assert rendered == GOLDEN_CHART.read_text(encoding="utf-8")

    def test_no_chords_at_all(self):
        rendered = render_chord_chart([], np.array([]), 4.0)
        assert NO_CHORD_CELL in rendered or "No chords detected" in rendered

    def test_gap_in_coverage_shows_no_chord_cell(self):
        chords = [seg(0.0, 1.0, "C", "maj")]
        rendered = render_chord_chart(chords, np.array([1.0, 2.0]), 3.0)
        lines = rendered.splitlines()
        bar2 = next(line for line in lines if line.startswith("| 2 |"))
        assert NO_CHORD_CELL in bar2

    def test_a_chord_change_within_one_bar_is_shown_as_a_sequence(self):
        chords = [seg(0.0, 1.0, "C", "maj"), seg(1.0, 2.0, "G", "dom7")]
        rendered = render_chord_chart(chords, np.array([]), 2.0)
        assert "C → G7" in rendered

    def test_repeated_identical_symbol_across_segments_is_collapsed(self):
        """Beat-synchronous chords produce one ChordSegment per beat even
        when the chord holds; the chart must not print duplicates."""
        chords = [seg(0.0, 1.0, "C", "maj"), seg(1.0, 2.0, "C", "maj")]
        rendered = render_chord_chart(chords, np.array([]), 2.0)
        bar1 = next(line for line in rendered.splitlines() if line.startswith("| 1 |"))
        assert bar1 == "| 1 | C |"

    def test_no_low_confidence_footnote_when_everything_is_confident(self):
        chords = [seg(0.0, 2.0, "C", "maj", confidence=0.9)]
        rendered = render_chord_chart(chords, np.array([]), 2.0)
        assert "?" not in rendered

    def test_renders_without_key_or_rhythm(self):
        rendered = render_chord_chart([seg(0.0, 1.0, "C", "maj")], np.array([]), 1.0)
        assert "Key" not in rendered
        assert "Tempo" not in rendered


class TestChordsJsonRoundTrip:
    def test_round_trips_to_identical_segments(self):
        chords = [
            seg(0.0, 1.5, "C", "maj", confidence=0.91, source="chordino"),
            seg(1.5, 3.0, "Bb", "min7", confidence=0.5, source="ensemble"),
        ]

        restored = chords_from_json(chords_to_json(chords))

        assert restored == chords

    def test_empty_list_round_trips(self):
        assert chords_from_json(chords_to_json([])) == []

    def test_json_is_a_plain_array_of_objects(self):
        import json

        data = json.loads(chords_to_json([seg(0.0, 1.0, "C", "maj")]))
        assert data == [
            {
                "start": 0.0,
                "end": 1.0,
                "root": "C",
                "quality": "maj",
                "confidence": 1.0,
                "source": "ensemble",
            }
        ]

    def test_malformed_json_raises(self):
        with pytest.raises(ValueError):
            chords_from_json("not json")


class TestWriteChordOutputs:
    def test_writes_both_files(self, tmp_path):
        chords = [seg(0.0, 2.0, "C", "maj")]

        write_chord_outputs(chords, np.array([]), 2.0, tmp_path, title="song")

        assert (tmp_path / "chords.md").exists()
        assert (tmp_path / "chords.json").exists()
        assert chords_from_json((tmp_path / "chords.json").read_text(encoding="utf-8")) == chords

    def test_creates_missing_parent_directories(self, tmp_path):
        out_dir = tmp_path / "nested" / "song-slug"

        write_chord_outputs([], np.array([]), 1.0, out_dir)

        assert out_dir.exists()
