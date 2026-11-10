# Copied from piano-transcriber v1 (C:/Users/aaron/Projects/piano-transcriber @ bc9f954, tests/unit/test_metrics.py).
# Changes: import path; ReferenceChord (v1 eval/synthetic.py) replaced by an equivalent dataclass
"""Tests for the accuracy metrics (T27).

Pure logic, no audio — these check the *scoring* is trustworthy, which
matters more than usual: a metric that is quietly too generous would hide
exactly the regressions the harness exists to catch.
"""

from dataclasses import dataclass

import numpy as np
import pytest

from t2.eval.metrics import (
    bar_count,
    chord_root_accuracy,
    downbeat_accuracy,
    note_count_ratio,
    pitch_class,
    sounding_pitch_count,
)


@dataclass(frozen=True)
class ReferenceChord:
    """v1 eval/synthetic.py ReferenceChord, inlined."""

    start: float
    end: float
    root: str
    quality: str


def chord(root, start, end, quality="maj"):
    return ReferenceChord(start=start, end=end, root=root, quality=quality)


class TestPitchClass:
    def test_naturals(self):
        assert [pitch_class(n) for n in "CDEFGAB"] == [0, 2, 4, 5, 7, 9, 11]

    def test_both_flat_conventions_agree(self):
        """This codebase mixes Chordino's "Bb" with music21's "B-"."""
        assert pitch_class("Bb") == pitch_class("B-") == 10

    def test_enharmonics_are_the_same_pitch_class(self):
        assert pitch_class("A#") == pitch_class("Bb") == 10
        assert pitch_class("C#") == pitch_class("Db") == 1

    def test_wraps_around_the_octave(self):
        assert pitch_class("B#") == 0
        assert pitch_class("Cb") == 11

    def test_unparseable_roots_return_none(self):
        assert pitch_class("H") is None
        assert pitch_class("") is None


class TestChordRootAccuracy:
    def test_perfect_match_scores_one(self):
        reference = [chord("C", 0.0, 1.0), chord("G", 1.0, 2.0)]
        assert chord_root_accuracy(reference, list(reference)) == 1.0

    def test_all_wrong_scores_zero(self):
        reference = [chord("C", 0.0, 1.0)]
        assert chord_root_accuracy(reference, [chord("F", 0.0, 1.0)]) == 0.0

    def test_enharmonic_spelling_still_counts_as_correct(self):
        """A detector returning A# where the reference says Bb is right,
        and a string comparison would call it wrong."""
        reference = [chord("Bb", 0.0, 1.0)]
        assert chord_root_accuracy(reference, [chord("A#", 0.0, 1.0)]) == 1.0

    def test_quality_is_ignored_only_the_root_is_scored(self):
        reference = [chord("C", 0.0, 1.0, quality="maj")]
        estimated = [chord("C", 0.0, 1.0, quality="min7")]
        assert chord_root_accuracy(reference, estimated) == 1.0

    def test_score_is_weighted_by_time_not_segment_count(self):
        """One wrong chord held for three quarters of the piece should cost
        three quarters of the score, however many segments surround it."""
        reference = [chord("C", 0.0, 3.0), chord("G", 3.0, 4.0)]
        estimated = [chord("F", 0.0, 3.0), chord("G", 3.0, 4.0)]

        assert chord_root_accuracy(reference, estimated) == 0.25

    def test_half_right_scores_half(self):
        reference = [chord("C", 0.0, 1.0), chord("G", 1.0, 2.0)]
        estimated = [chord("C", 0.0, 1.0), chord("A", 1.0, 2.0)]
        assert chord_root_accuracy(reference, estimated) == 0.5

    def test_an_empty_estimate_scores_zero_rather_than_being_skipped(self):
        assert chord_root_accuracy([chord("C", 0.0, 1.0)], []) == 0.0

    def test_empty_reference_scores_zero(self):
        assert chord_root_accuracy([], [chord("C", 0.0, 1.0)]) == 0.0

    def test_gaps_in_the_reference_are_not_scored(self):
        """Where the reference asserts no chord, an estimate there is
        neither rewarded nor punished."""
        reference = [chord("C", 0.0, 1.0), chord("G", 2.0, 3.0)]
        estimated = [chord("C", 0.0, 1.0), chord("F", 1.0, 2.0), chord("G", 2.0, 3.0)]
        assert chord_root_accuracy(reference, estimated) == 1.0


class TestDownbeatAccuracy:
    def test_exact_match_scores_one(self):
        beats = np.array([0.0, 2.0, 4.0])
        assert downbeat_accuracy(beats, beats, tolerance=0.1) == 1.0

    def test_within_tolerance_counts(self):
        reference = np.array([0.0, 2.0, 4.0])
        estimated = np.array([0.05, 1.95, 4.05])
        assert downbeat_accuracy(reference, estimated, tolerance=0.1) == 1.0

    def test_outside_tolerance_does_not_count(self):
        reference = np.array([0.0, 2.0])
        estimated = np.array([0.0, 2.5])
        assert downbeat_accuracy(reference, estimated, tolerance=0.1) == 0.5

    def test_each_estimate_can_only_claim_one_reference(self):
        """Guards the metric against being gamed by spurious downbeats: a
        burst near one bar must not score as matching several."""
        reference = np.array([0.0, 2.0, 4.0])
        estimated = np.array([0.0, 0.01, 0.02])

        assert downbeat_accuracy(reference, estimated, tolerance=0.1) < 0.5

    def test_extra_estimates_elsewhere_do_not_reduce_recall(self):
        reference = np.array([0.0, 2.0])
        estimated = np.array([0.0, 1.0, 2.0, 3.0])
        assert downbeat_accuracy(reference, estimated, tolerance=0.1) == 1.0

    def test_missing_estimates_lower_the_score(self):
        reference = np.array([0.0, 2.0, 4.0, 6.0])
        estimated = np.array([0.0, 4.0])
        assert downbeat_accuracy(reference, estimated, tolerance=0.1) == 0.5

    def test_empty_inputs_score_zero(self):
        assert downbeat_accuracy([], [1.0], tolerance=0.1) == 0.0
        assert downbeat_accuracy([1.0], [], tolerance=0.1) == 0.0


class TestNoteCountRatio:
    def test_faithful_notation_scores_one(self):
        assert note_count_ratio(56, 56) == 1.0

    def test_dropped_notes_score_below_one(self):
        """The exact shape of the real bug this caught: 56 notes in,
        32 engraved, because voiced measures were being skipped."""
        assert note_count_ratio(56, 32) == pytest.approx(0.571, abs=0.001)

    def test_invented_notes_score_above_one(self):
        assert note_count_ratio(50, 75) == 1.5

    def test_nothing_expected_scores_zero_rather_than_dividing_by_zero(self):
        assert note_count_ratio(0, 10) == 0.0


class TestSoundingPitchCount:
    def test_counts_chord_pitches_not_chord_objects(self):
        """music21's Note class excludes Chord, so counting Notes alone
        silently undercounts any real piano writing."""
        from music21 import chord, note, stream

        part = stream.Part()
        part.append(note.Note("C4"))
        part.append(chord.Chord(["E4", "G4", "B4"]))
        score = stream.Score()
        score.insert(0, part)

        assert sounding_pitch_count(score) == 4  # 1 note + 3 chord pitches

    def test_empty_score_counts_zero(self):
        from music21 import stream

        assert sounding_pitch_count(stream.Score()) == 0


class TestBarCount:
    def test_reads_one_staff_not_the_sum_across_staves(self):
        """A grand staff repeats the same bars per staff; summing would
        double the count."""
        from music21 import stream

        score = stream.Score()
        for _ in range(2):  # two staves, 4 measures each
            part = stream.Part()
            for i in range(4):
                part.append(stream.Measure(number=i + 1))
            score.insert(0, part)

        assert bar_count(score) == 4

    def test_a_score_with_no_parts_counts_zero(self):
        from music21 import stream

        assert bar_count(stream.Score()) == 0
