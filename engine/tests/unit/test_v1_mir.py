# Copied from piano-transcriber v1 (C:/Users/aaron/Projects/piano-transcriber @ bc9f954, tests/unit/test_mir.py).
# Changes: import path; COMMON_NUMERATORS inlined from v1 analysis/rhythm.py (T9 ports rhythm).
"""Tests for deck 1, the mir_eval wrapper (T50, D11, D12).

The plan's warning for this task is that every one of its criteria is "a
documented way to produce numbers that look fine and are not comparable to
anything". So these tests mostly assert *comparability* rather than
correctness: mir_eval already computes the metrics correctly, and the risk is
that this module feeds it the wrong thing or reports the wrong half.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from t2.eval.mir import (
    BEAT_TRIM_SECONDS,
    EXPRESSIBLE_NUMERATORS,
    downbeat_accuracy_within_one_beat,
    score_beats,
    score_chords,
    score_key,
    score_meter,
    score_notes,
)


def note(pitch, start, end):
    return SimpleNamespace(pitch=pitch, start=start, end=end)


def chord(start, end, root, quality="maj"):
    return SimpleNamespace(
        start=start, end=end, root=root, quality=quality, symbol=f"{root}{quality}"
    )


SCALE = [note(60 + i, float(i), float(i) + 1.0) for i in range(8)]
PROGRESSION = [chord(0, 2, "C"), chord(2, 4, "F"), chord(4, 6, "G"), chord(6, 8, "C")]


class TestNotesAreScoredBothWays:
    """Criterion 1. Offsets are much harder than onsets -- the published gap
    is 97.3% onset F1 against 83.3% note-value accuracy -- so one figure
    hides which half is failing."""

    def test_a_perfect_estimate_scores_one_on_both(self):
        scores = score_notes(SCALE, SCALE)

        assert scores.onset_f1 == pytest.approx(1.0)
        assert scores.full_f1 == pytest.approx(1.0)

    def test_a_wrong_offset_is_invisible_to_the_onset_figure(self):
        """The reason both are reported. Same notes, same onsets, one note
        released far too early."""
        clipped = [note(60, 0.0, 0.1), *SCALE[1:]]

        scores = score_notes(SCALE, clipped)

        assert scores.onset_f1 == pytest.approx(1.0)
        assert scores.full_f1 < scores.onset_f1

    def test_a_wrong_onset_is_visible_to_both(self):
        late = [note(60, 0.9, 1.9), *SCALE[1:]]

        scores = score_notes(SCALE, late)

        assert scores.onset_f1 < 1.0
        assert scores.full_f1 < 1.0

    def test_counts_are_reported_alongside_the_rates(self):
        scores = score_notes(SCALE, SCALE[:4])

        assert scores.reference_count == 8
        assert scores.estimated_count == 4

    @pytest.mark.parametrize("ref,est", [(SCALE, []), ([], SCALE), ([], [])])
    def test_an_empty_side_scores_zero_rather_than_raising(self, ref, est):
        """A stage that produced nothing is a result to record, not a crash."""
        assert score_notes(ref, est).onset_f1 == 0.0


class TestChordsFollowMirex:
    """Weighted by duration, and root is the figure AC2 is judged on."""

    def test_a_perfect_estimate_scores_one(self):
        assert score_chords(PROGRESSION, PROGRESSION).root_wcsr == pytest.approx(1.0)

    def test_root_forgives_a_quality_error_and_majmin_does_not(self):
        """Why AC2 is scored on root: a wrong quality on the right root is a
        far smaller error for someone playing from the chart."""
        wrong_quality = [chord(0, 2, "C", "min"), *PROGRESSION[1:]]

        scores = score_chords(PROGRESSION, wrong_quality)

        assert scores.root_wcsr == pytest.approx(1.0)
        assert scores.majmin_wcsr < 1.0

    def test_a_wrong_root_costs_root_wcsr(self):
        wrong_root = [chord(0, 2, "D"), *PROGRESSION[1:]]

        assert score_chords(PROGRESSION, wrong_root).root_wcsr < 1.0

    def test_scoring_is_weighted_by_duration_not_by_segment_count(self):
        """One long correct chord must outweigh several short wrong ones.
        Counting segments would let chord spam dominate."""
        reference = [chord(0, 10, "C"), chord(10, 11, "F")]
        long_right = [chord(0, 10, "C"), chord(10, 11, "G")]
        short_right = [chord(0, 10, "D"), chord(10, 11, "F")]

        assert (
            score_chords(reference, long_right).root_wcsr
            > score_chords(reference, short_right).root_wcsr
        )

    def test_segmentation_is_reported(self):
        scores = score_chords(PROGRESSION, PROGRESSION)

        assert 0.0 <= scores.over_segmentation <= 1.0
        assert 0.0 <= scores.under_segmentation <= 1.0

    def test_an_empty_side_scores_zero(self):
        assert score_chords(PROGRESSION, []).root_wcsr == 0.0


class TestBeatsAreTrimmedAndDiagnostic:
    """Criteria 2 and 4."""

    def test_the_lead_in_is_trimmed(self):
        """Trackers need seconds to lock on and every published beat number
        discards that lead-in. Errors inside it must not count."""
        reference = np.arange(0.0, 30.0, 0.5)
        bad_start = reference.copy()
        bad_start[:8] += 0.2  # all inside the trimmed window

        assert score_beats(reference, bad_start).f_measure == pytest.approx(1.0)

    def test_an_error_after_the_trim_window_does_count(self):
        reference = np.arange(0.0, 30.0, 0.5)
        bad_later = reference.copy()
        bad_later[reference > BEAT_TRIM_SECONDS] += 0.2

        assert score_beats(reference, bad_later).f_measure < 1.0

    def test_half_tempo_separates_cmlt_from_amlt(self):
        """Criterion 4, and the reason both are logged: AMLt accepts a
        half-tempo reading, CMLt does not, so the *pair* is the diagnosis."""
        reference = np.arange(0.0, 30.0, 0.5)
        half = np.arange(0.0, 30.0, 1.0)

        scores = score_beats(reference, half)

        assert scores.amlt > scores.cmlt
        assert scores.cmlt < 0.5
        assert scores.amlt > 0.9

    def test_a_perfect_track_scores_one_on_both(self):
        beats = np.arange(0.0, 30.0, 0.5)

        scores = score_beats(beats, beats)

        assert scores.f_measure == pytest.approx(1.0)
        assert scores.cmlt == pytest.approx(1.0)
        assert scores.amlt == pytest.approx(1.0)

    def test_too_few_beats_scores_zero_rather_than_raising(self):
        assert score_beats([1.0], [1.0]).f_measure == 0.0


class TestDownbeatWindowIsTempoRelative:
    """Criterion 3. AC10 asks for +/-1 beat; mir_eval's window is a fixed
    +/-70 ms, which is 7% of a beat at 60 BPM and 23% at 200."""

    REFERENCE = np.array([0.0, 2.0, 4.0, 6.0])

    def test_the_same_error_passes_at_a_slow_tempo_and_fails_at_a_fast_one(self):
        estimated = self.REFERENCE + 0.4

        assert downbeat_accuracy_within_one_beat(
            self.REFERENCE, estimated, tempo=60
        ) == pytest.approx(1.0)
        assert downbeat_accuracy_within_one_beat(
            self.REFERENCE, estimated, tempo=200
        ) == pytest.approx(0.0)

    def test_exact_downbeats_score_one(self):
        assert downbeat_accuracy_within_one_beat(
            self.REFERENCE, self.REFERENCE, tempo=120
        ) == pytest.approx(1.0)

    def test_a_partial_match_is_a_fraction(self):
        estimated = np.array([0.0, 2.0])

        assert downbeat_accuracy_within_one_beat(
            self.REFERENCE, estimated, tempo=240
        ) == pytest.approx(0.5)

    @pytest.mark.parametrize("tempo", [0.0, -120.0])
    def test_a_nonsense_tempo_scores_zero_rather_than_dividing_by_it(self, tempo):
        assert downbeat_accuracy_within_one_beat(self.REFERENCE, self.REFERENCE, tempo=tempo) == 0.0

    def test_an_empty_side_scores_zero(self):
        assert downbeat_accuracy_within_one_beat(self.REFERENCE, [], tempo=120) == 0.0


class TestKeyIsScoredByRelationship:
    """D12's second half: exact match changes which algorithm looks best."""

    def test_the_same_key_scores_one(self):
        assert score_key("C major", "C major").weighted == pytest.approx(1.0)

    def test_a_relative_minor_gets_partial_credit(self):
        """It draws the correct key signature on the staff, so it is nearly
        harmless to a learner -- exact match would score it a flat zero."""
        score = score_key("C major", "A minor")

        assert score.exact == 0.0
        assert 0.0 < score.weighted < 1.0

    def test_a_fifth_away_scores_above_a_relative_minor(self):
        """Asserted against the installed mir_eval rather than from memory."""
        fifth = score_key("C major", "G major").weighted
        relative = score_key("C major", "A minor").weighted

        assert fifth > relative

    def test_this_projects_flat_spelling_is_translated(self):
        """music21 writes E-flat as "E-"; mir_eval wants "Eb". Untranslated,
        a correct key scores zero."""
        assert score_key("E- major", "Eb major").weighted == pytest.approx(1.0)

    def test_music21_case_convention_is_understood(self):
        """Bare "c" is C minor in music21's naming."""
        assert score_key("c", "C minor").weighted == pytest.approx(1.0)

    def test_an_unparseable_key_scores_zero_rather_than_raising(self):
        assert score_key("H major", "C major").weighted == 0.0


class TestMeterScoring:
    """Meter drives barlines, so a wrong one is not cosmetic: a 2/4 reading
    of 4/4 material doubles the bar count in the engraved score.

    Scored in halves because the halves fail differently. Measured over 170
    Tier A fixtures, the numerator rule is right on 63.9% of what it can
    express while the denominator is hardcoded and wrong for 36.5% of the
    corpus -- a combined 40.6% describes neither defect."""

    def test_an_exact_match_scores_one_everywhere(self):
        score = score_meter((4, 4), (4, 4))

        assert score.exact == 1.0
        assert score.numerator == 1.0
        assert score.denominator == 1.0

    def test_the_halves_are_reported_separately(self):
        """The observed failure: right numerator, wrong denominator."""
        score = score_meter((6, 8), (6, 4))

        assert score.exact == 0.0
        assert score.numerator == 1.0
        assert score.denominator == 0.0

    def test_the_common_failure_is_a_halved_numerator(self):
        score = score_meter((4, 4), (2, 4))

        assert score.numerator == 0.0
        assert score.denominator == 1.0

    @pytest.mark.parametrize(
        "reference,reachable",
        [
            ((4, 4), True),
            ((3, 4), True),
            ((2, 4), True),
            ((6, 4), True),
            ((6, 8), False),
            ((12, 8), False),
            ((2, 2), False),
            ((5, 8), False),
            ((24, 16), False),
        ],
    )
    def test_reachability_tracks_what_the_inference_can_express(self, reference, reachable):
        """A denominator with no candidate is a missing capability, not a
        wrong answer. Mixing the two optimises the wrong half."""
        assert score_meter(reference, (4, 4)).reachable is reachable

    def test_an_unreachable_meter_can_still_be_scored(self):
        """It is scored and it fails -- `reachable` explains why, it does not
        excuse the fixture from being counted."""
        score = score_meter((6, 8), (4, 4))

        assert score.exact == 0.0
        assert score.reachable is False

    def test_a_reference_with_no_meter_is_not_measured(self):
        """None means 'not measured'. Returning 0.0 would claim the system
        got something wrong that the reference never asserted (AC27)."""
        assert score_meter(None, (4, 4)) is None

    def test_a_run_that_inferred_no_meter_is_not_measured(self):
        assert score_meter((4, 4), None) is None

    @pytest.mark.parametrize("bad", [(4,), "4/4", (4, 0), (None, 4), ()])
    def test_a_malformed_meter_is_not_measured_rather_than_crashing(self, bad):
        assert score_meter(bad, (4, 4)) is None
        assert score_meter((4, 4), bad) is None

    def test_a_list_is_accepted_as_well_as_a_tuple(self):
        """`analysis.json` round-trips a time signature as a JSON list."""
        assert score_meter((4, 4), [4, 4]).exact == 1.0

    def test_the_expressible_set_matches_the_inference_it_scores(self):
        """Duplicated from `analysis.rhythm` on purpose, so a change there
        shows up here as a failure rather than as silent agreement."""
        COMMON_NUMERATORS = (2, 3, 4, 6)  # v1 analysis/rhythm.py @ bc9f954 (rhythm not ported yet)

        assert EXPRESSIBLE_NUMERATORS == COMMON_NUMERATORS
