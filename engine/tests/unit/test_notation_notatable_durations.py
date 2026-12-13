# Copied from piano-transcriber v1 (C:/Users/aaron/Projects/piano-transcriber @ 53bfcc8, tests/unit/test_notatable_durations.py).
# Changes: import paths (piano_transcriber -> t2).
"""T81: grid durations become tied noteheads, not invented tuplet ratios.

Every expected decomposition here is one a player could read off the page, and
each is checked against what music21 does with the undecomposed value — the
defect was never that the durations were wrong, only that nothing split them.
"""

from fractions import Fraction

import pytest

from t2.notation.musicxml import (
    NOTATABLE_DURATIONS,
    is_notatable,
    notatable_components,
)


class TestSingleNoteheads:
    @pytest.mark.parametrize(
        "duration",
        [
            Fraction(4),  # whole
            Fraction(2),  # half
            Fraction(1),  # quarter
            Fraction(1, 2),  # eighth
            Fraction(1, 4),  # sixteenth
            Fraction(3),  # dotted half
            Fraction(3, 2),  # dotted quarter
            Fraction(3, 4),  # dotted eighth
            Fraction(2, 3),  # triplet quarter
            Fraction(1, 3),  # triplet eighth
            Fraction(1, 6),  # triplet sixteenth
            Fraction(4, 3),  # triplet half
        ],
    )
    def test_values_a_player_reads_as_one_note_are_left_alone(self, duration):
        assert is_notatable(duration)
        assert notatable_components(duration) == [duration]


class TestDecomposition:
    @pytest.mark.parametrize(
        ("duration", "expected"),
        [
            # Both components in the triplet family: one division on the page.
            (Fraction(5, 6), [Fraction(2, 3), Fraction(1, 6)]),
            (Fraction(5, 3), [Fraction(4, 3), Fraction(1, 3)]),
            # No same-family split exists for these three, so the rule takes
            # the one whose shorter component is longest -- 4/3 + 1/2 rather
            # than 3/2 + 1/3, and never 3/4 + 1/12.
            (Fraction(7, 6), [Fraction(2, 3), Fraction(1, 2)]),
            (Fraction(7, 3), [Fraction(4, 3), Fraction(1)]),
            (Fraction(11, 6), [Fraction(4, 3), Fraction(1, 2)]),
        ],
    )
    def test_the_durations_that_produced_exotic_ratios(self, duration, expected):
        """These five are exactly where the 11-, 12- and 24-tuplets sat in the
        2026-09-16 baseline."""
        assert not is_notatable(duration)
        assert notatable_components(duration) == expected

    @pytest.mark.parametrize(
        "duration",
        [Fraction(n, 12) for n in range(1, 49)],
    )
    def test_every_value_the_grid_can_produce_decomposes(self, duration):
        components = notatable_components(duration)
        assert sum(components) == duration
        assert all(is_notatable(c) for c in components)
        assert len(components) <= 3

    def test_components_are_ordered_longest_first(self):
        for numerator in range(1, 49):
            components = notatable_components(Fraction(numerator, 12))
            assert components == sorted(components, reverse=True)

    def test_a_zero_or_negative_duration_is_refused(self):
        for bad in (Fraction(0), Fraction(-1, 3)):
            with pytest.raises(ValueError):
                notatable_components(bad)


class TestAgainstMusic21:
    """The defect, stated as a test: the undecomposed value invents a ratio and
    the decomposition does not."""

    @pytest.mark.parametrize(
        ("duration", "invented"),
        [(Fraction(7, 6), 12), (Fraction(11, 6), 12), (Fraction(7, 3), 12)],
    )
    def test_undecomposed_durations_invent_a_ratio_music21_calls_a_tuplet(self, duration, invented):
        from music21 import note as m21note

        element = m21note.Note("C4")
        element.quarterLength = duration
        assert [int(t.numberNotesActual) for t in element.duration.tuplets] == [invented]

    @pytest.mark.parametrize("duration", [Fraction(7, 6), Fraction(11, 6), Fraction(7, 3)])
    def test_each_component_carries_only_a_ratio_a_player_recognises(self, duration):
        from music21 import note as m21note

        from t2.notation.lint import LEGITIMATE_TUPLETS

        for component in notatable_components(duration):
            element = m21note.Note("C4")
            element.quarterLength = component
            for tuplet in element.duration.tuplets or ():
                assert int(tuplet.numberNotesActual) in LEGITIMATE_TUPLETS


def test_the_notatable_set_holds_no_duplicates_and_is_sorted():
    assert list(NOTATABLE_DURATIONS) == sorted(set(NOTATABLE_DURATIONS), reverse=True)


class TestTheGridFloorIsRespected:
    """The accuracy gate caught the first version of this fix: splitting
    produced noteheads below the `--simplify` grid, dropping Tier A's
    `lint.shortest_note` from 0.333 to 0.180. AC7 forbids exactly that."""

    def test_no_component_falls_below_the_floor(self):
        floor = Fraction(1, 3)
        for numerator in range(4, 49):
            duration = Fraction(numerator, 12)
            try:
                components = notatable_components(duration, minimum=floor)
            except ValueError:
                continue  # left as one notehead by the caller
            assert min(components) >= floor, (duration, components)
            assert sum(components) == duration

    def test_the_floor_changes_the_chosen_split(self):
        assert notatable_components(Fraction(5, 6)) == [Fraction(2, 3), Fraction(1, 6)]
        assert notatable_components(Fraction(5, 6), minimum=Fraction(1, 3)) == [
            Fraction(1, 2),
            Fraction(1, 3),
        ]

    def test_an_impossible_floor_raises_rather_than_silently_ignoring_it(self):
        with pytest.raises(ValueError):
            notatable_components(Fraction(1, 3), minimum=Fraction(8))


def test_a_same_family_split_is_preferred_over_a_longer_sliver():
    """The rule's order of preference, stated as a test: one family first,
    and only then the longest shorter component."""
    assert notatable_components(Fraction(5, 3)) == [Fraction(4, 3), Fraction(1, 3)]
    assert notatable_components(Fraction(5, 3)) != [Fraction(3, 2), Fraction(1, 6)]
