# Copied from piano-transcriber v1 (C:/Users/aaron/Projects/piano-transcriber @ 53bfcc8, tests/unit/test_hands.py).
# Changes: import paths (piano_transcriber -> t2).
"""Tests for two-track hand assignment (T17).

The plan's warning is that a naive split ruins the score, so several of
these are written specifically to fail a fixed middle-C split — that is the
bar this module has to clear, not merely "puts low notes in the bass".
"""

import pretty_midi

from t2.notation.hands import (
    DEFAULT_MAX_SPAN,
    assign_hands,
    split_into_tracks,
)


def note(pitch, start=0.0, duration=0.5, velocity=80):
    return pretty_midi.Note(velocity=velocity, pitch=pitch, start=start, end=start + duration)


def pitches(notes):
    return [n.pitch for n in notes]


class TestObviousCases:
    def test_bass_and_treble_go_to_their_own_hands(self):
        hands = assign_hands([note(40), note(79)])
        assert pitches(hands.left) == [40]
        assert pitches(hands.right) == [79]

    def test_every_note_is_assigned_exactly_once(self):
        notes = [note(p, start=i * 0.5) for i, p in enumerate([36, 48, 60, 72, 84])]
        hands = assign_hands(notes)
        assert sorted(pitches(hands.left) + pitches(hands.right)) == [36, 48, 60, 72, 84]

    def test_empty_input_returns_empty_hands(self):
        hands = assign_hands([])
        assert hands.left == [] and hands.right == []

    def test_output_is_chronological(self):
        notes = [note(50, start=t) for t in (2.0, 0.0, 1.0)]
        hands = assign_hands(notes)
        starts = [n.start for n in hands.left + hands.right]
        assert starts == sorted(starts)


class TestBeatsANaiveSplit:
    def test_left_hand_climbing_above_middle_c_does_not_jump_staves(self):
        """A fixed split at 60 sends the top of this walk to the treble."""
        walk = [36, 43, 50, 57, 64]  # ends a fourth above middle C
        notes = [note(p, start=i * 0.5) for i, p in enumerate(walk)]
        # A high melody sounds against each step, so there is a real boundary.
        notes += [note(84, start=i * 0.5) for i in range(len(walk))]

        hands = assign_hands(notes)

        assert sorted(pitches(hands.left)) == walk
        assert set(pitches(hands.right)) == {84}

    def test_right_hand_reaching_below_middle_c_stays_in_the_treble(self):
        """The mirror case: an inner voice under middle C is still the RH."""
        melody = [59, 57, 55, 53]  # all below middle C
        notes = [note(p, start=i * 0.5) for i, p in enumerate(melody)]
        notes += [note(33, start=i * 0.5) for i in range(len(melody))]  # deep bass

        hands = assign_hands(notes)

        assert sorted(pitches(hands.right)) == sorted(melody)
        assert set(pitches(hands.left)) == {33}

    def test_a_chord_entirely_above_middle_c_can_be_one_hand(self):
        hands = assign_hands([note(72), note(76), note(79)])
        assert pitches(hands.left) == []
        assert sorted(pitches(hands.right)) == [72, 76, 79]

    def test_a_chord_entirely_below_middle_c_can_be_one_hand(self):
        hands = assign_hands([note(41), note(45), note(48)])
        assert pitches(hands.right) == []
        assert sorted(pitches(hands.left)) == [41, 45, 48]


class TestPlayability:
    def test_a_wide_chord_is_divided_rather_than_given_to_one_hand(self):
        # 40..70 is 30 semitones; no hand reaches that.
        hands = assign_hands([note(40), note(55), note(70)])
        assert hands.left and hands.right

    def test_neither_hand_is_left_with_an_unreachable_span(self):
        # Spans 23 semitones overall — too wide for one hand, but each half
        # is a comfortable fifth, so a good split leaves both reachable.
        hands = assign_hands([note(p) for p in (48, 55, 64, 71)])
        for assigned in (hands.left, hands.right):
            if len(assigned) > 1:
                assert max(pitches(assigned)) - min(pitches(assigned)) <= DEFAULT_MAX_SPAN

    def test_a_tighter_max_span_divides_more_eagerly(self):
        chord = [note(p) for p in (55, 62, 69)]
        wide = assign_hands(chord, max_span=24)
        narrow = assign_hands(chord, max_span=4)
        assert len(narrow.left) >= len(wide.left)


class TestOnsetGrouping:
    def test_near_simultaneous_onsets_are_treated_as_a_chord(self):
        # 5ms apart is one chord, not two events.
        hands = assign_hands([note(40, start=0.0), note(79, start=0.005)])
        assert pitches(hands.left) == [40]
        assert pitches(hands.right) == [79]

    def test_clearly_separate_onsets_are_not_grouped(self):
        hands = assign_hands([note(40, start=0.0), note(79, start=1.0)])
        assert pitches(hands.left) == [40]
        assert pitches(hands.right) == [79]


class TestSplitIntoTracks:
    def _midi(self, notes, is_drum=False):
        midi = pretty_midi.PrettyMIDI()
        instrument = pretty_midi.Instrument(program=0, is_drum=is_drum)
        instrument.notes.extend(notes)
        midi.instruments.append(instrument)
        return midi

    def test_produces_exactly_two_tracks_right_hand_first(self):
        result = split_into_tracks(self._midi([note(40), note(79)]))
        assert len(result.instruments) == 2
        assert result.instruments[0].name == "Right hand"
        assert result.instruments[1].name == "Left hand"
        assert pitches(result.instruments[0].notes) == [79]
        assert pitches(result.instruments[1].notes) == [40]

    def test_does_not_mutate_the_input(self):
        source = self._midi([note(40), note(79)])
        split_into_tracks(source)
        assert len(source.instruments) == 1

    def test_drum_tracks_are_excluded(self):
        midi = self._midi([note(40), note(79)])
        drums = pretty_midi.Instrument(program=0, is_drum=True)
        drums.notes.append(note(36))
        midi.instruments.append(drums)

        result = split_into_tracks(midi)

        total = len(result.instruments[0].notes) + len(result.instruments[1].notes)
        assert total == 2

    def test_a_hand_with_no_notes_still_gets_a_track(self):
        """MuseScore needs both staves present even if one is silent."""
        result = split_into_tracks(self._midi([note(72), note(76)]))
        assert len(result.instruments) == 2
        assert result.instruments[1].notes == []

    def test_note_timing_and_velocity_survive_the_split(self):
        source = self._midi([note(79, start=1.25, duration=0.5, velocity=101)])
        result = split_into_tracks(source)
        moved = result.instruments[0].notes[0]
        assert (moved.start, moved.end, moved.velocity) == (1.25, 1.75, 101)
