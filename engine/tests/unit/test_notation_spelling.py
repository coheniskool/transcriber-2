# Copied from piano-transcriber v1 (C:/Users/aaron/Projects/piano-transcriber @ 53bfcc8, tests/unit/test_spelling.py).
# Changes: import paths (piano_transcriber -> t2).
"""Tests for key-aware enharmonic spelling (T16, AC11).

These run against real music21 rather than a stand-in: the whole point of
the module is that music21's scales decide the spelling, so mocking them
would only test that the code calls itself.
"""

from typing import ClassVar

import pytest

from t2.detect.key import KeyResult
from t2.notation.spelling import DEFAULT_NAMES, spell_notes, spell_pitches
from t2.util.errors import StageError


class TestAC11:
    def test_spells_flats_in_a_flat_key(self):
        """The SPEC's own example: no D# in E-flat major."""
        [spelled] = spell_pitches([63], key="E-")
        assert spelled.name == "E-"

    def test_spells_sharps_in_a_sharp_key(self):
        # 66 is F#/G-; in D major (2 sharps) it is the leading tone F#.
        [spelled] = spell_pitches([66], key="D")
        assert spelled.name == "F#"

    def test_flat_material_spells_flats(self):
        """AC11, now settled by content rather than by the declared key.

        The input is E-flat major's own scale. Nothing here says "E-flat" --
        these seven pitch classes only sit compactly on the line of fifths
        when spelled flat, and that is the whole argument.
        """
        e_flat_major = [63, 65, 67, 68, 70, 72, 74]

        spelled = spell_pitches(e_flat_major)

        assert [s.name for s in spelled] == ["E-", "F", "G", "A-", "B-", "C", "D"]
        assert not any("#" in s.name for s in spelled)

    def test_sharp_material_spells_sharps(self):
        d_major = [62, 64, 66, 67, 69, 71, 73]

        spelled = spell_pitches(d_major)

        assert [s.name for s in spelled] == ["D", "E", "F#", "G", "A", "B", "C#"]
        assert not any("-" in s.name for s in spelled)

    def test_fully_chromatic_material_falls_back_to_convention(self):
        """All twelve classes present: no window is compact, so nothing in
        the content prefers one reading. Convention decides rather than the
        table order or the key."""
        spelled = spell_pitches(range(60, 72))

        assert [s.name for s in spelled] == list(DEFAULT_NAMES)


class TestTheoreticalKeys:
    """Key detection names a tonic by pitch class, so it really does emit
    things like "A#" for what every musician writes as B-flat. Left alone
    that spells a page of double sharps and defeats AC11 on real audio."""

    def test_a_sharp_major_is_respelled_as_b_flat(self):
        # A# major carries 10 sharps; B- major carries 2 flats.
        spelled = spell_pitches([70, 72, 74, 75], key="A#")
        assert [s.name for s in spelled] == ["B-", "C", "D", "E-"]

    def test_no_double_sharps_survive_a_theoretical_key(self):
        spelled = spell_pitches(range(60, 72), key="A#")
        assert not any("##" in s.name for s in spelled)

    def test_d_sharp_major_is_respelled_as_e_flat(self):
        [spelled] = spell_pitches([63], key="D#")
        assert spelled.name == "E-"

    def test_a_theoretical_detected_key_cannot_reach_the_spelling(self):
        """Exactly what detect_key() returned for the real test track.

        A# major carries ten sharps. Under the old key-gated policy that
        sprayed double sharps across the page; now the key simply is not
        consulted, so the content spells itself flat and the theoretical
        key is a non-event.
        """
        detected = KeyResult(tonic="A#", mode="major", confidence=0.7)
        b_flat_major = [70, 72, 74, 75, 77, 79, 81]

        spelled = spell_pitches(b_flat_major, key=detected)

        assert [s.name for s in spelled] == ["B-", "C", "D", "E-", "F", "G", "A"]
        assert not any("#" in s.name for s in spelled)

    def test_ordinary_keys_are_left_alone(self):
        from music21 import key as m21key

        from t2.notation.spelling import _normalize_key

        for name in ("C", "D", "E-", "F#", "C#", "c", "b-"):
            original = m21key.Key(name)
            assert _normalize_key(original).name == original.name


class TestDiatonicSpelling:
    def test_c_major_scale_is_all_naturals(self):
        # C D E F G A B
        spelled = spell_pitches([60, 62, 64, 65, 67, 69, 71], key="C")
        assert [s.name for s in spelled] == ["C", "D", "E", "F", "G", "A", "B"]

    def test_b_flat_major_scale_spells_its_two_flats(self):
        # B- C D E- F G A
        spelled = spell_pitches([70, 72, 74, 75, 77, 79, 81], key="B-")
        assert [s.name for s in spelled] == ["B-", "C", "D", "E-", "F", "G", "A"]

    def test_minor_keys_are_accepted(self):
        # Lowercase names are music21's minor convention; C minor has 3 flats.
        [spelled] = spell_pitches([63], key="c")
        assert spelled.name == "E-"


class TestChromaticSpelling:
    def test_a_chromatic_note_follows_the_material_around_it(self):
        """61 is outside E-flat major. Surrounded by flat material it spells
        D-, because that is what keeps the set compact -- the signature is
        never consulted."""
        with_context = [63, 65, 67, 68, 70, 72, 74] * 4 + [61]

        spelled = spell_pitches(with_context)

        assert spelled[-1].name == "D-"

    def test_the_same_chromatic_note_follows_sharp_material_the_other_way(self):
        with_context = [62, 64, 66, 67, 69, 71, 73] * 4 + [61]

        spelled = spell_pitches(with_context)

        assert spelled[-1].name == "C#"

    def test_a_lone_chromatic_note_uses_convention(self):
        assert spell_pitches([61])[0].name == "C#"


class TestOctaves:
    def test_octave_places_the_pitch_back_on_its_midi_number(self):
        for midi in range(21, 109):  # the piano's range
            [spelled] = spell_pitches([midi], key="C")
            assert spelled.midi == midi

    def test_middle_c_is_octave_four(self):
        [spelled] = spell_pitches([60], key="C")
        assert spelled.name_with_octave == "C4"

    def test_octave_survives_a_spelling_that_crosses_the_boundary(self):
        """B#3 and C4 are one key; naming it B# drops the octave number."""
        from music21 import pitch as m21pitch

        for key_name in ("C", "D", "E-", "F#"):
            [spelled] = spell_pitches([60], key=key_name)
            assert m21pitch.Pitch(spelled.name_with_octave).midi == 60


class TestInputForms:
    def test_accepts_a_key_result(self):
        [spelled] = spell_pitches([63], key=KeyResult(tonic="E-", mode="major", confidence=0.9))
        assert spelled.name == "E-"

    def test_accepts_a_music21_key(self):
        from music21 import key as m21key

        [spelled] = spell_pitches([63], key=m21key.Key("E-"))
        assert spelled.name == "E-"

    def test_minor_key_result_lowercases_its_tonic(self):
        [spelled] = spell_pitches([63], key=KeyResult(tonic="C", mode="minor", confidence=0.9))
        assert spelled.name == "E-"

    def test_preserves_input_order(self):
        spelled = spell_pitches([67, 60, 64], key="C")
        assert [s.midi for s in spelled] == [67, 60, 64]

    def test_empty_input_returns_empty(self):
        assert spell_pitches([], key="C") == []

    def test_unusable_key_raises(self):
        with pytest.raises(StageError, match="key"):
            spell_pitches([60], key="not-a-key")


class TestSpellNotes:
    def test_pairs_each_note_with_its_spelling(self):
        import pretty_midi

        notes = [
            pretty_midi.Note(velocity=80, pitch=63, start=0.0, end=1.0),
            pretty_midi.Note(velocity=80, pitch=70, start=1.0, end=2.0),
        ]
        paired = spell_notes(notes, key="E-")
        assert [s.name for _, s in paired] == ["E-", "B-"]
        assert [n.pitch for n, _ in paired] == [63, 70]


class TestAC16SpellingIsIndependentOfKey:
    """AC16. The whole point of T40: forcing a deliberately wrong global key
    must leave every note spelling untouched. Only the drawn signature moves.

    The old policy could not satisfy this and AC11 at once -- it met AC11 *by*
    consulting the key, which is exactly what AC16 forbids.
    """

    #: E-flat major's scale.
    MATERIAL: ClassVar[list[int]] = [63, 65, 67, 68, 70, 72, 74]

    @pytest.mark.parametrize("wrong_key", ["C", "D", "A#", "F#", "c", "f#", "B", "G-"])
    def test_a_forced_wrong_key_changes_nothing(self, wrong_key):
        baseline = [s.name for s in spell_pitches(self.MATERIAL)]

        forced = [s.name for s in spell_pitches(self.MATERIAL, key=wrong_key)]

        assert forced == baseline

    def test_every_key_in_the_circle_gives_the_same_spelling(self):
        names = {
            tuple(s.name for s in spell_pitches(self.MATERIAL, key=k))
            for k in ("C", "G", "D", "A", "E", "B", "F#", "C#", "F", "B-", "E-", "A-")
        }

        assert len(names) == 1, f"key leaked into spelling: {names}"

    def test_key_is_still_validated_when_supplied(self):
        """Ignored for spelling is not the same as unchecked: the caller is
        passing the key it will draw as the signature, so a malformed one is
        worth catching here rather than downstream."""
        with pytest.raises(StageError):
            spell_pitches([60], key="not-a-key")
