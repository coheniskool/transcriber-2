# Copied from piano-transcriber v1 (C:/Users/aaron/Projects/piano-transcriber @ 53bfcc8, tests/unit/test_musicxml.py).
# Changes: import paths (piano_transcriber -> t2).
"""Tests for native MusicXML grand-staff assembly (T37, ADR-006, AC17).

These run against real music21 and real file output. The point of the
module is that `joinPartStaffs()` fails *silently* — so most of what is
worth testing is not "does the happy path work" but "does each of the four
documented silent failures now raise". Each of those tests proves the
failure is genuinely silent first (music21 exports a wrong file and raises
nothing) and only then that our assertion catches it; without the first
half, a passing test would not distinguish a real guard from a no-op.
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from t2.notation.musicxml import (
    MAX_VOICES_PER_STAFF,
    assert_grand_staff,
    assert_joinable,
    build_grand_staff,
    write_grand_staff,
)
from t2.util.errors import StageError


class Note:
    """Minimal stand-in for a quantized note, positioned in beats."""

    def __init__(self, pitch, start, end, velocity=80):
        self.pitch = pitch
        self.start = start
        self.end = end
        self.velocity = velocity


#: Two bars of 4/4: a right-hand line over left-hand whole notes.
RIGHT = [Note(72 + i % 3, float(i), float(i) + 1.0) for i in range(8)]
LEFT = [Note(48, 0.0, 4.0), Note(43, 4.0, 8.0)]


def _export(score, path: Path) -> Path:
    """Export without our assertions, to show what music21 does unguarded."""
    score.write("musicxml", fp=str(path))
    return path


def _part_count(path: Path) -> int:
    return len(ET.parse(str(path)).getroot().findall("part"))


def _staff_numbers(path: Path) -> set[str]:
    return {e.text for e in ET.parse(str(path)).getroot().findall(".//staff")}


class TestAC17:
    """`score.musicxml` is exactly one piano part with `<staff>` children."""

    def test_emits_one_part_with_two_staves(self, tmp_path):
        score = build_grand_staff(RIGHT, LEFT, key="C")
        path = write_grand_staff(score, tmp_path / "score.musicxml")

        assert _part_count(path) == 1
        assert _staff_numbers(path) == {"1", "2"}

    def test_the_single_part_is_named_piano(self, tmp_path):
        score = build_grand_staff(RIGHT, LEFT, key="C")
        path = write_grand_staff(score, tmp_path / "score.musicxml")

        root = ET.parse(str(path)).getroot()
        names = [e.text for e in root.findall("part-list/score-part/part-name")]
        assert names == ["Piano"]

    def test_declares_two_staves(self, tmp_path):
        score = build_grand_staff(RIGHT, LEFT, key="C")
        path = write_grand_staff(score, tmp_path / "score.musicxml")

        root = ET.parse(str(path)).getroot()
        assert [e.text for e in root.findall(".//staves")] == ["2"]

    def test_key_time_and_both_clefs_land_in_the_joined_attributes(self, tmp_path):
        score = build_grand_staff(RIGHT, LEFT, key="E-", time_signature=(3, 4))
        path = write_grand_staff(score, tmp_path / "score.musicxml")

        root = ET.parse(str(path)).getroot()
        assert [e.text for e in root.findall(".//key/fifths")] == ["-3"]
        assert root.find(".//time/beats").text == "3"
        assert root.find(".//time/beat-type").text == "4"
        assert sorted(e.text for e in root.findall(".//clef/sign")) == ["F", "G"]


class TestTheJoinIsAsserted:
    """The four ways `joinPartStaffs()` declines to merge without raising.

    Each is verified against music21 10.5's own `joinableGroups()`: every
    one of these is a `continue`, not an exception.
    """

    def _staff(self, cls, *, with_measures=True):
        from music21 import clef, meter, note

        staff = cls()
        staff.partName = "Piano"
        staff.insert(0.0, clef.TrebleClef())
        staff.insert(0.0, meter.TimeSignature("4/4"))
        if with_measures:
            staff.insert(0.0, note.Note("C4", quarterLength=4.0))
            staff = staff.makeNotation()
            staff.partName = "Piano"
        return staff

    def _score(self, staves, *, group=True, insert=True):
        from music21 import layout, stream

        score = stream.Score()
        if insert:
            for staff in staves:
                score.insert(0.0, staff)
        if group:
            score.insert(0.0, layout.StaffGroup(staves, symbol="brace", barTogether=True))
        return score

    def test_a_plain_part_silently_produces_two_parts(self, tmp_path):
        from music21 import stream

        score = self._score([self._staff(stream.PartStaff), self._staff(stream.Part)])

        # Unguarded: a valid file, two separate pianos, nothing raised.
        assert _part_count(_export(score, tmp_path / "unguarded.musicxml")) == 2

        with pytest.raises(StageError, match="not a PartStaff"):
            assert_joinable(score)

    def test_a_missing_staff_group_silently_produces_two_parts(self, tmp_path):
        from music21 import stream

        score = self._score(
            [self._staff(stream.PartStaff), self._staff(stream.PartStaff)], group=False
        )

        assert _part_count(_export(score, tmp_path / "unguarded.musicxml")) == 2

        with pytest.raises(StageError, match="No StaffGroup"):
            assert_joinable(score)

    def test_a_measureless_partstaff_is_rejected(self, tmp_path):
        """`joinableGroups()` skips a group holding a measureless
        `PartStaff`, which is why ADR-006 lists it. Measured against
        music21 10.5, though, this one is *not* currently silent by the
        route we use: `Score.write()` runs `makeNotation()` on its working
        copy first and rescues it, and `makeNotation=False` raises
        outright. So the guard here is pre-emptive rather than
        bug-catching — it fails earlier, with a message naming the staff,
        and keeps the mode closed if the export route ever changes.
        """
        from music21 import stream

        score = self._score(
            [
                self._staff(stream.PartStaff),
                self._staff(stream.PartStaff, with_measures=False),
            ]
        )

        with pytest.raises(StageError, match="no measures"):
            assert_joinable(score)

        # The mode itself: music21 rescues it here rather than emitting a
        # wrong file, which is worth pinning so a regression is visible.
        assert _part_count(_export(score, tmp_path / "unguarded.musicxml")) == 1

    def test_a_staff_missing_from_the_score_loses_its_part_exporter(self, tmp_path):
        """The group names a staff the `Score` never got, so music21 builds
        no `PartExporter` for it: the staff vanishes from the output
        entirely rather than joining."""
        from music21 import layout, stream

        kept = self._staff(stream.PartStaff)
        orphan = self._staff(stream.PartStaff)
        score = stream.Score()
        score.insert(0.0, kept)
        score.insert(0.0, layout.StaffGroup([kept, orphan], symbol="brace"))

        path = _export(score, tmp_path / "unguarded.musicxml")
        assert _staff_numbers(path) == set()  # one lone staff, no <staff> tags

        with pytest.raises(StageError, match="not in the Score"):
            assert_joinable(score)

    def test_overlapping_staff_groups_are_rejected(self):
        from music21 import layout, stream

        staves = [self._staff(stream.PartStaff), self._staff(stream.PartStaff)]
        score = self._score(staves)
        score.insert(0.0, layout.StaffGroup(staves, symbol="bracket"))

        with pytest.raises(StageError, match="exactly 1 StaffGroup"):
            assert_joinable(score)

    def test_a_one_staff_group_is_rejected(self):
        from music21 import stream

        score = self._score([self._staff(stream.PartStaff)])

        with pytest.raises(StageError, match="needs 2"):
            assert_joinable(score)


class TestAssertGrandStaffFile:
    def test_rejects_a_file_with_two_parts(self, tmp_path):
        path = tmp_path / "two.musicxml"
        path.write_text(
            '<?xml version="1.0"?><score-partwise version="4.0">'
            '<part-list><score-part id="P1"><part-name>Piano</part-name></score-part>'
            '<score-part id="P2"><part-name>Piano</part-name></score-part></part-list>'
            '<part id="P1"><measure number="1"/></part>'
            '<part id="P2"><measure number="1"/></part></score-partwise>',
            encoding="utf-8",
        )

        with pytest.raises(StageError, match="AC17"):
            assert_grand_staff(path)

    def test_rejects_a_single_part_with_no_staff_tags(self, tmp_path):
        path = tmp_path / "one.musicxml"
        path.write_text(
            '<?xml version="1.0"?><score-partwise version="4.0">'
            '<part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>'
            '<part id="P1"><measure number="1"/></part></score-partwise>',
            encoding="utf-8",
        )

        with pytest.raises(StageError, match="no <staff> elements"):
            assert_grand_staff(path)

    def test_rejects_a_third_staff(self, tmp_path):
        path = tmp_path / "three.musicxml"
        path.write_text(
            '<?xml version="1.0"?><score-partwise version="4.0">'
            '<part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>'
            '<part id="P1"><measure number="1">'
            "<note><staff>1</staff></note><note><staff>2</staff></note>"
            "<note><staff>3</staff></note></measure></part></score-partwise>",
            encoding="utf-8",
        )

        with pytest.raises(StageError, match="staff numbers"):
            assert_grand_staff(path)

    def test_rejects_unparseable_musicxml(self, tmp_path):
        path = tmp_path / "broken.musicxml"
        path.write_text("<score-partwise>", encoding="utf-8")

        with pytest.raises(StageError, match="not parseable"):
            assert_grand_staff(path)

    def test_accepts_the_real_thing(self, tmp_path):
        score = build_grand_staff(RIGHT, LEFT, key="C")
        path = write_grand_staff(score, tmp_path / "score.musicxml")

        assert_grand_staff(path)  # does not raise


class TestAssembly:
    def test_notes_that_start_and_end_together_become_one_chord(self, tmp_path):
        from music21 import chord

        triad = [Note(60, 0.0, 4.0), Note(64, 0.0, 4.0), Note(67, 0.0, 4.0)]
        score = build_grand_staff(triad, LEFT, key="C")

        right = next(iter(score.parts))
        chords = list(right.recurse().getElementsByClass(chord.Chord))
        assert len(chords) == 1
        assert sorted(p.midi for p in chords[0].pitches) == [60, 64, 67]

    def test_every_pitch_is_deliberately_spelled(self, tmp_path):
        """D6: music21 treats an inferred spelling as replaceable."""
        from music21 import note as m21note

        score = build_grand_staff(RIGHT, LEFT, key="E-")

        pitches = [
            p
            for element in score.recurse().getElementsByClass(m21note.NotRest)
            for p in element.pitches
        ]
        assert pitches
        assert not any(p.spellingIsInferred for p in pitches)

    def test_an_empty_hand_still_gets_a_staff(self, tmp_path):
        """AC9: one silent hand must not collapse the grand staff into a
        single-staff part, which is what a measureless PartStaff does."""
        score = build_grand_staff(RIGHT, [], key="C")
        path = write_grand_staff(score, tmp_path / "score.musicxml")

        assert _part_count(path) == 1
        assert _staff_numbers(path) == {"1", "2"}

    def test_both_hands_empty_raises(self):
        with pytest.raises(StageError, match="No notes"):
            build_grand_staff([], [], key="C")

    def test_barlines_follow_the_time_signature(self, tmp_path):
        score = build_grand_staff(RIGHT, LEFT, key="C", time_signature=(2, 4))
        path = write_grand_staff(score, tmp_path / "score.musicxml")

        root = ET.parse(str(path)).getroot()
        # Eight beats of music in 2/4 is four bars, not two.
        assert len(root.findall("part/measure")) == 4

    def test_write_creates_missing_directories(self, tmp_path):
        score = build_grand_staff(RIGHT, LEFT, key="C")
        path = write_grand_staff(score, tmp_path / "nested" / "deeper" / "score.musicxml")

        assert path.exists()


class TestVoiceNumberingIsValidAndBounded:
    """The bug that made a 1143-note score render as a blank page.

    `makeNotation()` numbers voices from 0 and creates as many as the
    overlaps demand; a real piano cover reached voice 7. MusicXML voice
    numbers are 1-based, so MuseScore dropped every note in voice 0 -- over
    half of them -- and ignored everything past its four-voice-per-staff
    limit. Nothing errored: the file parsed, the measures were present, the
    notes simply were not drawn.

    The synthetic fixtures never had more than three simultaneous notes per
    hand, so they stayed inside valid numbering and every test passed.
    """

    def dense_hand(self, count):
        """A hand with `count` genuinely overlapping notes, which is what
        forces makeNotation to allocate a voice apiece."""
        return [Note(60 + 4 * i, i * 0.25, i * 0.25 + 1.5) for i in range(count)]

    def voices_in(self, score):
        from music21 import stream

        return [v.id for v in score.recurse().getElementsByClass(stream.Voice)]

    def test_no_voice_is_numbered_zero(self):
        score = build_grand_staff(self.dense_hand(6), self.dense_hand(6), key="C")

        assert 0 not in self.voices_in(score)

    def test_voices_start_at_one(self):
        score = build_grand_staff(self.dense_hand(6), self.dense_hand(6), key="C")

        assert min(self.voices_in(score)) == 1

    def test_voices_never_exceed_what_musescore_renders(self):
        score = build_grand_staff(self.dense_hand(8), self.dense_hand(8), key="C")

        assert max(self.voices_in(score)) <= MAX_VOICES_PER_STAFF

    def test_the_exported_musicxml_carries_no_voice_zero(self):
        """Asserted on the exported bytes, not the in-memory stream -- the
        export is where the invalid number actually reached MuseScore."""
        from music21.musicxml.m21ToXml import GeneralObjectExporter

        score = build_grand_staff(self.dense_hand(6), self.dense_hand(6), key="C")
        xml = GeneralObjectExporter().parse(score).decode("utf-8")

        assert "<voice>0</voice>" not in xml
        assert "<voice>1</voice>" in xml

    def test_dense_material_keeps_all_its_notes(self):
        """Overflow voices are folded into the last renderable one rather
        than dropped; silent note loss is the failure T41 was about."""
        from music21.musicxml.m21ToXml import GeneralObjectExporter

        right, left = self.dense_hand(8), self.dense_hand(8)
        score = build_grand_staff(right, left, key="C")
        xml = GeneralObjectExporter().parse(score).decode("utf-8")

        assert xml.count("<pitch>") >= len(right) + len(left)

    def test_a_sparse_hand_still_uses_a_single_voice(self):
        """The fix must not invent voices where none are needed."""
        simple = [Note(60, float(i), float(i) + 1.0) for i in range(4)]

        score = build_grand_staff(simple, simple, key="C")

        assert set(self.voices_in(score)) <= {1}


class TestAccidentals:
    """T80: signs are decided over the whole staff's bar, across voices."""

    def _signs(self, tmp_path, right, pitch_step):
        score = build_grand_staff(right, [Note(48, 0.0, 8.0)], key="C")
        path = write_grand_staff(score, tmp_path / "score.musicxml")

        found = []
        for element in ET.parse(str(path)).getroot().iter("note"):
            if element.findtext("pitch/step") == pitch_step and element.findtext("staff") == "1":
                found.append(element.findtext("accidental"))
        return found

    def test_a_natural_cancels_a_sharp_from_another_voice(self, tmp_path):
        # A held whole note puts the C# and the later C natural in different
        # voices, which is where music21 lost the natural.
        right = [Note(76, 0.0, 4.0), Note(73, 1.0, 2.0), Note(72, 2.0, 3.0)]

        assert self._signs(tmp_path, right, "C") == ["sharp", "natural"]

    def test_a_repeated_sharp_is_printed_once(self, tmp_path):
        right = [Note(78, 0.0, 1.0), Note(78, 1.0, 2.0)]

        assert self._signs(tmp_path, right, "F") == ["sharp", None]

    def test_a_tied_continuation_prints_nothing(self, tmp_path):
        right = [Note(78, 3.0, 5.0), Note(78, 5.0, 6.0)]

        assert self._signs(tmp_path, right, "F") == ["sharp", None, "sharp"]

    def test_a_clash_struck_together_prints_both(self, tmp_path):
        # The E is there so that the spelling reads C sharp, not D flat.
        right = [Note(72, 0.0, 1.0), Note(73, 0.0, 1.0), Note(76, 1.0, 2.0)]

        assert sorted(self._signs(tmp_path, right, "C")) == ["natural", "sharp"]
