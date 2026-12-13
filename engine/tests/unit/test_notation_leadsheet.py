# Copied from piano-transcriber v1 (C:/Users/aaron/Projects/piano-transcriber @ 53bfcc8, tests/unit/test_leadsheet.py).
# Changes: import paths (piano_transcriber -> t2).
"""Tests for lead sheet construction (T21, AC4).

Real music21 throughout; only `render()` (the MuseScore subprocess) is
stubbed. The chord-symbol tests matter most: music21's parser fails
*silently* on our chord spelling, so these pin the exact misparse.
"""

from pathlib import Path

import numpy as np
import pytest

from t2.detect.chords_chordino import ChordSegment
from t2.detect.key import KeyResult
from t2.notation import leadsheet as leadsheet_module
from t2.notation.leadsheet import (
    LyricLine,
    Lyrics,
    _distribute_lyrics,
    build_leadsheet,
    chord_figure,
    music21_root,
)
from t2.notation.melody import MelodyNote
from t2.util.errors import StageError

BEATS = np.arange(0.0, 16.0, 0.5)  # 120 bpm, 32 beats


def melody_note(pitch, start, end):
    return MelodyNote(start=start, end=end, pitch=pitch, confidence=1.0)


def chord(root, quality, start, end):
    return ChordSegment(
        start=start, end=end, root=root, quality=quality, confidence=1.0, source="test"
    )


def stub_render(monkeypatch):
    def fake(source, dest, **kwargs):
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"fake pdf")
        return dest

    monkeypatch.setattr(leadsheet_module, "render", fake)


class TestChordSpelling:
    """music21's ChordSymbol wants "B-", not "Bb". Getting this wrong is not
    a clean failure, which is what makes it dangerous."""

    def test_flat_root_is_converted(self):
        assert music21_root("Bb") == "B-"
        assert music21_root("Eb") == "E-"

    def test_sharp_and_natural_roots_are_untouched(self):
        assert music21_root("C#") == "C#"
        assert music21_root("F") == "F"

    def test_a_b_inside_a_suffix_is_not_rewritten(self):
        """`m7b5` means flat five. Rewriting that `b` would change the
        chord, so only the root is ever converted."""
        assert chord_figure(chord("Bb", "hdim7", 0.0, 1.0)) == "B-m7b5"

    def test_bb7_would_silently_misparse_without_conversion(self):
        """The exact defect this conversion exists for: music21 reads the
        raw "Bb7" as B major 7 -- a semitone off, wrong key -- and raises
        nothing at all."""
        from music21 import harmony

        misparsed = harmony.ChordSymbol("Bb7")
        assert misparsed.root().name == "B"
        assert [p.name for p in misparsed.pitches] == ["B", "D#", "F#", "A"]

        correct = harmony.ChordSymbol(chord_figure(chord("Bb", "dom7", 0.0, 1.0)))
        assert correct.root().name == "B-"
        assert [p.name for p in correct.pitches] == ["B-", "D", "F", "A-"]

    @pytest.mark.parametrize(
        "root,quality,expected",
        [
            ("Bb", "maj", "B-"),
            ("Bb", "maj7", "B-maj7"),
            ("Eb", "maj", "E-"),
            ("C", "min7", "Cm7"),
            ("F", "aug", "Faug"),
            ("G", "min", "Gm"),
        ],
    )
    def test_real_symbols_from_the_test_track_all_parse(self, root, quality, expected):
        from music21 import harmony

        figure = chord_figure(chord(root, quality, 0.0, 1.0))
        assert figure == expected
        assert harmony.ChordSymbol(figure) is not None


class TestBuildLeadsheet:
    def test_writes_musicxml_and_pdf(self, tmp_path, monkeypatch):
        stub_render(monkeypatch)

        musicxml_path, pdf_path = build_leadsheet(
            [melody_note(72, 0.0, 1.0), melody_note(74, 1.0, 2.0)],
            [chord("Bb", "maj", 0.0, 2.0)],
            BEATS,
            key="B-",
            output_dir=tmp_path,
        )

        assert musicxml_path == tmp_path / "lead-sheet.musicxml"
        assert pdf_path == tmp_path / "lead-sheet.pdf"
        assert musicxml_path.exists() and pdf_path.exists()

    def test_ac4_output_has_both_a_melody_staff_and_chord_symbols(self, tmp_path, monkeypatch):
        stub_render(monkeypatch)

        musicxml_path, _ = build_leadsheet(
            [melody_note(72, 0.0, 1.0), melody_note(74, 1.0, 2.0)],
            [chord("Bb", "maj", 0.0, 1.0), chord("Eb", "maj7", 1.0, 2.0)],
            BEATS,
            key="B-",
            output_dir=tmp_path,
        )

        from music21 import converter, harmony, note

        parsed = converter.parse(str(musicxml_path))
        assert len(list(parsed.recurse().getElementsByClass(note.Note))) >= 2
        symbols = list(parsed.recurse().getElementsByClass(harmony.ChordSymbol))
        assert len(symbols) >= 2

    def test_ac11_melody_is_respelled_for_the_key(self, tmp_path, monkeypatch):
        stub_render(monkeypatch)

        musicxml_path, _ = build_leadsheet(
            [melody_note(63, 0.0, 1.0)],  # D#/E-
            [chord("Bb", "maj", 0.0, 1.0)],
            BEATS,
            key="E-",
            output_dir=tmp_path,
        )

        from music21 import converter, note

        parsed = converter.parse(str(musicxml_path))
        [first] = list(parsed.recurse().getElementsByClass(note.Note))[:1]
        assert first.pitch.name == "E-"

    def test_ac7_no_tuplets_are_invented(self, tmp_path, monkeypatch):
        """Every offset and duration comes from the snapped beat grid, so
        nothing should require a triplet to engrave."""
        stub_render(monkeypatch)

        melody = [melody_note(72, i * 0.5, i * 0.5 + 0.5) for i in range(8)]
        musicxml_path, _ = build_leadsheet(
            melody, [chord("F", "maj", 0.0, 4.0)], BEATS, key="F", output_dir=tmp_path
        )

        from music21 import converter, note

        parsed = converter.parse(str(musicxml_path))
        for element in parsed.recurse().getElementsByClass(note.GeneralNote):
            assert not element.duration.tuplets

    def test_a_theoretical_key_is_normalized(self, tmp_path, monkeypatch):
        """A# major (10 sharps) must not put double sharps on a lead sheet
        any more than on a score."""
        stub_render(monkeypatch)

        musicxml_path, _ = build_leadsheet(
            [melody_note(70, 0.0, 1.0)],
            [chord("Bb", "maj", 0.0, 1.0)],
            BEATS,
            key=KeyResult(tonic="A#", mode="major", confidence=0.7),
            output_dir=tmp_path,
        )

        from music21 import converter, note

        parsed = converter.parse(str(musicxml_path))
        for element in parsed.recurse().getElementsByClass(note.Note):
            assert "##" not in element.pitch.name

    def test_an_unparseable_symbol_is_skipped_not_fatal(self, tmp_path, monkeypatch):
        """One bad chord should cost that chord, not the lead sheet."""
        stub_render(monkeypatch)

        musicxml_path, _ = build_leadsheet(
            [melody_note(72, 0.0, 1.0)],
            [chord("H", "wat", 0.0, 1.0), chord("F", "maj", 1.0, 2.0)],
            BEATS,
            key="F",
            output_dir=tmp_path,
        )

        assert musicxml_path.exists()

    def test_empty_melody_raises(self, tmp_path, monkeypatch):
        stub_render(monkeypatch)

        with pytest.raises(StageError, match="No melody"):
            build_leadsheet([], [chord("F", "maj", 0.0, 1.0)], BEATS, key="F", output_dir=tmp_path)

    def test_unknown_simplify_raises(self, tmp_path, monkeypatch):
        stub_render(monkeypatch)

        with pytest.raises(StageError, match="simplify"):
            build_leadsheet(
                [melody_note(72, 0.0, 1.0)],
                [],
                BEATS,
                key="F",
                output_dir=tmp_path,
                simplify=9,
            )

    def test_no_chords_still_produces_a_melody_staff(self, tmp_path, monkeypatch):
        stub_render(monkeypatch)

        musicxml_path, _ = build_leadsheet(
            [melody_note(72, 0.0, 1.0)], [], BEATS, key="F", output_dir=tmp_path
        )

        from music21 import converter, note

        parsed = converter.parse(str(musicxml_path))
        assert list(parsed.recurse().getElementsByClass(note.Note))

    def test_title_is_written_into_the_metadata(self, tmp_path, monkeypatch):
        stub_render(monkeypatch)

        musicxml_path, _ = build_leadsheet(
            [melody_note(72, 0.0, 1.0)],
            [],
            BEATS,
            key="F",
            output_dir=tmp_path,
            title="The Gambler",
        )

        assert "The Gambler" in musicxml_path.read_text(encoding="utf-8")


class TestDistributeLyrics:
    # A simple 1-second-per-beat grid, distinct from the file's BEATS
    # (0.5s/beat) -- keeps grid positions numerically equal to seconds so
    # test times are easy to read.
    ONE_SECOND_BEATS = np.arange(0.0, 10.0, 1.0)

    def test_one_word_per_note_starting_at_the_lines_position(self):
        positions = np.array([0.0, 1.0, 2.0, 3.0])
        lines = [LyricLine(time=0.0, text="hello there friend")]
        result = _distribute_lyrics(positions, lines, self.ONE_SECOND_BEATS, step=1.0)
        assert result == {0: "hello", 1: "there", 2: "friend"}

    def test_a_line_starting_mid_stream_finds_its_note(self):
        positions = np.array([0.0, 1.0, 2.0, 3.0])
        lines = [LyricLine(time=2.0, text="third fourth")]
        result = _distribute_lyrics(positions, lines, self.ONE_SECOND_BEATS, step=1.0)
        assert result == {2: "third", 3: "fourth"}

    def test_words_do_not_bleed_into_the_next_lines_notes(self):
        positions = np.array([0.0, 1.0, 2.0, 3.0])
        lines = [
            LyricLine(time=0.0, text="one two three four five"),
            LyricLine(time=2.0, text="second line"),
        ]
        result = _distribute_lyrics(positions, lines, self.ONE_SECOND_BEATS, step=1.0)
        # "three four five" never get placed -- they'd land at/after the
        # second line's start.
        assert result == {0: "one", 1: "two", 2: "second", 3: "line"}

    def test_lines_out_of_time_order_are_sorted_first(self):
        positions = np.array([0.0, 1.0, 2.0, 3.0])
        lines = [
            LyricLine(time=2.0, text="second"),
            LyricLine(time=0.0, text="first"),
        ]
        result = _distribute_lyrics(positions, lines, self.ONE_SECOND_BEATS, step=1.0)
        assert result[0] == "first"
        assert result[2] == "second"

    def test_a_line_past_the_last_note_places_nothing(self):
        positions = np.array([0.0, 1.0])
        lines = [LyricLine(time=10.0, text="too late")]
        assert _distribute_lyrics(positions, lines, self.ONE_SECOND_BEATS, step=1.0) == {}

    def test_no_lines_returns_empty(self):
        positions = np.array([0.0, 1.0])
        assert _distribute_lyrics(positions, [], self.ONE_SECOND_BEATS, step=1.0) == {}

    def test_empty_line_text_places_nothing_for_that_line(self):
        positions = np.array([0.0, 1.0])
        lines = [LyricLine(time=0.0, text="")]
        assert _distribute_lyrics(positions, lines, self.ONE_SECOND_BEATS, step=1.0) == {}


class TestBuildLeadsheetLyrics:
    def test_lyrics_appear_on_the_musicxml_notes(self, tmp_path, monkeypatch):
        stub_render(monkeypatch)
        lyrics = Lyrics(
            lines=[LyricLine(time=0.0, text="hello world")], plain="hello world", synced=True
        )

        musicxml_path, _ = build_leadsheet(
            [melody_note(72, 0.0, 0.5), melody_note(74, 0.5, 1.0)],
            [chord("F", "maj", 0.0, 1.0)],
            BEATS,
            key="F",
            output_dir=tmp_path,
            lyrics=lyrics,
        )

        from music21 import converter, note

        parsed = converter.parse(str(musicxml_path))
        notes = list(parsed.recurse().getElementsByClass(note.Note))
        assert [n.lyric for n in notes] == ["hello", "world"]

    def test_unsynced_lyrics_are_not_placed(self, tmp_path, monkeypatch):
        """No per-line timing exists for unsynced lyrics, so nothing is
        placed rather than guessed at (AC4: "where available")."""
        stub_render(monkeypatch)
        lyrics = Lyrics(lines=[], plain="some unsynced text", synced=False)

        musicxml_path, _ = build_leadsheet(
            [melody_note(72, 0.0, 1.0)],
            [chord("F", "maj", 0.0, 1.0)],
            BEATS,
            key="F",
            output_dir=tmp_path,
            lyrics=lyrics,
        )

        from music21 import converter, note

        parsed = converter.parse(str(musicxml_path))
        [n] = list(parsed.recurse().getElementsByClass(note.Note))
        assert n.lyric is None

    def test_no_lyrics_argument_still_builds_normally(self, tmp_path, monkeypatch):
        stub_render(monkeypatch)

        musicxml_path, _ = build_leadsheet(
            [melody_note(72, 0.0, 1.0)],
            [chord("F", "maj", 0.0, 1.0)],
            BEATS,
            key="F",
            output_dir=tmp_path,
        )

        assert musicxml_path.exists()
