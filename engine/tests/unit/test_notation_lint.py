# Copied from piano-transcriber v1 (C:/Users/aaron/Projects/piano-transcriber @ 53bfcc8, tests/unit/test_lint.py).
# Changes: import paths (piano_transcriber -> t2).
"""Tests for deck 3, the structural lint (T52, AC7, AC17, AC20).

The deck's value is that every check reports a *measured number*, so these
tests assert the numbers rather than only the verdicts. A lint that answers
pass/fail cannot show a trend, and a trend is what says whether a change
helped.
"""

from fractions import Fraction

import pytest

from t2.notation.lint import (
    LEGITIMATE_TUPLETS,
    MAX_PLAYABLE_SIMULTANEITY,
    LintFinding,
    LintReport,
    lint_score,
    lint_stream,
)
from t2.util.errors import StageError


def staff(durations, *, pitches=None, per_chord=1):
    """A one-part score whose notes have the given quarter lengths."""
    from music21 import chord, meter, note, stream

    part = stream.Part()
    part.insert(0.0, meter.TimeSignature("4/4"))
    offset = 0.0
    for i, length in enumerate(durations):
        if per_chord > 1:
            base = (pitches or [60])[0] + i
            element = chord.Chord([base + 3 * k for k in range(per_chord)])
        else:
            element = note.Note((pitches or [60 + i % 12])[i % len(pitches or [60])])
        element.quarterLength = length
        part.insert(offset, element)
        offset += length
    score = stream.Score()
    score.insert(0.0, part)
    return score.makeNotation()


class TestEveryCheckReportsANumber:
    """AC20's actual requirement: measured values, not verdicts."""

    def test_all_checks_contribute_a_finding(self):
        report = lint_stream(staff([1.0] * 8))

        names = {f.name for f in report.findings}
        assert names == {
            "shortest_note",
            "spurious_tuplets",
            "notes_per_bar",
            "notes_per_beat",
            "max_simultaneity",
            "staff_parts",
            "redundant_accidentals",
            "missing_accidentals",
        }

    def test_a_passing_check_still_carries_its_value(self):
        """The point of the deck. "Fine" and "fine, and drifting" have to be
        distinguishable."""
        report = lint_stream(staff([1.0] * 8))

        density = next(f for f in report.findings if f.name == "notes_per_bar")
        assert density.ok
        assert density.value > 0

    def test_values_are_addressable_by_name(self):
        report = lint_stream(staff([1.0] * 8))

        assert report.value("notes_per_bar") == pytest.approx(4.0)
        assert report.value("not_a_check") is None

    def test_as_dict_is_flat_for_baselines(self):
        flat = lint_stream(staff([1.0] * 8)).as_dict()

        assert set(flat) == {
            "shortest_note",
            "spurious_tuplets",
            "notes_per_bar",
            "notes_per_beat",
            "max_simultaneity",
            "staff_parts",
            "redundant_accidentals",
            "missing_accidentals",
        }
        assert all(isinstance(v, float) for v in flat.values())

    def test_every_finding_names_its_unit(self):
        for finding in lint_stream(staff([1.0] * 8)).findings:
            assert finding.unit, f"{finding.name} reports a bare number"


class TestShortestNote:
    """AC7's first half."""

    def test_the_shortest_duration_is_measured(self):
        report = lint_stream(staff([1.0, 0.5, 0.25, 1.0]))

        assert report.value("shortest_note") == pytest.approx(0.25)

    def test_it_passes_when_everything_clears_the_grid(self):
        report = lint_stream(staff([1.0, 0.5] * 4), min_duration=0.5)

        assert next(f for f in report.findings if f.name == "shortest_note").ok

    def test_it_fails_when_a_note_is_below_the_grid(self):
        report = lint_stream(staff([1.0, 0.25, 1.0]), min_duration=0.5)

        assert not next(f for f in report.findings if f.name == "shortest_note").ok

    def test_without_a_declared_grid_it_measures_but_does_not_judge(self):
        """Claiming a pass with nothing to compare against would be a false
        assurance."""
        report = lint_stream(staff([1.0, 0.125, 1.0]))

        finding = next(f for f in report.findings if f.name == "shortest_note")
        assert finding.ok
        assert finding.value == pytest.approx(0.125)


class TestSpuriousTuplets:
    """AC7's second half. Not "are there tuplets" -- triplets are correct and
    T39 exists to admit them -- but tuplets at ratios nobody plays."""

    def test_a_triplet_is_legitimate(self):
        third = Fraction(1, 3)
        report = lint_stream(staff([third] * 3 + [1.0] * 3))

        assert report.value("spurious_tuplets") == 0.0

    def test_the_legitimate_set_covers_the_ordinary_ratios(self):
        assert {3, 5, 6, 7} <= set(LEGITIMATE_TUPLETS)
        assert 12 not in LEGITIMATE_TUPLETS
        assert 24 not in LEGITIMATE_TUPLETS

    def test_a_clean_score_reports_zero(self):
        report = lint_stream(staff([1.0] * 8))

        assert report.value("spurious_tuplets") == 0.0


class TestDensityAndSimultaneity:
    def test_notes_per_bar_uses_the_median(self):
        """Median so one busy bar cannot make a sparse piece read as dense."""
        report = lint_stream(staff([1.0] * 16))

        assert report.value("notes_per_bar") == pytest.approx(4.0)

    def test_simultaneity_counts_notes_in_one_hand(self):
        report = lint_stream(staff([1.0] * 4, pitches=[60], per_chord=4))

        assert report.value("max_simultaneity") == pytest.approx(4.0)

    def test_an_unplayable_chord_fails(self):
        report = lint_stream(
            staff([1.0] * 4, pitches=[48], per_chord=MAX_PLAYABLE_SIMULTANEITY + 2)
        )

        finding = next(f for f in report.findings if f.name == "max_simultaneity")
        assert not finding.ok
        assert finding.value >= MAX_PLAYABLE_SIMULTANEITY + 2

    def test_a_playable_chord_passes(self):
        report = lint_stream(staff([1.0] * 4, pitches=[48], per_chord=3))

        assert next(f for f in report.findings if f.name == "max_simultaneity").ok


class TestGrandStaffCount:
    """AC17, promoted out of T37 into a measurement.

    The first implementation counted `score.parts` and reported all three real
    scores as a failed join when their files were correct: a grand staff is
    one `<score-part>` with `<staves>2</staves>`, which music21 re-parses into
    two `PartStaff` objects. A lint that false-positives is worse than none.
    """

    def grand_staff(self):
        from t2.notation.musicxml import build_grand_staff

        right = [_Note(72, i, i + 1) for i in range(4)]
        left = [_Note(48, 0, 4)]
        return build_grand_staff(right, left, key="C")

    def test_a_joined_grand_staff_counts_as_one_part(self):
        report = lint_stream(self.grand_staff())

        assert report.value("staff_parts") == pytest.approx(1.0)

    def test_a_joined_grand_staff_passes(self):
        report = lint_stream(self.grand_staff())

        assert next(f for f in report.findings if f.name == "staff_parts").ok

    def test_two_separate_parts_fail(self):
        from music21 import stream

        score = stream.Score()
        for _ in range(2):
            part = stream.Part()
            part.append(_m21_note())
            score.insert(0.0, part)

        report = lint_stream(score.makeNotation())

        assert report.value("staff_parts") == pytest.approx(2.0)
        assert not next(f for f in report.findings if f.name == "staff_parts").ok


class TestReportAggregates:
    def test_ok_is_true_only_when_every_check_passes(self):
        clean = LintReport([LintFinding("a", 1.0, "x", True)])
        dirty = LintReport([LintFinding("a", 1.0, "x", True), LintFinding("b", 2.0, "x", False)])

        assert clean.ok
        assert not dirty.ok

    def test_failures_lists_only_the_failing_checks(self):
        report = LintReport([LintFinding("a", 1.0, "x", True), LintFinding("b", 2.0, "x", False)])

        assert [f.name for f in report.failures()] == ["b"]

    def test_a_finding_renders_its_value(self):
        assert "3" in str(LintFinding("notes_per_bar", 3.0, "notes/bar", True))


class TestFileEntryPoint:
    def test_an_unparseable_file_raises_a_stage_error(self, tmp_path):
        bad = tmp_path / "not-a-score.musicxml"
        bad.write_text("this is not MusicXML", encoding="utf-8")

        with pytest.raises(StageError):
            lint_score(bad)

    def test_the_source_name_is_carried_into_the_findings(self, tmp_path):
        from t2.notation.musicxml import build_grand_staff, write_grand_staff

        path = tmp_path / "score.musicxml"
        score = build_grand_staff([_Note(72, 0, 1)], [_Note(48, 0, 1)], key="C")
        write_grand_staff(score, path)

        report = lint_score(path)

        assert all("score.musicxml" in f.detail for f in report.findings)


class _Note:
    """Minimal quantized-note stand-in, positioned in beats."""

    def __init__(self, pitch, start, end, velocity=80):
        self.pitch = pitch
        self.start = start
        self.end = end
        self.velocity = velocity


def _m21_note():
    from music21 import note

    n = note.Note(60)
    n.quarterLength = 4.0
    return n


def tied_staff(fragments, *, pitch=60):
    """A one-part score holding a single note engraved as tied fragments."""
    from music21 import meter, note, stream, tie

    part = stream.Part()
    part.insert(0.0, meter.TimeSignature("4/4"))
    offset = 0.0
    for index, length in enumerate(fragments):
        element = note.Note(pitch)
        element.quarterLength = length
        if len(fragments) > 1:
            if index == 0:
                element.tie = tie.Tie("start")
            elif index == len(fragments) - 1:
                element.tie = tie.Tie("stop")
            else:
                element.tie = tie.Tie("continue")
        part.insert(offset, element)
        offset += length
    score = stream.Score()
    score.insert(0.0, part)
    return score


class TestShortestNoteMeasuresSoundingDuration:
    """A note tied across a boundary is engraved as several components and
    played as one. Measuring the components reported a violation on real
    material where music21 split a triplet eighth into two tied
    sixteenth-triplets -- every component read 1/6 under a 1/3 grid while
    the note itself was 1/3."""

    def test_a_tie_chain_is_measured_as_its_total(self):
        report = lint_stream(tied_staff([Fraction(1, 6), Fraction(1, 6)]), min_duration=1 / 3)

        finding = next(f for f in report.findings if f.name == "shortest_note")
        assert finding.value == pytest.approx(1 / 3)
        assert finding.ok

    def test_the_first_component_of_a_tie_is_not_reported_on_its_own(self):
        """`start` is a fragment exactly as `continue` and `stop` are, and it
        is the one that used to get measured."""
        report = lint_stream(
            tied_staff([Fraction(1, 6), Fraction(1, 6), Fraction(1, 3)]), min_duration=1 / 3
        )

        finding = next(f for f in report.findings if f.name == "shortest_note")
        assert finding.value == pytest.approx(2 / 3)

    def test_an_untied_note_below_the_grid_is_still_caught(self):
        """The check has to stay able to fail, or collapsing tie chains has
        bought a clean number by measuring nothing."""
        report = lint_stream(staff([Fraction(1, 6), 1.0, 1.0]), min_duration=1 / 3)

        finding = next(f for f in report.findings if f.name == "shortest_note")
        assert finding.value == pytest.approx(1 / 6)
        assert not finding.ok

    def test_a_short_untied_note_beside_a_tie_chain_still_fails(self):
        from music21 import note

        score = tied_staff([Fraction(1, 6), Fraction(1, 6)])
        stray = note.Note(72)
        stray.quarterLength = Fraction(1, 8)
        assert stray.tie is None or stray.tie.type != "start"
        score.parts[0].insert(3.0, stray)

        report = lint_stream(score, min_duration=1 / 3)

        finding = next(f for f in report.findings if f.name == "shortest_note")
        assert finding.value == pytest.approx(1 / 8)
        assert not finding.ok

    def test_the_collapsed_chain_count_is_reported(self):
        """The adjustment is visible in the detail rather than silently
        improving the number."""
        report = lint_stream(tied_staff([Fraction(1, 6), Fraction(1, 6)]), min_duration=1 / 3)

        finding = next(f for f in report.findings if f.name == "shortest_note")
        assert "1 tie chain" in finding.detail

    def test_an_unterminated_chain_is_still_counted(self):
        """music21 leaves a dangling `start` when it cannot match a chain
        across a voice boundary -- which is exactly what it did on the real
        score that prompted this. Dropping it would lose a real note."""
        from music21 import meter, note, stream, tie

        part = stream.Part()
        part.insert(0.0, meter.TimeSignature("4/4"))
        dangling = note.Note(60)
        dangling.quarterLength = Fraction(1, 6)
        dangling.tie = tie.Tie("start")
        part.insert(0.0, dangling)
        score = stream.Score()
        score.insert(0.0, part)

        report = lint_stream(score, min_duration=1 / 3)

        finding = next(f for f in report.findings if f.name == "shortest_note")
        assert finding.value == pytest.approx(1 / 6)
        assert not finding.ok, "a dangling start is a real note, not a fragment to ignore"

    def test_two_chains_on_different_pitches_do_not_merge(self):
        from music21 import meter, note, stream, tie

        part = stream.Part()
        part.insert(0.0, meter.TimeSignature("4/4"))
        for offset, pitch in ((0.0, 60), (0.0, 67)):
            for index, length in enumerate((Fraction(1, 6), Fraction(1, 6))):
                element = note.Note(pitch)
                element.quarterLength = length
                element.tie = tie.Tie("start" if index == 0 else "stop")
                part.insert(offset + index * float(length), element)
        score = stream.Score()
        score.insert(0.0, part)

        report = lint_stream(score, min_duration=1 / 3)

        finding = next(f for f in report.findings if f.name == "shortest_note")
        assert finding.value == pytest.approx(1 / 3), "each chain totals 1/3, not 2/3 merged"


class TestDensityInBeatSpace:
    """`notes_per_bar` divides by a bar length the tool infers, and
    `meter.exact` is correct on 45.9% of the reference corpus -- a 2/4
    reading of 4/4 halves every bar and halves the metric with it. T61
    budgets against beats instead, which the quantization grid is already
    expressed in."""

    def test_eight_quarter_notes_are_one_note_per_beat(self):
        report = lint_stream(staff([1.0] * 8))

        assert report.value("notes_per_beat") == pytest.approx(1.0)

    def test_halving_the_note_values_doubles_the_density(self):
        assert lint_stream(staff([0.5] * 16)).value("notes_per_beat") == pytest.approx(2.0)

    def test_the_meter_does_not_move_it(self):
        """The whole reason it exists: same notes, different barring, same
        number. `notes_per_bar` cannot say that."""
        from music21 import meter as m21meter

        two_four = staff([1.0] * 8)
        for part in two_four.parts:
            part.insert(0.0, m21meter.TimeSignature("2/4"))

        assert lint_stream(two_four).value("notes_per_beat") == pytest.approx(
            lint_stream(staff([1.0] * 8)).value("notes_per_beat")
        )

    def test_an_empty_score_is_zero_rather_than_a_division_error(self):
        assert lint_stream(staff([])).value("notes_per_beat") == 0.0


def signed_score(*bars, sharps=0):
    """One staff of 4/4 bars. A note is `(name, sign_printed)` or
    `(name, sign_printed, tie_type)`, one quarter long."""
    from music21 import key, meter, note, stream

    part = stream.Part()
    for number, bar in enumerate(bars, start=1):
        measure = stream.Measure(number=number)
        if number == 1:
            measure.insert(0.0, key.KeySignature(sharps))
            measure.insert(0.0, meter.TimeSignature("4/4"))
        for name, printed, *tie_type in bar:
            element = note.Note(name, quarterLength=1.0)
            if element.pitch.accidental is not None:
                element.pitch.accidental.displayStatus = printed
            if tie_type:
                from music21 import tie

                element.tie = tie.Tie(tie_type[0])
            measure.append(element)
        part.append(measure)
    score = stream.Score()
    score.insert(0.0, part)
    return score


def accidentals(score) -> tuple[float, float]:
    report = lint_stream(score)
    return report.value("redundant_accidentals"), report.value("missing_accidentals")


class TestAccidentals:
    """T80. Every answer here is countable by eye."""

    def test_a_restatement_within_the_bar_is_redundant(self):
        assert accidentals(signed_score([("F#4", True), ("F#4", True)])) == (1, 0)

    def test_restating_the_key_signature_is_redundant(self):
        assert accidentals(signed_score([("F#4", True)], sharps=1)) == (1, 0)

    def test_an_unprinted_change_is_missing(self):
        assert accidentals(signed_score([("F#4", True), ("Fn4", False)])) == (0, 1)

    def test_an_accidental_binds_one_octave_only(self):
        assert accidentals(signed_score([("F#4", True), ("F#5", False)])) == (0, 1)

    def test_the_barline_cancels_so_the_sign_is_needed_again(self):
        assert accidentals(signed_score([("F#4", True)], [("F#4", False)])) == (0, 1)

    def test_a_cancellation_in_the_following_bar_is_courtesy_once(self):
        bars = [("F#4", True)], [("Fn4", True), ("Fn4", True)]

        assert accidentals(signed_score(*bars)) == (1, 0)

    def test_a_tie_across_the_barline_may_stay_silent_or_restate(self):
        for restated in (False, True):
            bars = [("F#4", True, "start")], [("F#4", restated, "stop"), ("F#4", True)]

            assert accidentals(signed_score(*bars)) == (0, 0)

    def test_a_tie_inside_the_bar_must_not_reprint(self):
        bar = [("F#4", True, "start"), ("F#4", True, "stop")]

        assert accidentals(signed_score(bar)) == (1, 0)
