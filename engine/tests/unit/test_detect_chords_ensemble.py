# Copied from piano-transcriber v1 (C:/Users/aaron/Projects/piano-transcriber @ bc9f954, tests/unit/test_chords_ensemble.py).
# Changes: import paths (piano_transcriber.analysis -> t2.detect, util.errors -> t2.util.errors).
"""Tests for the chord ensemble layer (T10)."""

import numpy as np
import pytest

from t2.detect import chords as chords_module
from t2.detect.chords import (
    UNCHECKED_CONFIDENCE,
    agreement_score,
    cross_check,
    detect_chords,
)
from t2.detect.chords_chordino import ChordSegment
from t2.util.errors import StageError

SR = 22050


def seg(start, end, root, quality, *, confidence=1.0, source="chordino") -> ChordSegment:
    return ChordSegment(
        start=start,
        end=end,
        root=root,
        quality=quality,
        confidence=confidence,
        source=source,
    )


@pytest.fixture
def audio():
    return np.zeros(SR, dtype=np.float32)


def patch_recognizers(monkeypatch, *, chordino, chroma):
    """Replace both recognizers with canned results or a raising stand-in."""

    def make(result):
        if isinstance(result, Exception):

            def raise_it(*args, **kwargs):
                raise result

            return raise_it
        return lambda *args, **kwargs: list(result)

    monkeypatch.setattr(chords_module, "detect_chords_chordino", make(chordino))

    # T42 replaced `detect_chords_chroma` with `chroma_evidence` +
    # `decode_evidence` behind `_run_chroma`, which returns (labels,
    # evidence). These orchestration tests only care about the labels, so
    # they hand back evidence=None and exercise cross_check's decoded-label
    # path; the evidence path is covered against real evidence elsewhere.
    if isinstance(chroma, Exception):
        # _run_chroma catches StageError/ImportError itself and degrades to
        # "no chroma opinion", so model the degraded return rather than
        # letting the exception escape it.
        def fake_run_chroma(audio, sr, beats):
            return [], None
    else:

        def fake_run_chroma(audio, sr, beats):
            return list(chroma), None

    monkeypatch.setattr(chords_module, "_run_chroma", fake_run_chroma)


class TestAgreementScore:
    def test_identical_chords_agree_fully(self):
        assert agreement_score(seg(0, 1, "C", "maj"), seg(0, 1, "C", "maj")) == 1.0

    def test_enharmonic_spellings_agree(self):
        """Chordino writes Bb where the chroma recognizer writes A#."""
        assert agreement_score(seg(0, 1, "Bb", "maj"), seg(0, 1, "A#", "maj")) == 1.0

    def test_same_root_different_quality_gets_partial_credit(self):
        score = agreement_score(seg(0, 1, "C", "maj"), seg(0, 1, "C", "maj7"))
        assert 0.0 < score < 1.0

    def test_roots_sharing_no_pitch_classes_do_not_agree(self):
        """A tritone apart shares nothing: {C,E,G} vs {F#,A#,C#}."""
        assert agreement_score(seg(0, 1, "C", "maj"), seg(0, 1, "F#", "maj")) == 0.0

    def test_different_roots_sharing_a_note_get_partial_credit(self):
        """C major and F major share C, so this is 2*1/(3+3), not zero.

        Graded on purpose (T42, D5): the old three-valued score collapsed
        every wrong root to the floor, which is what let the low-confidence
        flag saturate.
        """
        assert agreement_score(seg(0, 1, "C", "maj"), seg(0, 1, "F", "maj")) == pytest.approx(1 / 3)

    def test_missing_counterpart_does_not_agree(self):
        assert agreement_score(seg(0, 1, "C", "maj"), None) == 0.0
        assert agreement_score(None, None) == 0.0

    def test_unparseable_root_does_not_crash(self):
        assert agreement_score(seg(0, 1, "H", "maj"), seg(0, 1, "C", "maj")) == 0.0


class TestCrossCheck:
    def test_agreeing_recognizers_yield_high_confidence(self):
        primary = [seg(0.0, 2.0, "C", "maj")]
        secondary = [seg(0.0, 2.0, "C", "maj", source="chroma")]

        checked = cross_check(primary, secondary)

        assert checked[0].confidence == pytest.approx(1.0)

    def test_disagreeing_recognizers_yield_low_confidence(self):
        """AC: a segment the two recognizers disagree on is downgraded so
        REPORT.md can flag it."""
        primary = [seg(0.0, 2.0, "C", "maj")]
        secondary = [seg(0.0, 2.0, "F", "min", source="chroma")]

        checked = cross_check(primary, secondary)

        # Graded, not binary: a different root *and* quality still scores 1/3
        # rather than 0, which is what keeps the flag from saturating (D5).
        assert checked[0].confidence == pytest.approx(1 / 3)

    def test_labels_are_never_changed_by_the_cross_check(self):
        primary = [seg(0.0, 2.0, "C", "maj")]
        secondary = [seg(0.0, 2.0, "F", "min", source="chroma")]

        checked = cross_check(primary, secondary)

        assert (checked[0].root, checked[0].quality) == ("C", "maj")
        assert (checked[0].start, checked[0].end) == (0.0, 2.0)

    def test_partial_overlap_lands_between_agreement_and_disagreement(self):
        """Second half disagrees: confidence drops but not to the floor."""
        primary = [seg(0.0, 2.0, "C", "maj")]
        secondary = [
            seg(0.0, 1.0, "C", "maj", source="chroma"),
            seg(1.0, 2.0, "G", "maj", source="chroma"),
        ]

        checked = cross_check(primary, secondary)

        assert 0.0 < checked[0].confidence < 1.0

    def test_quality_only_disagreement_is_punished_less_than_root(self):
        primary = [seg(0.0, 2.0, "C", "maj")]
        quality_diff = cross_check(primary, [seg(0.0, 2.0, "C", "maj7", source="chroma")])
        root_diff = cross_check(primary, [seg(0.0, 2.0, "F", "maj", source="chroma")])

        assert quality_diff[0].confidence > root_diff[0].confidence

    def test_gaps_in_the_secondary_do_not_count_as_disagreement(self):
        """A segment the secondary has no opinion on keeps its own confidence.

        This reverses the pre-T42 behaviour, deliberately. Scoring "no second
        opinion" as total disagreement is half of what made the low-confidence
        flag saturate at 96.9% of segments on real material (D5, ADR-007):
        the chroma recognizer is routinely silent over stretches the primary
        is perfectly sure about, and silence is not dissent.
        """
        primary = [seg(0.0, 2.0, "C", "maj")]

        checked = cross_check(primary, [seg(5.0, 6.0, "C", "maj", source="chroma")])

        assert checked[0].confidence == pytest.approx(primary[0].confidence)

    def test_marks_output_as_ensemble_sourced(self):
        checked = cross_check(
            [seg(0.0, 2.0, "C", "maj")],
            [seg(0.0, 2.0, "C", "maj", source="chroma")],
        )

        assert checked[0].source == "ensemble"

    def test_primary_uncertainty_is_carried_through(self):
        """An agreed-on chord the primary was already unsure of stays unsure."""
        primary = [seg(0.0, 2.0, "C", "maj", confidence=0.4, source="chroma")]
        secondary = [seg(0.0, 2.0, "C", "maj", source="chordino")]

        checked = cross_check(primary, secondary)

        assert checked[0].confidence == pytest.approx(0.4)

    def test_empty_secondary_passes_primary_through_untouched(self):
        primary = [seg(0.0, 2.0, "C", "maj")]
        assert cross_check(primary, []) == primary

    def test_zero_length_segment_does_not_divide_by_zero(self):
        checked = cross_check(
            [seg(1.0, 1.0, "C", "maj")],
            [seg(0.0, 2.0, "C", "maj", source="chroma")],
        )

        assert len(checked) == 1
        assert 0.0 <= checked[0].confidence <= 1.0


class TestDetectChords:
    def test_rejects_an_unknown_preference(self, audio):
        with pytest.raises(ValueError):
            detect_chords(audio, SR, prefer="nonesuch")

    def test_chordino_labels_win_by_default(self, monkeypatch, audio):
        patch_recognizers(
            monkeypatch,
            chordino=[seg(0.0, 2.0, "C", "maj")],
            chroma=[seg(0.0, 2.0, "A", "min", source="chroma")],
        )

        segments = detect_chords(audio, SR)

        assert (segments[0].root, segments[0].quality) == ("C", "maj")
        assert segments[0].source == "ensemble"

    def test_prefer_chroma_flips_which_labels_win(self, monkeypatch, audio):
        patch_recognizers(
            monkeypatch,
            chordino=[seg(0.0, 2.0, "C", "maj")],
            chroma=[seg(0.0, 2.0, "A", "min", source="chroma")],
        )

        segments = detect_chords(audio, SR, prefer="chroma")

        assert (segments[0].root, segments[0].quality) == ("A", "min")

    def test_chroma_alone_is_usable_when_chordino_is_absent(self, monkeypatch, audio):
        """AC: a missing Vamp plugin costs accuracy, not the chord chart."""
        patch_recognizers(
            monkeypatch,
            chordino=StageError("chords_chordino", "vamp module not importable"),
            chroma=[seg(0.0, 2.0, "C", "maj", confidence=0.9, source="chroma")],
        )

        segments = detect_chords(audio, SR)

        assert [(s.root, s.quality) for s in segments] == [("C", "maj")]
        # Labels survive; the confidence does not pretend to have been
        # verified, because nothing was there to verify it (T42).
        assert segments[0].source == "chroma-unchecked"
        assert segments[0].confidence == pytest.approx(UNCHECKED_CONFIDENCE)

    def test_chordino_alone_is_usable_when_chroma_fails(self, monkeypatch, audio):
        patch_recognizers(
            monkeypatch,
            chordino=[seg(0.0, 2.0, "C", "maj")],
            chroma=StageError("chords_chroma", "empty audio"),
        )

        segments = detect_chords(audio, SR)

        assert segments[0].source == "chordino-unchecked"

    def test_missing_librosa_is_survivable(self, monkeypatch, audio):
        patch_recognizers(
            monkeypatch,
            chordino=[seg(0.0, 2.0, "C", "maj")],
            chroma=ImportError("No module named 'librosa'"),
        )

        assert detect_chords(audio, SR)[0].source == "chordino-unchecked"

    def test_raises_stage_error_when_neither_recognizer_produces_chords(self, monkeypatch, audio):
        patch_recognizers(
            monkeypatch,
            chordino=StageError("chords_chordino", "vamp module not importable"),
            chroma=StageError("chords_chroma", "empty audio"),
        )

        with pytest.raises(StageError):
            detect_chords(audio, SR)

    def test_empty_results_from_both_also_raise(self, monkeypatch, audio):
        patch_recognizers(monkeypatch, chordino=[], chroma=[])

        with pytest.raises(StageError):
            detect_chords(audio, SR)

    def test_beats_are_forwarded_to_the_chroma_recognizer(self, monkeypatch, audio):
        """Beats must reach `chroma_evidence`, which is what beat-aligns the CQT.

        Asserted against the real seam rather than a stubbed `_run_chroma`,
        so a refactor that stops threading beats through is caught here.
        """
        received = {}

        def fake_evidence(a, sr, *, beats=None, **kwargs):
            received["beats"] = beats
            # Bailing out here is fine: detect_chords falls back to Chordino,
            # and this test is about the argument, not the return value.
            raise StageError("chords_chroma", "stubbed")

        monkeypatch.setattr(
            chords_module, "detect_chords_chordino", lambda *a, **k: [seg(0.0, 2.0, "C", "maj")]
        )
        monkeypatch.setattr(chords_module, "chroma_evidence", fake_evidence)

        beats = np.array([0.0, 0.5, 1.0])
        detect_chords(audio, SR, beats=beats)

        assert np.array_equal(received["beats"], beats)


def test_ensemble_agrees_with_itself_on_a_real_c_major_triad():
    """Both recognizers, no mocking — the ensemble should be confident here."""
    t = np.arange(int(2.0 * SR)) / SR
    audio = sum(0.1 * np.sin(2 * np.pi * f * t) for f in (261.63, 329.63, 392.0)).astype(np.float32)

    segments = detect_chords(audio, SR)

    assert segments
    assert any(s.root == "C" and s.quality == "maj" for s in segments)


class TestSingleRecognizerRunsAreMarkedUnchecked:
    """T42's fourth criterion. With one recognizer there is no second
    opinion, so every segment would otherwise carry the same placeholder --
    1.0 for Chordino, whose Vamp output has no per-chord score -- and the
    percentile flag would then flag nothing at all, on any track, silently.
    """

    def test_a_chordino_only_run_is_not_reported_as_certain(self, monkeypatch, audio):
        patch_recognizers(
            monkeypatch,
            chordino=[seg(float(i), i + 1.0, "C", "maj") for i in range(8)],
            chroma=StageError("chords_chroma", "empty audio"),
        )

        segments = detect_chords(audio, SR)

        assert all(s.confidence == pytest.approx(UNCHECKED_CONFIDENCE) for s in segments)
        assert all(s.source.endswith("-unchecked") for s in segments)

    def test_unchecked_confidence_sits_below_certainty(self):
        """It has to be distinguishable from a genuinely cross-checked
        segment, or the marking says nothing."""
        assert 0.0 < UNCHECKED_CONFIDENCE < 1.0

    def test_a_cross_checked_run_is_never_marked_unchecked(self):
        checked = cross_check(
            [seg(0.0, 2.0, "C", "maj")], [seg(0.0, 2.0, "C", "maj", source="chroma")]
        )

        assert checked[0].source == "ensemble"
        assert not checked[0].source.endswith("-unchecked")
