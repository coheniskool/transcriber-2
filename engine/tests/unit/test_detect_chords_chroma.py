# Copied from piano-transcriber v1 (C:/Users/aaron/Projects/piano-transcriber @ bc9f954, tests/unit/test_chords_chroma.py).
# Changes: import paths (piano_transcriber.analysis -> t2.detect, util.errors -> t2.util.errors).
"""Tests for the chroma fallback chord recognizer (T10)."""

import numpy as np
import pytest

from t2.detect.chords_chroma import (
    NO_CHORD_QUALITY,
    PITCH_CLASSES,
    build_templates,
    decode_chroma,
    detect_chords_chroma,
    pitch_class,
    score_templates,
    viterbi_decode,
)
from t2.util.errors import StageError

SR = 22050

_QUALITY_INTERVALS = {
    "maj": (0, 4, 7),
    "min": (0, 3, 7),
    "dom7": (0, 4, 7, 10),
    "min7": (0, 3, 7, 10),
    "maj7": (0, 4, 7, 11),
}


def synth_chord(root_pc: int, quality: str, *, duration: float = 2.0, sr: int = SR) -> np.ndarray:
    """Sum of pure sines for the chord's notes, voiced from C4 upward."""
    t = np.arange(int(duration * sr)) / sr
    audio = np.zeros_like(t)
    for interval in _QUALITY_INTERVALS[quality]:
        midi = 60 + root_pc + interval
        freq = 440.0 * 2.0 ** ((midi - 69) / 12.0)
        audio += np.sin(2 * np.pi * freq * t)
    return (0.3 * audio / len(_QUALITY_INTERVALS[quality])).astype(np.float32)


def chroma_for(root_pc: int, quality: str) -> np.ndarray:
    """A single ideal chroma column for a chord — one unit per chord tone."""
    column = np.zeros(12)
    for interval in _QUALITY_INTERVALS[quality]:
        column[(root_pc + interval) % 12] = 1.0
    return column


class TestPitchClass:
    def test_naturals_and_sharps(self):
        assert pitch_class("C") == 0
        assert pitch_class("F#") == 6
        assert pitch_class("B") == 11

    def test_flats_resolve_enharmonically(self):
        assert pitch_class("Bb") == pitch_class("A#")
        assert pitch_class("Eb") == pitch_class("D#")

    def test_wraparound_spellings(self):
        assert pitch_class("Cb") == pitch_class("B")
        assert pitch_class("B#") == pitch_class("C")

    def test_unknown_name_raises(self):
        with pytest.raises(ValueError):
            pitch_class("H")


class TestBuildTemplates:
    def test_covers_every_root_of_every_quality_plus_no_chord(self):
        templates, labels = build_templates()
        assert templates.shape == (len(labels), 12)
        assert len(labels) % 12 == 1  # 12 roots per quality, plus the N state
        assert labels[-1] == (NO_CHORD_QUALITY, NO_CHORD_QUALITY)
        assert len(set(labels)) == len(labels)

    def test_templates_are_unit_normalized(self):
        templates, _ = build_templates()
        assert np.allclose(np.linalg.norm(templates, axis=1), 1.0)

    def test_c_major_template_holds_exactly_c_e_g(self):
        templates, labels = build_templates()
        row = templates[labels.index(("C", "maj"))]
        assert set(np.flatnonzero(row)) == {0, 4, 7}


class TestScoreTemplates:
    def _best_label(self, chroma_column: np.ndarray) -> tuple[str, str]:
        templates, labels = build_templates()
        scores = score_templates(chroma_column[:, None], templates, labels)
        return labels[int(np.argmax(scores[:, 0]))]

    def test_triad_prefers_the_triad_over_richer_templates(self):
        """Cosine similarity penalises a template's missing notes, so a plain
        C triad must not be swallowed by Cmaj7 or C7."""
        assert self._best_label(chroma_for(0, "maj")) == ("C", "maj")

    def test_seventh_chords_are_not_flattened_to_triads(self):
        """The quality prior is gentle enough that a real 7th still wins."""
        assert self._best_label(chroma_for(0, "maj7")) == ("C", "maj7")
        assert self._best_label(chroma_for(0, "dom7")) == ("C", "dom7")
        assert self._best_label(chroma_for(0, "min7")) == ("C", "min7")

    def test_silence_scores_as_no_chord(self):
        templates, labels = build_templates()
        scores = score_templates(np.zeros((12, 1)), templates, labels)
        assert labels[int(np.argmax(scores[:, 0]))][1] == NO_CHORD_QUALITY

    def test_flat_chroma_scores_as_no_chord(self):
        assert self._best_label(np.ones(12))[1] == NO_CHORD_QUALITY

    def test_scores_stay_in_unit_range(self):
        templates, labels = build_templates()
        rng = np.random.default_rng(0)
        scores = score_templates(rng.random((12, 20)), templates, labels)
        assert scores.min() >= 0.0
        assert scores.max() <= 1.0


class TestViterbiDecode:
    def test_rejects_out_of_range_self_transition(self):
        scores = np.ones((3, 4))
        for bad in (0.0, 1.0, -0.5, 1.5):
            with pytest.raises(ValueError):
                viterbi_decode(scores, self_transition=bad)

    def test_empty_input_returns_empty_path(self):
        assert viterbi_decode(np.zeros((5, 0)), self_transition=0.9).size == 0

    def test_follows_emissions_when_evidence_is_unambiguous(self):
        scores = np.array([[0.9, 0.9, 0.1, 0.1], [0.1, 0.1, 0.9, 0.9]])
        assert list(viterbi_decode(scores, self_transition=0.9)) == [0, 0, 1, 1]

    def test_smoothing_suppresses_single_frame_flicker(self):
        """One marginally-better frame must not break a sustained state."""
        scores = np.full((2, 9), 0.30)
        scores[0] = 0.35
        scores[1, 4] = 0.36  # a hair better, for one frame only

        assert list(viterbi_decode(scores, self_transition=0.9)) == [0] * 9

    def test_weak_smoothing_lets_the_same_flicker_through(self):
        """Confirms the previous test passes because of the bias, not because
        the emission difference was too small to matter."""
        scores = np.full((2, 9), 0.30)
        scores[0] = 0.35
        scores[1, 4] = 0.36

        path = viterbi_decode(scores, self_transition=0.5)
        assert path[4] == 1


class TestDecodeChroma:
    def _spans(self, n: int, step: float = 0.5) -> list[tuple[float, float]]:
        return [(i * step, (i + 1) * step) for i in range(n)]

    def test_merges_a_sustained_chord_into_one_segment(self):
        chroma = np.tile(chroma_for(0, "maj")[:, None], (1, 8))

        segments = decode_chroma(chroma, self._spans(8))

        assert len(segments) == 1
        assert (segments[0].root, segments[0].quality) == ("C", "maj")
        assert segments[0].start == 0.0
        assert segments[0].end == 4.0
        assert segments[0].source == "chroma"

    def test_emits_a_segment_per_chord_change(self):
        chroma = np.concatenate(
            [
                np.tile(chroma_for(0, "maj")[:, None], (1, 4)),
                np.tile(chroma_for(5, "maj")[:, None], (1, 4)),
            ],
            axis=1,
        )

        segments = decode_chroma(chroma, self._spans(8))

        assert [(s.root, s.quality) for s in segments] == [("C", "maj"), ("F", "maj")]
        assert segments[0].end == segments[1].start

    def test_drops_no_chord_runs(self):
        chroma = np.concatenate(
            [
                np.tile(chroma_for(0, "maj")[:, None], (1, 4)),
                np.zeros((12, 4)),
                np.tile(chroma_for(7, "maj")[:, None], (1, 4)),
            ],
            axis=1,
        )

        segments = decode_chroma(chroma, self._spans(12))

        assert [(s.root, s.quality) for s in segments] == [("C", "maj"), ("G", "maj")]
        assert segments[0].end < segments[1].start  # the silent gap isn't papered over

    def test_unambiguous_chord_is_high_confidence(self):
        chroma = np.tile(chroma_for(0, "maj")[:, None], (1, 4))
        assert decode_chroma(chroma, self._spans(4))[0].confidence > 0.8

    def test_ambiguous_chord_is_lower_confidence(self):
        """A triad with an added 6th sits between Cmaj6 and Amin7."""
        column = chroma_for(0, "maj")
        column[9] = 1.0
        chroma = np.tile(column[:, None], (1, 4))

        segments = decode_chroma(chroma, self._spans(4))

        assert segments[0].confidence < 0.5

    def test_empty_chroma_returns_no_segments(self):
        assert decode_chroma(np.zeros((12, 0)), []) == []

    def test_rejects_wrong_shaped_chroma(self):
        with pytest.raises(ValueError):
            decode_chroma(np.zeros((7, 3)), self._spans(3))

    def test_rejects_span_count_mismatch(self):
        with pytest.raises(ValueError):
            decode_chroma(np.zeros((12, 3)), self._spans(2))


class TestDetectChordsChroma:
    @pytest.mark.parametrize("root_pc", range(12))
    @pytest.mark.parametrize("quality", ["maj", "min"])
    def test_detects_triads_on_every_root(self, root_pc, quality):
        audio = synth_chord(root_pc, quality)

        segments = detect_chords_chroma(audio, SR)

        assert segments
        assert (segments[0].root, segments[0].quality) == (PITCH_CLASSES[root_pc], quality)

    @pytest.mark.parametrize("root_pc", range(12))
    @pytest.mark.parametrize("quality", ["dom7", "min7", "maj7"])
    def test_detects_sevenths_on_every_root(self, root_pc, quality):
        audio = synth_chord(root_pc, quality)

        segments = detect_chords_chroma(audio, SR)

        assert segments
        assert (segments[0].root, segments[0].quality) == (PITCH_CLASSES[root_pc], quality)

    def test_sustained_chord_does_not_flicker(self):
        """AC: Viterbi smoothing must not emit a chord per analysis frame."""
        segments = detect_chords_chroma(synth_chord(0, "maj", duration=4.0), SR)

        assert len(segments) == 1
        assert segments[0].end == pytest.approx(4.0, abs=0.1)

    def test_beat_aligned_boundaries_land_on_beats(self):
        beats = np.arange(0.0, 4.0, 0.5)

        segments = detect_chords_chroma(synth_chord(0, "maj", duration=4.0), SR, beats=beats)

        assert len(segments) == 1
        assert segments[0].start == pytest.approx(0.0)
        assert segments[0].end == pytest.approx(4.0)

    def test_beats_do_not_cause_flicker_either(self):
        """Beat-synchronous chroma is where per-beat flicker would show up."""
        audio = np.concatenate([synth_chord(0, "maj"), synth_chord(5, "maj")])
        beats = np.arange(0.0, 4.0, 0.5)

        segments = detect_chords_chroma(audio, SR, beats=beats)

        assert [(s.root, s.quality) for s in segments] == [("C", "maj"), ("F", "maj")]

    def test_empty_audio_raises_stage_error(self):
        with pytest.raises(StageError):
            detect_chords_chroma(np.zeros(0, dtype=np.float32), SR)
