# Copied from piano-transcriber v1 (C:/Users/aaron/Projects/piano-transcriber @ bc9f954, tests/unit/test_rhythm.py).
# Changes: import paths (piano_transcriber.analysis -> t2.detect, util.errors -> t2.util.errors).
"""Tests for rhythm detection: beats, downbeats, time signature (T7)."""

import logging

import numpy as np
import pytest

from t2.detect import rhythm


def _click_track(bpm: float, duration: float = 8.0, sr: int = 22050) -> np.ndarray:
    """Synthetic click track at a fixed tempo — no copyrighted audio."""
    import librosa

    click_times = np.arange(0, duration, 60.0 / bpm)
    return librosa.clicks(times=click_times, sr=sr, length=int(duration * sr)).astype(np.float32)


class TestInferTimeSignature:
    def test_four_beats_per_bar_is_4_4(self):
        beats = np.arange(0, 8, 0.5)
        downbeats = beats[::4]
        assert rhythm.infer_time_signature(beats, downbeats) == (4, 4)

    def test_three_beats_per_bar_is_3_4(self):
        beats = np.arange(0, 6, 0.5)
        downbeats = beats[::3]
        assert rhythm.infer_time_signature(beats, downbeats) == (3, 4)

    def test_defaults_to_4_4_with_too_little_data(self):
        assert rhythm.infer_time_signature(np.array([]), np.array([])) == (4, 4)
        assert rhythm.infer_time_signature(np.array([0.0, 0.5]), np.array([0.0])) == (4, 4)

    def test_two_four_is_still_recognized(self):
        """The correction below must not turn every 2/4 piece into 4/4."""
        beats = np.arange(0, 12, 0.5)
        downbeats = beats[::2]
        assert rhythm.infer_time_signature(beats, downbeats) == (2, 4)

    def test_six_eight_style_grouping_is_recognized(self):
        beats = np.arange(0, 12, 0.5)
        downbeats = beats[::6]
        assert rhythm.infer_time_signature(beats, downbeats) == (6, 4)

    def test_inserted_mid_bar_downbeats_do_not_halve_the_meter(self):
        """Reproduces the real failure: on a 4/4 track beat-this marked many
        backbeats as downbeats, so gaps of 2 beats outnumbered gaps of 4 (98
        to 46). The median then said 2/4 and the score came out with twice
        as many barlines as the music has."""
        beats = np.arange(0, 100, 0.5)
        downbeats = []
        for bar_start in range(0, len(beats) - 4, 4):
            downbeats.append(beats[bar_start])
            if bar_start % 8 == 0:  # spurious backbeat inside every other bar
                downbeats.append(beats[bar_start + 2])

        assert rhythm.infer_time_signature(beats, np.array(downbeats)) == (4, 4)

    def test_a_fully_subdivided_meter_cannot_be_recovered(self):
        """Documents the limit, so nobody assumes more than it does: when
        *every* bar is halved, no gap of the true length survives and 2/4
        is indistinguishable from a subdivided 4/4 by spacing alone."""
        beats = np.arange(0, 100, 0.5)
        downbeats = beats[::2]  # every bar halved, no evidence left

        assert rhythm.infer_time_signature(beats, downbeats) == (2, 4)

    def test_a_few_stray_downbeats_do_not_sway_a_clean_meter(self):
        beats = np.arange(0, 100, 0.5)
        downbeats = list(beats[::4])
        downbeats.insert(3, beats[2])  # one lone spurious downbeat

        assert rhythm.infer_time_signature(beats, np.array(sorted(downbeats))) == (4, 4)


class TestTempoFromBeats:
    @pytest.mark.parametrize("bpm", [80.0, 120.0, 160.0])
    def test_matches_known_tempo_within_one_bpm(self, bpm):
        beats = np.arange(0, 8, 60.0 / bpm)
        assert abs(rhythm._tempo_from_beats(beats) - bpm) < 1.0

    def test_returns_zero_for_fewer_than_two_beats(self):
        assert rhythm._tempo_from_beats(np.array([1.0])) == 0.0


class TestConfidenceFromBeats:
    def test_regular_intervals_score_higher_than_irregular(self):
        regular = np.arange(0, 8, 0.5)
        irregular = np.array([0, 0.3, 1.1, 1.15, 3.0, 3.05, 5.0])
        assert rhythm._confidence_from_beats(regular) > rhythm._confidence_from_beats(irregular)

    def test_bounded_between_zero_and_one(self):
        regular = np.arange(0, 8, 0.5)
        conf = rhythm._confidence_from_beats(regular)
        assert 0.0 <= conf <= 1.0


class TestLibrosaFallbackDSP:
    """Exercises the real librosa signal path (no model download needed)."""

    @pytest.mark.parametrize("bpm", [80.0, 120.0, 160.0])
    def test_tracks_tempo_on_synthetic_click_within_tolerance(self, bpm):
        audio = _click_track(bpm)
        beats, _downbeats = rhythm._detect_librosa_fallback(audio, 22050)
        tempo = rhythm._tempo_from_beats(beats)
        # librosa's onset-based tracker is coarser than beat-this; a few BPM
        # of slack keeps this robust while still proving it tracks tempo.
        assert abs(tempo - bpm) < 5.0


class TestDetectRhythm:
    def test_uses_beat_this_when_available(self, monkeypatch):
        fake_beats = np.arange(0, 4.0, 0.5)  # 120 BPM
        fake_downbeats = fake_beats[::4]
        # _detect_beat_this now also returns the per-beat peak heights (T43).
        monkeypatch.setattr(
            rhythm,
            "_detect_beat_this",
            lambda audio, sr, device: (
                fake_beats,
                fake_downbeats,
                np.full(len(fake_beats), 0.9),
                np.full(len(fake_downbeats), 0.8),
            ),
        )

        result = rhythm.detect_rhythm(np.zeros(1000, dtype=np.float32), 22050)

        assert result.source == "beat-this"
        assert abs(result.tempo - 120.0) < 1.0
        assert result.time_signature == (4, 4)
        assert 0.0 <= result.confidence <= 1.0
        assert not result.confidence_is_proxy
        assert len(result.beat_confidences) == len(result.beats)
        assert result.confidence == pytest.approx(0.9)

    def test_falls_back_to_librosa_with_logged_warning_when_beat_this_fails(
        self, monkeypatch, caplog
    ):
        def _raise(*args, **kwargs):
            raise RuntimeError("no checkpoint available")

        monkeypatch.setattr(rhythm, "_detect_beat_this", _raise)
        audio = _click_track(120.0)

        with caplog.at_level(logging.WARNING):
            result = rhythm.detect_rhythm(audio, 22050)

        assert result.source == "librosa"
        assert "beat-this" in caplog.text.lower()

    def test_returns_rhythm_analysis_dataclass(self, monkeypatch):
        fake_beats = np.arange(0, 4.0, 0.5)
        monkeypatch.setattr(
            rhythm, "_detect_beat_this", lambda audio, sr, device: (fake_beats, fake_beats[::4])
        )
        result = rhythm.detect_rhythm(np.zeros(1000, dtype=np.float32), 22050)
        assert isinstance(result, rhythm.RhythmAnalysis)
        assert isinstance(result.beats, np.ndarray)
        assert isinstance(result.downbeats, np.ndarray)


@pytest.mark.slow
def test_detect_rhythm_on_real_click_track():
    """Integration test using the real beat-this model (downloads a checkpoint).

    An undifferentiated click has no accent pattern, so it carries none of
    the harmonic/dynamic cues beat-this uses to infer meter — the model
    marks every beat as a downbeat rather than reproducing 4/4. That's a
    property of the input, not a bug; meter accuracy is validated against
    real, hand-labelled audio in T27's accuracy harness instead. This test
    only proves the real model loads and tracks tempo correctly end-to-end.
    """
    audio = _click_track(120.0)
    result = rhythm.detect_rhythm(audio, 22050)
    assert result.source == "beat-this"
    assert abs(result.tempo - 120.0) < 1.0


class TestPeakPicking:
    """T43 / D13. `Audio2Beats` returns times only, so the sigmoid at each
    picked peak -- the model's own per-beat confidence, already computed --
    was being discarded. Picking peaks here is only justified if it
    reproduces the model's rule exactly, so that is asserted directly rather
    than eyeballed."""

    def library_peaks(self, logits):
        """The same rule, run through beat-this's own code."""
        import torch
        import torch.nn.functional as F
        from beat_this.model.postprocessor import deduplicate_peaks

        values = torch.as_tensor(np.asarray(logits, dtype=np.float32))[None, :]
        peaks = values.masked_fill(values != F.max_pool1d(values[None], 7, 1, 3)[0], -1000)
        frames = torch.nonzero((peaks > 0)[0]).cpu().numpy()[:, 0]
        return deduplicate_peaks(frames, width=1) / 50.0

    @pytest.mark.parametrize("seed", range(25))
    def test_matches_beat_this_s_own_postprocessor(self, seed):
        rng = np.random.default_rng(seed)
        logits = rng.normal(-1.5, 2.0, int(rng.integers(50, 400))).astype(np.float32)

        times, _ = rhythm._pick_peaks(logits)

        assert times == pytest.approx(self.library_peaks(logits), abs=1e-9)

    def test_confidence_is_the_sigmoid_at_the_peak(self):
        logits = np.full(40, -5.0, dtype=np.float32)
        logits[10] = 2.0  # sigmoid(2) ~= 0.8808

        times, confidences = rhythm._pick_peaks(logits)

        assert times == pytest.approx([10 / 50])
        assert confidences == pytest.approx([1 / (1 + np.exp(-2.0))], abs=1e-6)

    def test_a_weak_peak_is_less_confident_than_a_strong_one(self):
        logits = np.full(60, -5.0, dtype=np.float32)
        logits[10] = 0.2  # barely over the 0.5 probability threshold
        logits[40] = 4.0

        _times, confidences = rhythm._pick_peaks(logits)

        assert len(confidences) == 2
        assert confidences[0] < confidences[1]
        assert 0.5 < confidences[0] < 0.6

    def test_peaks_at_or_below_half_probability_are_rejected(self):
        """The documented cut is logit > 0, i.e. probability > 0.5."""
        logits = np.full(40, -5.0, dtype=np.float32)
        logits[10] = 0.0

        times, _ = rhythm._pick_peaks(logits)

        assert len(times) == 0

    def test_adjacent_peaks_merge_to_their_mean(self):
        logits = np.full(40, -5.0, dtype=np.float32)
        logits[10] = logits[11] = 3.0

        times, confidences = rhythm._pick_peaks(logits)

        assert times == pytest.approx([10.5 / 50])
        assert len(confidences) == 1

    def test_empty_and_silent_input_yield_nothing(self):
        assert len(rhythm._pick_peaks(np.array([]))[0]) == 0
        assert len(rhythm._pick_peaks(np.full(40, -9.0, dtype=np.float32))[0]) == 0


class TestConfidenceVariesAcrossATrack:
    """The plan's verification: confidence must actually move. The retired
    proxy could not -- it was one number for the whole track."""

    def test_a_shaky_passage_drags_the_track_number_down(self):
        strong = np.full(200, -5.0, dtype=np.float32)
        strong[::25] = 5.0
        shaky = strong.copy()
        shaky[100::25] = 0.3  # second half barely clears the threshold

        _, confident = rhythm._pick_peaks(strong)
        _, mixed = rhythm._pick_peaks(shaky)

        assert confident.mean() > mixed.mean()
        assert mixed.std() > confident.std(), "a mixed track should not look uniform"

    def test_per_beat_values_are_not_all_equal_on_a_varying_track(self):
        logits = np.full(200, -5.0, dtype=np.float32)
        for i, frame in enumerate(range(0, 200, 25)):
            logits[frame] = 0.5 + i  # steadily more certain

        _, confidences = rhythm._pick_peaks(logits)

        assert len(set(np.round(confidences, 6))) == len(confidences)


class TestLibrosaFallbackIsMarkedAsAProxy:
    def test_fallback_still_yields_confidence_but_flags_it(self, monkeypatch):
        def explode(*a, **k):
            raise RuntimeError("no checkpoint")

        monkeypatch.setattr(rhythm, "_detect_beat_this", explode)
        monkeypatch.setattr(
            rhythm,
            "_detect_librosa_fallback",
            lambda audio, sr: (np.arange(0, 4.0, 0.5), np.arange(0, 4.0, 2.0)),
        )

        result = rhythm.detect_rhythm(np.zeros(1000, dtype=np.float32), 22050)

        assert result.source == "librosa"
        assert result.confidence_is_proxy is True
        assert 0.0 <= result.confidence <= 1.0
        assert len(result.beat_confidences) == len(result.beats)

    def test_the_model_path_is_not_marked_a_proxy(self, monkeypatch):
        monkeypatch.setattr(
            rhythm,
            "_detect_beat_this",
            lambda audio, sr, device: (
                np.arange(0, 4.0, 0.5),
                np.arange(0, 4.0, 2.0),
                np.full(8, 0.95),
                np.full(2, 0.9),
            ),
        )

        result = rhythm.detect_rhythm(np.zeros(1000, dtype=np.float32), 22050)

        assert result.confidence_is_proxy is False


class TestPeakPickingAcceptsModelOutputDirectly:
    """`Audio2Frames` hands back torch tensors on the model's own device, and
    numpy cannot see CUDA memory. Every other test in this file passes
    `_pick_peaks` a numpy array, so the real integration -- model to picker --
    went unexercised and a CUDA run raised "can't convert cuda:0 device type
    tensor to numpy", taking out the whole rhythm stage. Found by running an
    actual song, not by the suite.
    """

    def test_a_cpu_tensor_is_accepted(self):
        import torch

        logits = torch.full((40,), -5.0)
        logits[10] = 3.0

        times, confidences = rhythm._pick_peaks(logits)

        assert times == pytest.approx([10 / 50])
        assert len(confidences) == 1

    def test_a_tensor_matches_the_equivalent_array(self):
        import torch

        raw = np.array([-5.0] * 40, dtype=np.float32)
        raw[10] = 2.0
        raw[25] = 1.0

        from_array = rhythm._pick_peaks(raw)
        from_tensor = rhythm._pick_peaks(torch.as_tensor(raw))

        assert from_array[0] == pytest.approx(from_tensor[0])
        assert from_array[1] == pytest.approx(from_tensor[1])

    def test_a_tensor_needing_grad_does_not_raise(self):
        """Detached before conversion; numpy refuses a grad-tracking tensor."""
        import torch

        logits = torch.full((40,), -5.0, requires_grad=True).clone()
        with torch.no_grad():
            logits[10] = 3.0

        assert len(rhythm._pick_peaks(logits)[0]) == 1

    @pytest.mark.skipif(
        not __import__("torch").cuda.is_available(), reason="no CUDA on this machine"
    )
    def test_a_cuda_tensor_is_accepted(self):
        """The exact failure. Marked so it skips rather than fails on CPU-only
        machines, but it is the case that actually broke."""
        import torch

        logits = torch.full((40,), -5.0, device="cuda")
        logits[10] = 3.0

        times, _ = rhythm._pick_peaks(logits)

        assert times == pytest.approx([10 / 50])


class TestMeterOverrideAndEvidence:
    """T74/ADR-015. Meter is right on 40.6% of a 170-piece reference set, so
    an explicit meter wins outright and an inferred one shows its working."""

    def grid(self, beats_per_bar=4, bars=12, spacing=0.5):
        import numpy as np

        beats = np.arange(bars * beats_per_bar) * spacing
        downbeats = beats[::beats_per_bar]
        return beats, downbeats

    def test_the_inference_reports_the_evidence_it_used(self):
        from t2.detect.rhythm import infer_time_signature_with_evidence

        beats, downbeats = self.grid(4)

        meter, evidence = infer_time_signature_with_evidence(beats, downbeats)

        assert meter == (4, 4)
        assert evidence["basis"] == "supported_gap"
        assert evidence["beats_per_bar_histogram"] == {4: 11}
        assert evidence["support"] == pytest.approx(1.0)
        assert evidence["bars_measured"] == 11

    def test_the_evidence_names_the_runner_up(self):
        """A reader deciding whether to override needs to know what the
        second-best answer was, not only the winner."""
        from t2.detect.rhythm import infer_time_signature_with_evidence

        _, evidence = infer_time_signature_with_evidence(*self.grid(3))

        assert "runner_up" in evidence
        assert "runner_up_support" in evidence

    def test_too_few_downbeats_is_recorded_as_a_default_not_a_measurement(self):
        import numpy as np

        from t2.detect.rhythm import infer_time_signature_with_evidence

        meter, evidence = infer_time_signature_with_evidence(np.array([0.0, 1.0]), np.array([0.0]))

        assert meter == (4, 4)
        assert evidence["basis"] == "default"
        assert "reason" in evidence

    def test_the_evidence_is_json_serialisable(self):
        """It goes straight into analysis.json; numpy ints would break it."""
        import json

        from t2.detect.rhythm import infer_time_signature_with_evidence

        _, evidence = infer_time_signature_with_evidence(*self.grid(4))

        json.dumps(evidence)

    def test_the_wrapper_agrees_with_the_evidence_version(self):
        from t2.detect.rhythm import (
            infer_time_signature,
            infer_time_signature_with_evidence,
        )

        beats, downbeats = self.grid(3)

        assert (
            infer_time_signature(beats, downbeats)
            == (infer_time_signature_with_evidence(beats, downbeats)[0])
        )

    def test_an_override_is_used_verbatim(self, monkeypatch):
        import numpy as np

        from t2.detect import rhythm as rhythm_module

        beats, downbeats = self.grid(4)
        monkeypatch.setattr(
            rhythm_module,
            "_detect_beat_this",
            lambda *a, **k: (beats, downbeats, np.ones(len(beats)), np.ones(len(downbeats))),
        )

        result = rhythm_module.detect_rhythm(np.zeros(1000), 22050, time_signature=(6, 8))

        assert result.time_signature == (6, 8)
        assert result.time_signature_source == "override"

    def test_an_override_records_what_would_have_been_inferred(self, monkeypatch):
        """So a user can see what they overrode, and the tool can be judged
        against their answer later."""
        import numpy as np

        from t2.detect import rhythm as rhythm_module

        beats, downbeats = self.grid(4)
        monkeypatch.setattr(
            rhythm_module,
            "_detect_beat_this",
            lambda *a, **k: (beats, downbeats, np.ones(len(beats)), np.ones(len(downbeats))),
        )

        result = rhythm_module.detect_rhythm(np.zeros(1000), 22050, time_signature=(6, 8))

        assert result.meter_evidence["would_have_inferred"] == [4, 4]

    def test_without_an_override_the_source_says_inferred(self, monkeypatch):
        import numpy as np

        from t2.detect import rhythm as rhythm_module

        beats, downbeats = self.grid(4)
        monkeypatch.setattr(
            rhythm_module,
            "_detect_beat_this",
            lambda *a, **k: (beats, downbeats, np.ones(len(beats)), np.ones(len(downbeats))),
        )

        result = rhythm_module.detect_rhythm(np.zeros(1000), 22050)

        assert result.time_signature_source == "inferred"
        assert "would_have_inferred" not in result.meter_evidence


class TestDoubledGapPreference:
    """T76. A downbeat tracker inserts mid-bar downbeats far more often than
    it misses real ones, so observed gaps are halved and the true bar length
    sits above the modal one. The module always argued this; it expressed it
    as an absolute threshold, which cannot work -- the doubled gap is rare in
    absolute terms *because* most of its bars got halved."""

    def bars(self, gaps: dict):
        """Beats and downbeats reproducing a beats-per-bar histogram."""
        import numpy as np

        beats, downbeats, t = [], [], 0.0
        for gap, count in sorted(gaps.items()):
            for _ in range(count):
                downbeats.append(t)
                for _ in range(gap):
                    beats.append(t)
                    t += 1.0
        downbeats.append(t)
        return np.array(beats), np.array(downbeats)

    def test_the_real_failure_is_recovered(self):
        """Haydn's histogram: the true gap of 4 has 14.4% support and loses
        to 2 under an absolute 20% bar. Relative to 2's support it wins."""
        meter, evidence = rhythm.infer_time_signature_with_evidence(
            *self.bars({2: 72, 1: 24, 4: 17, 3: 5})
        )

        assert meter == (4, 4)
        assert evidence["basis"] == "doubled_gap"
        assert evidence["halved_candidate"] == 2

    @pytest.mark.parametrize(
        "histogram,expected",
        [
            ({2: 160, 1: 121, 4: 58, 3: 45}, 4),  # Mozart
            ({2: 72, 1: 37, 3: 21, 4: 17}, 4),  # Glinka
        ],
    )
    def test_other_measured_halvings_are_recovered(self, histogram, expected):
        meter, _ = rhythm.infer_time_signature_with_evidence(*self.bars(histogram))

        assert meter[0] == expected

    def test_a_genuine_two_four_is_not_promoted(self):
        """The rule must not simply double everything: a real 2/4 has no
        meaningful support at 4."""
        meter, evidence = rhythm.infer_time_signature_with_evidence(
            *self.bars({2: 100, 1: 10, 4: 2})
        )

        assert meter == (2, 4)
        assert evidence["basis"] == "supported_gap"

    def test_a_clean_four_four_is_unchanged(self):
        meter, evidence = rhythm.infer_time_signature_with_evidence(*self.bars({4: 40, 2: 3}))

        assert meter == (4, 4)
        assert evidence["basis"] == "supported_gap"

    def test_a_clean_three_four_is_not_promoted_to_six(self):
        meter, _ = rhythm.infer_time_signature_with_evidence(*self.bars({3: 60, 1: 5}))

        assert meter == (3, 4)

    def test_triple_grouping_is_reachable_too(self):
        """2 -> 6 needs the x3 branch; without it a bar of six read as three
        bars of two stays wrong.

        6 is kept just under the absolute threshold here (12/72 = 16.7%) so
        the doubling branch is what recovers it, not `max(supported)`."""
        meter, evidence = rhythm.infer_time_signature_with_evidence(*self.bars({2: 60, 6: 12}))

        assert meter == (6, 4)
        assert evidence["basis"] == "doubled_gap"

    def test_the_evidence_records_what_was_rejected(self):
        """A reader deciding whether to override needs to see that the tool
        chose the longer bar, and over what."""
        _, evidence = rhythm.infer_time_signature_with_evidence(*self.bars({2: 72, 4: 17}))

        assert evidence["halved_candidate"] == 2
        assert "halved_candidate_support" in evidence

    def test_retuning_the_absolute_threshold_is_left_alone(self):
        """Measured worth ~2 points at p=0.203 over 200 held-out splits. The
        constant stays put and the comment says why; this pins it so nobody
        quietly re-tunes it."""
        from t2.detect.rhythm import _NUMERATOR_SUPPORT

        assert _NUMERATOR_SUPPORT == 0.2


class TestCompoundMetreIsOptInAndConservative:
    """T79. Worth +2.7% +/- 3.4% on exact-metre accuracy: it fixes about 6
    tracks in 84 and breaks about 4. Both halves are real, so it is offered
    rather than imposed, and it fires only on strong evidence."""

    def onsets_at(self, subdivision, beats=200, spacing=1.0):
        """Onsets dividing each beat into `subdivision` parts."""
        import numpy as np

        return np.arange(0, beats * spacing, spacing / subdivision)

    def beats(self, count=200, spacing=1.0):
        import numpy as np

        return np.arange(count) * spacing

    def test_triple_subdivision_reads_as_compound(self):
        ratio = rhythm.subdivision_ratio(self.beats(), self.onsets_at(3))

        assert ratio > rhythm.COMPOUND_RATIO_THRESHOLD

    def test_duple_subdivision_reads_as_simple(self):
        ratio = rhythm.subdivision_ratio(self.beats(), self.onsets_at(2))

        assert ratio <= rhythm.COMPOUND_RATIO_THRESHOLD

    def test_too_few_onsets_is_no_verdict_rather_than_a_guess(self):
        """Below the minimum the ratio is meaningless, and returning a number
        anyway is how a coin toss gets mistaken for a measurement."""
        import numpy as np

        assert rhythm.subdivision_ratio(self.beats(), np.array([0.5, 1.5, 2.5])) is None

    def test_no_beats_is_no_verdict(self):
        import numpy as np

        assert rhythm.subdivision_ratio(np.array([0.0, 1.0]), self.onsets_at(3)) is None

    @pytest.mark.parametrize(
        "grouping,expected",
        [((2, 4), (6, 8)), ((3, 4), (9, 8)), ((4, 4), (12, 8))],
    )
    def test_a_grouping_maps_to_its_compound_spelling(self, grouping, expected):
        assert rhythm.as_compound(grouping) == expected

    @pytest.mark.parametrize("grouping", [(6, 4), (5, 4), (2, 2), (6, 8)])
    def test_a_grouping_with_no_standard_compound_spelling_is_declined(self, grouping):
        """Inventing one would be worse than leaving the metre alone."""
        assert rhythm.as_compound(grouping) is None

    def test_detection_is_off_by_default(self, monkeypatch):
        """The default is the recommendation, not an oversight."""
        import numpy as np

        beats = self.beats()
        downbeats = beats[::2]
        monkeypatch.setattr(
            rhythm,
            "_detect_beat_this",
            lambda *a, **k: (beats, downbeats, np.ones(len(beats)), np.ones(len(downbeats))),
        )
        called = []
        monkeypatch.setattr(
            rhythm, "_apply_compound_detection", lambda *a, **k: called.append(1) or (2, 4)
        )

        rhythm.detect_rhythm(np.zeros(2048), 22050)

        assert not called, "compound detection must not run unless asked for"

    def test_a_weak_ratio_leaves_the_metre_simple(self):
        """The mirror of T76's 'a genuine 2/4 is not promoted'. At ratio > 1.5
        the rule nets -4 across the reference set; declining is the fix."""
        import numpy as np

        evidence = {}
        beats = self.beats()

        class FakeLibrosa:
            class onset:
                @staticmethod
                def onset_detect(**kwargs):
                    return np.arange(0, 200, 0.5)  # clean duple

        import sys

        sys.modules["librosa"] = FakeLibrosa
        try:
            result = rhythm._apply_compound_detection(
                np.zeros(2048), 22050, beats, (2, 4), evidence
            )
        finally:
            del sys.modules["librosa"]

        assert result == (2, 4)
        assert evidence["subdivision"] == "simple"

    def test_a_strong_ratio_promotes_and_records_what_it_replaced(self):
        import sys

        import numpy as np

        evidence = {}

        class FakeLibrosa:
            class onset:
                @staticmethod
                def onset_detect(**kwargs):
                    return np.arange(0, 200, 1 / 3)  # clean triple

        sys.modules["librosa"] = FakeLibrosa
        try:
            result = rhythm._apply_compound_detection(
                np.zeros(2048), 22050, self.beats(), (2, 4), evidence
            )
        finally:
            del sys.modules["librosa"]

        assert result == (6, 8)
        assert evidence["subdivision"] == "compound"
        assert evidence["simple_spelling"] == [2, 4]

    def test_the_threshold_stays_conservative(self):
        """Pinned. At 1.5 the rule is a net loss across the reference set
        while still scoring above the always-simple baseline, so accuracy
        alone would not catch a regression here."""
        assert rhythm.COMPOUND_RATIO_THRESHOLD >= 2.5
