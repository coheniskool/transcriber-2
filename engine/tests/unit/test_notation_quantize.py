# Copied from piano-transcriber v1 (C:/Users/aaron/Projects/piano-transcriber @ 53bfcc8, tests/unit/test_quantize.py).
# Changes: import paths (piano_transcriber -> t2).
"""Tests for downbeat-relative quantization (T15).

The property that matters most is that the grid is anchored to the *beats*,
not to the clock — so these use a deliberately accelerating beat track. A
seconds-based quantizer passes the steady-tempo cases and fails those.
"""

import itertools

import numpy as np
import pretty_midi
import pytest

from t2.notation.quantize import (
    ALLOWED_SUBDIVISIONS,
    SUBDIVISIONS_PER_BEAT,
    QuantizedNote,
    _grid,
    _resolve_same_pitch_overlaps,
    from_beat_space,
    quantize_midi,
    quantize_notes,
    rebase_to_steady_tempo,
    to_beat_space,
)
from t2.util.errors import StageError

STEADY = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
#: Intervals shrink from 1.0s to 0.6s — a real accelerando.
ACCELERATING = np.array([0.0, 1.0, 1.9, 2.7, 3.4, 4.0])


def note(pitch=60, start=0.0, end=1.0, velocity=80):
    return pretty_midi.Note(velocity=velocity, pitch=pitch, start=start, end=end)


def _random_note(rng, *, low, high, span, duration=None):
    """A valid random note. Duration is drawn separately from the onset --
    `pretty_midi.Note` refuses `end <= start`, so an independently drawn end
    raises rather than producing the awkward input a fixture wants."""
    start = float(rng.uniform(0.0, span))
    length = duration if duration is not None else float(rng.uniform(0.01, 0.3))
    return note(pitch=int(rng.integers(low, high)), start=start, end=start + length)


class TestBeatSpace:
    def test_beats_map_to_their_indices(self):
        positions = to_beat_space(ACCELERATING, ACCELERATING)
        assert np.allclose(positions, np.arange(len(ACCELERATING)))

    def test_midpoint_between_beats_is_a_half(self):
        # Between beat 2 (1.9s) and beat 3 (2.7s).
        assert to_beat_space(np.array([2.3]), ACCELERATING)[0] == pytest.approx(2.5)

    def test_round_trips_back_to_seconds(self):
        times = np.array([0.3, 1.4, 2.55, 3.9])
        recovered = from_beat_space(to_beat_space(times, ACCELERATING), ACCELERATING)
        assert np.allclose(recovered, times)

    def test_extrapolates_before_and_after_rather_than_clamping(self):
        # Clamping would collapse every early note onto beat 0.
        before = to_beat_space(np.array([-1.0]), STEADY)[0]
        after = to_beat_space(np.array([4.0]), STEADY)[0]
        assert before == pytest.approx(-2.0)  # 1s before, at 0.5s/beat
        assert after == pytest.approx(8.0)


class TestQuantizeNotes:
    def test_notes_already_on_the_grid_do_not_move(self):
        [result] = quantize_notes([note(start=0.5, end=1.0)], STEADY, simplify=2)
        assert result.start == pytest.approx(0.5)
        assert result.end == pytest.approx(1.0)

    def test_snaps_a_late_onset_back_to_the_beat(self):
        [result] = quantize_notes([note(start=0.54, end=1.02)], STEADY, simplify=2)
        assert result.start == pytest.approx(0.5)
        assert result.end == pytest.approx(1.0)

    def test_grid_follows_an_accelerando_instead_of_the_clock(self):
        """The core of T15.

        Beat 1->2 spans 0.9s and beat 3->4 spans 0.7s, so the 8th-note
        offbeat between each pair sits at a different distance from its
        beat. A fixed-seconds grid cannot place both correctly.
        """
        offbeats = quantize_notes(
            [note(start=1.44, end=1.5), note(start=3.03, end=3.1)],
            ACCELERATING,
            simplify=2,
        )
        assert offbeats[0].start == pytest.approx(1.45)  # midway 1.0 -> 1.9
        assert offbeats[1].start == pytest.approx(3.05)  # midway 2.7 -> 3.4

    def test_downbeats_stay_exactly_on_the_grid(self):
        """AC10: barlines must not drift."""
        downbeats = ACCELERATING[::4]
        results = quantize_notes(
            [note(start=float(t), end=float(t) + 0.1) for t in downbeats],
            ACCELERATING,
            simplify=1,
        )
        assert np.allclose([r.start for r in results], downbeats)

    @pytest.mark.parametrize(
        "simplify,expected",
        # STEADY runs at 0.5s per beat. The floor is the *shortest value the
        # level admits*, which since T39 is the triplet member, not the
        # binary one: a triplet 16th is 1/6 beat, a triplet 8th 1/3 beat,
        # and level 3 has nothing to triplet against so stays a quarter.
        [(1, 0.5 / 6), (2, 0.5 / 3), (3, 0.5)],
    )
    def test_simplify_selects_the_grid_resolution(self, simplify, expected):
        # A note a hair past the beat is held for one grid step.
        [result] = quantize_notes([note(start=0.0, end=0.01)], STEADY, simplify=simplify)
        assert result.end - result.start == pytest.approx(expected)

    def test_coarser_grids_are_strictly_coarser(self):
        """Levels stay meaningfully different densities (T39 acceptance).

        Checked on the piano grid that actually snaps notes, not on the
        binary table the lead sheet still uses -- admitting triplets could
        have collapsed two levels together, and this is what would catch it.
        """
        floors = [1.0 / max(ALLOWED_SUBDIVISIONS[level]) for level in (1, 2, 3)]
        assert floors[0] < floors[1] < floors[2]
        assert SUBDIVISIONS_PER_BEAT[1] > SUBDIVISIONS_PER_BEAT[2] > SUBDIVISIONS_PER_BEAT[3]

    def test_no_note_survives_shorter_than_the_grid(self):
        """AC7, restated for a grid that admits triplets.

        The floor is the shortest value the level can notate. At
        `--simplify=2` that is the triplet 8th (1/3 beat = 0.1667s at 0.5s
        per beat), not the straight 8th -- a triplet 8th is a legitimate
        value, so refusing to emit one would be the bug.
        """
        floor = 0.5 / max(ALLOWED_SUBDIVISIONS[2])
        tiny = [note(start=0.0, end=0.001), note(start=1.0, end=1.004)]
        for result in quantize_notes(tiny, STEADY, simplify=2):
            assert result.end - result.start >= floor - 1e-9

    def test_same_pitch_notes_never_overlap_after_snapping(self):
        # Both round toward each other; the first must be truncated.
        crowded = [note(pitch=60, start=0.0, end=0.74), note(pitch=60, start=0.76, end=1.4)]
        results = quantize_notes(crowded, STEADY, simplify=2)
        by_time = sorted(results, key=lambda n: n.start)
        for earlier, later in itertools.pairwise(by_time):
            if earlier.pitch == later.pitch:
                assert earlier.end <= later.start + 1e-9

    def test_different_pitches_may_overlap(self):
        chord = [note(pitch=60, start=0.0, end=1.0), note(pitch=64, start=0.0, end=1.0)]
        results = quantize_notes(chord, STEADY, simplify=2)
        assert len(results) == 2
        assert all(r.start == pytest.approx(0.0) for r in results)

    def test_velocity_and_pitch_are_preserved(self):
        [result] = quantize_notes([note(pitch=42, velocity=99)], STEADY)
        assert (result.pitch, result.velocity) == (42, 99)

    def test_empty_input_returns_empty(self):
        assert quantize_notes([], STEADY) == []

    def test_unknown_simplify_level_raises(self):
        with pytest.raises(StageError, match="simplify"):
            quantize_notes([note()], STEADY, simplify=7)

    def test_too_few_beats_raises(self):
        with pytest.raises(StageError, match="at least 2 beats"):
            quantize_notes([note()], np.array([0.0]))

    def test_unsorted_or_duplicated_beats_are_tolerated(self):
        messy = np.array([1.0, 0.0, 0.5, 0.5, 1.5])
        [result] = quantize_notes([note(start=0.54, end=1.0)], messy, simplify=2)
        assert result.start == pytest.approx(0.5)


class TestQuantizeMidi:
    def _midi(self, notes, is_drum=False):
        midi = pretty_midi.PrettyMIDI()
        instrument = pretty_midi.Instrument(program=0, is_drum=is_drum)
        instrument.notes.extend(notes)
        midi.instruments.append(instrument)
        return midi

    def test_quantizes_notes_in_place_of_the_originals(self):
        result = quantize_midi(self._midi([note(start=0.54, end=1.02)]), STEADY, simplify=2)
        assert result.instruments[0].notes[0].start == pytest.approx(0.5)

    def test_does_not_mutate_the_input(self):
        source = self._midi([note(start=0.54, end=1.02)])
        quantize_midi(source, STEADY, simplify=2)
        assert source.instruments[0].notes[0].start == pytest.approx(0.54)

    def test_drum_tracks_are_left_alone(self):
        source = self._midi([note(start=0.54, end=1.02)], is_drum=True)
        result = quantize_midi(source, STEADY, simplify=2)
        assert result.instruments[0].notes[0].start == pytest.approx(0.54)


class TestRebaseToSteadyTempo:
    """A score is notation, not a recording: barlines belong on a steady
    grid. A MIDI carries one tempo, so performance drift written into it
    slides notes off the beat and inflates the bar count."""

    def test_beats_land_exactly_one_quarter_apart(self):
        # ACCELERATING drifts from 1.0s to 0.6s per beat; at 60 BPM every
        # beat must come out exactly 1.0s apart regardless.
        on_beats = [note(start=float(t), end=float(t) + 0.1) for t in ACCELERATING]

        rebased = rebase_to_steady_tempo(on_beats, ACCELERATING, tempo=60.0)

        assert np.allclose([n.start for n in rebased], np.arange(len(ACCELERATING)) * 1.0)

    def test_tempo_sets_the_seconds_per_beat(self):
        on_beats = [note(start=float(t), end=float(t) + 0.1) for t in ACCELERATING]

        rebased = rebase_to_steady_tempo(on_beats, ACCELERATING, tempo=120.0)

        # 120 BPM is half a second per beat.
        assert np.allclose([n.start for n in rebased], np.arange(len(ACCELERATING)) * 0.5)

    def test_an_offbeat_stays_halfway_between_its_beats(self):
        # Midway between beat 2 (1.9s) and beat 3 (2.7s) in performance time.
        [rebased] = rebase_to_steady_tempo([note(start=2.3, end=2.4)], ACCELERATING, tempo=60.0)
        assert rebased.start == pytest.approx(2.5)

    def test_drift_is_removed_not_merely_reduced(self):
        """The failure this fixes: with a wrong single tempo the error
        accumulates across the piece rather than staying local."""
        on_beats = [note(start=float(t), end=float(t) + 0.1) for t in ACCELERATING]

        rebased = rebase_to_steady_tempo(on_beats, ACCELERATING, tempo=60.0)

        spacings = np.diff([n.start for n in rebased])
        assert np.allclose(spacings, spacings[0])  # perfectly even

    def test_pitch_and_velocity_survive(self):
        [rebased] = rebase_to_steady_tempo([note(pitch=42, velocity=99)], STEADY, tempo=120.0)
        assert (rebased.pitch, rebased.velocity) == (42, 99)

    def test_empty_input_returns_empty(self):
        assert rebase_to_steady_tempo([], STEADY, tempo=120.0) == []

    def test_non_positive_tempo_raises(self):
        with pytest.raises(StageError, match="Tempo"):
            rebase_to_steady_tempo([note()], STEADY, tempo=0.0)


class TestTripletGrid:
    """T39 / AC18. Twelve sub-beats admit triplets; TRIPLET_BIAS stops them
    being invented (AC7). These two criteria pull against each other, so the
    cases below pin both sides of the boundary, not just the happy one."""

    def beat_positions(self, results):
        return to_beat_space(np.array([n.start for n in results]), STEADY)

    def test_a_triplet_passage_round_trips_as_a_triplet(self):
        """AC18: three notes across one beat land on exact thirds."""
        third = 0.5 / 3  # STEADY is 0.5s per beat
        played = [
            note(pitch=60, start=0.0, end=third),
            note(pitch=62, start=third, end=2 * third),
            note(pitch=64, start=2 * third, end=0.5),
        ]

        positions = self.beat_positions(quantize_notes(played, STEADY, simplify=2))

        assert positions == pytest.approx([0.0, 1 / 3, 2 / 3], abs=1e-9)

    def test_straight_eighths_stay_straight(self):
        played = [note(pitch=60, start=0.0, end=0.25), note(pitch=62, start=0.25, end=0.5)]

        positions = self.beat_positions(quantize_notes(played, STEADY, simplify=2))

        assert positions == pytest.approx([0.0, 0.5], abs=1e-9)

    def test_a_late_eighth_is_not_promoted_to_a_triplet(self):
        """AC7. 0.42 of a beat is nearer the triplet position (1/3) than the
        eighth (1/2), and without TRIPLET_BIAS it would be notated as one."""
        played = [note(start=0.42 * 0.5, end=0.5)]

        [position] = self.beat_positions(quantize_notes(played, STEADY, simplify=2))

        assert position == pytest.approx(0.5)

    def test_a_real_triplet_still_wins_despite_the_bias(self):
        """The bias is a penalty, not a veto: 1/3 is 1/6 of a beat clear of
        the nearest binary position, far outside the 1/24 margin."""
        played = [note(start=(1 / 3) * 0.5, end=0.5)]

        [position] = self.beat_positions(quantize_notes(played, STEADY, simplify=2))

        assert position == pytest.approx(1 / 3)

    def test_the_coarsest_level_admits_no_triplets_at_all(self):
        offsets, is_binary = _grid(3)

        assert list(offsets) == [0.0, 1.0]
        assert all(is_binary)

    def test_every_level_admits_both_families_except_the_coarsest(self):
        for level in (1, 2):
            _, is_binary = _grid(level)
            assert is_binary.any(), f"level {level} lost its binary positions"
            assert not is_binary.all(), f"level {level} admits no triplets"


class TestDownbeatReset:
    """D9. The module claimed downbeat-relative snapping without doing it."""

    def test_onsets_are_measured_from_the_containing_downbeat(self):
        downbeats = np.array([0.0, 2.0, 4.0])
        played = [note(start=2.26, end=2.6), note(start=4.26, end=4.6)]

        with_reset = quantize_notes(played, STEADY, simplify=2, downbeats=downbeats)

        # Both sit the same distance past their own downbeat, so both must
        # land on the same offset within their bar.
        offsets = [
            round(to_beat_space(np.array([n.start]), STEADY)[0] % 1.0, 9) for n in with_reset
        ]
        assert offsets[0] == offsets[1]

    def test_an_even_beat_track_is_unchanged_by_the_reset(self):
        """The reset is a no-op on a perfectly even grid -- which is why D9
        was harmless rather than wrong. It stops being a no-op the moment the
        beat track is uneven."""
        played = [note(start=0.26, end=0.6), note(start=1.26, end=1.6)]

        without = quantize_notes(played, STEADY, simplify=2)
        with_reset = quantize_notes(played, STEADY, simplify=2, downbeats=np.array([0.0, 2.0]))

        assert [n.start for n in without] == pytest.approx([n.start for n in with_reset])

    def test_downbeats_are_optional(self):
        assert quantize_notes([note()], STEADY, simplify=2, downbeats=None)


class TestOverlapResolutionLosesNothing:
    """T41. Snapping used to drop a note that landed inside the next note of
    the same pitch, logging it at `debug` -- silent note loss."""

    def test_a_swallowed_note_is_merged_not_dropped(self):
        """The exact case the old code dropped: a short note the following
        note of that pitch entirely covers after snapping."""
        swallowed = [note(pitch=60, start=0.02, end=0.05), note(pitch=60, start=0.0, end=1.0)]

        stats = {}
        results = quantize_notes(swallowed, STEADY, simplify=2, stats=stats)

        assert stats["dropped_notes"] == 0
        assert len(results) == 1
        assert (results[0].start, results[0].end) == pytest.approx((0.0, 1.0))

    def test_well_formed_input_drops_nothing(self):
        crowded = [
            note(pitch=60, start=0.0, end=0.74),
            note(pitch=60, start=0.76, end=1.4),
            note(pitch=62, start=0.0, end=0.3),
        ]

        stats = {}
        quantize_notes(crowded, STEADY, simplify=2, stats=stats)

        assert stats["dropped_notes"] == 0

    def test_a_degenerate_note_is_counted_rather_than_hidden(self):
        """The counter is real, exercised against the resolver directly.

        `pretty_midi.Note` refuses to construct `end <= start`, so this goes
        through `QuantizedNote` -- the resolver still has to defend against a
        degenerate span reaching it from anywhere else.
        """
        degenerate = [
            QuantizedNote(pitch=60, start=1.0, end=1.0, velocity=80),
            QuantizedNote(pitch=62, start=0.0, end=0.5, velocity=80),
        ]

        resolved, dropped = _resolve_same_pitch_overlaps(degenerate)

        assert dropped == 1
        assert [n.pitch for n in resolved] == [62]

    def test_quantization_itself_can_no_longer_drop_anything(self):
        """Stronger than T41 asked for: the duration clamp runs *before* the
        resolver, so no note can arrive degenerate and the drop path is
        unreachable from `quantize_notes`. The counter stays as a guard, and
        this pins the reason it should read zero."""
        rng = np.random.default_rng(7)
        awkward = [_random_note(rng, low=48, high=84, span=4.0, duration=1e-6) for _ in range(200)]

        stats = {}
        quantize_notes(awkward, STEADY, simplify=2, stats=stats)

        assert stats["dropped_notes"] == 0

    def test_a_dense_fixture_conserves_every_attack(self):
        """Note-count conservation on a dense fixture (T41 acceptance).

        Output cannot simply equal input: the grid legitimately fuses two
        notes of one pitch that snapped onto the same onset -- they were one
        attack in the performance. So the invariant is that every distinct
        (pitch, snapped onset) survives, and nothing is dropped.
        """
        rng = np.random.default_rng(0)
        dense = [_random_note(rng, low=48, high=84, span=4.0) for _ in range(300)]

        stats = {}
        results = quantize_notes(dense, STEADY, simplify=2, stats=stats)

        assert stats["dropped_notes"] == 0
        assert len(results) == len({(n.pitch, round(n.start, 9)) for n in results})

    def test_no_two_notes_of_a_pitch_overlap_on_a_dense_fixture(self):
        rng = np.random.default_rng(1)
        dense = [
            # Few pitches, so collisions are frequent.
            _random_note(rng, low=58, high=64, span=3.0)
            for _ in range(200)
        ]

        results = quantize_notes(dense, STEADY, simplify=2)

        for pitch in {n.pitch for n in results}:
            spans = sorted(
                ((n.start, n.end) for n in results if n.pitch == pitch), key=lambda s: s[0]
            )
            for (_, earlier_end), (later_start, _) in itertools.pairwise(spans):
                assert earlier_end <= later_start + 1e-9

    def test_stats_is_optional(self):
        assert quantize_notes([note()], STEADY, simplify=2)


class TestTheGridFloorSurvivesOverlapResolution:
    """AC7, and the interaction that broke it on real material.

    T39 clamps durations up to the level's floor (step 2), and T41 resolves
    same-pitch overlaps by truncating the earlier note (step 3). Step 3 had no
    floor of its own, so it undid step 2: 21 notes reached the engraved score
    at 1/6 beat under a 1/3 grid. The clamp was never wrong; it just was not
    the last word.
    """

    def beat_durations(self, results, beats=None):
        beats = STEADY if beats is None else beats
        starts = to_beat_space(np.array([n.start for n in results]), beats)
        ends = to_beat_space(np.array([n.end for n in results]), beats)
        return ends - starts

    def test_truncation_never_takes_a_note_below_the_floor(self):
        """Two attacks closer together than the grid can express: truncating
        the first to the second's onset would leave it under the floor."""
        floor = 1.0 / max(ALLOWED_SUBDIVISIONS[2])
        crowded = [
            note(pitch=60, start=0.0, end=0.9),
            note(pitch=60, start=0.09, end=1.2),
        ]

        results = quantize_notes(crowded, STEADY, simplify=2)

        assert all(d >= floor - 1e-9 for d in self.beat_durations(results))

    @pytest.mark.parametrize("simplify", [1, 2, 3])
    def test_the_floor_holds_at_every_level_on_dense_material(self, simplify):
        floor = 1.0 / max(ALLOWED_SUBDIVISIONS[simplify])
        rng = np.random.default_rng(11)
        dense = [_random_note(rng, low=58, high=64, span=6.0) for _ in range(300)]

        results = quantize_notes(dense, STEADY, simplify=simplify)

        durations = self.beat_durations(results)
        assert durations.min() >= floor - 1e-9, f"shortest {durations.min()}"

    def test_nothing_is_dropped_while_enforcing_the_floor(self):
        """The floor must be met by merging, not by discarding -- silent note
        loss is what T41 was about."""
        rng = np.random.default_rng(12)
        dense = [_random_note(rng, low=58, high=62, span=4.0) for _ in range(200)]

        stats = {}
        quantize_notes(dense, STEADY, simplify=2, stats=stats)

        assert stats["dropped_notes"] == 0

    def test_the_floor_is_enforced_in_beats_not_seconds(self):
        """On an uneven beat track a single seconds-per-beat is wrong
        somewhere. Converting the floor with the median left notes at half
        the beats they needed, because their local beat was twice it.
        """
        # Second half runs at half the tempo of the first.
        uneven = np.concatenate([np.arange(0.0, 8.0, 0.5), np.arange(8.0, 24.0, 1.0)])
        floor = 1.0 / max(ALLOWED_SUBDIVISIONS[2])
        crowded = [
            note(pitch=60, start=12.0, end=12.9),
            note(pitch=60, start=12.12, end=14.0),
        ]

        results = quantize_notes(crowded, uneven, simplify=2)

        assert all(d >= floor - 1e-9 for d in self.beat_durations(results, uneven))
