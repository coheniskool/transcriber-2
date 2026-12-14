"""T17a: builder interface, chart tempo map and the guitar Expert policy. Synthetic analyses only."""

from pathlib import Path

import pytest

from t2.charts.builder import (
    BuildContext,
    ChartSettings,
    build_chart,
    chart_tempo,
    check_published,
    failing_by_severity,
    snap_onsets,
)
from t2.charts.guitar import (
    GuitarBuilder,
    GuitarPolicy,
    contour_lanes,
    lane_cuts,
    natural_kinds,
)
from t2.charts.midi_notes import read_midi_chart
from t2.charts.midi_write import write_midi_chart
from t2.schema.analysis import AnalysisFile, Detected, Provenance, RunInfo, SongAnalysis, Source
from t2.schema.events import (
    BLUE,
    GREEN,
    OPEN,
    ORANGE,
    RED,
    YELLOW,
    Note,
    TempoChange,
    TempoMap,
    TimeSignature,
    Track,
)

BPM = 120.0
SPB = 60.0 / BPM


def analysis(notes: list[Note], *, t0: float = 0.1, tempos=None, sigs=None) -> AnalysisFile:
    pending = Detected(by=Provenance(detector="x"))
    tm = TempoMap(
        tempos=tempos or [TempoChange(time=t0, bpm=BPM)],
        time_signatures=sigs or [TimeSignature(time=t0, numerator=4, denominator=4)],
    )
    song = SongAnalysis(
        tuning=pending,
        tempo=Detected(by=Provenance(detector="strum.tempo"), status="ok", value=tm),
        key=pending,
        chords=pending,
        sections=pending,
        lyrics=pending,
    )
    guitar = Detected(
        by=Provenance(detector="strum.guitar"),
        status="ok",
        value=Track(part="guitar", notes=notes),
    )
    return AnalysisFile(
        source=Source("file", "song.flac", "0" * 64, 60.0, 44100, 2, None, "T", "A"),
        song=song,
        run=RunInfo("test", "2026-01-01T00:00:00+00:00", "cpu", 0.0),
        parts={"guitar": guitar},
    )


def beat(i: float, t0: float = 0.1) -> float:
    return t0 + i * SPB


def n(i: float, lane: int | None = None, length: float = 0.0, *, pitch=None, conf=0.9) -> Note:
    return Note(onset=beat(i), offset=beat(i + length), lane=lane, pitch=pitch, confidence=conf)


# ── Tempo map ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("t0", [0.0, 0.1, 0.4, 1.3])
def test_chart_tempo_tick_zero_is_audio_zero_and_beats_land_on_ticks(t0):
    tm = chart_tempo(analysis([], t0=t0))
    assert tm.resolution == 480 and tm.tempos[0].tick == 0 and tm.seconds_at(0) == 0.0
    for k in range(4, 40):  # every detected beat after the lead-in is a whole-beat tick
        t = t0 + k * SPB
        tick = tm.tick_at(t)
        assert tick % 480 == 0 and abs(tm.seconds_at(tick) - t) < 1e-6
    assert tm.tempos[0].bpm >= BPM - 1e-6
    assert tm.time_signatures[-1].tick == tm.tick_at(t0)  # the first downbeat starts a measure


def test_chart_tempo_change_lands_exactly_and_signatures_align():
    tempos = [TempoChange(time=0.0, bpm=120.0), TempoChange(time=10.013, bpm=140.0)]
    sigs = [
        TimeSignature(time=0.0, numerator=4, denominator=4),
        TimeSignature(time=6.1, numerator=3, denominator=4),  # off a measure start
    ]
    tm = chart_tempo(analysis([], tempos=tempos, sigs=sigs))
    change = tm.tempos[-1]
    assert change.tick % 120 == 0 and abs(tm.seconds_at(change.tick) - 10.013) < 1e-9
    ts = tm.time_signatures
    assert [(s.numerator, s.tick % (4 * 480)) for s in ts] == [(4, 0), (3, 0)]


def test_chart_tempo_pickup_makes_first_downbeat_a_measure_start():
    tm = chart_tempo(analysis([], t0=0.05 + 2 * SPB))  # downbeat on the third beat
    ts = tm.time_signatures
    assert [(s.tick, s.numerator) for s in ts] == [(0, 3), (3 * 480, 4)]
    assert abs(tm.seconds_at(3 * 480) - (0.05 + 2 * SPB)) < 1e-9


def test_snap_onsets_one_grid_per_beat():
    res = 480
    # a triplet beat and a 16th beat: no 1/12-beat mix inside either
    got = snap_onsets([0, 158, 322, 480, 602, 719, 838], res)
    assert got == [0, 160, 320, 480, 600, 720, 840]


# ── Lanes ───────────────────────────────────────────────────────────────────────


def test_contour_follows_pitch_direction_and_repeats():
    pitches = [52, 55, 57, 59, 57, 57, 64, 52]
    lanes = contour_lanes([(i * 0.25, [p]) for i, p in enumerate(pitches)])
    flat = [ls[0] for ls in lanes]
    for a, b, pa, pb in zip(flat, flat[1:], pitches, pitches[1:], strict=False):
        if pb > pa:
            assert b > a or b == 4
        elif pb < pa:
            assert b < a or b == 0
        else:
            assert b == a
    assert all(0 <= x <= 4 for x in flat)


def test_contour_chords_take_adjacent_lanes_and_fit():
    lanes = contour_lanes([(0.0, [40, 47, 52]), (0.5, [76, 83]), (1.0, [60])])
    assert lanes[0] == list(range(lanes[0][0], lanes[0][0] + 3))
    assert lanes[1][-1] <= 4 and len(lanes[1]) == 2


def test_lane_cuts_follow_weights():
    assert lane_cuts() == pytest.approx([0.2, 0.4, 0.6, 0.8])
    assert lane_cuts([4, 1, 1, 1, 1])[0] == pytest.approx(0.5)


# ── HOPOs ───────────────────────────────────────────────────────────────────────


def test_natural_kinds_match_clone_hero_rule():
    on = [
        (0, frozenset({GREEN})),
        (120, frozenset({RED})),  # close, new note: HOPO
        (240, frozenset({RED})),  # same note: strum
        (480, frozenset({GREEN, RED})),  # chord: strum
        (600, frozenset({RED})),  # note of the previous chord: strum
        (720, frozenset({YELLOW})),  # HOPO
        (1200, frozenset({BLUE})),  # far: strum
    ]
    assert natural_kinds(on, 161) == ["strum", "hopo", "strum", "strum", "strum", "hopo", "strum"]


# ── Guitar builder ──────────────────────────────────────────────────────────────


def build(notes, policy=None, settings=None):
    chart, results = build_chart(
        analysis(notes), [GuitarBuilder(policy=policy or GuitarPolicy())], settings
    )
    return chart, results[0]


def by_tick(track):
    out = {}
    for x in track.notes:
        out.setdefault(x.tick, []).append(x)
    return out


def test_chord_shapes_fixed():
    notes = [
        n(0, OPEN), n(0, RED),  # open in a chord: dropped
        n(2, GREEN), n(2, RED), n(2, YELLOW), n(2, BLUE, conf=0.1),  # 4 gems: weakest dropped
        n(4, GREEN), n(4, YELLOW), n(4, ORANGE),  # green+orange 3-chord: orange to blue
    ]  # fmt: skip
    chart, res = build(notes)
    groups = by_tick(chart.tracks[0])
    lanes = [sorted(x.lane for x in g) for _, g in sorted(groups.items())]
    assert lanes == [[RED], [GREEN, RED, YELLOW], [GREEN, YELLOW, BLUE]]
    assert res.log["open_removed_from_chord"] == 1 and res.log["chord_gem_dropped"] == 1
    assert res.log["chord_green_orange_reshaped"] == 1
    assert sum("chart_edit" in f.flags for f in res.flags) >= 1


def test_sustains_keep_gaps_and_short_notes_are_under_cutoff():
    notes = [n(0, GREEN, 2.0), n(1.5, RED, 0.1), n(4, YELLOW, 1.0), n(4, BLUE, 1.0), n(8, GREEN)]
    chart, res = build(notes)
    t = chart.tracks[0]
    groups = sorted(by_tick(t).items())
    cutoff = ChartSettings().sustain_cutoff
    (t0, g0), (t1, g1), (t2, g2), (_t3, _) = groups
    end0 = g0[0].tick_end
    assert end0 - t0 > cutoff and t1 - end0 >= 60  # cut back to leave 1/32 note
    assert g1[0].tick_end - t1 == 30  # short note: 1/64 note, no sustain
    assert {x.tick_end for x in g2} == {t2 + 480}  # chord: one length
    assert res.log["sustains"] == 2


def test_c3_option_drops_sustains_before_close_onsets():
    notes = [n(0, GREEN, 0.6), n(0.625, RED), n(2, YELLOW, 1.0), n(4, GREEN)]
    _, default = build(notes)
    _, c3 = build(notes, GuitarPolicy(c3_min_ioi=True))
    assert default.log["sustains"] == 2 and c3.log["sustains"] == 1
    assert c3.log["sustain_dropped_c3_ioi"] == 1


def test_eighthnote_hopo_setting_changes_threshold_and_kinds():
    notes = [n(0, GREEN), n(0.5, RED), n(1.0, YELLOW)]
    chart, _ = build(notes)
    assert [x.kind for x in chart.tracks[0].notes] == ["strum"] * 3
    eighth = ChartSettings(eighthnote_hopo=True)
    chart, _ = build(notes, settings=eighth)
    assert [x.kind for x in chart.tracks[0].notes] == ["strum", "hopo", "hopo"]
    assert chart.tracks[0].settings["hopo_threshold_ticks"] == 241
    assert eighth.ini_fields() == {"hopo_frequency": 241, "eighthnote_hopo": True}


def test_pitch_only_notes_get_contour_lanes_and_flags():
    pitches = [52, 55, 57, 59, 60, 59, 57, 55]
    notes = [n(i, pitch=p) for i, p in enumerate(pitches)]
    chart, res = build(notes)
    lanes = [x.lane for x in chart.tracks[0].notes]
    assert lanes[:5] == sorted(lanes[:5]) and len(set(lanes)) >= 3
    assert res.log["lanes_from_contour"] == len(pitches)
    assert any("lane_from_contour" in f.flags for f in res.flags)


def test_priors_never_touch_strum_lanes_and_are_off_by_default():
    notes = [n(i, lane) for i, lane in enumerate([GREEN, RED, YELLOW, BLUE, ORANGE])]
    priors = {"parts": {"guitar": {"expert": {"pooled": {"features": {
        f"lane_share_{k}": [0, 0, 0, 0, 0.9 if k == 0 else 0.025, 0, 0] for k in range(5)
    }}}}}}  # fmt: skip
    base, _ = build(notes)
    with_priors, res = build(notes, GuitarPolicy(use_priors=True, priors=priors))
    lanes = [x.lane for x in with_priors.tracks[0].notes]
    assert lanes == [x.lane for x in base.tracks[0].notes] == [GREEN, RED, YELLOW, BLUE, ORANGE]
    assert any("not applied" in s for s in res.notes)
    assert GuitarPolicy().use_priors is False


def test_low_confidence_flags_carry_score():
    notes = [n(i, GREEN if i % 2 else RED, conf=0.9) for i in range(20)]
    notes[7].confidence = 0.2
    _, res = build(notes)
    low = [f for f in res.flags if "low_confidence" in f.flags]
    assert low and low[0].score == pytest.approx(0.2) and low[0].target == "chart.guitar.expert"
    assert low[0].start <= beat(7) <= low[0].end


def test_missing_part_gives_no_track():
    af = analysis([])
    af.parts["guitar"].status = "failed"
    af.parts["guitar"].value = None
    chart, results = build_chart(af, [GuitarBuilder()])
    assert chart.tracks == [] and results[0].track is None and results[0].notes


def test_builder_context_helpers():
    af = analysis([])
    ctx = BuildContext(af, chart_tempo(af))
    assert ctx.song_bpm() == pytest.approx(BPM)
    tick = ctx.tempo.tick_at(beat(8))
    g = ctx.ticks_before(tick, 40.0)
    assert (ctx.seconds(tick) - ctx.seconds(tick - g)) * 1000 >= 40.0


def test_built_chart_round_trips_midi_and_passes_published_rules(tmp_path: Path):
    notes = []
    for bar in range(16):  # a riff with chords, runs and held notes
        b = bar * 4
        notes += [n(b, GREEN, 0.9), n(b + 1, RED), n(b + 1.25, YELLOW), n(b + 1.5, RED)]
        notes += [n(b + 2, GREEN), n(b + 2, RED), n(b + 3, BLUE, 0.5), n(b + 3, ORANGE, 0.5)]
    settings = ChartSettings()
    chart, res = build(notes, settings=settings)
    results = check_published(chart)
    assert failing_by_severity(results)["error"] == 0
    assert failing_by_severity(results)["warning"] == 0, [r for r in results if r.failures]
    path = tmp_path / "notes.mid"
    write_midi_chart(chart, path)
    back = read_midi_chart(path, settings.ini_strings())
    got = sorted((x.tick, x.tick_end, x.lane, x.kind) for x in back.track("guitar", "expert").notes)
    assert got == sorted((x.tick, x.tick_end, x.lane, x.kind) for x in chart.tracks[0].notes)
    assert failing_by_severity(check_published(back))["error"] == 0
    assert res.log["natural_hopos"] > 0
