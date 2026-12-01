"""R21a: tempo halve/double and note re-gridding on synthetic charts (no audio, no models)."""

import pytest

from t2.schema.analysis import (
    AnalysisFile,
    Detected,
    Provenance,
    RunInfo,
    SongAnalysis,
    Source,
)
from t2.schema.events import (
    Beat,
    Chart,
    DrumHit,
    Lyric,
    Note,
    Section,
    Span,
    SpanKind,
    TempoChange,
    TempoMap,
    TextEvent,
    TimeSignature,
    Track,
)
from t2.tempo import cli as tempo_cli
from t2.tempo import scale

RES = 480


def make_chart(bpms=((0, 120.0), (1920, 90.0), (3840, 150.0))) -> Chart:
    """Three tempo events, a time signature, and one event of every tick-bearing kind."""
    tm = TempoMap(resolution=RES)
    for tick, bpm in bpms:
        tm.tempos.append(TempoChange(time=0.0, bpm=bpm, tick=tick))
    for c in tm.tempos:
        c.time = tm.seconds_at(c.tick)
    tm.time_signatures = [TimeSignature(time=0.0, numerator=4, denominator=4, tick=0)]
    tm.beats = [Beat(time=0.5 * k, downbeat=k % 4 == 0) for k in range(8)]

    def t(tick):
        return tm.seconds_at(tick)

    notes = [
        Note(onset=t(k), offset=t(k + 100), lane=0, tick=k, tick_end=k + 100)
        for k in (0, 480, 2400, 4000, 4321)
    ]
    hits = [DrumHit(time=t(k), lane=1, tick=k) for k in (240, 1920, 3841)]
    lyrics = [Lyric(time=t(960), text="a", tick=960)]
    spans = [Span(kind=SpanKind.SOLO, start=t(1920), end=t(2880), tick=1920, tick_end=2880)]
    texts = [TextEvent(time=t(480), text="x", tick=480)]
    return Chart(
        tempo=tm,
        format="chart",
        tracks=[
            Track(part="guitar", difficulty="expert", notes=notes, spans=spans),
            Track(part="drums", difficulty="expert", hits=hits, text_events=texts),
            Track(part="vocals", difficulty="expert", lyrics=lyrics),
        ],
        sections=[Section(start=t(1920), name="Chorus", tick=1920)],
    )


def all_ticks(c: Chart, tempo: bool = True) -> list[int]:
    out = [x.tick for x in c.tempo.tempos] if tempo else []
    out += [x.tick for x in c.tempo.time_signatures]
    out += [s.tick for s in c.sections]
    for tr in c.tracks:
        out += [n.tick for n in tr.notes] + [n.tick_end for n in tr.notes]
        out += [h.tick for h in tr.hits] + [ly.tick for ly in tr.lyrics]
        out += [s.tick for s in tr.spans] + [s.tick_end for s in tr.spans]
        out += [e.tick for e in tr.text_events]
    return out


def all_seconds(c: Chart) -> list[float]:
    out = [x.time for x in c.tempo.tempos]
    out += [s.start for s in c.sections]
    for tr in c.tracks:
        out += [n.onset for n in tr.notes] + [n.offset for n in tr.notes]
        out += [h.time for h in tr.hits] + [ly.time for ly in tr.lyrics]
        out += [s.start for s in tr.spans] + [s.end for s in tr.spans]
    return out


def seconds_of_ticks(c: Chart) -> list[float]:
    return [c.tempo.seconds_at(t) for t in all_ticks(c, tempo=False)]


def test_factor_must_be_half_or_double():
    for bad in (1, 3, 0, -2, 0.25):
        with pytest.raises(ValueError):
            scale.check_factor(bad)
    assert scale.check_factor(2) == 2.0 and scale.check_factor(0.5) == 0.5


def test_double_doubles_every_bpm_and_every_tick():
    c = make_chart()
    d = scale.regrid_chart(c, 2)
    assert [x.bpm for x in d.tempo.tempos] == [240.0, 180.0, 300.0]
    assert all_ticks(d) == [2 * t for t in all_ticks(c)]
    assert d.tempo.resolution == RES
    assert all_seconds(d) == all_seconds(c)  # event times in seconds are untouched
    assert seconds_of_ticks(d) == pytest.approx(seconds_of_ticks(c), abs=1e-9)


def test_does_not_mutate_input_and_is_not_a_noop():
    c = make_chart()
    before = all_ticks(c)
    d = scale.regrid_chart(c, 2)
    assert all_ticks(c) == before
    assert all_ticks(d) != before and d is not c


def test_round_trip_restores_original():
    c = make_chart()
    back = scale.regrid_chart(scale.regrid_chart(c, 2), 0.5)
    assert all_ticks(back) == all_ticks(c)
    assert [x.bpm for x in back.tempo.tempos] == [x.bpm for x in c.tempo.tempos]
    assert back.tempo.beats == c.tempo.beats


def test_halve_rounds_odd_ticks_and_reports_it():
    c = make_chart()
    rep = scale.ScaleReport()
    h = scale.regrid_chart(c, 0.5, report=rep)
    assert [x.bpm for x in h.tempo.tempos] == [60.0, 45.0, 75.0]
    assert rep.rounded >= 2  # ticks 4321 and 3841 are odd
    assert 0 < rep.max_time_error_s < 0.002  # half a new tick
    for a, b in zip(c.tracks[0].notes, h.tracks[0].notes, strict=True):
        assert b.tick == (a.tick + 1) // 2  # half up


def test_missing_tick0_event_gets_scaled_default():
    c = make_chart(bpms=((960, 100.0),))
    d = scale.regrid_chart(c, 2)
    # the implicit 120 bpm before the first event is written out at 240
    assert [(x.tick, x.bpm) for x in d.tempo.tempos] == [(0, 240.0), (1920, 200.0)]


def test_section_range_scales_only_that_stretch():
    c = make_chart()
    s0, s1 = c.tempo.seconds_at(1920), c.tempo.seconds_at(3840)
    d = scale.regrid_chart(c, ranges=[scale.ScaleRange(s0, s1, 2.0)])
    assert [(x.tick, x.bpm) for x in d.tempo.tempos] == [(0, 120.0), (1920, 180.0), (5760, 150.0)]
    notes = d.tracks[0].notes
    assert [n.tick for n in notes[:2]] == [0, 480]  # before the range
    assert notes[2].tick == 1920 + 2 * (2400 - 1920)  # inside
    assert notes[3].tick == 5760 + (4000 - 3840)  # after, shifted by the extra beats
    assert seconds_of_ticks(d) == pytest.approx(seconds_of_ticks(c), abs=1e-9)


def test_range_boundary_adds_event_inside_a_tempo_segment():
    c = make_chart(bpms=((0, 120.0),))
    d = scale.regrid_chart(c, ranges=[scale.ScaleRange(2.0, 4.0, 0.5)])  # ticks 1920..3840
    assert [(x.tick, x.bpm) for x in d.tempo.tempos] == [(0, 120.0), (1920, 60.0), (2880, 120.0)]
    assert seconds_of_ticks(d) == pytest.approx(seconds_of_ticks(c), abs=1e-9)


def test_two_ranges_open_end_and_overlap_rejected():
    c = make_chart(bpms=((0, 100.0),))
    rs = [scale.ScaleRange(1.0, 2.0, 2.0), scale.ScaleRange(3.0, None, 0.5)]
    d = scale.regrid_chart(c, ranges=rs)
    assert [x.bpm for x in d.tempo.tempos] == [100.0, 200.0, 100.0, 50.0]
    assert seconds_of_ticks(d) == pytest.approx(seconds_of_ticks(c), abs=2e-3)
    with pytest.raises(ValueError):
        scale.regrid_chart(c, ranges=[scale.ScaleRange(1, 3, 2.0), scale.ScaleRange(2, 4, 2.0)])
    with pytest.raises(ValueError):
        scale.regrid_chart(c, 2, ranges=rs)


def test_range_round_trip():
    c = make_chart()
    there = scale.regrid_chart(c, ranges=[scale.ScaleRange(1.5, 4.5, 2.0)])
    # the new map has the doubled stretch; undo it over the same chart seconds
    back = scale.regrid_chart(there, ranges=[scale.ScaleRange(1.5, 4.5, 0.5)])
    assert all_ticks(back) == all_ticks(c)
    assert [(x.tick, x.bpm) for x in back.tempo.tempos] == [(x.tick, x.bpm) for x in c.tempo.tempos]


def test_beats_densify_and_thin():
    beats = [Beat(time=float(k), downbeat=k % 4 == 0) for k in range(9)]
    dbl = scale.rescale_beats(beats, [scale.ScaleRange(0.0, None, 2.0)])
    assert len(dbl) == 17 and dbl[1].time == 0.5 and dbl[1].downbeat is False
    half = scale.rescale_beats(beats, [scale.ScaleRange(0.0, None, 0.5)])
    assert [b.time for b in half] == [0.0, 2.0, 4.0, 6.0, 8.0]
    assert scale.rescale_beats(dbl, [scale.ScaleRange(0.0, None, 0.5)]) == beats


# -- analysis.json ---------------------------------------------------------------------------


def make_analysis() -> AnalysisFile:
    def pend(n):
        return Detected(by=Provenance(detector=n))

    af = AnalysisFile(
        source=Source("file", "x.wav", "0" * 64, 60.0, 44100, 1, "source.wav"),
        song=SongAnalysis(*(pend(n) for n in ("t", "tempo", "k", "c", "s", "l"))),
        run=RunInfo("t", "2026-12-01T00:00:00+00:00", "cpu", 1.0),
    )
    af.song.tempo = Detected(
        by=Provenance(detector="strum.tempo", version="1", settings={"cross_check": "beat_this"}),
        status="ok",
        confidence=0.8,
        value=TempoMap(
            tempos=[TempoChange(0.1, 80.0), TempoChange(30.0, 100.0)],
            time_signatures=[TimeSignature(0.1, 4, 4)],
            beats=[Beat(0.1 + 0.75 * k, k % 4 == 0, 0.9) for k in range(8)],
        ),
    )
    af.song.sections = Detected(
        by=Provenance(detector="strum.sections"),
        status="ok",
        value=[Section(0.0, "Intro"), Section(10.0, "Chorus"), Section(20.0, "Verse")],
    )
    return af


def test_scale_analysis_marks_override_and_scales_bpm():
    af = make_analysis()
    info = scale.scale_analysis(af, 2, version="9")
    f = af.song.tempo
    assert [c.bpm for c in f.value.tempos] == [160.0, 200.0]
    assert info["bpm_before"] == [80.0, 100.0]
    assert f.by.source == "override" and f.by.detector == scale.DETECTOR and f.by.version == "9"
    assert f.by.settings["tempo_scale"]["detected_by"]["detector"] == "strum.tempo"
    assert f.by.settings["cross_check"] == "beat_this"  # earlier settings kept
    assert f.confidence is None and f.status == "ok"
    assert len(f.value.beats) == 15
    scale.scale_analysis(af, 0.5)  # a second step keeps the original detector, not the override
    assert [c.bpm for c in af.song.tempo.value.tempos] == [80.0, 100.0]
    assert af.song.tempo.by.settings["tempo_scale"]["detected_by"]["detector"] == "strum.tempo"
    assert len(af.song.tempo.by.settings["tempo_scale"]["steps"]) == 2
    assert af.song.tempo.value.beats == make_analysis().song.tempo.value.beats


def test_scale_analysis_section_by_name_and_failed_field():
    af = make_analysis()
    assert scale.resolve_section(af.song.sections.value, "chorus") == (10.0, 20.0)
    r = tempo_cli.parse_section("Chorus=0.5", af.song.sections.value)
    assert (r.start, r.end, r.factor) == (10.0, 20.0, 0.5)
    r2 = tempo_cli.parse_section("5.5-=2", af.song.sections.value)
    assert (r2.start, r2.end) == (5.5, None)
    scale.scale_analysis(af, ranges=[r])
    assert [(c.time, c.bpm) for c in af.song.tempo.value.tempos] == [
        (0.1, 80.0),
        (10.0, 40.0),
        (20.0, 80.0),
        (30.0, 100.0),
    ]
    with pytest.raises(SystemExit):
        tempo_cli.parse_section("Bridge=2", af.song.sections.value)
    with pytest.raises(SystemExit):
        tempo_cli.parse_section("Chorus=3", af.song.sections.value)
    bad = make_analysis()
    bad.song.tempo.status, bad.song.tempo.value = "failed", None
    with pytest.raises(ValueError):
        scale.scale_analysis(bad, 2)


def test_cli_end_to_end(tmp_path):
    from t2.cli import main
    from t2.schema import io

    p = tmp_path / "analysis.json"
    io.dump(make_analysis(), p)
    assert main(["tempo-scale", "--analysis", str(p), "--tempo-scale", "2"]) == 0
    af = io.load(p)
    assert af.song.tempo.by.source == "override"
    assert [c.bpm for c in af.song.tempo.value.tempos] == [160.0, 200.0]
    assert main(["tempo-scale", "--analysis", str(p), "--tempo-scale", "0.5"]) == 0
    assert [c.bpm for c in io.load(p).song.tempo.value.tempos] == [80.0, 100.0]
    with pytest.raises(SystemExit):
        main(["tempo-scale", "--analysis", str(p)])
