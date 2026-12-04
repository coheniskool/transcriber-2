"""R21d: reference tempo (`--reference-tempo`) and `TempoMap.origin_s`, on synthetic maps and audio."""

import json
from pathlib import Path

import mido
import pytest
from test_overrides_apply import OFFSET, PPQ, chart_times, make_analysis

from t2.cli import main
from t2.overrides.align import AlignResult
from t2.schema import io
from t2.schema.analysis import SCHEMA_VERSION
from t2.schema.events import TempoChange, TempoMap, TimeSignature
from t2.tempo import reference

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "analysis"


# -- schema: origin_s --------------------------------------------------------------------------


def _map(origin=0.0):
    return TempoMap(
        tempos=[TempoChange(0.0, 120.0, 0), TempoChange(0.0, 60.0, 1920)],
        resolution=480,
        origin_s=origin,
    )


def test_origin_s_shifts_the_tick_helpers():
    base, shifted = _map(), _map(0.25)
    assert base.seconds_at(0) == 0.0 and shifted.seconds_at(0) == 0.25
    for tick in (0, 480, 1920, 2400):
        assert shifted.seconds_at(tick) == pytest.approx(base.seconds_at(tick) + 0.25)
        assert shifted.tick_at(shifted.seconds_at(tick)) == tick


def test_negative_origin_round_trips():
    tm = _map(-0.5)
    assert tm.seconds_at(0) == -0.5
    assert tm.tick_at(-0.5) == 0 and tm.tick_at(0.0) == 480


def test_default_origin_is_zero_and_unchanged():
    assert TempoMap().origin_s == 0.0
    assert _map().seconds_at(1920) == pytest.approx(2.0)


def test_schema_version_bumped_and_committed_schema_has_origin():
    assert SCHEMA_VERSION == "1.2"
    defs = io.json_schema()["$defs"]
    assert defs["TempoMap"]["properties"]["origin_s"] == {"type": "number"}
    assert "origin_s" not in defs["TempoMap"]["required"]


def test_tempo_map_without_origin_s_still_loads():
    """Backward compatibility: a 1.1 file has no `origin_s` and must validate and load as 0.0."""
    af = io.load(FIXTURES / "minimal.json")
    data = io.to_dict(af)
    data["schema_version"] = "1.1"
    data["song"]["tempo"] = {
        "by": {"detector": "t", "version": "1", "source": "detector", "settings": {}, "inputs": []},
        "status": "ok",
        "value": {
            "tempos": [{"time": 0.0, "bpm": 120.0, "tick": None}],
            "time_signatures": [],
            "beats": [],
            "resolution": None,
        },
    }
    assert "origin_s" not in data["song"]["tempo"]["value"]
    assert io.validate(data) == []
    back = io.from_dict(type(af), data)
    assert back.song.tempo.value.origin_s == 0.0


@pytest.mark.parametrize("name", ["minimal.json", "skeleton.json"])
def test_existing_fixtures_still_validate(name):
    data = json.loads((FIXTURES / name).read_text(encoding="utf-8"))
    assert io.validate(data) == []
    io.load(FIXTURES / name)


def test_origin_s_round_trips_through_json(tmp_path):
    af = io.load(FIXTURES / "minimal.json")
    ref_map = reference.shift_tempo_map(_map(), 0.3, 10.0)
    af.song.tempo.value = ref_map
    af.song.tempo.status = "ok"
    out = tmp_path / "analysis.json"
    io.dump(af, out)
    assert io.load(out).song.tempo.value.origin_s == pytest.approx(0.3)


# -- shift_tempo_map ---------------------------------------------------------------------------


def test_shift_keeps_ticks_and_moves_times():
    tm = TempoMap(
        tempos=[TempoChange(0.0, 120.0, 0), TempoChange(2.0, 60.0, 1920)],
        time_signatures=[TimeSignature(0.0, 4, 4, 0), TimeSignature(2.0, 3, 4, 1920)],
        resolution=480,
    )
    out = reference.shift_tempo_map(tm, 0.25, 12.0)
    assert [c.tick for c in out.tempos] == [0, 1920]
    assert [c.time for c in out.tempos] == [0.25, 2.25]
    assert [s.time for s in out.time_signatures] == [0.25, 2.25]
    assert out.resolution == 480 and out.origin_s == 0.25
    for c in out.tempos:
        assert out.seconds_at(c.tick) == pytest.approx(c.time)


def test_beats_and_downbeats_follow_time_signatures():
    tm = TempoMap(
        tempos=[TempoChange(0.0, 120.0, 0)],
        time_signatures=[TimeSignature(0.0, 4, 4, 0), TimeSignature(4.0, 3, 4, 3840)],
        resolution=480,
    )
    out = reference.shift_tempo_map(tm, 0.1, 8.0)
    downs = [b.time for b in out.beats if b.downbeat]
    # 4/4 bars at 0, 2 s; the 3/4 section starts at 4 s with bars every 1.5 s
    assert downs == pytest.approx([0.1, 2.1, 4.1, 5.6, 7.1])
    assert out.beats[1].time - out.beats[0].time == pytest.approx(0.5)


def test_negative_origin_drops_beats_before_the_audio():
    out = reference.shift_tempo_map(_map(), -0.7, 3.0)
    assert out.beats[0].time >= 0.0
    assert out.beats[0].time == pytest.approx(0.3)  # tick 480 at 0.5 - 0.7 + 0.5 is 0.3


def test_missing_first_tempo_gets_the_chart_default():
    tm = TempoMap(tempos=[TempoChange(1.0, 90.0, 960)], resolution=480)
    out = reference.shift_tempo_map(tm, 0.0, 4.0)
    assert out.tempos[0].tick == 0 and out.tempos[0].bpm == 120.0


# -- end to end on synthetic audio and a synthetic chart ---------------------------------------


def write_chart_with_tempo(folder: Path, ticks, bpm_changes=()):
    folder.mkdir(parents=True, exist_ok=True)
    mf = mido.MidiFile(ticks_per_beat=PPQ)
    tempo = mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=500_000, time=0)])
    drums = mido.MidiTrack([mido.MetaMessage("track_name", name="PART DRUMS", time=0)])
    prev = 0
    for i, t in enumerate(ticks):
        note = (96, 97, 98)[i % 3]
        drums.append(mido.Message("note_on", note=note, velocity=100, time=int(t) - prev))
        drums.append(mido.Message("note_off", note=note, velocity=0, time=0))
        prev = int(t)
    mf.tracks += [tempo, drums]
    mf.save(str(folder / "notes.mid"))


@pytest.fixture
def world(tmp_path):
    ticks, secs = chart_times()
    chart = tmp_path / "chart"
    write_chart_with_tempo(chart, ticks)
    song = tmp_path / "song"
    af = make_analysis(song, secs + OFFSET, secs + OFFSET)
    io.dump(af, song / "analysis.json")
    return chart, song, af


def test_reference_tempo_aligns_and_shifts(world):
    chart, song, af = world
    ref = reference.reference_tempo(chart, song, af=af)
    assert ref.fmt == "chart" and ref.part == "drums" and ref.audio == "stems.drums"
    assert ref.origin_s == pytest.approx(OFFSET, abs=0.015)
    tm = ref.tempo_map
    assert tm.origin_s == ref.origin_s and tm.resolution == PPQ
    assert tm.tempos[0].bpm == pytest.approx(120.0) and tm.tempos[0].tick == 0
    assert tm.seconds_at(0) == pytest.approx(ref.origin_s)
    assert tm.beats[0].time >= 0 and tm.beats[0].downbeat


def test_apply_writes_provenance(world):
    chart, song, af = world
    ref = reference.reference_tempo(chart, song, af=af)
    reference.apply_reference_tempo(af, ref, "9.9")
    by = af.song.tempo.by
    assert (by.detector, by.source, by.version) == ("reference.chart", "reference", "9.9")
    assert by.settings["method"] == "reference" and by.settings["part"] == "drums"
    assert by.settings["origin_s"] == pytest.approx(ref.origin_s, abs=1e-5)
    assert af.song.tempo.value.origin_s == ref.origin_s
    assert io.validate(io.to_dict(af)) == []


def test_part_without_notes_is_refused(world):
    chart, song, af = world
    with pytest.raises(reference.ReferenceRefused, match="no notes"):
        reference.reference_tempo(chart, song, part="bass", af=af)


def _fake(**kw):
    base = {
        "offset_s": 0.2, "xcorr_offset_s": 0.2, "method_gap_s": 0.0, "ncc": 0.9, "peak_ratio": 2.0,
        "n_ref": 100, "n_matched": 100, "match_rate": 1.0, "residual_median_s": 0.005,
        "residual_p90_s": 0.01, "n_audio_onsets": 100, "ok": True,
    }  # fmt: skip
    return lambda *a, **k: AlignResult(**{**base, **kw})


def test_drifting_reference_is_refused_not_stretched(world):
    chart, song, af = world
    with pytest.raises(reference.ReferenceRefused, match="does not follow"):
        reference.reference_tempo(
            chart, song, af=af, estimate=_fake(window_spread_s=0.035, drift_check_weak=True)
        )  # 35 ms spread passes no 20 ms test: refused either way, by the aligner or the drift test


def test_untrustworthy_alignment_is_refused(world):
    chart, song, af = world
    with pytest.raises(reference.ReferenceRefused, match="does not align"):
        reference.reference_tempo(
            chart, song, af=af, estimate=_fake(ok=False, reason="no clear xcorr peak")
        )


def test_tab_without_notes_is_refused(tmp_path, world):
    _chart, song, af = world
    mf = mido.MidiFile(ticks_per_beat=480)
    mf.tracks.append(mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=500_000, time=0)]))
    p = tmp_path / "tempo_only.mid"
    mf.save(str(p))
    with pytest.raises(reference.ReferenceRefused, match="no notes"):
        reference.reference_tempo(p, song, af=af)


def test_unknown_file_type_is_refused(tmp_path, world):
    _chart, song, af = world
    p = tmp_path / "x.txt"
    p.write_text("hi")
    with pytest.raises(reference.ReferenceRefused, match="not a chart folder"):
        reference.reference_tempo(p, song, af=af)


def test_cli_tempo_reference_writes_the_map(world):
    chart, song, _af = world
    assert main(["tempo-reference", str(song), str(chart)]) == 0
    back = io.load(song / "analysis.json")
    assert back.song.tempo.by.detector == "reference.chart"
    assert back.song.tempo.value.origin_s == pytest.approx(OFFSET, abs=0.015)


def test_cli_tempo_reference_refusal_leaves_the_file(world, tmp_path):
    _chart, song, _af = world
    before = (song / "analysis.json").read_bytes()
    bad = tmp_path / "empty_chart"
    write_chart_with_tempo(bad, [])
    assert main(["tempo-reference", str(song), str(bad)]) == 1
    assert (song / "analysis.json").read_bytes() == before
