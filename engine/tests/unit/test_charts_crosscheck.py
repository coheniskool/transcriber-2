"""S2d: the comparison logic of the scan-chart cross-check. Node-backed test skips without scan-chart."""

import shutil
from pathlib import Path

import mido
import pytest

from t2.charts import crosscheck as cc
from t2.charts.chart_reader import read_chart_file
from t2.charts.midi_notes import read_midi_chart
from t2.charts.scan import TOOLS_DIR

HAVE_SCAN = bool(shutil.which("node")) and (TOOLS_DIR / "node_modules" / "scan-chart").is_dir()

CHART = """[Song]
{
  Resolution = 192
}
[SyncTrack]
{
  0 = TS 4
  0 = B 120000
  1536 = B 90000
}
[Events]
{
  0 = E "section Intro"
  768 = E "section Verse"
}
[ExpertSingle]
{
  0 = N 0 0
  192 = N 1 96
  192 = N 2 96
  384 = N 7 0
  576 = N 3 0
  576 = N 6 0
  768 = S 2 384
  768 = N 4 0
  960 = N 0 0
  960 = N 5 0
  1152 = E solo
  1344 = E soloend
}
[ExpertDrums]
{
  0 = N 32 0
  192 = N 1 0
  192 = N 0 0
  384 = N 2 0
  384 = N 66 0
  576 = N 3 0
}
"""


def test_compare_lists_every_difference_and_nothing_else():
    ours = {"meta": {"tempos": 2, "sections": 1}, "guitar/expert": {"gems": 10, "open": 1}}
    theirs = {"meta": {"tempos": 2, "sections": 2}, "guitar/expert": {"gems": 9, "open": 1}}
    got = cc.compare(ours, theirs)
    assert got == [
        cc.Mismatch("guitar/expert", "gems", 10, 9),
        cc.Mismatch("meta", "sections", 1, 2),
    ]
    assert got[0].delta == 1


def test_compare_equal_is_empty_and_ignores_private_keys():
    a = {"meta": {"tempos": 1}, "_drum_type": 1}
    b = {"meta": {"tempos": 1}, "_drum_type": 2}
    assert cc.compare(a, b) == []


def test_compare_flags_a_track_only_one_side_has():
    got = cc.compare({}, {"bass/hard": {"gems": 4, "open": 0}})
    assert got == [cc.Mismatch("bass/hard", "gems", 0, 4)]


def test_explain_only_covers_ghl_tracks_we_do_not_decode():
    assert cc.explain(cc.Mismatch("guitarghl/expert", "gems", 0, 5))
    assert cc.explain(cc.Mismatch("guitarghl/expert", "gems", 3, 5)) is None
    assert cc.explain(cc.Mismatch("guitar/expert", "gems", 0, 5)) is None


def test_ini_modifiers_types_and_drops_bad_values():
    got = cc.ini_modifiers(
        {"pro_drums": "True", "hopo_frequency": "170", "eighthnote_hopo": "x", "name": "n"}
    )
    assert got == {"pro_drums": True, "hopo_frequency": 170}


def test_pick_sample_is_seeded_order_independent_and_meets_requirements():
    songs = [{"id": f"s{i}", "diffs_keys": "X" if i % 5 == 0 else ""} for i in range(60)]
    a = cc.pick_sample(songs, n=10, seed=1, require={"keys": 4})
    b = cc.pick_sample(list(reversed(songs)), n=10, seed=1, require={"keys": 4})
    assert a == b
    assert len(a) == 10
    assert sum(bool(s["diffs_keys"]) for s in a) >= 4
    assert cc.pick_sample(songs, n=10, seed=2) != cc.pick_sample(songs, n=10, seed=1)


def test_song_alias_is_stable_and_distinct():
    assert cc.song_alias("Songs/A - B") == cc.song_alias("Songs/A - B")
    assert cc.song_alias("Songs/A - B") != cc.song_alias("Songs/A - C")
    assert "Songs" not in cc.song_alias("Songs/A - B")


def test_ours_counts_on_a_chart_file(tmp_path: Path):
    f = tmp_path / "notes.chart"
    f.write_text(CHART, encoding="utf-8")
    c = cc.ours_counts(read_chart_file(f))
    g = c["guitar/expert"]
    assert (g["gems"], g["onsets"], g["open"], g["tap"], g["starPower"], g["solo"]) == (
        7,
        6,
        1,
        1,
        1,
        1,
    )
    d = c["drums/expert"]
    assert (d["gems"], d["kick"], d["doubleKick"], d["cymbal"]) == (5, 2, 1, 1)
    assert c["meta"] == {"tempos": 2, "time_signatures": 1, "sections": 2}


def test_raw_vocal_counts_and_our_counts_agree_on_a_synthetic_midi(tmp_path: Path):
    mid = mido.MidiFile(ticks_per_beat=480)
    mid.tracks.append(
        mido.MidiTrack(
            [mido.MetaMessage("set_tempo", tempo=500000), mido.MetaMessage("end_of_track")]
        )
    )
    v = mido.MidiTrack([mido.MetaMessage("track_name", name="PART VOCALS")])
    v.append(mido.Message("note_on", note=105, velocity=100, time=0))
    for text, pitch in (("Hel-", 60), ("lo", 62)):
        v.append(mido.MetaMessage("lyrics", text=text, time=0))
        v.append(mido.Message("note_on", note=pitch, velocity=100, time=0))
        v.append(mido.Message("note_off", note=pitch, velocity=0, time=240))
    v.append(mido.Message("note_off", note=105, velocity=0, time=0))
    v.append(mido.MetaMessage("end_of_track"))
    mid.tracks.append(v)
    f = tmp_path / "notes.mid"
    mid.save(f)
    raw = cc.raw_vocal_counts(f)
    assert raw == {"vocals": {"pitched": 2, "percussion": 0, "phrases": 1, "lyrics": 2}}
    assert cc.compare_vocals(cc.our_vocal_counts(read_midi_chart(f)), raw) == []


@pytest.mark.skipif(not HAVE_SCAN, reason="scan-chart not installed (npm ci in tools/scan)")
def test_scan_chart_agrees_with_ours_on_a_chart_file(tmp_path: Path):
    f = tmp_path / "notes.chart"
    f.write_text(CHART, encoding="utf-8")
    theirs = cc.scan_counts(f, "chart")
    assert cc.compare(cc.ours_counts(read_chart_file(f)), theirs) == []
    # and the comparison would notice a wrong count
    broken = cc.ours_counts(read_chart_file(f))
    broken["guitar/expert"]["gems"] += 1
    assert [m.metric for m in cc.compare(broken, theirs)] == ["gems"]
