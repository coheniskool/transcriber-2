"""T11: guitar/bass chart reader and onset-F1 scoring (synthetic charts, no library needed)."""

import mido
import pytest

from t2.bench import fret_score as fs
from t2.schema.events import Note

CHART = """[Song]
{
  Resolution = 192
}
[SyncTrack]
{
  0 = TS 4
  0 = B 120000
}
[ExpertSingle]
{
  0 = N 0 0
  192 = N 1 0
  192 = N 2 0
  384 = N 7 0
  384 = N 4 96
  384 = N 4 0
}
[ExpertDoubleBass]
{
  0 = N 3 0
}
[HardSingle]
{
  0 = N 0 0
}
"""


def test_chart_reader_lanes_times_and_dropped_open(tmp_path):
    p = tmp_path / "notes.chart"
    p.write_text(CHART, encoding="utf-8")
    g = fs.read_chart_frets(tmp_path, "guitar")
    assert g.fmt == "chart"
    assert g.notes == [
        (0.0, 0),
        (0.5, 1),
        (0.5, 2),
        (1.0, 4),
    ]  # 120 bpm, 192 per beat; dup collapsed
    assert g.dropped_open == 1
    assert fs.read_chart_frets(p, "bass").notes == [(0.0, 3)]


def _mid(path, track_name, notes, ppq=480, tempo=500000):
    mf = mido.MidiFile(ticks_per_beat=ppq)
    tempo_track = mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=tempo, time=0)])
    mf.tracks.append(tempo_track)
    tr = mido.MidiTrack([mido.MetaMessage("track_name", name=track_name, time=0)])
    events = [(t, 1, n) for t, n in notes] + [(t + 10, 0, n) for t, n in notes]
    last = 0
    for tick, on, note in sorted(events):
        tr.append(mido.Message("note_on", note=note, velocity=100 if on else 0, time=tick - last))
        last = tick
    mf.tracks.append(tr)
    mf.save(path)


def test_mid_reader_picks_expert_notes_of_the_right_track(tmp_path):
    _mid(tmp_path / "notes.mid", "PART BASS", [(0, 96), (480, 98), (960, 84), (960, 100)])
    b = fs.read_chart_frets(tmp_path, "bass")
    assert b.fmt == "mid"
    assert b.notes == [(0.0, 0), (0.5, 2), (1.0, 4)]  # note 84 is Hard green, ignored
    assert fs.read_chart_frets(tmp_path, "guitar").notes == []


def test_reader_rejects_other_parts_and_missing_files(tmp_path):
    with pytest.raises(ValueError):
        fs.read_chart_frets(tmp_path, "keys")
    with pytest.raises(FileNotFoundError):
        fs.read_chart_frets(tmp_path, "guitar")


def test_scores_lane_and_onset_only():
    ref = [(1.0, 0), (2.0, 1), (3.0, 2), (4.0, 3)]
    pred = [
        Note(1.01, 1.01, lane=0),
        Note(2.0, 2.0, lane=4),
        Note(3.0, 3.0, lane=2),
        Note(9.0, 9.0, lane=1),
    ]
    lane = fs.score_frets(pred, ref, lane=True, search=False)
    onset = fs.score_frets(pred, ref, lane=False, search=False)
    assert lane.micro.tp == 2 and onset.micro.tp == 3
    assert onset.micro.f1 > lane.micro.f1


def test_offset_search_recovers_a_shift():
    ref = [(float(t), t % 5) for t in range(1, 40)]
    pred = [Note(t + 0.15, t + 0.15, lane=lane) for t, lane in ref]
    res = fs.score_frets(pred, ref, lane=False)
    assert res.micro.f1 == 1.0 and res.best_offset_s == pytest.approx(-0.15, abs=0.011)


def test_score_song_reports_both_scores(tmp_path):
    (tmp_path / "notes.chart").write_text(CHART, encoding="utf-8")
    pred = [
        Note(0.0, 0.0, lane=0),
        Note(0.5, 0.5, lane=1),
        Note(0.5, 0.5, lane=2),
        Note(1.0, 1.0, lane=3),
    ]
    r = fs.score_song(pred, tmp_path, "guitar", search=False)
    assert r["n_ref"] == 4 and r["n_pred"] == 4 and r["dropped_open"] == 1
    assert r["onset_f1"] == 1.0 and r["lane_f1"] == 0.75
    assert r["per_lane_f1"]["4"] == 0.0
