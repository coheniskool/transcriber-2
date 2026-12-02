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
        (1.0, 7),
    ]  # 120 bpm, 192 per beat; dup collapsed; N 7 is the open lane, kept (S2a)
    assert g.n_open == 1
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
    assert r["n_ref"] == 5 and r["n_pred"] == 4 and r["n_open"] == 1
    assert r["onset_f1"] == pytest.approx(8 / 9, abs=1e-4) and r["lane_f1"] == pytest.approx(6 / 9, abs=1e-4)
    assert r["per_lane_f1"]["4"] == 0.0


def _mid_with_open(path, via):
    """Same chart as CHART's first bar in `.mid`: green at 0, red+yellow at 480, an OPEN note at 960."""
    mf = mido.MidiFile(ticks_per_beat=480)
    mf.tracks.append(mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=500000, time=0)]))
    tr = mido.MidiTrack([mido.MetaMessage("track_name", name="PART GUITAR", time=0)])
    ev: list[tuple[int, int, object]] = []
    for tick, note in [(0, 96), (480, 97), (480, 98)]:
        ev += [(tick, 1, note), (tick + 10, 0, note)]
    if via == "sysex":  # Phase Shift open phrase over a green gem
        ev += [(960, 1, 96), (970, 0, 96)]
        ev += [(955, 2, [0x50, 0x53, 0, 0, 3, 1, 1]), (975, 2, [0x50, 0x53, 0, 0, 3, 1, 0])]
    else:  # ENHANCED_OPENS: note 95
        ev += [(0, 3, "[ENHANCED_OPENS]"), (960, 1, 95), (970, 0, 95)]
    last = 0
    for tick, kind, x in sorted(ev, key=lambda e: (e[0], e[1] != 0)):
        if kind == 2:
            tr.append(mido.Message("sysex", data=x, time=tick - last))
        elif kind == 3:
            tr.append(mido.MetaMessage("text", text=x, time=tick - last))
        else:
            tr.append(
                mido.Message("note_on", note=x, velocity=100 if kind else 0, time=tick - last)
            )
        last = tick
    mf.tracks.append(tr)
    mf.save(path)


@pytest.mark.parametrize("via", ["sysex", "enhanced"])
def test_open_is_lane_7_in_mid_and_chart_alike(tmp_path, via):
    """S2a / R4 section 0.2: an open note is OPEN (7), not green, and `.chart` and `.mid` agree."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    _mid_with_open(tmp_path / "a" / "notes.mid", via)
    (tmp_path / "b" / "notes.chart").write_text(
        "[Song]\n{\n  Resolution = 480\n}\n[SyncTrack]\n{\n  0 = B 120000\n}\n"
        "[ExpertSingle]\n{\n  0 = N 0 0\n  480 = N 1 0\n  480 = N 2 0\n  960 = N 7 0\n}\n",
        encoding="utf-8",
    )
    m = fs.read_chart_frets(tmp_path / "a", "guitar")
    c = fs.read_chart_frets(tmp_path / "b", "guitar")
    assert m.notes == c.notes == [(0.0, 0), (0.5, 1), (0.5, 2), (1.0, 7)]
    assert m.n_open == c.n_open == 1
    # the canonical reader gives the same lanes and the OPEN flag
    from t2.overrides.chart_ref import read_chart_part
    from t2.schema.events import NoteFlag

    for folder in ("a", "b"):
        notes = read_chart_part(tmp_path / folder, "guitar", raw_sustains=True).track.notes
        assert [n.lane for n in notes] == [0, 1, 2, 7]
        assert NoteFlag.OPEN in notes[-1].flags
