"""R26: `t2 chart diff` recovers edit counts exactly on synthetic charts (.chart and .mid)."""

import json
from pathlib import Path

import mido
import pytest

from t2.charts import diff as cd
from t2.charts.notes import read_notes
from t2.cli import main

RES = 192  # ticks per beat; 120 bpm, so one beat = 0.5 s
Notes = list[tuple[int, int, int]]


def write_chart(path: Path, tracks: dict[str, Notes], bpm: int = 120, res: int = RES) -> Path:
    """tracks: section name -> [(tick, lane, sustain_ticks)]."""
    head = f"[Song]\n{{\n  Resolution = {res}\n}}\n[SyncTrack]\n{{\n  0 = TS 4\n  0 = B {bpm * 1000}\n}}\n"
    out = [head]
    for sec, notes in tracks.items():
        body = "".join(f"  {t} = N {lane} {sus}\n" for t, lane, sus in sorted(notes))
        out.append(f"[{sec}]\n{{\n{body}}}\n")
    path.write_text("".join(out), encoding="utf-8")
    return path


def write_mid(path: Path, tracks: dict[str, Notes], bpm: int = 120) -> Path:
    """tracks: MIDI track name -> [(tick, note_number, length_ticks)] at 480 ppq."""
    mf = mido.MidiFile(ticks_per_beat=480)
    tempo = mido.MidiTrack()
    tempo.append(mido.MetaMessage("set_tempo", tempo=int(60e6 / bpm), time=0))
    mf.tracks.append(tempo)
    for name, notes in tracks.items():
        tr = mido.MidiTrack()
        tr.append(mido.MetaMessage("track_name", name=name, time=0))
        ev = []
        for t, n, length in notes:
            ev.append((t, 1, n))
            ev.append((t + max(length, 1), 0, n))
        last = 0
        for t, on, n in sorted(ev):
            tr.append(mido.Message("note_on", note=n, velocity=100 if on else 0, time=t - last))
            last = t
        mf.tracks.append(tr)
    mf.save(str(path))
    return path


def beat(n: float) -> int:
    return int(n * RES)


def base_notes() -> Notes:
    # 16 notes, one per beat, lanes cycling 0..2; beat 4 has a 2-beat sustain
    return [(beat(i), i % 3, beat(2) if i == 4 else 0) for i in range(16)]


def counts(r: dict) -> dict[str, int]:
    return r["totals"]["counts"]


def exact(**kw: int) -> dict[str, int]:
    return {**dict.fromkeys(cd.EDIT_TYPES, 0), **kw}


def run(tmp_path: Path, final: Notes, draft: Notes | None = None) -> dict:
    a = write_chart(tmp_path / "a.chart", {"ExpertSingle": draft or base_notes()})
    b = write_chart(tmp_path / "b.chart", {"ExpertSingle": final})
    return cd.diff_charts(a, b)


def test_identical_has_zero_edits(tmp_path):
    r = run(tmp_path, base_notes())
    assert counts(r) == exact()
    assert r["totals"]["hter"] == 0.0
    assert r["totals"]["notes_final"] == 16


def test_added_and_deleted(tmp_path):
    final = [n for n in base_notes() if n[0] not in (beat(2), beat(9), beat(10))]  # 3 deleted
    final += [(beat(20), 1, 0), (beat(21), 4, 0)]  # 2 added
    r = run(tmp_path, final)
    assert counts(r) == exact(added=2, deleted=3)
    assert r["totals"]["edits"] == 5
    assert r["totals"]["notes_final"] == 15
    assert r["totals"]["hter"] == pytest.approx(5 / 15, abs=1e-4)


def test_moved_within_a_beat_vs_beyond(tmp_path):
    draft = [(beat(4 * i), 1, 0) for i in range(5)]
    final = [
        (beat(0) + beat(0.5), 1, 0),  # half a beat later: moved
        (beat(4) - beat(1), 1, 0),  # exactly one beat earlier: moved
        (beat(8) + beat(1.5), 1, 0),  # 1.5 beats later: deleted + added
        (beat(12), 1, 0),  # unchanged
        (beat(16) + 3, 1, 0),  # 3 ticks = 7.8 ms: same note
    ]
    r = run(tmp_path, final, draft)
    assert counts(r) == exact(added=1, deleted=1, moved=2)
    assert r["tracks"][0]["kept"] == 2


def test_relaned(tmp_path):
    final = base_notes()
    final[5] = (final[5][0], (final[5][1] + 1) % 5, 0)
    final[6] = (final[6][0], (final[6][1] + 2) % 5, 0)
    r = run(tmp_path, final)
    assert counts(r) == exact(relaned=2)


def test_sustain_changed_and_none(tmp_path):
    final = base_notes()
    final[4] = (final[4][0], final[4][1], beat(1))  # 2 beats -> 1 beat: changed
    final[8] = (final[8][0], final[8][1], beat(1))  # none -> 1 beat: changed
    final[9] = (final[9][0], final[9][1], beat(0.25))  # none -> 0.25 beat: still none, no edit
    r = run(tmp_path, final)
    assert counts(r) == exact(sustain_changed=2)


def test_moved_and_sustain_changed_counts_both(tmp_path):
    final = base_notes()
    final[4] = (final[4][0] + beat(0.5), final[4][1], beat(1))
    r = run(tmp_path, final)
    assert counts(r) == exact(moved=1, sustain_changed=1)
    assert r["totals"]["edits"] == 2


def test_mixed_edit_set_exact(tmp_path):
    final = [n for n in base_notes() if n[0] not in (beat(0), beat(1))]  # 2 deleted
    final = [
        (t + beat(0.5), lane, s) if t == beat(7) else (t, lane, s) for t, lane, s in final
    ]  # 1 moved
    final = [
        (t, (lane + 1) % 5, s) if t == beat(11) else (t, lane, s) for t, lane, s in final
    ]  # 1 relaned
    final = [(t, lane, beat(1) if t == beat(4) else s) for t, lane, s in final]  # 1 sustain
    final += [(beat(30), 0, 0), (beat(31), 1, 0), (beat(32), 2, 0)]  # 3 added
    r = run(tmp_path, final)
    assert counts(r) == exact(added=3, deleted=2, moved=1, relaned=1, sustain_changed=1)
    assert r["totals"]["edits"] == 8
    assert r["totals"]["notes_final"] == 17
    assert r["totals"]["hter"] == pytest.approx(8 / 17, abs=1e-4)


def test_chords_diff_per_gem(tmp_path):
    draft = [(beat(0), 0, 0), (beat(0), 1, 0), (beat(1), 2, 0)]
    final = [(beat(0), 1, 0), (beat(0), 2, 0), (beat(1), 2, 0)]  # chord {0,1} -> {1,2}: one relane
    r = run(tmp_path, final, draft)
    assert counts(r) == exact(relaned=1)


def test_spans_group_nearby_edits(tmp_path):
    final = [n for n in base_notes() if n[0] not in (beat(1), beat(2), beat(12))]
    final += [(beat(40), 0, 0)]
    r = run(tmp_path, final)
    spans = r["tracks"][0]["spans"]
    assert [(s["start_s"], s["end_s"], s["edits"]) for s in spans] == [
        (0.5, 1.0, 2),
        (6.0, 6.0, 1),
        (20.0, 20.0, 1),
    ]


def test_per_difficulty_and_unmatched_tracks(tmp_path):
    a = write_chart(
        tmp_path / "a.chart",
        {"ExpertSingle": base_notes(), "HardSingle": base_notes()[:8], "ExpertDrums": [(0, 0, 0)]},
    )
    b = write_chart(
        tmp_path / "b.chart", {"ExpertSingle": base_notes()[:15], "HardSingle": base_notes()[:8]}
    )
    r = cd.diff_charts(a, b)
    by = {(t["instrument"], t["difficulty"]): t for t in r["tracks"]}
    assert by[("guitar", "X")]["counts"]["deleted"] == 1
    assert by[("guitar", "H")]["edits"] == 0
    assert r["only_in_draft"] == ["drums/expert"]
    assert len(cd.diff_charts(a, b, difficulty="hard")["tracks"]) == 1


def test_different_resolution_same_music_is_zero(tmp_path):
    # twice the resolution with every tick doubled is the same music: compared in seconds
    a = write_chart(tmp_path / "a.chart", {"ExpertSingle": base_notes()})
    doubled = [(t * 2, lane, s * 2) for t, lane, s in base_notes()]
    b = write_chart(tmp_path / "b.chart", {"ExpertSingle": doubled}, res=RES * 2)
    assert cd.diff_charts(a, b)["totals"]["edits"] == 0


MIDI_TRACK = "PART GUITAR"
X = 96  # expert base note


def mid_notes(spec: list[tuple[float, int, float]]) -> Notes:
    """(beat, lane, sustain_beats) -> (tick, note, length) at 480 ppq."""
    return [(int(b * 480), X + lane, int(s * 480)) for b, lane, s in spec]


def test_midi_edit_counts(tmp_path):
    draft = [(float(i), i % 3, 2.0 if i == 4 else 0.0) for i in range(16)]
    final = [g for g in draft if g[0] not in (2.0, 9.0)]  # 2 deleted
    final = [(b + 0.5, lane, s) if b == 7.0 else (b, lane, s) for b, lane, s in final]  # 1 moved
    final = [
        (b, (lane + 1) % 5, s) if b == 11.0 else (b, lane, s) for b, lane, s in final
    ]  # 1 relaned
    final = [(b, lane, 1.0 if b == 4.0 else s) for b, lane, s in final]  # 1 sustain
    final += [(30.0, 0, 0.0)]  # 1 added
    a = write_mid(tmp_path / "a.mid", {MIDI_TRACK: mid_notes(draft)})
    b = write_mid(tmp_path / "b.mid", {MIDI_TRACK: mid_notes(final)})
    r = cd.diff_charts(a, b)
    assert counts(r) == exact(added=1, deleted=2, moved=1, relaned=1, sustain_changed=1)


def test_chart_vs_mid_same_notes_is_zero(tmp_path):
    spec = [(float(i), i % 4, 2.0 if i == 4 else 0.0) for i in range(12)]
    a = write_chart(
        tmp_path / "a.chart", {"ExpertSingle": [(beat(b), lane, beat(s)) for b, lane, s in spec]}
    )
    b = write_mid(tmp_path / "b.mid", {MIDI_TRACK: mid_notes(spec)})
    r = cd.diff_charts(a, b)
    assert r["totals"]["edits"] == 0
    assert r["totals"]["notes_final"] == 12


def test_drum_cymbal_vs_tom_is_relane(tmp_path):
    # .chart: yellow tom (N 2) -> yellow cymbal (N 2 plus the N 66 cymbal marker)
    a = write_chart(
        tmp_path / "a.chart", {"ExpertDrums": [(0, 0, 0), (beat(1), 2, 0), (beat(2), 1, 0)]}
    )
    b = write_chart(
        tmp_path / "b.chart",
        {"ExpertDrums": [(0, 0, 0), (beat(1), 2, 0), (beat(1), 66, 0), (beat(2), 1, 0)]},
    )
    r = cd.diff_charts(a, b)
    assert counts(r) == exact(relaned=1)
    assert r["totals"]["notes_final"] == 3


def test_midi_drum_tom_markers(tmp_path):
    # RB drums: yellow (98) is a cymbal unless the yellow tom marker (110) covers it
    notes = [(0, 96, 0), (480, 98, 0), (960, 110, 480), (960, 98, 0)]
    a = write_mid(tmp_path / "a.mid", {"PART DRUMS": notes})
    assert {g.lane for g in read_notes(a)[("drums", "X")]} == {"0", "2c", "2"}


def test_cli_writes_json_and_markdown(tmp_path, capsys):
    final = [n for n in base_notes() if n[0] != beat(3)] + [(beat(30), 0, 0)]
    a = write_chart(tmp_path / "a.chart", {"ExpertSingle": base_notes()})
    b = write_chart(tmp_path / "b.chart", {"ExpertSingle": final})
    j, m = tmp_path / "out" / "r.json", tmp_path / "out" / "r.md"
    assert main(["chart", "diff", str(a), str(b), "--json", str(j), "--md", str(m)]) == 0
    data = json.loads(j.read_text(encoding="utf-8"))
    assert data["totals"]["counts"]["added"] == 1
    assert data["totals"]["counts"]["deleted"] == 1
    md = m.read_text(encoding="utf-8")
    assert "HTER" in md
    assert "guitar/expert" in md
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert json.loads(last)["type"] == "done"


def test_cli_missing_file_is_an_error_line(tmp_path, capsys):
    assert main(["chart", "diff", str(tmp_path / "x.chart"), str(tmp_path / "y.chart")]) == 1
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["type"] == "error"
