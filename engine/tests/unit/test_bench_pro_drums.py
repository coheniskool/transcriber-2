"""R5 (R10 `pro_markers_missing`): a drum chart is pro only with song.ini `pro_drums` AND tom/cymbal markers."""

import mido
import pytest

from t2.bench.canon import canonicalise
from t2.overrides.chart_ref import read_chart_part


def _mid(path, tom_marker: bool):
    mf = mido.MidiFile(ticks_per_beat=480)
    mf.tracks.append(mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=500000, time=0)]))
    tr = mido.MidiTrack([mido.MetaMessage("track_name", name="PART DRUMS", time=0)])
    ev = [(0, 1, 96), (10, 0, 96), (480, 1, 98), (490, 0, 98)]  # kick, yellow
    if tom_marker:
        ev += [(470, 1, 110), (500, 0, 110)]  # yellow is a tom
    last = 0
    for tick, on, n in sorted(ev):
        tr.append(mido.Message("note_on", note=n, velocity=100 if on else 0, time=tick - last))
        last = tick
    mf.tracks.append(tr)
    mf.save(path)


@pytest.mark.parametrize(
    ("ini_pro", "marker", "pro", "missing", "cymbal"),
    [
        (True, True, True, False, False),  # marker: the yellow hit is a tom
        (True, False, False, True, None),  # pro_drums set but no marker: flagged, no cymbal info
        (False, False, False, False, None),  # not pro, and not read as all-cymbals
        (False, True, False, False, None),  # markers without the ini flag: not pro either
    ],
)
def test_pro_needs_ini_flag_and_markers(tmp_path, ini_pro, marker, pro, missing, cymbal):
    _mid(tmp_path / "notes.mid", marker)
    (tmp_path / "song.ini").write_text(f"[song]\npro_drums = {ini_pro}\n", encoding="utf-8")
    ref = read_chart_part(tmp_path, "drums")
    assert ref.track.settings["pro_drums"] is pro
    assert ref.track.settings["pro_markers_missing"] is missing
    yellow = next(h for h in ref.track.hits if h.lane == 2)
    assert yellow.cymbal is cymbal
    assert canonicalise(ref.track).has_pro is pro
