"""T15 readers: CH chart folders, MIDI and Guitar Pro tabs, and the Chorus Encore client (offline)."""

from pathlib import Path

import mido
import pytest

from t2.overrides import chorus
from t2.overrides.chart_ref import UnsupportedPart, read_chart_part
from t2.overrides.tab import UnsupportedTab, _unroll, read_tab

PPQ = 480  # 120 bpm: one tick is 1/960 s


def write_chart_mid(path: Path):
    mf = mido.MidiFile(ticks_per_beat=PPQ)
    tempo = mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=500_000, time=0)])
    drums = mido.MidiTrack([mido.MetaMessage("track_name", name="PART DRUMS", time=0)])
    for tick, note in [(0, 96), (480, 97), (960, 98), (1440, 96)]:
        drums.append(mido.Message("note_on", note=note, velocity=100, time=tick - sum_ticks(drums)))
        drums.append(mido.Message("note_off", note=note, velocity=0, time=10))
    guitar = mido.MidiTrack([mido.MetaMessage("track_name", name="PART GUITAR", time=0)])
    guitar.append(mido.Message("note_on", note=96, velocity=100, time=0))  # green, sustain 1 beat
    guitar.append(mido.Message("note_off", note=96, velocity=0, time=PPQ))
    guitar.append(mido.Message("note_on", note=98, velocity=100, time=PPQ))  # yellow, short
    guitar.append(mido.Message("note_off", note=98, velocity=0, time=20))
    guitar.append(mido.Message("note_on", note=84, velocity=100, time=100))  # hard: ignored
    guitar.append(mido.Message("note_off", note=84, velocity=0, time=10))
    mf.tracks += [tempo, drums, guitar]
    mf.save(str(path))


def sum_ticks(track):
    return sum(m.time for m in track)


def test_chart_mid_drums_and_guitar(tmp_path):
    write_chart_mid(tmp_path / "notes.mid")
    (tmp_path / "song.ini").write_text("[song]\nname = T\ncharter = Harmonix\ndelay = 35\n")
    d = read_chart_part(tmp_path, "drums")
    assert [(round(h.time, 3), h.lane) for h in d.track.hits] == [
        (0.0, 0), (0.5, 1), (1.0, 2), (1.5, 0),
    ]  # fmt: skip
    assert d.fmt == "mid" and d.delay_ms == 35 and d.meta["charter"] == "Harmonix"
    assert d.times == [0.0, 0.5, 1.0, 1.5]
    g = read_chart_part(tmp_path, "guitar")
    notes = g.track.notes
    assert [(round(n.onset, 3), n.lane) for n in notes] == [(0.0, 0), (1.0, 2)]
    assert notes[0].offset == pytest.approx(0.5)  # a one-beat sustain
    assert notes[1].offset == notes[1].onset  # 20 ticks: no sustain


def test_chart_text_format_and_open_note(tmp_path):
    (tmp_path / "notes.chart").write_text(
        "[Song]\n{\n  Resolution = 192\n}\n[SyncTrack]\n{\n  0 = TS 4\n  0 = B 120000\n}\n"
        "[ExpertSingle]\n{\n  0 = N 0 0\n  192 = N 7 96\n  384 = N 2 0\n  384 = N 3 0\n}\n"
        "[ExpertDrums]\n{\n  0 = N 0 0\n  96 = N 1 0\n}\n"
    )
    g = read_chart_part(tmp_path, "guitar")
    assert [(round(n.onset, 3), n.lane) for n in g.track.notes] == [
        (0.0, 0), (0.5, 7), (1.0, 2), (1.0, 3),
    ]  # fmt: skip
    assert g.track.notes[1].offset == pytest.approx(0.75)  # 96 ticks at 192/beat, 120 bpm
    assert [round(h.time, 3) for h in read_chart_part(tmp_path, "drums").track.hits] == [0.0, 0.25]


def test_chart_unsupported_and_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_chart_part(tmp_path, "drums")
    write_chart_mid(tmp_path / "notes.mid")
    with pytest.raises(UnsupportedPart):
        read_chart_part(tmp_path, "vocals")


# ── MIDI tabs ───────────────────────────────────────────────────────────────────


def write_gm_midi(path: Path):
    mf = mido.MidiFile(ticks_per_beat=PPQ)
    t0 = mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=500_000, time=0)])
    drums = mido.MidiTrack([mido.MetaMessage("track_name", name="Drums", time=0)])
    for note, gap in [(36, 0), (38, 470), (42, 470), (49, 470), (60, 470)]:  # 60 is not a GM drum
        drums.append(mido.Message("note_on", channel=9, note=note, velocity=90, time=gap))
        drums.append(mido.Message("note_off", channel=9, note=note, velocity=0, time=10))
    gtr = mido.MidiTrack([mido.MetaMessage("track_name", name="Lead Guitar", time=0)])
    gtr.append(mido.Message("note_on", channel=0, note=64, velocity=80, time=0))
    gtr.append(mido.Message("note_off", channel=0, note=64, velocity=0, time=960))
    mf.tracks += [t0, drums, gtr]
    mf.save(str(path))


def test_midi_drums_use_gm_lanes(tmp_path):
    write_gm_midi(tmp_path / "t.mid")
    ref = read_tab(tmp_path / "t.mid", "drums")
    assert [(h.lane, h.cymbal) for h in ref.track.hits] == [
        (0, None),
        (1, None),
        (2, True),
        (4, True),
    ]
    assert [round(h.time, 3) for h in ref.track.hits] == [0.0, 0.5, 1.0, 1.5]
    assert ref.dropped == {"gm_60": 1} and ref.kind == "midi"


def test_midi_pitched_part_and_track_selection(tmp_path):
    write_gm_midi(tmp_path / "t.mid")
    ref = read_tab(tmp_path / "t.mid", "guitar")
    assert ref.track.notes[0].pitch == 64 and ref.track.notes[0].offset == pytest.approx(1.0)
    assert read_tab(tmp_path / "t.mid", "guitar", "lead").track_name == "Lead Guitar"
    with pytest.raises(UnsupportedTab):
        read_tab(tmp_path / "t.mid", "guitar", "nothing like this")
    with pytest.raises(UnsupportedTab):
        read_tab(tmp_path / "t.mid", "guitar", 9)


def test_rock_band_layout_midi_is_read_as_a_chart(tmp_path):
    write_chart_mid(tmp_path / "notes.mid")
    ref = read_tab(tmp_path / "notes.mid", "drums")
    assert ref.kind == "midi-chart" and len(ref.track.hits) == 4


def test_unsupported_extension(tmp_path):
    (tmp_path / "song.gpx").write_bytes(b"x")
    with pytest.raises(UnsupportedTab, match="gpx"):
        read_tab(tmp_path / "song.gpx", "guitar")


# ── Guitar Pro ──────────────────────────────────────────────────────────────────


def make_gp(path: Path, tempo=120, repeat=False):
    import guitarpro as gp

    song = gp.models.Song(tempo=tempo, title="Test")
    song.measureHeaders = []
    song.tracks = []
    for i in range(2):
        h = gp.models.MeasureHeader(number=i + 1, start=gp.Duration.quarterTime * 4 * i)
        if repeat and i == 0:
            h.isRepeatOpen = True
        if repeat and i == 1:
            h.repeatClose = 1
        song.measureHeaders.append(h)
    gtr = gp.models.Track(song, number=1, name="Guitar", strings=[gp.models.GuitarString(1, 64)])
    drm = gp.models.Track(song, number=2, name="Drums", isPercussionTrack=True,
                          strings=[gp.models.GuitarString(1, 0)])  # fmt: skip
    for trk, value in ((gtr, 3), (drm, 36)):
        trk.measures = []
        for h in song.measureHeaders:
            m = gp.models.Measure(trk, h)
            v = m.voices[0]
            b = gp.models.Beat(v, start=h.start)
            b.duration = gp.models.Duration(value=4)  # a quarter
            b.status = gp.BeatStatus.normal
            n = gp.models.Note(b, value=value, string=1, velocity=95, type=gp.NoteType.normal)
            b.notes.append(n)
            v.beats.append(b)
            trk.measures.append(m)
        song.tracks.append(trk)
    gp.write(song, str(path), version=(5, 1, 0))


def test_guitar_pro_pitched_and_drums(tmp_path):
    make_gp(tmp_path / "t.gp5")
    g = read_tab(tmp_path / "t.gp5", "guitar")
    assert g.kind == "guitarpro" and g.tempo_bpm == 120.0 and g.title == "Test"
    assert [(round(n.onset, 3), n.pitch) for n in g.track.notes] == [(0.0, 67), (2.0, 67)]
    assert g.track.notes[0].offset == pytest.approx(0.5)
    d = read_tab(tmp_path / "t.gp5", "drums")
    assert [(round(h.time, 3), h.lane) for h in d.track.hits] == [(0.0, 0), (2.0, 0)]
    assert read_tab(tmp_path / "t.gp5", "guitar", "guit").track_name == "Guitar"
    assert read_tab(tmp_path / "t.gp5", "drums", 1).track_name == "Drums"


def test_guitar_pro_tempo_and_repeat(tmp_path):
    make_gp(tmp_path / "slow.gp5", tempo=60)
    g = read_tab(tmp_path / "slow.gp5", "guitar")
    assert [round(n.onset, 3) for n in g.track.notes] == [0.0, 4.0]  # 60 bpm: a 4/4 bar is 4 s
    make_gp(tmp_path / "rep.gp5", repeat=True)
    r = read_tab(tmp_path / "rep.gp5", "guitar")
    assert [round(n.onset, 3) for n in r.track.notes] == [0.0, 2.0, 4.0, 6.0]  # both bars twice


def test_unroll_alternate_endings():
    class H:
        def __init__(self, open_=False, close=0, alt=0):
            self.isRepeatOpen, self.repeatClose, self.repeatAlternative = open_, close, alt

    # bar0 (open), bar1 (ending 1, close x1), bar2 (ending 2), bar3
    hs = [H(open_=True), H(close=1, alt=0b01), H(alt=0b10), H()]
    assert _unroll(hs) == [0, 1, 0, 2, 3]


def test_unparseable_guitar_pro(tmp_path):
    (tmp_path / "bad.gp5").write_bytes(b"not a guitar pro file")
    with pytest.raises(UnsupportedTab, match="cannot parse"):
        read_tab(tmp_path / "bad.gp5", "guitar")


# ── Chorus Encore ───────────────────────────────────────────────────────────────

ROWS = [
    {"name": "Johnny", "artist": "Di-Rect", "charter": "Neversoft", "md5": "aaa", "song_length": 215000,
     "notesData": {"instruments": ["drums", "guitar"]}},
    {"name": "Johnny", "artist": "Di-Rect", "charter": "someone", "md5": "bbb", "song_length": 190000,
     "notesData": {"instruments": ["guitar"]}},
    {"name": "Johnny B. Goode", "artist": "Chuck Berry", "charter": "x", "md5": "ccc", "song_length": 160000,
     "notesData": {"instruments": ["drums"]}},
]  # fmt: skip


class FakeFetch:
    def __init__(self, data=None, exc=None):
        self.data, self.exc, self.calls = data, exc, []

    def __call__(self, url, payload, headers, timeout):
        self.calls.append((url, payload, headers))
        if self.exc:
            raise self.exc
        return self.data


def test_chorus_ranks_and_filters():
    f = FakeFetch({"data": ROWS})
    res = chorus.search("Di-Rect", "Johnny", duration_s=214.0, instrument="drums", fetch=f)
    assert res.status == "found"
    assert [c.md5 for c in res.candidates] == ["aaa"]  # bbb has no drums, ccc is another song
    best = res.best
    assert best.score == pytest.approx(1.0) and "official charter" in best.reasons
    assert best.download_url == "https://files.enchor.us/aaa.sng"
    url, payload, headers = f.calls[0]
    assert url == chorus.ENDPOINT and payload["search"] == "Di-Rect Johnny"
    assert payload["instrument"] == "drums" and "User-Agent" in headers


def test_chorus_no_metadata_makes_no_call():
    f = FakeFetch({"data": ROWS})
    assert chorus.search(None, "Johnny", fetch=f).status == "skipped"
    assert chorus.search("Di-Rect", "", fetch=f).status == "skipped"
    assert f.calls == []


def test_chorus_failure_and_empty():
    assert chorus.search("a", "b", fetch=FakeFetch(exc=TimeoutError("slow"))).status == "error"
    assert chorus.search("a", "b", fetch=FakeFetch(None)).status == "not_found"
    assert chorus.search("a", "Zzz", fetch=FakeFetch({"data": ROWS})).status == "not_found"


def test_chorus_never_touches_the_network_in_tests(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network")

    monkeypatch.setattr(chorus.urllib.request, "urlopen", boom)
    assert chorus.search("a", "b", fetch=FakeFetch({"data": []})).status == "not_found"
