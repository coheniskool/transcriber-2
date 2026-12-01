"""S2a: `.mid` instrument-note decoder, one fixture per row of docs/chart-encoding.md."""

import mido
import pytest

from t2.charts.midi_notes import played_drum, read_midi_chart, sustain_ticks
from t2.schema import NoteFlag, SpanKind
from t2.schema.events import OPEN

TPB = 480  # 120 BPM -> 480 ticks = 0.5 s
EXPERT, HARD, MEDIUM, EASY = 96, 84, 72, 60  # 5-fret green / drum kick per difficulty


def _on(n, vel=100):
    return mido.Message("note_on", note=n, velocity=vel)


def _off(n):
    return mido.Message("note_off", note=n, velocity=0)


def _text(s):
    return mido.MetaMessage("text", text=s)


def _sysex(diff, kind, on):
    return mido.Message("sysex", data=[0x50, 0x53, 0, 0, diff, kind, 1 if on else 0])


def note(n, start, length=0, vel=100):
    """A note-on/off pair as (tick, msg) items."""
    return [(start, _on(n, vel)), (start + length, _off(n))]


def _track(name, items):
    tr = mido.MidiTrack([mido.MetaMessage("track_name", name=name, time=0)])
    last = 0
    for tick, msg in sorted(items, key=lambda x: x[0]):  # stable: a pair's on stays before its off
        tr.append(msg.copy(time=tick - last))
        last = tick
    tr.append(mido.MetaMessage("end_of_track", time=0))
    return tr


@pytest.fixture
def write(tmp_path):
    """write({track name: items}, events=[...]) -> path of a type-1 .mid at 120 BPM."""

    def _write(tracks, events=()):
        mid = mido.MidiFile(type=1, ticks_per_beat=TPB)
        tempo = mido.MidiTrack(
            [
                mido.MetaMessage("track_name", name="tempo", time=0),
                mido.MetaMessage("set_tempo", tempo=500000, time=0),
                mido.MetaMessage("end_of_track", time=0),
            ]
        )
        mid.tracks.append(tempo)
        if events:
            mid.tracks.append(_track("EVENTS", [(t, _text(s)) for t, s in events]))
        for name, items in tracks.items():
            mid.tracks.append(_track(name, items))
        path = tmp_path / "notes.mid"
        mid.save(str(path))
        return path

    return _write


def _flat(*groups):
    return [item for g in groups for item in g]


def _spans(track, kind):
    return [(s.tick, s.tick_end, s.value) for s in track.spans if s.kind == kind]


# ── 5-fret ──────────────────────────────────────────────────────────────────────


def test_fret_gems_lanes_difficulties_and_times(write):
    items = _flat(*(note(EXPERT + i, 480 * i, 0, vel=90 + i) for i in range(5)))
    items += note(HARD, 0) + note(MEDIUM + 4, 0) + note(EASY + 2, 0)
    chart = read_midi_chart(write({"PART GUITAR": items}))
    assert chart.format == "mid" and chart.tempo.resolution == TPB
    x = chart.track("guitar", "expert")
    assert [n.lane for n in x.notes] == [0, 1, 2, 3, 4]
    assert [n.velocity for n in x.notes] == [90, 91, 92, 93, 94]
    assert [n.tick for n in x.notes] == [0, 480, 960, 1440, 1920]
    assert x.notes[2].onset == pytest.approx(1.0)
    assert chart.track("guitar", "hard").notes[0].lane == 0
    assert chart.track("guitar", "medium").notes[0].lane == 4
    assert chart.track("guitar", "easy").notes[0].lane == 2


@pytest.mark.parametrize(
    "name,part",
    [
        ("PART BASS", "bass"),
        ("PART RHYTHM", "rhythm"),
        ("PART GUITAR COOP", "guitar_coop"),
        ("PART KEYS", "keys"),
        ("T1 GEMS", "guitar"),
    ],
)
def test_fret_track_names(write, name, part):
    chart = read_midi_chart(write({name: note(EXPERT + 1, 0)}))
    assert chart.track(part, "expert").notes[0].lane == 1


def test_open_note_from_enhanced_opens(write):
    items = [(0, _text("[ENHANCED_OPENS]"))] + note(95, 0) + note(83, 0) + note(59, 0)
    chart = read_midi_chart(write({"PART BASS": items}))
    for diff in ("expert", "hard", "easy"):
        t = chart.track("bass", diff)
        assert t.notes[0].lane == OPEN and NoteFlag.OPEN in t.notes[0].flags
        assert t.settings["enhanced_opens"] is True


def test_open_note_numbers_without_enhanced_opens_are_not_gems(write):
    chart = read_midi_chart(write({"PART BASS": note(95, 0) + note(59, 0) + note(EXPERT, 480)}))
    x = chart.track("bass", "expert")
    assert [n.lane for n in x.notes] == [0]  # never green, never open
    assert x.settings["enhanced_opens"] is False
    assert sorted(v for *_, v in _spans(x, SpanKind.RAW_NOTE)) == ["59:100", "95:100"]
    assert chart.track("bass", "easy") is None


def test_open_note_from_sysex_collapses_chord_to_longest(write):
    items = (
        [(0, _sysex(3, 1, True)), (10, _sysex(3, 1, False))]
        + note(EXPERT, 0, 100)
        + note(EXPERT + 1, 0, 300)
        + note(EXPERT + 2, 480)
    )
    x = read_midi_chart(write({"PART GUITAR": items})).track("guitar", "expert")
    assert [(n.tick, n.lane, n.tick_end) for n in x.notes] == [(0, OPEN, 300), (480, 2, 480)]
    assert NoteFlag.OPEN in x.notes[0].flags
    assert _spans(x, SpanKind.OPEN) == [(0, 10, "sysex")]
    assert x.settings["sysex_open_dropped"] == 1


def test_sysex_all_difficulties_only_charted(write):
    # Real files write difficulty 0xFF, which mido cannot build; write 0x7E, then patch the bytes.
    items = [(0, _sysex(0x7E, 1, True)), (10, _sysex(0x7E, 1, False))]
    items += note(EXPERT, 0) + note(HARD, 0)
    path = write({"PART GUITAR": items})
    data = path.read_bytes()
    marker = bytes([0x50, 0x53, 0, 0, 0x7E])
    assert data.count(marker) == 2
    path.write_bytes(data.replace(marker, bytes([0x50, 0x53, 0, 0, 0xFF])))
    chart = read_midi_chart(path)
    assert chart.track("guitar", "expert").notes[0].lane == OPEN
    assert chart.track("guitar", "hard").notes[0].lane == OPEN
    assert chart.track("guitar", "medium") is None


def _kinds(track):
    return [(n.tick, n.lane, n.kind) for n in track.notes]


def test_natural_hopo_rules(write):
    # threshold at 480 res: floor(1 + 480/3) = 161
    g, r, y = EXPERT, EXPERT + 1, EXPERT + 2
    items = _flat(
        note(g, 0),  # first: strum
        note(r, 161),  # within threshold, different: hopo
        note(y, 323),  # gap 162: strum
        note(y, 400),  # same single note: strum
        note(g, 1000),
        note(r, 1000),  # chord: strum
        note(g, 1100),  # subset of previous chord (.mid exception): strum
        note(g, 2000),
        note(r, 2000),
        note(y, 2100),  # not a subset of previous chord: hopo
    )
    x = read_midi_chart(write({"PART GUITAR": items})).track("guitar", "expert")
    assert x.settings["hopo_threshold_ticks"] == 161
    assert _kinds(x) == [
        (0, 0, "strum"),
        (161, 1, "hopo"),
        (323, 2, "strum"),
        (400, 2, "strum"),
        (1000, 0, "strum"),
        (1000, 1, "strum"),
        (1100, 0, "strum"),
        (2000, 0, "strum"),
        (2000, 1, "strum"),
        (2100, 2, "hopo"),
    ]
    assert all(n.flags == () for n in x.notes)


@pytest.mark.parametrize(
    "ini,threshold", [({"hopo_frequency": "200"}, 200), ({"eighthnote_hopo": "1"}, 241)]
)
def test_hopo_threshold_from_song_ini(write, ini, threshold):
    items = note(EXPERT, 0) + note(EXPERT + 1, 200)
    x = read_midi_chart(write({"PART GUITAR": items}), ini=ini).track("guitar", "expert")
    assert x.settings["hopo_threshold_ticks"] == threshold
    assert x.notes[1].kind == "hopo"


def test_forced_hopo_and_strum(write):
    items = _flat(
        note(EXPERT, 0),
        note(EXPERT, 100),  # same note: naturally strum, forced HOPO
        note(101, 100, 1),
        note(EXPERT + 1, 200),  # naturally hopo, forced strum
        note(102, 200, 1),
    )
    x = read_midi_chart(write({"PART GUITAR": items})).track("guitar", "expert")
    assert [n.kind for n in x.notes] == ["strum", "hopo", "strum"]
    assert x.notes[1].flags == (NoteFlag.FORCE_HOPO,)
    assert x.notes[2].flags == (NoteFlag.FORCE_STRUM,)
    assert _spans(x, SpanKind.FORCE_HOPO) == [(100, 101, None)]
    assert _spans(x, SpanKind.FORCE_STRUM) == [(200, 201, None)]


def test_force_marker_is_per_difficulty(write):
    items = note(EXPERT, 0) + note(HARD, 0) + note(101, 0, 1)
    chart = read_midi_chart(write({"PART GUITAR": items}))
    assert chart.track("guitar", "expert").notes[0].kind == "hopo"
    assert chart.track("guitar", "hard").notes[0].kind == "strum"


def test_tap_from_note_104_beats_forcing(write):
    items = note(EXPERT, 0) + note(EXPERT + 1, 480) + note(104, 480, 10) + note(102, 480, 1)
    x = read_midi_chart(write({"PART GUITAR": items})).track("guitar", "expert")
    assert x.notes[1].kind == "tap"
    assert set(x.notes[1].flags) == {NoteFlag.TAP, NoteFlag.FORCE_STRUM}
    assert _spans(x, SpanKind.TAP) == [(480, 490, None)]


def test_tap_from_sysex(write):
    items = [(0, _sysex(3, 4, True)), (480, _sysex(3, 4, False))]
    items += note(EXPERT, 0) + note(EXPERT + 1, 240) + note(EXPERT + 2, 480)
    x = read_midi_chart(write({"PART GUITAR": items})).track("guitar", "expert")
    assert [n.kind for n in x.notes] == ["tap", "tap", "strum"]  # end tick excluded
    assert _spans(x, SpanKind.TAP) == [(0, 480, "sysex")]


def test_sustain_raw_and_resolved(write):
    items = note(EXPERT, 0, 161) + note(EXPERT + 1, 480, 162)
    path = write({"PART GUITAR": items})
    x = read_midi_chart(path).track("guitar", "expert")
    assert [n.tick_end for n in x.notes] == [161, 642]  # raw length kept
    assert x.notes[1].offset == pytest.approx(642 / 960)
    assert x.settings["sustain_cutoff_ticks"] == 161
    assert [sustain_ticks(n, x) for n in x.notes] == [0, 162]
    y = read_midi_chart(path, ini={"sustain_cutoff_threshold": "0"}).track("guitar", "expert")
    assert [sustain_ticks(n, y) for n in y.notes] == [161, 162]


def test_star_power_and_solo_on_charted_difficulties(write):
    items = note(EXPERT, 0) + note(HARD, 0) + note(116, 0, 960) + note(103, 480, 960)
    chart = read_midi_chart(write({"PART GUITAR": items}))
    for diff in ("expert", "hard"):
        t = chart.track("guitar", diff)
        assert _spans(t, SpanKind.STAR_POWER) == [(0, 960, None)]
        assert _spans(t, SpanKind.SOLO) == [(480, 1440, None)]
    assert chart.track("guitar", "medium") is None


def test_legacy_103_star_power(write):
    items = note(EXPERT, 0) + note(103, 0, 100) + note(103, 480, 100)
    path = write({"PART GUITAR": items})
    x = read_midi_chart(path).track("guitar", "expert")
    assert _spans(x, SpanKind.STAR_POWER) == [(0, 100, "103"), (480, 580, "103")]
    assert _spans(x, SpanKind.SOLO) == []
    x = read_midi_chart(path, ini={"multiplier_note": "116"}).track("guitar", "expert")
    assert len(_spans(x, SpanKind.SOLO)) == 2 and _spans(x, SpanKind.STAR_POWER) == []


def test_tremolo_and_trill_velocity_per_difficulty(write):
    items = note(EXPERT, 0) + note(HARD, 0) + note(MEDIUM, 0)
    items += note(126, 0, 100, vel=45) + note(127, 200, 100, vel=100)
    chart = read_midi_chart(write({"PART GUITAR": items}))
    assert _spans(chart.track("guitar", "expert"), SpanKind.TREMOLO) == [(0, 100, "45")]
    assert _spans(chart.track("guitar", "hard"), SpanKind.TREMOLO) == [(0, 100, "45")]
    assert _spans(chart.track("guitar", "medium"), SpanKind.TREMOLO) == []
    assert _spans(chart.track("guitar", "expert"), SpanKind.TRILL) == [(200, 300, "100")]
    assert _spans(chart.track("guitar", "hard"), SpanKind.TRILL) == []


def test_big_rock_ending_versus_text_and_unterminated(write):
    items = note(EXPERT, 0) + note(HARD, 0) + note(120, 960, 480) + note(121, 960, 480)
    items += note(105, 0, 480) + note(106, 480, 480) + [(0, _text("[idle]")), (5, _on(EXPERT + 3))]
    chart = read_midi_chart(write({"PART GUITAR": items}))
    x, h = chart.track("guitar", "expert"), chart.track("guitar", "hard")
    assert _spans(x, SpanKind.BIG_ROCK_ENDING) == [(960, 1440, None)]
    assert _spans(h, SpanKind.BIG_ROCK_ENDING) == [(960, 1440, None)]
    assert _spans(x, SpanKind.RAW_NOTE) == [(960, 1440, "121:100")]
    assert _spans(x, SpanKind.VERSUS) == [(0, 480, "1"), (480, 960, "2")]
    assert _spans(h, SpanKind.VERSUS) == [] and _spans(h, SpanKind.RAW_NOTE) == []
    assert [e.text for e in x.text_events] == ["[idle]"] and h.text_events == []
    assert [n.lane for n in x.notes] == [0]
    assert x.settings["unterminated_notes"] == 1


def test_meta_from_s2c_is_kept(write):
    chart = read_midi_chart(
        write({"PART GUITAR": note(EXPERT, 0)}, events=[(0, "[section intro]")])
    )
    assert [s.name for s in chart.sections] == ["intro"]
    assert chart.tempo.tempos[0].bpm == pytest.approx(120)


# ── Drums ───────────────────────────────────────────────────────────────────────


def _hits(track):
    return [(h.tick, h.lane, h.cymbal) for h in track.hits]


def test_drum_lanes_double_kick_and_five_lane_detection(write):
    items = _flat(*(note(EXPERT + i, 100 * i) for i in range(6))) + note(95, 600)
    x = read_midi_chart(write({"PART DRUMS": items})).track("drums", "expert")
    assert x.settings["drum_type"] == "five_lane"
    assert _hits(x) == [
        (0, 0, False),
        (100, 1, False),
        (200, 2, True),
        (300, 3, False),
        (400, 4, True),
        (500, 5, False),
        (600, 0, False),
    ]
    assert x.hits[6].flags == (NoteFlag.DOUBLE_KICK,)


def test_pro_drums_tom_markers(write):
    items = _flat(
        note(EXPERT, 0),
        note(EXPERT + 1, 0),
        note(EXPERT + 2, 0),  # yellow under 110: tom
        note(110, 0, 1),
        note(EXPERT + 2, 480),  # yellow, no marker: cymbal
        note(EXPERT + 3, 480),
        note(EXPERT + 4, 480),
    )
    x = read_midi_chart(write({"PART DRUMS": items})).track("drums", "expert")
    assert x.settings["drum_type"] == "four_lane_pro" and x.settings["pro_drums"] is True
    assert _hits(x) == [
        (0, 0, False),
        (0, 1, False),
        (0, 2, False),
        (480, 2, True),
        (480, 3, True),
        (480, 4, True),
    ]
    assert x.hits[2].flags == (NoteFlag.TOM_MARKER,)
    assert _spans(x, SpanKind.TOM_YELLOW) == [(0, 1, None)]


def test_tom_marker_only_covers_its_colour(write):
    items = note(EXPERT + 3, 0) + note(110, 0, 10)
    x = read_midi_chart(write({"PART DRUMS": items})).track("drums", "expert")
    assert _hits(x) == [(0, 3, True)] and x.hits[0].flags == ()


def test_four_lane_has_no_cymbal_info_unless_ini_says_pro(write):
    path = write({"PART DRUMS": note(EXPERT + 2, 0) + note(EXPERT + 1, 0)})
    x = read_midi_chart(path).track("drums", "expert")
    assert x.settings["drum_type"] == "four_lane"
    assert [h.cymbal for h in x.hits] == [None, None]
    x = read_midi_chart(path, ini={"pro_drums": "True"}).track("drums", "expert")
    assert x.settings["drum_type"] == "four_lane_pro"
    assert [(h.lane, h.cymbal) for h in x.hits] == [(1, False), (2, True)]
    x = read_midi_chart(path, ini={"five_lane_drums": "1", "pro_drums": "1"}).track(
        "drums", "expert"
    )
    assert x.settings["drum_type"] == "five_lane"


def test_disco_flip(write):
    r, y = EXPERT + 1, EXPERT + 2
    items = [
        (0, _text("[mix 3 drums0d]")),
        (0, _text("[mix 1 drums0d]")),
        (960, _text("mix_3_drums0dnoflip")),
        (1920, _text("[mix 3 drums0]")),
    ]
    items += _flat(note(r, 0), note(y, 0), note(EXPERT, 0), note(110, 960, 1))
    items += _flat(note(r, 960), note(y, 960), note(r, 1920), note(MEDIUM + 1, 0))
    chart = read_midi_chart(write({"PART DRUMS": items}))
    x = chart.track("drums", "expert")
    flags = [(h.tick, h.lane, h.flags) for h in x.hits]
    assert flags == [
        (0, 0, ()),
        (0, 1, (NoteFlag.DISCO,)),
        (0, 2, (NoteFlag.DISCO,)),
        (960, 1, (NoteFlag.DISCO_NOFLIP,)),
        (960, 2, (NoteFlag.TOM_MARKER, NoteFlag.DISCO_NOFLIP)),
        (1920, 1, ()),
    ]
    dt = x.settings["drum_type"]
    assert [played_drum(h, dt) for h in x.hits] == [
        (0, False),
        (2, True),  # red under disco flip is played as the yellow cymbal
        (1, False),  # yellow is played as red
        (1, False),
        (2, False),
        (1, False),
    ]
    assert [e.text for e in x.text_events] == [
        "[mix 3 drums0d]",
        "mix_3_drums0dnoflip",
        "[mix 3 drums0]",
    ]
    m = chart.track("drums", "medium")
    assert m.hits[0].flags == (NoteFlag.DISCO,)
    assert [e.text for e in m.text_events] == ["[mix 1 drums0d]"]


def test_disco_flip_does_not_move_notes_on_non_pro(write):
    items = [(0, _text("[mix 3 drums0d]"))] + note(EXPERT + 1, 0)
    x = read_midi_chart(write({"PART DRUMS": items})).track("drums", "expert")
    assert played_drum(x.hits[0], x.settings["drum_type"]) == (1, None)


@pytest.mark.parametrize("dynamics", [False, True])
def test_accent_and_ghost_need_chart_dynamics(write, dynamics):
    items = note(EXPERT + 1, 0, vel=127) + note(EXPERT + 2, 100, vel=1) + note(EXPERT, 200, vel=127)
    if dynamics:
        items += [(0, _text("ENABLE_CHART_DYNAMICS"))]
    x = read_midi_chart(write({"PART DRUMS": items})).track("drums", "expert")
    assert [h.velocity for h in x.hits] == [127, 1, 127]
    assert x.settings["chart_dynamics"] is dynamics
    want = [(NoteFlag.ACCENT,), (NoteFlag.GHOST,), (NoteFlag.ACCENT,)] if dynamics else [()] * 3
    assert [h.flags for h in x.hits] == want


def test_flam_star_power_solo(write):
    items = _flat(
        note(EXPERT + 1, 0),
        note(EXPERT, 0),
        note(109, 0, 1),
        note(EXPERT + 1, 480),
        note(116, 0, 960),
        note(103, 0, 480),
    )
    x = read_midi_chart(write({"PART DRUMS": items})).track("drums", "expert")
    assert [h.flags for h in x.hits] == [(NoteFlag.FLAM,), (NoteFlag.FLAM,), ()]
    assert _spans(x, SpanKind.FLAM) == [(0, 1, None)]
    assert _spans(x, SpanKind.STAR_POWER) == [(0, 960, None)]
    assert _spans(x, SpanKind.SOLO) == [(0, 480, None)]


def test_fill_and_big_rock_ending(write):
    items = note(EXPERT, 0) + note(120, 480, 480) + note(124, 480, 480) + note(120, 3000, 480)
    chart = read_midi_chart(write({"PART DRUMS": items}, events=[(2000, "[coda]")]))
    x = chart.track("drums", "expert")
    assert _spans(x, SpanKind.FILL) == [(480, 960, None)]
    assert _spans(x, SpanKind.BIG_ROCK_ENDING) == [(3000, 3480, None)]
    assert _spans(x, SpanKind.RAW_NOTE) == [(480, 960, "124:100")]


def test_rolls_and_animations(write):
    items = note(EXPERT, 0) + note(HARD, 0) + note(EASY, 0)
    items += note(126, 0, 480, vel=100) + note(127, 960, 480, vel=30) + note(30, 0, 10)
    chart = read_midi_chart(write({"PART DRUMS": items}))
    x, h, e = (chart.track("drums", d) for d in ("expert", "hard", "easy"))
    assert _spans(x, SpanKind.ROLL) == [(0, 480, "100")] and _spans(h, SpanKind.ROLL) == []
    for t in (x, h, e):
        assert _spans(t, SpanKind.SWELL) == [(960, 1440, "30")]
    assert _spans(x, SpanKind.RAW_NOTE) == [(0, 10, "30:100")]
    assert _spans(e, SpanKind.RAW_NOTE) == []
    assert [len(t.hits) for t in (x, h, e)] == [1, 1, 1]
