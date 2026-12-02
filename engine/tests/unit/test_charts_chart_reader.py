"""S2b: `.chart` reader, one fixture per `.chart` cell of docs/chart-encoding.md, plus a song in both formats."""

import mido
import pytest

from t2.charts.chart_reader import read_chart_file
from t2.charts.midi_notes import read_midi_chart, sustain_ticks
from t2.schema import NoteFlag, SpanKind
from t2.schema.events import OPEN

RES = 480


def _chart(tmp_path, body, song="Resolution = 480", sync="0 = TS 4\n  0 = B 120000", events=""):
    def blk(name, text):
        return f"[{name}]\n{{\n  {text}\n}}\n" if text else ""

    text = blk("Song", song) + blk("SyncTrack", sync) + blk("Events", events)
    for name, lines in body.items():
        text += blk(name, "\n  ".join(lines))
    p = tmp_path / "notes.chart"
    p.write_text(text, encoding="utf-8-sig")
    return p


def _track(chart, part, diff="expert"):
    return next(t for t in chart.tracks if t.part == part and t.difficulty == diff)


def _spans(track, kind):
    return [(s.tick, s.tick_end, s.value) for s in track.spans if s.kind == kind]


def _guitar(tmp_path, body, **kw):
    return _track(read_chart_file(_chart(tmp_path, {"ExpertSingle": body}), **kw), "guitar")


def _drums(tmp_path, body, events="", **kw):
    return _track(
        read_chart_file(_chart(tmp_path, {"ExpertDrums": body}, events=events), **kw), "drums"
    )


# ── Song, sync, events ───────────────────────────────────────────────────────────


def test_song_resolution_offset_and_meta(tmp_path):
    p = _chart(
        tmp_path, {}, song='Name = "A Song"\n  Resolution = 192\n  Offset = 1.5\n  Genre = "rock"'
    )
    c = read_chart_file(p)
    assert c.format == "chart"
    assert c.tempo.resolution == 192
    assert c.audio_offset == 1.5
    assert c.meta["Name"] == "A Song" and c.meta["Genre"] == "rock"


def test_default_resolution_192_when_missing(tmp_path):
    p = _chart(tmp_path, {}, song='Name = "x"')
    assert read_chart_file(p).tempo.resolution == 192


def test_tempo_and_time_signatures(tmp_path):
    p = _chart(tmp_path, {}, sync="0 = TS 4\n  0 = B 120000\n  1920 = TS 6 3\n  1920 = B 90500")
    c = read_chart_file(p)
    assert [(t.tick, t.bpm) for t in c.tempo.tempos] == [(0, 120.0), (1920, 90.5)]
    assert [(s.tick, s.numerator, s.denominator) for s in c.tempo.time_signatures] == [
        (0, 4, 4),
        (1920, 6, 8),
    ]
    assert c.tempo.tempos[1].time == pytest.approx(2.0)  # 4 beats at 120 BPM


def test_sections_and_global_events(tmp_path):
    ev = '480 = E "section Verse 1"\n  0 = E "section Intro"\n  960 = E "lighting (flare)"\n  1920 = E coda'
    c = read_chart_file(_chart(tmp_path, {}, events=ev))
    assert [(s.tick, s.name) for s in c.sections] == [(0, "Intro"), (480, "Verse 1")]
    assert c.sections[0].end == c.sections[1].start
    assert [(e.tick, e.text) for e in c.events] == [(960, "lighting (flare)"), (1920, "coda")]


def test_prc_section_form(tmp_path):
    c = read_chart_file(_chart(tmp_path, {}, events='0 = E "prc_chorus"'))
    assert [s.name for s in c.sections] == ["chorus"]


# ── 5-fret ───────────────────────────────────────────────────────────────────────


def test_fret_gems_lanes_sustain_and_seconds(tmp_path):
    t = _guitar(tmp_path, ["0 = N 0 0", "480 = N 4 960", "1920 = N 2 0"])
    assert [(n.lane, n.tick, n.tick_end) for n in t.notes] == [
        (0, 0, 0),
        (4, 480, 1440),
        (2, 1920, 1920),
    ]
    assert t.notes[1].onset == pytest.approx(0.5) and t.notes[1].offset == pytest.approx(1.5)
    assert all(n.kind == "strum" for n in t.notes)
    assert sustain_ticks(t.notes[1], t) == 960 and sustain_ticks(t.notes[0], t) == 0


def test_sustain_cutoff_from_ini(tmp_path):
    body = ["0 = N 0 100", "960 = N 1 200"]
    t = _guitar(tmp_path, body, ini={"sustain_cutoff_threshold": "150"})
    assert t.settings["sustain_cutoff_ticks"] == 150
    assert [sustain_ticks(n, t) for n in t.notes] == [0, 200]
    assert _guitar(tmp_path, body).settings["sustain_cutoff_ticks"] == 0


def test_open_note_is_lane_7_never_green(tmp_path):
    n = _guitar(tmp_path, ["0 = N 7 0"]).notes[0]
    assert n.lane == OPEN and NoteFlag.OPEN in n.flags


def test_natural_hopo_rules_and_threshold(tmp_path):
    body = ["0 = N 0 0", "100 = N 1 0", "200 = N 1 0", "300 = N 2 0", "300 = N 3 0", "400 = N 0 0"]
    t = _guitar(tmp_path, body)
    assert t.settings["hopo_threshold_ticks"] == 162  # floor(65/192 * 480)
    assert [(n.tick, n.lane, n.kind) for n in t.notes] == [
        (0, 0, "strum"),  # first note
        (100, 1, "hopo"),  # close, different single
        (200, 1, "strum"),  # same single as previous
        (300, 2, "strum"),  # chord
        (300, 3, "strum"),
        (400, 0, "hopo"),  # single after a chord (no .mid subset exception in .chart)
    ]


def test_hopo_threshold_gap_and_ini_overrides(tmp_path):
    body = ["0 = N 0 0", "200 = N 1 0"]
    assert _guitar(tmp_path, body).notes[1].kind == "strum"  # 200 > 162
    t = _guitar(tmp_path, body, ini={"hopo_frequency": "250"})
    assert t.notes[1].kind == "hopo" and t.settings["hopo_threshold_ticks"] == 250
    t = _guitar(tmp_path, body, ini={"eighthnote_hopo": "1"})
    assert t.settings["hopo_threshold_ticks"] == 1 + RES // 2  # 241
    assert t.notes[1].kind == "hopo"


def test_force_flip_flag_inverts_natural(tmp_path):
    body = [
        "0 = N 0 0",
        "100 = N 1 0",
        "100 = N 5 0",
        "1000 = N 2 0",
        "2000 = N 3 0",
        "2000 = N 5 0",
    ]
    t = _guitar(tmp_path, body)
    by_tick = {n.tick: n for n in t.notes}
    assert by_tick[100].kind == "strum" and NoteFlag.FORCE_FLIP in by_tick[100].flags
    assert by_tick[2000].kind == "hopo" and NoteFlag.FORCE_FLIP in by_tick[2000].flags
    assert by_tick[1000].kind == "strum" and NoteFlag.FORCE_FLIP not in by_tick[1000].flags
    assert len(t.notes) == 4  # N 5 is a modifier, not a gem


def test_tap_flag_beats_flip_and_natural(tmp_path):
    t = _guitar(tmp_path, ["0 = N 0 0", "100 = N 1 0", "100 = N 6 0", "100 = N 5 0"])
    n = t.notes[1]
    assert n.kind == "tap" and NoteFlag.TAP in n.flags and NoteFlag.FORCE_FLIP in n.flags


def test_orphan_modifier_is_counted_not_a_gem(tmp_path):
    t = _guitar(tmp_path, ["0 = N 0 0", "960 = N 6 0"])
    assert len(t.notes) == 1 and t.settings["orphan_modifiers"] == 1


def test_star_power_solo_and_versus_phrases(tmp_path):
    body = [
        "0 = S 2 480",
        "0 = E solo",
        "0 = N 0 0",
        "960 = N 1 0",
        "960 = E soloend",
        "0 = S 0 240",
        "480 = S 1 240",
    ]
    t = _guitar(tmp_path, body)
    assert _spans(t, SpanKind.STAR_POWER) == [(0, 480, None)]
    assert _spans(t, SpanKind.SOLO) == [(0, 961, None)]  # soloend inclusive -> end + 1
    assert _spans(t, SpanKind.VERSUS) == [(0, 240, "1"), (480, 720, "2")]
    assert not any("solo" in e.text for e in t.text_events)


def test_unterminated_solo_is_zero_length_and_counted(tmp_path):
    t = _guitar(tmp_path, ["0 = N 0 0", "480 = E solo"])
    assert _spans(t, SpanKind.SOLO) == [(480, 480, None)]
    assert t.settings["unterminated_phrases"] == 1


def test_track_text_event_kept_verbatim(tmp_path):
    t = _guitar(tmp_path, ["0 = N 0 0", "0 = E ENHANCED_OPENS"])
    assert [(e.tick, e.text) for e in t.text_events] == [(0, "ENHANCED_OPENS")]


def test_unknown_note_number_kept_as_raw_note(tmp_path):
    t = _guitar(tmp_path, ["0 = N 0 0", "480 = N 12 30"])
    assert _spans(t, SpanKind.RAW_NOTE) == [(480, 510, "12:30")]
    assert len(t.notes) == 1


@pytest.mark.parametrize(
    "section,part",
    [
        ("Single", "guitar"),
        ("DoubleBass", "bass"),
        ("DoubleRhythm", "rhythm"),
        ("DoubleGuitar", "guitar_coop"),
        ("Keyboard", "keys"),
    ],
)
def test_instrument_sections(tmp_path, section, part):
    body = {f"Expert{section}": ["0 = N 0 0"], f"Easy{section}": ["0 = N 1 0"]}
    c = read_chart_file(_chart(tmp_path, body))
    assert [(t.part, t.difficulty) for t in c.tracks] == [(part, "expert"), (part, "easy")]


def test_all_four_difficulties_in_hardest_first_order(tmp_path):
    body = {f"{d}Single": ["0 = N 0 0"] for d in ("Easy", "Medium", "Hard", "Expert")}
    c = read_chart_file(_chart(tmp_path, body))
    assert [t.difficulty for t in c.tracks] == ["expert", "hard", "medium", "easy"]


def test_empty_and_unsupported_sections_make_no_track(tmp_path):
    c = read_chart_file(_chart(tmp_path, {"ExpertSingle": [], "ExpertGHLGuitar": ["0 = N 0 0"]}))
    assert c.tracks == []


# ── Drums ────────────────────────────────────────────────────────────────────────


def test_drum_lanes_four_lane_cymbal_none(tmp_path):
    t = _drums(tmp_path, ["0 = N 0 0", "0 = N 1 0", "480 = N 4 0"])
    assert [(h.tick, h.lane, h.cymbal) for h in t.hits] == [
        (0, 0, None),
        (0, 1, None),
        (480, 4, None),
    ]
    assert t.settings["drum_type"] == "four_lane" and t.settings["pro_drums"] is False


def test_pro_drums_cymbal_markers_default_tom(tmp_path):
    body = [
        "0 = N 1 0",
        "0 = N 2 0",
        "0 = N 66 0",
        "480 = N 3 0",
        "960 = N 4 0",
        "960 = N 68 0",
        "960 = N 0 0",
    ]
    t = _drums(tmp_path, body)
    hits = {(h.tick, h.lane): h for h in t.hits}
    assert t.settings["drum_type"] == "four_lane_pro"
    assert hits[(0, 1)].cymbal is False  # snare
    assert hits[(0, 2)].cymbal is True and NoteFlag.CYMBAL_MARKER in hits[(0, 2)].flags
    assert hits[(480, 3)].cymbal is False  # no marker: tom
    assert hits[(960, 4)].cymbal is True
    assert hits[(960, 0)].cymbal is False  # kick
    assert len(t.hits) == 5  # markers are not hits


def test_pro_type_is_part_wide(tmp_path):
    body = {"ExpertDrums": ["0 = N 2 0", "0 = N 66 0"], "EasyDrums": ["0 = N 2 0"]}
    easy = _track(read_chart_file(_chart(tmp_path, body)), "drums", "easy")
    assert easy.settings["drum_type"] == "four_lane_pro"
    assert easy.hits[0].cymbal is False  # a tom there: no marker on that difficulty


def test_five_lane_drums(tmp_path):
    t = _drums(tmp_path, ["0 = N 2 0", "0 = N 4 0", "480 = N 5 0", "480 = N 3 0"])
    assert t.settings["drum_type"] == "five_lane"
    cym = {(h.tick, h.lane): h.cymbal for h in t.hits}
    assert cym == {(0, 2): True, (0, 4): True, (480, 5): False, (480, 3): False}


def test_ini_drum_type_wins(tmp_path):
    t = _drums(tmp_path, ["0 = N 2 0", "0 = N 66 0"], ini={"five_lane_drums": "True"})
    assert t.settings["drum_type"] == "five_lane"
    t = _drums(tmp_path, ["0 = N 2 0"], ini={"pro_drums": "1"})
    assert t.settings["drum_type"] == "four_lane_pro" and t.hits[0].cymbal is False


def test_double_kick_accent_ghost_flags(tmp_path):
    body = ["0 = N 32 0", "480 = N 1 0", "480 = N 35 0", "960 = N 2 0", "960 = N 42 0"]
    t = _drums(tmp_path, body)
    hits = {(h.tick, h.lane): h for h in t.hits}
    assert NoteFlag.DOUBLE_KICK in hits[(0, 0)].flags
    assert NoteFlag.ACCENT in hits[(480, 1)].flags
    assert NoteFlag.GHOST in hits[(960, 2)].flags
    assert len(t.hits) == 3


def test_disco_flip_flags_per_difficulty_state(tmp_path):
    body = [
        "0 = N 1 0",
        "480 = E mix_3_drums0d",
        "480 = N 1 0",
        "480 = N 2 0",
        "480 = N 3 0",
        "960 = E mix_3_drums0dnoflip",
        "960 = N 1 0",
        "1440 = E mix_3_drums0",
        "1440 = N 1 0",
    ]
    t = _drums(tmp_path, body)
    flags = {(h.tick, h.lane): h.flags for h in t.hits}
    assert flags[(0, 1)] == ()
    assert flags[(480, 1)] == (NoteFlag.DISCO,) and flags[(480, 2)] == (NoteFlag.DISCO,)
    assert flags[(480, 3)] == ()  # blue never flips
    assert flags[(960, 1)] == (NoteFlag.DISCO_NOFLIP,)
    assert flags[(1440, 1)] == ()
    assert len(t.text_events) == 3  # mix events kept verbatim


def test_drum_phrases_fill_bre_rolls_swells(tmp_path):
    body = [
        "0 = N 1 0",
        "0 = S 2 480",
        "480 = S 64 479",
        "960 = S 65 240",
        "1200 = S 66 240",
        "2000 = S 64 100",
        "0 = E solo",
        "480 = E soloend",
    ]
    t = _drums(tmp_path, body, events="1920 = E coda")
    assert _spans(t, SpanKind.STAR_POWER) == [(0, 480, None)]
    assert _spans(t, SpanKind.FILL) == [(480, 960, None)]  # end inclusive: 480 + 479 + 1
    assert _spans(t, SpanKind.BIG_ROCK_ENDING) == [(2000, 2101, None)]  # after [coda]
    assert _spans(t, SpanKind.ROLL) == [(960, 1200, None)]
    assert _spans(t, SpanKind.SWELL) == [(1200, 1440, None)]
    assert _spans(t, SpanKind.SOLO) == [(0, 481, None)]


# ── Robustness ───────────────────────────────────────────────────────────────────


def test_crlf_bom_blank_lines_and_odd_case(tmp_path):
    raw = "﻿[Song]\r\n{\r\n  Resolution = 480\r\n}\r\n\r\n[expertsingle]\r\n{\r\n  0 = n 0 0\r\n\r\n}\r\n"
    p = tmp_path / "x.chart"
    p.write_bytes(raw.encode("utf-8"))
    assert len(_track(read_chart_file(p), "guitar").notes) == 1


def test_malformed_lines_are_counted_not_fatal(tmp_path):
    t = _guitar(tmp_path, ["0 = N 0 0", "garbage here", "x = N 1 0", "480 = N"])
    assert len(t.notes) == 1 and t.settings["unparsed_lines"] == 3


def test_not_a_chart_raises(tmp_path):
    p = tmp_path / "bad.chart"
    p.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError):
        read_chart_file(p)


# ── One song, both formats ───────────────────────────────────────────────────────


def _mid_track(name, items):
    tr = mido.MidiTrack([mido.MetaMessage("track_name", name=name, time=0)])
    last = 0
    for tick, msg in sorted(items, key=lambda x: x[0]):
        tr.append(msg.copy(time=tick - last))
        last = tick
    tr.append(mido.MetaMessage("end_of_track", time=0))
    return tr


def _n(n, start, length=0, vel=100):
    return [
        (start, mido.Message("note_on", note=n, velocity=vel)),
        (start + length, mido.Message("note_off", note=n, velocity=0)),
    ]


def _t(s):
    return mido.MetaMessage("text", text=s)


def _signature(chart):
    """What both formats must agree on: gems, drum hits, phrase spans, sections, tempo."""
    out = {
        "tempo": [(c.tick, c.bpm) for c in chart.tempo.tempos],
        "sig": [(s.tick, s.numerator, s.denominator) for s in chart.tempo.time_signatures],
        "sections": [(s.tick, s.name) for s in chart.sections],
        "coda": any(e.text.strip("[] ") == "coda" for e in chart.events),
    }
    flags_kept = (
        NoteFlag.DOUBLE_KICK,
        NoteFlag.ACCENT,
        NoteFlag.GHOST,
        NoteFlag.DISCO,
        NoteFlag.DISCO_NOFLIP,
    )
    for t in chart.tracks:
        key = (t.part, t.difficulty)
        out[key, "notes"] = [
            (
                n.tick,
                n.tick_end,
                n.lane,
                n.kind,
                sorted(f for f in n.flags if f != NoteFlag.FORCE_FLIP),
            )
            for n in t.notes
        ]
        out[key, "onsets"] = [round(n.onset, 6) for n in t.notes]
        out[key, "hits"] = [
            (
                h.tick,
                h.lane,
                h.cymbal,
                round(h.time, 6),
                sorted(f for f in h.flags if f in flags_kept),
            )
            for h in t.hits
        ]
        for kind in (SpanKind.STAR_POWER, SpanKind.SOLO, SpanKind.FILL, SpanKind.BIG_ROCK_ENDING):
            out[key, kind] = [(s.tick, s.tick_end) for s in t.spans if s.kind == kind]
        out[key, "drum_type"] = t.settings.get("drum_type")
    return out


def test_one_song_in_both_formats_parses_to_the_same_events(tmp_path):
    # Gaps are clear of both HOPO thresholds (.mid 161, .chart 162): 120 is close, 480 is far.
    guitar = [
        (0, 0, 0),
        (120, 1, 0),
        (480, 2, 960),
        (480, 3, 480),
        (1920, 7, 0),
        (2040, 0, 0),
        (2400, 1, 0),
        (2400, 2, 0),
    ]
    # (tick, lane): yellow@480 is a cymbal, blue@960 a tom, green@960 a cymbal, plus a 2x kick.
    drums = [(0, 0), (0, 1), (480, 2), (960, 3), (960, 4), (1440, 0), (1440, 32)]
    # `.chart`
    gl = ["0 = S 2 960", "0 = E solo", "2400 = E soloend", "1920 = N 6 0"]
    gl += [f"{t} = N {lane} {ln}" for t, lane, ln in guitar]
    dl = ["0 = S 2 480", "960 = S 64 479", "2880 = S 64 100", "480 = N 66 0", "960 = N 68 0"]
    dl += [f"{t} = N {lane} 0" for t, lane in drums]
    chart = _chart(
        tmp_path,
        {"ExpertSingle": gl, "ExpertDrums": dl},
        sync="0 = TS 4\n  0 = B 120000\n  1920 = B 150000",
        events='0 = E "section Intro"\n  1920 = E "section Verse"\n  2880 = E coda',
    )
    # `.mid`: the open is a green gem under a Phase Shift sysex open, and the tap is the sysex tap.
    mid = mido.MidiFile(type=1, ticks_per_beat=RES)
    mid.tracks.append(
        _mid_track(
            "tempo",
            [
                (0, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120))),
                (0, mido.MetaMessage("time_signature", numerator=4, denominator=4)),
                (1920, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(150))),
            ],
        )
    )
    events = [(0, _t("[section Intro]")), (1920, _t("[section Verse]")), (2880, _t("[coda]"))]
    mid.tracks.append(_mid_track("EVENTS", events))
    g = _n(116, 0, 960) + _n(103, 0, 2401)  # soloend is inclusive at 2400
    for t, lane, ln in guitar:
        g += _n(96 + (0 if lane == 7 else lane), t, ln)
    for diff_byte, kind in ((3, 1), (3, 4)):
        g += [
            (1920, mido.Message("sysex", data=[0x50, 0x53, 0, 0, diff_byte, kind, 1])),
            (1921, mido.Message("sysex", data=[0x50, 0x53, 0, 0, diff_byte, kind, 0])),
        ]
    mid.tracks.append(_mid_track("PART GUITAR", g))
    d = _n(116, 0, 480) + _n(120, 960, 480) + _n(120, 2880, 101)
    for t, lane in drums:
        d += _n(96 + (-1 if lane == 32 else lane), t, 0)
    d += _n(111, 960, 1)  # tom marker on the blue hit; unmarked yellow/green stay cymbals
    mid.tracks.append(_mid_track("PART DRUMS", d))
    path = tmp_path / "both.mid"
    mid.save(str(path))

    from_chart = _signature(read_chart_file(chart))
    from_mid = _signature(read_midi_chart(path))
    assert from_chart.keys() == from_mid.keys()
    for key in from_mid:
        assert from_chart[key] == from_mid[key], key
    assert from_mid[("guitar", "expert"), "notes"]  # not vacuous
    assert from_mid[("drums", "expert"), "hits"]
