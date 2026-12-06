"""R17: a tab/MIDI file with several candidate tracks is never silently mapped to one track per part."""

from pathlib import Path
from types import SimpleNamespace

import mido
import pytest

from t2.overrides import cli as override_cli
from t2.overrides.apply import OverrideSpec, _load
from t2.overrides.tab import UnsupportedTab, read_tab

PPQ = 480


def _track(name, channel, program, notes):
    tr = mido.MidiTrack()
    if name is not None:
        tr.append(mido.MetaMessage("track_name", name=name, time=0))
    if program is not None:
        tr.append(mido.Message("program_change", channel=channel, program=program, time=0))
    for i, n in enumerate(notes):
        gap = 0 if i == 0 else 240
        tr.append(mido.Message("note_on", channel=channel, note=n, velocity=90, time=gap))
        tr.append(mido.Message("note_off", channel=channel, note=n, velocity=0, time=240))
    return tr


def write_midi(path: Path, specs):
    """specs: (name, channel, program, notes) per track; track 0 is a tempo track."""
    mf = mido.MidiFile(ticks_per_beat=PPQ)
    mf.tracks.append(mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=500_000, time=0)]))
    for name, ch, prog, notes in specs:
        mf.tracks.append(_track(name, ch, prog, notes))
    mf.save(str(path))
    return path


BAND = [
    ("Drums", 9, None, [36, 38, 42, 38]),  # 1
    ("Lead Guitar", 0, 30, [64, 66, 67, 69]),  # 2
    ("Rhythm Guitar", 1, 29, [52, 54, 55, 57]),  # 3
    ("Bass", 2, 33, [40, 43, 45, 47]),  # 4
    ("Piano", 3, 0, [60, 64, 67, 72]),  # 5
]


def test_full_band_maps_each_part_to_its_own_track(tmp_path):
    p = write_midi(tmp_path / "band.mid", BAND)
    got = {part: read_tab(p, part) for part in ("drums", "guitar", "rhythm", "bass", "keys")}
    assert {k: v.track_index for k, v in got.items()} == {
        "drums": 1, "guitar": 2, "rhythm": 3, "bass": 4, "keys": 5,
    }  # fmt: skip
    assert len({v.track_index for v in got.values()}) == 5  # no track feeds two parts


def test_name_match_with_no_program(tmp_path):
    p = write_midi(
        tmp_path / "n.mid", [("Vocals", 0, None, [60, 62]), ("BASS GTR", 1, None, [40, 41])]
    )
    assert read_tab(p, "bass").track_name == "BASS GTR"


def test_program_match_when_names_are_useless(tmp_path):
    p = write_midi(
        tmp_path / "prog.mid",
        [("Track 2", 0, 0, [60, 62]), ("Track 3", 1, 33, [40, 41]), ("Track 4", 2, 30, [64, 65])],
    )
    assert read_tab(p, "bass").track_index == 2
    assert read_tab(p, "guitar").track_index == 3
    assert read_tab(p, "keys").track_index == 1


def test_program_narrows_after_a_name_match_that_is_still_ambiguous(tmp_path):
    p = write_midi(
        tmp_path / "two.mid",
        [("Guitar 1", 0, 30, [64, 65]), ("Guitar 2", 1, 0, [60, 62])],  # the 2nd is a piano
    )
    assert read_tab(p, "guitar").track_index == 1


def test_ambiguity_is_refused_and_lists_candidates(tmp_path):
    p = write_midi(
        tmp_path / "amb.mid",
        [("Synth A", 0, 81, [60, 62]), ("Synth B", 1, 90, [64, 65]), ("Drums", 9, None, [36])],
    )
    with pytest.raises(UnsupportedTab) as e:
        read_tab(p, "keys")
    msg = str(e.value)
    assert "--track keys=" in msg and "'Synth A'" in msg and "'Synth B'" in msg
    assert "Drums" not in msg  # not a candidate for a pitched part


def test_explicit_track_resolves_ambiguity(tmp_path):
    p = write_midi(
        tmp_path / "amb.mid", [("Synth A", 0, 81, [60, 62]), ("Synth B", 1, 90, [64, 65])]
    )
    assert read_tab(p, "keys", 2).track_name == "Synth B"
    assert read_tab(p, "keys", "synth a").track_index == 1
    with pytest.raises(UnsupportedTab, match="matches several"):
        read_tab(p, "keys", "synth")
    with pytest.raises(UnsupportedTab, match="no track named"):
        read_tab(p, "keys", "organ")


def test_two_drum_tracks_need_a_choice_unless_a_name_settles_it(tmp_path):
    p = write_midi(
        tmp_path / "d.mid", [("Shaker", 9, None, [56, 60]), ("Drum Kit", 9, None, [36, 38])]
    )
    assert read_tab(p, "drums").track_name == "Drum Kit"
    q = write_midi(tmp_path / "d2.mid", [("A", 9, None, [36]), ("B", 9, None, [38])])
    with pytest.raises(UnsupportedTab, match="--track drums="):
        read_tab(q, "drums")


def test_one_pitched_track_cannot_feed_two_parts(tmp_path):
    p = write_midi(tmp_path / "solo.mid", [("Melody", 0, 0, [60, 62, 64, 65])])
    claims: dict = {}
    _load(OverrideSpec("guitar", "tab", p), claims)
    with pytest.raises(UnsupportedTab, match=r"already used for guitar.*--track bass="):
        _load(OverrideSpec("bass", "tab", p), claims)


def test_same_track_for_two_parts_only_when_explicit(tmp_path):
    p = write_midi(tmp_path / "solo.mid", [("Melody", 0, 0, [60, 62, 64, 65])])
    claims: dict = {}
    _load(OverrideSpec("guitar", "tab", p, track=1), claims)
    _load(OverrideSpec("bass", "tab", p, track=1), claims)  # the user said so


def _ns(tab, track):
    return SimpleNamespace(
        reference_chart=None, override_parts=[], override_mode="replace", tab=tab, track=track
    )


def test_cli_track_flag_feeds_the_matching_tab():
    ns = _ns([["keys", "k.mid"], ["bass", "k.mid", "Bass"]], ["keys=3"])
    specs = override_cli.specs_from_run_args(ns)
    assert [(s.part, s.track) for s in specs] == [("keys", 3), ("bass", "Bass")]
    for bad in (["keys"], ["nope=1"], ["guitar=1"]):  # malformed, unknown part, no such --tab
        with pytest.raises(SystemExit):
            override_cli.specs_from_run_args(_ns([["keys", "k.mid"]], bad))


# ── R18b-fix items 1, 2 and the `candidates` field of 3 ─────────────────────────


def test_synth_pad_program_alone_does_not_choose_keys(tmp_path):
    p = write_midi(
        tmp_path / "gp.mid",
        [("Track 2", 0, 95, [60, 62]), ("Track 3", 1, 30, [64, 65]), ("Track 4", 2, 33, [40, 41])],
    )
    with pytest.raises(UnsupportedTab) as e:
        read_tab(p, "keys")
    assert [c.index for c in e.value.candidates] == [1, 2, 3]
    assert "[1]" in str(e.value)


def test_synth_pad_chosen_when_its_name_says_so(tmp_path):
    p = write_midi(
        tmp_path / "pad.mid", [("Synth Pad", 0, 90, [60, 62]), ("Track 3", 1, 30, [64, 65])]
    )
    assert read_tab(p, "keys").track_name == "Synth Pad"


def test_a_real_keys_program_still_beats_a_pad(tmp_path):
    p = write_midi(tmp_path / "k.mid", [("Track 2", 0, 95, [60, 62]), ("Track 3", 1, 0, [64, 65])])
    assert read_tab(p, "keys").track_index == 2


def test_mandolin_and_banjo_are_not_guitar(tmp_path):
    p = write_midi(
        tmp_path / "m.mid",
        [("Mandolin", 0, 24, [60, 62]), ("Banjo", 1, 24, [64, 65]), ("Track 4", 2, 25, [52, 54])],
    )
    assert read_tab(p, "guitar").track_index == 3


def test_excluded_names_still_leave_a_tie_refused_with_candidates(tmp_path):
    p = write_midi(
        tmp_path / "t.mid",
        [("Mandolin", 0, 24, [60]), ("Guitar 1", 1, 25, [64, 65]), ("Guitar 2", 2, 25, [52, 54])],
    )
    with pytest.raises(UnsupportedTab) as e:
        read_tab(p, "guitar")
    assert [c.index for c in e.value.candidates] == [2, 3]


def test_a_lone_mandolin_is_not_excluded_to_nothing(tmp_path):
    p = write_midi(tmp_path / "l.mid", [("Mandolin", 0, 24, [60, 62])])
    assert read_tab(p, "guitar").track_name == "Mandolin"
