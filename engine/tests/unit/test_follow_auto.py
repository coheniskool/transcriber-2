"""R18b-fix-3b: `choose_by_audio` and `--track PART=auto-follow` (the audio settles tied tracks)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import mido
import numpy as np
import pytest
import soundfile as sf
from test_overrides_apply import PPQ, make_analysis

from t2.overrides import cli as override_cli
from t2.overrides.apply import OverrideSpec, apply_overrides
from t2.overrides.tab import AUTO_FOLLOW, Candidate, UnsupportedTab, choose_by_audio

SR = 22050


def _cands(n=2):
    return [Candidate(4 + i, f"Guitar {i + 1}", 29, False, 100) for i in range(n)]


def test_choose_by_audio_takes_the_clear_winner():
    got = choose_by_audio(_cands(), {4: 0.20, 5: 0.55}.__getitem__)
    assert got.index == 5


def test_choose_by_audio_refuses_a_tie_and_names_both_kappas():
    with pytest.raises(UnsupportedTab, match=r"kappa 0\.500.*kappa 0\.450") as e:
        choose_by_audio(_cands(), {4: 0.45, 5: 0.50}.__getitem__)
    assert [c.index for c in e.value.candidates] == [4, 5]


def test_choose_by_audio_margin_is_a_parameter_and_single_candidate_passes():
    assert choose_by_audio(_cands(), {4: 0.45, 5: 0.50}.__getitem__, margin=0.04).index == 5
    assert choose_by_audio(_cands(1), lambda i: pytest.fail("not scored")).index == 4
    with pytest.raises(UnsupportedTab):
        choose_by_audio([], lambda i: 0.0)


def test_cli_accepts_auto_follow_as_a_track_value():
    ns = SimpleNamespace(
        reference_chart=None,
        override_parts=[],
        override_mode="replace",
        tab=[["guitar", "t.mid"]],
        track=["guitar=auto-follow"],
    )
    (spec,) = override_cli.specs_from_run_args(ns)
    assert spec.track == AUTO_FOLLOW


# -- end to end ------------------------------------------------------------------------------------


def _line(seed, n=90):
    rng = np.random.default_rng(seed)
    scale = np.array([0, 2, 3, 5, 7, 8, 10])  # a minor scale, MIDI 45..
    pitches = 45 + scale[rng.integers(0, 7, n)] + 12 * rng.integers(0, 2, n)
    dur = rng.choice([0.25, 0.25, 0.5], n)
    return np.r_[1.0, 1.0 + np.cumsum(dur)[:-1]], pitches, dur


def _guitar_audio(onsets, pitches, durs, dur_s):
    y = np.zeros(int((dur_s + 1.0) * SR))
    for t, p, d in zip(onsets, pitches, durs, strict=True):
        f = 440.0 * 2 ** ((p - 69) / 12)
        n = int(min(d * 0.95, 1.0) * SR)
        k = np.arange(n) / SR
        w = sum(np.sin(2 * np.pi * f * h * k) / h for h in (1, 2, 3)) * np.exp(-k * 3.0)
        i = round(t * SR)
        y[i : i + n] += (0.3 * w)[: len(y) - i]
    return y.astype(np.float32)


def _two_guitar_midi(path: Path, lines):
    mf = mido.MidiFile(ticks_per_beat=PPQ)
    mf.tracks.append(mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=500_000, time=0)]))
    for k, (onsets, pitches, durs) in enumerate(lines):
        tr = mido.MidiTrack([mido.MetaMessage("track_name", name=f"Guitar {k + 1}", time=0)])
        tr.append(mido.Message("program_change", channel=k, program=29, time=0))
        prev = 0
        for t, p, d in zip(onsets, pitches, durs, strict=True):
            on = round(t * 960)
            tr.append(mido.Message("note_on", channel=k, note=int(p), velocity=90, time=on - prev))
            tr.append(
                mido.Message(
                    "note_off", channel=k, note=int(p), velocity=0, time=int(d * 960 * 0.9)
                )
            )
            prev = on + int(d * 960 * 0.9)
        mf.tracks.append(tr)
    mf.save(str(path))


def _setup(tmp_path):
    a, b = _line(1), _line(2)
    mid = tmp_path / "gtr.mid"
    _two_guitar_midi(mid, [a, b])
    onsets, pitches, durs = a
    audio_t = (
        1.2 + onsets * 1.1 + 0.3 * np.sin(onsets / 6.0)
    )  # the recording plays line A, drifting
    song = tmp_path / "song"
    af = make_analysis(song, audio_t, audio_t)
    y = _guitar_audio(audio_t, pitches, durs * 1.1, float(audio_t[-1]) + 1)
    sf.write(str(song / "source.wav"), y, SR)  # no guitar stem: the mix stands in
    af.parts.pop("drums")
    return af, song, mid


def test_a_tie_without_the_flag_is_refused_and_lists_the_candidates(tmp_path):
    af, song, mid = _setup(tmp_path)
    (rep,) = apply_overrides(af, song, [OverrideSpec("guitar", "tab", mid)])
    assert not rep.applied and "Guitar 1" in rep.reason and "Guitar 2" in rep.reason


def test_auto_follow_picks_the_track_the_audio_plays(tmp_path):
    af, song, mid = _setup(tmp_path)
    (rep,) = apply_overrides(af, song, [OverrideSpec("guitar", "tab", mid, track=AUTO_FOLLOW)])
    assert rep.applied, rep.reason
    assert af.parts["guitar"].by.settings["tab_track"] == "Guitar 1"


def test_auto_follow_refuses_when_the_audio_plays_neither_line(tmp_path):
    af, song, mid = _setup(tmp_path)
    t, p, d = _line(99)
    other = 1.2 + t * 1.1
    sf.write(str(song / "source.wav"), _guitar_audio(other, p, d, float(other[-1]) + 1), SR)
    (rep,) = apply_overrides(af, song, [OverrideSpec("guitar", "tab", mid, track=AUTO_FOLLOW)])
    assert not rep.applied and "guitar" not in af.parts
