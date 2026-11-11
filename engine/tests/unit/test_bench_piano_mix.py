"""Unit tests for `t2 bench piano-mix` (T7b): mixer, decision rule, resume. No GPU, no models:
transcription and separation are fakes that write MIDI/FLAC from known notes.
"""

import json
from pathlib import Path

import numpy as np
import pretty_midi
import pytest
import soundfile as sf

from t2.bench import piano_mix as pm
from t2.bench import piano_stem as ps
from t2.data import maestro as mz

N = ps.Note


def _noise(seed, n=44100 * 3, amp=0.3):
    return (np.random.default_rng(seed).standard_normal((2, n)) * amp).astype(np.float32)


@pytest.mark.parametrize("level", [0.0, -6.0, -12.0])
def test_mixer_level_and_peak(level):
    piano, backing = _noise(1, amp=0.05), _noise(2, amp=0.4)
    m = pm.mix_at_level(piano, backing, level)
    assert abs(m["achieved_db"] - level) < 1e-6
    assert abs(pm.level_db(m["piano"], m["backing"]) - level) < 1e-3  # holds after the scaling
    peak_db = 20 * np.log10(np.abs(m["mix"]).max())
    assert peak_db == pytest.approx(-1.0, abs=1e-4) and np.abs(m["mix"]).max() < 1.0
    np.testing.assert_allclose(m["piano"] + m["backing"], m["mix"], atol=1e-5)


def test_flac_roundtrip_keeps_level(tmp_path):
    m = pm.mix_at_level(_noise(1, amp=0.05), _noise(2, amp=0.4), -6.0)
    pm.write_flac(tmp_path / "a" / "m.flac", m["mix"])
    back, sr = sf.read(str(tmp_path / "a" / "m.flac"), dtype="float32", always_2d=True)
    assert sr == mz.SR and np.abs(back.T - m["mix"]).max() < 1e-6


def test_entry_key_depends_on_every_parameter():
    e = {"piece_id": "2004/x", "start": 12.5, "backing_song": "Songs/a", "backing_start": 30.0}
    base = pm.entry_key(e, 1)
    assert pm.entry_key(e, 2) != base
    for k, v in (("start", 13.0), ("backing_song", "Songs/b"), ("backing_start", 31.0)):
        assert pm.entry_key({**e, k: v}, 1) != base
    assert pm.entry_key(dict(e), 1) == base


def _summary(rows):
    return {"levels": {lv: {"inputs": {pm.PRIMARY: {"delta_vs_mix": r}}} for lv, r in rows.items()}}


def _r(median, p, better=60, worse=30):
    return {"median": median, "wilcoxon_p": p, "better": better, "worse": worse, "n": 150}


def test_decision_rule():
    helps, flat = _r(0.03, 0.001), _r(0.005, 0.5)
    neg = _r(-0.02, 0.001, 20, 100)
    levels = ("0.0", "-6.0", "-12.0")
    assert (
        pm.decide(_summary(dict(zip(levels, (helps, helps, flat), strict=True))))["verdict"]
        == "stems help"
    )
    assert (
        pm.decide(_summary(dict(zip(levels, (flat, flat, flat), strict=True))))["verdict"]
        == "stems do not help"
    )
    # negative at two levels overrides one passing level
    assert (
        pm.decide(_summary(dict(zip(levels, (helps, neg, neg), strict=True))))["verdict"]
        == "stems do not help"
    )
    # median passes but not significant, or better count not above worse: not a "help" level
    out = pm.decide(_summary(dict(zip(levels, (_r(0.05, 0.2), _r(0.05, 0.2), helps), strict=True))))
    assert out["levels_where_it_helps"] == ["-12.0"]
    out = pm.decide(_summary({lv: _r(0.05, 0.001, 10, 50) for lv in levels}))
    assert out["levels_where_it_helps"] == []


def test_decision_mixed_when_one_level_helps():
    helps, small = _r(0.03, 0.001), _r(0.01, 0.2)
    out = pm.decide(_summary({"0.0": helps, "-6.0": small, "-12.0": small}))
    assert out["levels_negative"] == [] and out["levels_where_it_helps"] == ["0.0"]
    assert out["verdict"] == "mixed"


# ------------------------------------------------------------------ end to end with fakes

TRUTH = [N(60 + i % 12, 0.5 * i, 0.5 * i + 0.3) for i in range(100)]


def _write_midi(path: Path, notes):
    midi = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(0)
    inst.notes = [pretty_midi.Note(80, n.pitch, n.start, n.end) for n in notes]
    midi.instruments.append(inst)
    path.parent.mkdir(parents=True, exist_ok=True)
    midi.write(str(path))
    path.with_suffix(".json").write_text(
        json.dumps({"runtime_s": 1.0, "audio_seconds": 60.0, "peak_vram_mb": 1.0}), encoding="utf-8"
    )


class Fakes:
    def __init__(self):
        self.transcribed = []
        self.separated = []

    def transcribe(self, audio, midi_path, device):
        self.transcribed.append(midi_path.name)
        by_name = {"oracle": TRUTH, "mix": TRUTH[::2], "backing_only": TRUTH[:3]}
        _write_midi(midi_path, by_name.get(midi_path.stem, TRUTH[::3]))
        return {"runtime_s": 1.0, "audio_seconds": 60.0, "peak_vram_mb": 1.0}

    def separate(self, audio_path, model, overrides, out, device):
        self.separated.append((audio_path.name, model))
        folder = audio_path.parent / "stems" / audio_path.stem / model
        folder.mkdir(parents=True, exist_ok=True)
        names = ["piano", "other"] if model == "htdemucs_6s" else ["other"]
        for s in names:
            sf.write(str(folder / f"{s}.flac"), _noise(3, 44100).T, mz.SR, format="FLAC")
        return {"folder": str(folder), "stems": names}


@pytest.fixture
def env(tmp_path, monkeypatch):
    fk = Fakes()
    monkeypatch.setattr(pm, "_truth", lambda midi, start: TRUTH)
    monkeypatch.setattr(pm.mz, "decode_excerpt", lambda *a, **k: _noise(1, amp=0.05))
    monkeypatch.setattr(pm.bk, "load_backing", lambda *a, **k: _noise(2, amp=0.4))
    monkeypatch.setattr(pm.ps, "transcribe", fk.transcribe)
    monkeypatch.setattr("t2.separate.runner.separate_file", fk.separate)
    monkeypatch.setattr(pm.cache, "stem_file", lambda folder, s: Path(folder) / f"{s}.flac")
    piece = mz.Piece("2004/x", "C", "T", "test", Path("x.midi"), Path("x.wav"), 200.0)
    song = pm.bk.BackingSong("Songs/a", "/x", 240.0, {"song": ["song.ogg"]})
    e = {"piece_id": "2004/x", "start": 20.0, "backing_song": "Songs/a", "backing_start": 30.0}
    return fk, piece, song, e, pm.Paths(tmp_path / "out")


def test_run_entry_scores_all_inputs_and_resumes(env):
    fk, piece, song, e, paths = env
    key = pm.entry_key(e, 1)
    recs = pm.run_entry(e, piece, song, key, paths, "cpu", pm.LEVELS_DB, rescore=False)
    assert [r["level_db"] for r in recs] == list(pm.LEVELS_DB)
    assert set(recs[0]["inputs"]) == set(pm.INPUTS)
    assert recs[0]["inputs"]["oracle"]["exact"]["onset_f1"] == 1.0
    assert recs[0]["inputs"]["mix"]["exact"]["onset_f1"] == pytest.approx(2 / 3, abs=0.01)
    assert recs[0]["achieved_db"] == pytest.approx(0.0, abs=pm.LEVEL_TOL_DB)
    # oracle and backing are transcribed once per piece, not per level
    assert fk.transcribed.count("oracle.mid") == 1
    assert fk.transcribed.count("backing_only.mid") == 1
    assert fk.transcribed.count("mix.mid") == 3
    first = (len(fk.transcribed), len(fk.separated))
    again = pm.run_entry(e, piece, song, key, paths, "cpu", pm.LEVELS_DB, rescore=False)
    assert again == recs and (len(fk.transcribed), len(fk.separated)) == first  # no GPU work


def test_rescore_uses_cached_midi_only(env, monkeypatch):
    fk, piece, song, e, paths = env
    key = pm.entry_key(e, 1)
    pm.run_entry(e, piece, song, key, paths, "cpu", pm.LEVELS_DB, rescore=False)
    n_t, n_s = len(fk.transcribed), len(fk.separated)
    monkeypatch.setattr(pm.mz, "decode_excerpt", lambda *a, **k: pytest.fail("audio decoded"))
    pm.run_entry(e, piece, song, key, paths, "cpu", pm.LEVELS_DB, rescore=True)
    assert (len(fk.transcribed), len(fk.separated)) == (n_t, n_s)


def test_aggregate_and_report(env):
    _fk, piece, song, e, paths = env
    recs = []
    for i in range(6):
        e2 = {**e, "start": 20.0 + i}
        key = pm.entry_key(e2, 1)
        recs += pm.run_entry(e2, piece, song, key, paths, "cpu", pm.LEVELS_DB, False)
    summary = pm.aggregate(recs)
    assert summary["n_excerpts"] == 6 and set(summary["levels"]) == {"0.0", "-6.0", "-12.0"}
    d = summary["levels"]["0.0"]["inputs"]
    assert d["oracle"]["share_of_oracle"] == 1.0
    assert d["htdemucs other"]["delta_vs_mix"]["median"] == pytest.approx(0.5075 - 2 / 3, abs=0.01)
    decision = pm.decide(summary)
    assert decision["verdict"] == "stems do not help"
    md = pm.render_markdown(summary, decision, {"generated": "t", "tag": "x", "seed": 1}, [], None)
    assert md.index("STEMS DO NOT HELP") < md.index("## Piano level")


def test_mixer_rejects_wrong_level(env, monkeypatch):
    _fk, piece, song, e, paths = env
    real = pm.mix_at_level
    monkeypatch.setattr(
        pm, "mix_at_level", lambda p, b, lv: {**real(p, b, lv), "achieved_db": lv + 1}
    )
    with pytest.raises(RuntimeError, match="level"):
        pm.run_entry(e, piece, song, pm.entry_key(e, 1), paths, "cpu", pm.LEVELS_DB, False)


def test_tiny_p_value_is_not_treated_as_missing():
    """Regression: p rounded to 0.0 was falsy and made a 150/0 sweep read 'do not help'."""
    sure = _r(0.12, 1e-20, 148, 2)
    levels = ("0.0", "-6.0", "-12.0")
    assert pm.decide(_summary(dict.fromkeys(levels, sure)))["verdict"] == "stems help"
    assert pm.decide(_summary(dict.fromkeys(levels, _r(0.12, 0.0, 148, 2))))["verdict"] == (
        "stems help"
    )
    assert pm.decide(_summary(dict.fromkeys(levels, _r(0.12, None, 148, 2))))["verdict"] != (
        "stems help"
    )
    diffs = [0.1 + 0.001 * i for i in range(150)]
    assert 0 < pm._wilcoxon_exact(diffs) < 1e-20
    assert pm.fmt_p(1e-20) == "<1e-4" and pm.fmt_p(0.0123) == "0.0123"
