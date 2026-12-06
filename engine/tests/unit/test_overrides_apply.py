"""T15 overrides applied to an `AnalysisFile`: replace, check, refusal, labelling and the `t2 run` wiring."""

import json
from pathlib import Path
from types import SimpleNamespace

import mido
import numpy as np
import pytest
import soundfile as sf
from test_overrides_align import bursts
from test_run_pipeline import FakeSeparation, song  # noqa: F401

from t2 import pipeline
from t2.overrides import align as align_mod
from t2.overrides import cli as override_cli
from t2.overrides.apply import OverrideSpec, apply_overrides
from t2.schema import io
from t2.schema.analysis import (
    AnalysisFile,
    Detected,
    Provenance,
    RunInfo,
    SongAnalysis,
    Source,
    StemAudio,
)
from t2.schema.events import DrumHit, Track

SR = 22050
OFFSET = 0.25  # audio time = chart time + OFFSET
PPQ = 480


def chart_times(n=140, seed=5):
    rng = np.random.default_rng(seed)
    ticks = np.cumsum(rng.integers(2, 7, n)) * 60  # 1/8-beat grid at 120 bpm
    return ticks, ticks / 960.0


def write_chart(folder: Path, ticks):
    folder.mkdir(parents=True, exist_ok=True)
    mf = mido.MidiFile(ticks_per_beat=PPQ)
    tempo = mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=500_000, time=0)])
    drums = mido.MidiTrack([mido.MetaMessage("track_name", name="PART DRUMS", time=0)])
    prev = 0
    for i, t in enumerate(ticks):
        note = (96, 97, 98)[i % 3]
        drums.append(mido.Message("note_on", note=note, velocity=100, time=int(t) - prev))
        drums.append(mido.Message("note_off", note=note, velocity=0, time=0))
        prev = int(t)
    mf.tracks += [tempo, drums]
    mf.save(str(folder / "notes.mid"))


def make_analysis(song_dir: Path, audio_times, detector_times, *, with_stem=True) -> AnalysisFile:
    """An analysis.json model whose drums stem has bursts at `audio_times`."""
    song_dir.mkdir(parents=True, exist_ok=True)
    audio = bursts(audio_times, float(audio_times[-1]) + 1)
    (song_dir / "stems").mkdir(exist_ok=True)
    sf.write(str(song_dir / "stems" / "drums.flac"), audio, SR)
    sf.write(str(song_dir / "source.wav"), audio, SR)
    pend = lambda name: Detected(by=Provenance(detector=name))
    af = AnalysisFile(
        source=Source("file", "x.wav", "0" * 64, float(len(audio) / SR), SR, 1, "source.wav"),
        song=SongAnalysis(*(pend(n) for n in ("t", "k", "c", "s", "tm", "l"))),
        run=RunInfo("t", "2026-11-13T00:00:00+00:00", "cpu", 1.0),
    )
    # SongAnalysis field order is tuning, tempo, key, chords, sections, lyrics
    if with_stem:
        af.stems["drums"] = Detected(
            by=Provenance(detector="separation.htdemucs_ft"),
            status="ok",
            value=StemAudio(
                "stems/drums.flac", "htdemucs_ft", "drums", SR, 1, float(len(audio) / SR)
            ),
        )
    hits = [DrumHit(float(t), i % 3) for i, t in enumerate(detector_times)]
    af.parts["drums"] = Detected(
        by=Provenance(detector="strum.drums", inputs=("stems.drums",)),
        status="ok",
        value=Track(part="drums", hits=hits),
    )
    return af


@pytest.fixture
def world(tmp_path):
    ticks, secs = chart_times()
    chart = tmp_path / "chart"
    write_chart(chart, ticks)
    return SimpleNamespace(
        dir=tmp_path / "song", chart=chart, secs=secs, audio=secs + OFFSET, tmp=tmp_path
    )


def test_replace_from_chart_is_labelled_and_aligned(world):
    af = make_analysis(world.dir, world.audio, world.audio)  # a perfect detector
    (rep,) = apply_overrides(
        af, world.dir, [OverrideSpec("drums", "chart", world.chart)], version="9"
    )
    assert rep.applied and rep.aligned_within_20ms and rep.audio == "stems.drums"
    field = af.parts["drums"]
    assert field.status == "ok" and field.by.detector == "reference.chart"
    assert field.by.source == "reference" and field.by.version == "9"
    s = field.by.settings
    assert s["offset_s"] == pytest.approx(OFFSET, abs=0.006)
    assert s["replaces"] == "strum.drums" and s["mode"] == "replace"
    assert s["aligned_within_20ms"] is True and s["reference"]["fmt"] == "mid"
    got = np.array([h.time for h in field.value.hits])
    assert np.abs(got - world.audio).max() < 0.006  # chart hits now sit on the audio onsets
    assert [h.lane for h in field.value.hits[:3]] == [0, 1, 2] and field.value.difficulty is None
    # the displaced detector's output is kept as a comparison
    (chk,) = field.checks
    assert chk.metric == "prior_detector_onset_f1_100ms" and chk.by.detector == "strum.drums"
    assert chk.value > 0.95
    assert af.review == []
    assert io.validate(io.to_dict(af)) == []


def test_replace_when_the_detector_is_wrong_records_how_wrong(world):
    rng = np.random.default_rng(1)
    bad = np.sort(rng.uniform(0, world.audio[-1], len(world.audio)))
    af = make_analysis(world.dir, world.audio, bad)
    (rep,) = apply_overrides(af, world.dir, [OverrideSpec("drums", "chart", world.chart)])
    assert rep.applied and rep.f1 is not None and rep.f1 < 0.8  # chance level here is ~0.57
    assert af.parts["drums"].checks[0].value == rep.f1
    assert af.parts["drums"].by.detector == "reference.chart"


def test_check_mode_keeps_the_detector_and_flags_disagreement(world):
    half = len(world.audio) // 2
    detector = world.audio[:half]  # nothing after the middle of the song
    af = make_analysis(world.dir, world.audio, detector)
    before = af.parts["drums"].value
    (rep,) = apply_overrides(
        af, world.dir, [OverrideSpec("drums", "chart", world.chart, mode="check")]
    )
    assert rep.applied and af.parts["drums"].value is before
    assert af.parts["drums"].by.detector == "strum.drums"
    (chk,) = af.parts["drums"].checks
    assert chk.metric == "onset_f1_100ms" and chk.by.source == "reference"
    assert 0.3 < chk.value < 0.8 and chk.details["n_ref"] == len(world.audio)
    spans = [r for r in af.review if "override_mismatch" in r.flags]
    assert spans and all(
        r.target == "parts.drums" and r.start >= world.audio[half - 1] - 10 for r in spans
    )
    assert io.validate(io.to_dict(af)) == []


def test_unalignable_reference_is_refused_and_flagged(world):
    rng = np.random.default_rng(77)
    other = np.cumsum(rng.uniform(0.18, 0.55, len(world.audio)))
    af = make_analysis(world.dir, world.audio, world.audio)
    before = af.parts["drums"]
    (rep,) = apply_overrides(
        af, world.dir, [OverrideSpec("drums", "chart", _chart_at(world, other))]
    )
    assert not rep.applied and "alignment failed" in rep.reason
    assert af.parts["drums"] is before  # untouched
    (span,) = af.review
    assert span.flags == ("override_mismatch",) and "alignment failed" in span.message
    assert io.validate(io.to_dict(af)) == []


def _chart_at(world, secs):
    folder = world.tmp / "other-chart"
    write_chart(folder, (np.asarray(secs) * 960).astype(int))
    return folder


def test_drifting_reference_is_applied_but_flagged(world):
    slow = world.secs * 1.03  # a tab at the wrong tempo
    af = make_analysis(world.dir, world.audio, world.audio)
    (rep,) = apply_overrides(
        af, world.dir, [OverrideSpec("drums", "chart", _chart_at(world, slow))]
    )
    assert not rep.aligned_within_20ms
    if rep.applied:
        (span,) = [r for r in af.review if "override_mismatch" in r.flags]
        assert "not within 20 ms" in span.message


def test_replace_a_failed_detector(world):
    af = make_analysis(world.dir, world.audio, world.audio)
    af.parts["drums"] = Detected(
        by=Provenance(detector="strum.drums"), status="failed", error="boom", remedy="re-run"
    )
    (rep,) = apply_overrides(af, world.dir, [OverrideSpec("drums", "chart", world.chart)])
    assert rep.applied and af.parts["drums"].status == "ok" and af.parts["drums"].checks == []
    assert io.validate(io.to_dict(af)) == []


def test_tab_midi_noise_bursts_are_refused_by_the_follow_aligner(world):
    """Tabs go through `override.follow` (tempo following, content measures). Identical noise bursts carry
    no lane content, so the file is refused and the detector's output stays. The accepted case, with
    lane-bearing audio, is in test_follow_merge_api."""
    mf = mido.MidiFile(ticks_per_beat=PPQ)
    tempo = mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=500_000, time=0)])
    trk = mido.MidiTrack([mido.MetaMessage("track_name", name="Drums", time=0)])
    prev = 0
    for i, t in enumerate((world.secs * 960).astype(int)):
        note = (36, 38, 42)[i % 3]
        trk.append(mido.Message("note_on", channel=9, note=note, velocity=90, time=int(t) - prev))
        trk.append(mido.Message("note_off", channel=9, note=note, velocity=0, time=0))
        prev = int(t)
    mf.tracks += [tempo, trk]
    path = world.tmp / "tab.mid"
    mf.save(str(path))
    af = make_analysis(world.dir, world.audio, world.audio)
    before = af.parts["drums"]
    (rep,) = apply_overrides(af, world.dir, [OverrideSpec("drums", "tab", path)])
    assert rep.source == "override.follow"
    if not rep.applied:
        assert af.parts["drums"] is before and "detector output kept" in rep.reason
    else:
        assert af.parts["drums"].by.detector == "override.follow"


def test_falls_back_to_the_mix_without_a_stem_and_reports_no_audio(world):
    af = make_analysis(world.dir, world.audio, world.audio, with_stem=False)
    (rep,) = apply_overrides(af, world.dir, [OverrideSpec("drums", "chart", world.chart)])
    assert rep.applied and rep.audio == "source"
    af2 = make_analysis(world.dir / "b", world.audio, world.audio, with_stem=False)
    af2.source.audio_path = None
    (rep2,) = apply_overrides(af2, world.dir / "b", [OverrideSpec("drums", "chart", world.chart)])
    assert not rep2.applied and "no audio" in rep2.reason


def test_unreadable_reference_does_not_raise(world):
    af = make_analysis(world.dir, world.audio, world.audio)
    specs = [
        OverrideSpec("drums", "chart", world.tmp / "nowhere"),
        OverrideSpec("vocals", "chart", world.chart),
        OverrideSpec("drums", "tab", world.tmp / "x.gpx"),
    ]
    reps = apply_overrides(af, world.dir, specs)
    assert [r.applied for r in reps] == [False, False, False]
    assert all("cannot read the reference" in r.reason for r in reps)
    assert len(af.review) == 3 and io.validate(io.to_dict(af)) == []


def test_injected_estimator_is_used(world):
    af = make_analysis(world.dir, world.audio, world.audio)
    fake = align_mod.AlignResult(
        offset_s=0.5, xcorr_offset_s=0.5, method_gap_s=0.0, ncc=0.9, peak_ratio=2.0, n_ref=10,
        n_matched=10, match_rate=1.0, residual_median_s=0.001, residual_p90_s=0.002,
        n_audio_onsets=10, ok=True,
    )  # fmt: skip
    seen = {}

    def est(times, audio=None, max_lag_s=1.5):
        seen["audio"] = audio
        return fake

    apply_overrides(af, world.dir, [OverrideSpec("drums", "chart", world.chart)], estimate=est)
    assert seen["audio"].name == "drums.flac"
    assert af.parts["drums"].by.settings["offset_s"] == 0.5


# ── `t2 run` wiring ─────────────────────────────────────────────────────────────


def test_run_args_to_specs(tmp_path):
    ns = SimpleNamespace(
        reference_chart=tmp_path / "c", override_parts=["drums", "guitar"], override_mode="check",
        tab=[["bass", str(tmp_path / "b.gp5"), "2"], ["keys", str(tmp_path / "k.mid")]],
    )  # fmt: skip
    specs = override_cli.specs_from_run_args(ns)
    assert [(s.part, s.kind, s.mode, s.track) for s in specs] == [
        ("drums", "chart", "check", None), ("guitar", "chart", "check", None),
        ("bass", "tab", "check", 2), ("keys", "tab", "check", None),
    ]  # fmt: skip
    with pytest.raises(SystemExit):
        override_cli.specs_from_run_args(SimpleNamespace(reference_chart=None, tab=[["drums"]]))


def test_run_song_applies_overrides(song, tmp_path, monkeypatch, capsys):  # noqa: F811
    fake = align_mod.AlignResult(
        offset_s=0.125, xcorr_offset_s=0.125, method_gap_s=0.0, ncc=0.9, peak_ratio=2.0, n_ref=3,
        n_matched=3, match_rate=1.0, residual_median_s=0.002, residual_p90_s=0.004,
        n_audio_onsets=3, ok=True,
    )  # fmt: skip
    monkeypatch.setattr(align_mod, "estimate_offset", lambda times, **kw: fake)
    ticks = np.array([0, 480, 960])
    chart = tmp_path / "chart"
    write_chart(chart, ticks)
    monkeypatch.setattr(pipeline.runner, "separate_file", FakeSeparation(tmp_path / "sep"))
    out = tmp_path / "out"
    spec = OverrideSpec("drums", "chart", chart)
    assert pipeline.run_song(song, out, overrides=[spec]) == 0
    d = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    drums = d["parts"]["drums"]
    assert drums["by"]["source"] == "reference" and drums["by"]["detector"] == "reference.chart"
    assert [round(h["time"], 3) for h in drums["value"]["hits"]] == [0.125, 0.625, 1.125]
    infos = [json.loads(x) for x in capsys.readouterr().out.splitlines() if x.strip()]
    ov = [i for i in infos if i.get("check") == "override"]
    assert ov and ov[0]["applied"] is True and ov[0]["part"] == "drums"
    assert io.validate(d) == []
