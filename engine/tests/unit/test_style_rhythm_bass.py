"""S3 rhythm-as-bass fallback: the mapping gate, stub skipping and `aud_stem_source`."""

import pandas as pd
import pytest
import soundfile as sf
from test_style_features import RES, SR, click_track, load

from t2.style import audio_align as aa
from t2.style import features as F


def test_rhythm_for_bass_gate_truth_table():
    """(a) no usable bass stem, (b) no rhythm part in the chart; a rhythm stem and a bass part are needed."""
    gate = aa.rhythm_for_bass
    assert gate({"guitar", "bass"}, {"guitar", "rhythm"})
    assert not gate({"guitar", "bass"}, {"guitar", "rhythm", "bass"})  # (a) bass stem exists
    assert not gate({"guitar", "bass", "rhythm"}, {"guitar", "rhythm"})  # (b) rhythm part charted
    assert not gate({"guitar"}, {"guitar", "rhythm"})  # no bass chart
    assert not gate({"bass"}, {"guitar"})  # no rhythm stem


def test_stub_stems_are_skipped_and_logged(tmp_path):
    (tmp_path / "bass.opus").write_bytes(
        b"0" * 49_210
    )  # the Rush - 2112 Pt. 3 size: under the floor
    (tmp_path / "drums_1.opus").write_bytes(b"0" * 120_000)
    (tmp_path / "rhythm.opus").write_bytes(b"0" * 120_000)  # same size as a drums file: a stub
    (tmp_path / "guitar.opus").write_bytes(b"0" * 120_001)
    files = {"bass": ["bass.opus"], "drums": ["drums_1.opus"], "rhythm": ["rhythm.opus"],
             "guitar": ["guitar.opus"]}  # fmt: skip
    skipped: list = []
    assert aa.usable_stem_files(tmp_path, "bass", files, skipped) == []
    assert aa.usable_stem_files(tmp_path, "rhythm", files, skipped) == []
    assert aa.usable_stem_files(tmp_path, "guitar", files, skipped) == [tmp_path / "guitar.opus"]
    assert aa.usable_stem_files(tmp_path, "drums", files, skipped) == [tmp_path / "drums_1.opus"]
    assert [(s["stem"], s["bytes"]) for s in skipped] == [("bass", 49_210), ("rhythm", 120_000)]
    assert all(s["reason"].startswith("stub") for s in skipped)


def bass_rhythm_setup(tmp_path, *, rhythm_matches_bass=True, rhythm_part=False):
    """Bass chart on even beats; `rhythm.wav` low clicks and `guitar.wav` high clicks; which one lines up
    with the chart depends on `rhythm_matches_bass`."""
    beats = list(range(2, 38, 2))
    off = [b + 1 for b in beats[:-1]]  # clicks nowhere near the chart
    tracks = {"ExpertDoubleBass": [f"{b * RES} = N {i % 3} 0" for i, b in enumerate(beats)]}
    if rhythm_part:
        tracks["ExpertDoubleRhythm"] = [f"{b * RES} = N 0 0" for b in beats]
    chart = load(tmp_path, tracks, end=RES * 40)
    on_rhythm, on_guitar = (beats, off) if rhythm_matches_bass else (off, beats)
    sf.write(tmp_path / "rhythm.wav", click_track([b * 0.5 for b in on_rhythm], freq=90.0), SR)
    sf.write(tmp_path / "guitar.wav", click_track([b * 0.5 for b in on_guitar], freq=2500.0), SR)
    ctx = F.make_ctx(chart)
    onsets = {(t.part, t.difficulty or "none"): F.track_onsets(t) for t in chart.tracks}
    return chart, ctx, onsets, {"rhythm": ["rhythm.wav"], "guitar": ["guitar.wav"]}


def test_rhythm_bass_maps_bass_to_rhythm_stem(tmp_path):
    chart, ctx, onsets, stems = bass_rhythm_setup(tmp_path)
    log: dict = {}
    out = aa.audio_features(chart, ctx, onsets, tmp_path, stems, rhythm_bass=True, log=log)
    r = out[("bass", "expert")]
    assert (r["aud_stem"], r["aud_stem_source"]) == ("rhythm", "rhythm")
    assert r["aud_recall"] == pytest.approx(1.0, abs=0.1)
    assert log["gate"]["rhythm"]["f1"] > log["gate"]["guitar"]["f1"]
    assert log["gate"]["rhythm"]["centroid_hz"] < log["gate"]["guitar"]["centroid_hz"]
    assert set(out) == {("bass", "expert")}  # bass part only


def test_rhythm_bass_blocked_when_guitar_matches_better_or_rhythm_charted(tmp_path):
    chart, ctx, onsets, stems = bass_rhythm_setup(tmp_path, rhythm_matches_bass=False)
    log: dict = {}
    assert aa.audio_features(chart, ctx, onsets, tmp_path, stems, rhythm_bass=True, log=log) == {}
    assert "gate (c) failed" in log["reason"]
    chart, ctx, onsets, stems = bass_rhythm_setup(tmp_path, rhythm_part=True)
    log = {}
    assert aa.audio_features(chart, ctx, onsets, tmp_path, stems, rhythm_bass=True, log=log) == {}
    assert "gate (a)/(b)" in log["reason"]


def test_rhythm_bass_blocked_by_stub_rhythm_stem(tmp_path):
    chart, ctx, onsets, stems = bass_rhythm_setup(tmp_path)
    (tmp_path / "rhythm.wav").write_bytes(b"0" * 1000)  # stub: no usable rhythm stem
    log: dict = {}
    assert aa.audio_features(chart, ctx, onsets, tmp_path, stems, rhythm_bass=True, log=log) == {}
    assert log["skipped"][0]["stem"] == "rhythm"


def test_aud_stem_source_in_assemble(tmp_path):
    def row(part):
        return {"id": "a", "tier": 1, "alias": "a", "part": part, "difficulty": "expert"}

    def aud(part, stem, recall):
        return {"alias": "a", "part": part, "difficulty": "expert", "aud_stem": stem,
                "aud_recall": recall}  # fmt: skip

    chart_res = [{"id": "a", "rows": [row("guitar"), row("bass"), row("keys")], "sections": []}]
    own = [{"id": "a", "audio": [aud("guitar", "guitar", 0.5)]}]
    rb = [{"id": "a", "audio": [aud("bass", "rhythm", 0.9)]}]
    out = tmp_path / "f.parquet"
    F.assemble(chart_res, own, out, tmp_path / "s.parquet", rb)
    df = pd.read_parquet(out).set_index("part")
    assert df.loc["guitar", "aud_stem_source"] == "bass"  # the part's own stem
    assert df.loc["bass", "aud_stem_source"] == "rhythm" and df.loc["bass", "aud_recall"] == 0.9
    assert df.loc["keys", "aud_stem_source"] == "none" and pd.isna(df.loc["keys", "aud_stem"])
    # the fallback never overwrites an own-stem result
    own2 = [{"id": "a", "audio": [aud("bass", "bass", 0.1)]}]
    F.assemble(chart_res, own2, out, tmp_path / "s.parquet", rb)
    b = pd.read_parquet(out).set_index("part").loc["bass"]
    assert (b["aud_stem_source"], b["aud_recall"]) == ("bass", 0.1)
