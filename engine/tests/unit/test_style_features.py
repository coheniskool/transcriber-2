"""S3: feature extraction. Every feature is checked on a hand-built chart with a known answer.

Known-answer checks from SPEC-chart-style section 8: a chart compared with itself has style distance 0,
and a chart with every note doubled has double the density.
"""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from t2.charts.chart_reader import read_chart_file
from t2.style import audio_align as aa
from t2.style import features as F

RES = 192


def chart_text(tracks: dict[str, list[str]], *, extra: str = "", end: int | None = None) -> str:
    """A `.chart` with 4/4 at 120 BPM (1 beat = 0.5 s), two sections and the given track bodies."""
    ev = ['0 = E "section Intro"', f'{RES * 8} = E "section Verse 1"']
    if end is not None:
        ev.append(f'{end} = E "end"')
    out = [
        f"[Song]\n{{\n  Resolution = {RES}\n}}",
        "[SyncTrack]\n{\n  0 = TS 4\n  0 = B 120000\n}",
        "[Events]\n{\n  " + "\n  ".join(ev) + "\n}",
    ]
    for name, lines in tracks.items():
        out.append(f"[{name}]\n{{\n  " + "\n  ".join(lines) + "\n}")
    return "\n".join(out) + extra


def load(tmp_path: Path, tracks: dict[str, list[str]], **kw):
    p = tmp_path / "notes.chart"
    p.write_text(chart_text(tracks, **kw), encoding="utf-8")
    return read_chart_file(p)


def guitar(n: int, step: int = RES, lanes=(0, 1, 2, 3, 4)) -> list[str]:
    return [f"{i * step} = N {lanes[i % len(lanes)]} 0" for i in range(n)]


def feats(chart, part="guitar", diff="expert") -> dict:
    ctx = F.make_ctx(chart)
    return F.track_features(chart.track(part, diff), ctx)


# -- reader pin: same-tick kick + 2x kick ----------------------------------------


def test_same_tick_kick_and_double_kick_pinned(tmp_path):
    """docs/chart-encoding.md: duplicates (same tick, same lane) are kept by the reader; the feature
    layer counts one onset and one kick, like scan-chart."""
    chart = load(tmp_path, {"ExpertDrums": ["0 = N 0 0", "0 = N 32 0", "192 = N 1 0"]})
    hits = chart.track("drums", "expert").hits
    assert len(hits) == 3  # reader keeps both kick events
    assert sorted(h.lane for h in hits) == [0, 0, 1]
    f = feats(chart, "drums")
    assert f["n_onsets"] == 2
    assert f["kick_onsets"] == 1
    assert f["double_kick_onsets"] == 1


# -- known-answer checks ----------------------------------------------------------


def test_self_distance_is_zero(tmp_path):
    chart = load(tmp_path, {"ExpertSingle": guitar(40)}, end=RES * 48)
    f = feats(chart)
    assert F.style_distance(f, dict(f)) == 0.0
    other = load(tmp_path, {"ExpertSingle": guitar(40, step=RES // 2)}, end=RES * 48)
    assert F.style_distance(f, feats(other)) > 0.05


def test_doubled_notes_double_the_density(tmp_path):
    base = guitar(40)
    doubled = [
        x
        for i in range(40)
        for x in (f"{i * RES} = N {i % 5} 0", f"{i * RES + RES // 2} = N {(i + 1) % 5} 0")
    ]
    end = RES * 48
    a = feats(load(tmp_path, {"ExpertSingle": base}, end=end))
    b = feats(load(tmp_path, {"ExpertSingle": doubled}, end=end))
    assert b["n_onsets"] == 2 * a["n_onsets"]
    assert b["density_per_s"] == pytest.approx(2 * a["density_per_s"])
    assert b["density_per_beat"] == pytest.approx(2 * a["density_per_beat"])


# -- common features --------------------------------------------------------------


def test_density_and_grid_shares(tmp_path):
    # 8 quarter notes then 8 eighths-off-beat notes (beat + 1/2) then 4 sixteenths (+1/4) then 4 triplets
    lines = [f"{i * RES} = N 0 0" for i in range(8)]
    lines += [f"{(8 + i) * RES + RES // 2} = N 1 0" for i in range(8)]
    lines += [f"{(16 + i) * RES + RES // 4} = N 2 0" for i in range(4)]
    lines += [f"{(20 + i) * RES + RES // 3} = N 3 0" for i in range(4)]
    chart = load(tmp_path, {"ExpertSingle": lines}, end=RES * 32)
    f = feats(chart)
    assert f["n_onsets"] == 24
    assert f["density_per_s"] == pytest.approx(24 / 16.0)  # 32 beats at 120 BPM = 16 s
    assert f["grid_4th"] == pytest.approx(8 / 24)
    assert f["grid_8th"] == pytest.approx(8 / 24)
    assert f["grid_16th"] == pytest.approx(4 / 24)
    assert f["grid_triplet"] == pytest.approx(4 / 24)
    assert f["bpm_median"] == pytest.approx(120.0)
    assert f["density_peak_to_mean"] >= 1.0


def test_sections_table_and_names(tmp_path):
    chart = load(tmp_path, {"ExpertSingle": guitar(16)}, end=RES * 16)
    ctx = F.make_ctx(chart)
    rows = F.section_rows(chart.track("guitar", "expert"), ctx)
    assert [r["section_type"] for r in rows] == ["intro", "verse"]
    assert rows[0]["onsets"] == 8 and rows[1]["onsets"] == 8
    song = F.song_features(chart, ctx)
    assert song["n_sections"] == 2 and song["section_names"] == ["Intro", "Verse 1"]


# -- fret features ----------------------------------------------------------------


def test_chords_sustains_hopo_and_lanes(tmp_path):
    lines = [
        "0 = N 0 0",
        "0 = N 4 0",  # G+O chord
        f"{RES} = N 1 0",
        f"{RES} = N 2 0",
        f"{RES} = N 3 0",  # 3-note chord
        f"{2 * RES} = N 2 {RES}",  # one beat sustain, ends exactly at the next note
        f"{3 * RES} = N 3 0",
        f"{3 * RES + RES // 4} = N 1 0",
        f"{3 * RES + RES // 4} = N 5 0",  # forced flip -> HOPO or strum
        f"{4 * RES} = N 7 0",  # open
        f"{5 * RES} = N 2 0",
        f"{5 * RES} = N 6 0",  # tap
    ]
    f = feats(load(tmp_path, {"ExpertSingle": lines}, end=RES * 8))
    assert f["n_onsets"] == 7
    assert f["chord_rate"] == pytest.approx(2 / 7)
    assert f["chord_size3_share"] == pytest.approx(1 / 7)
    assert f["go_chord_share"] == pytest.approx(1 / 7)
    assert f["open_share"] == pytest.approx(1 / 7)
    assert f["sustain_share"] == pytest.approx(1 / 7)
    assert f["sustain_len_beats_min"] == pytest.approx(1.0)
    assert f["release_gap_beats_min"] == pytest.approx(0.0)
    assert f["tap_share"] == pytest.approx(1 / 7)
    assert f["forced_share"] > 0
    shapes = json.loads(f["chord_shapes_json"])
    assert shapes["GO"] == 1 and shapes["RYB"] == 1


def test_fret_jumps_and_repeats(tmp_path):
    lines = [f"{i * RES} = N {lane} 0" for i, lane in enumerate([0, 0, 4, 4, 1])]
    f = feats(load(tmp_path, {"ExpertSingle": lines}, end=RES * 8))
    # deltas: 0, 4, 0, 3
    assert f["repeat_rate"] == pytest.approx(2 / 4)
    assert f["jump_mean"] == pytest.approx(7 / 4)
    assert f["jump_ge3_share"] == pytest.approx(2 / 4)
    assert f["lanes_used"] == 3


def test_star_power_and_solo_features(tmp_path):
    lines = guitar(16) + [
        f"0 = S 2 {RES * 4 - 1}",
        f"{RES * 8} = S 2 {RES * 2}",
        f"{RES * 4} = E solo",
        f"{RES * 6} = E soloend",
    ]
    f = feats(load(tmp_path, {"ExpertSingle": lines}, end=RES * 16))
    assert f["sp_count"] == 2
    assert f["sp_len_beats_mean"] == pytest.approx(3.0, abs=1.1)
    assert f["sp_at_section_start_share"] == pytest.approx(1.0)  # starts at tick 0 and at the Verse
    assert f["solo_count"] == 1


# -- drums ------------------------------------------------------------------------


def test_drum_features(tmp_path):
    lines = [
        "0 = N 0 0",
        "0 = N 1 0",
        "0 = N 2 0",  # kick + snare + hat: 2 hands + kick
        f"{RES // 4} = N 0 0",  # 16th kick
        f"{RES} = N 1 0",
        f"{RES} = N 2 0",
        f"{RES} = N 3 0",  # three hands
        f"{2 * RES} = N 32 0",  # 2x kick
        f"{4 * RES} = S 64 {RES}",  # fill
    ]
    f = feats(load(tmp_path, {"ExpertDrums": lines}, end=RES * 8), "drums")
    assert f["n_onsets"] == 4
    assert f["kick_onsets"] == 3
    assert f["double_kick_onsets"] == 1
    assert f["max_hands"] == 3
    assert f["hands3_share"] == pytest.approx(1 / 4)
    assert f["kick_16th_share"] == pytest.approx(1 / 3)
    assert f["fill_count"] == 1
    assert f["kick_gap_beats_min"] == pytest.approx(0.25)


# -- difficulty reduction ---------------------------------------------------------


def test_reduction_between_difficulties(tmp_path):
    expert = [f"{i * RES} = N 0 0" for i in range(16)] + [
        f"{i * RES} = N 1 0" for i in range(0, 16, 2)
    ]
    hard = [f"{i * RES} = N 0 0" for i in range(0, 16, 2)]
    chart = load(tmp_path, {"ExpertSingle": expert, "HardSingle": hard}, end=RES * 16)
    rows = {r["difficulty"]: r for r in F.chart_rows(chart, "S1", {})}
    h = rows["hard"]
    assert h["red_from"] == "expert"
    assert h["red_kept_share"] == pytest.approx(0.5)
    assert h["red_lower_in_upper_share"] == pytest.approx(1.0)
    assert h["red_chord_to_single_share"] == pytest.approx(1.0)
    assert h["red_survive_downbeat"] == pytest.approx(1.0)  # beats 0, 4, 8, 12 all kept
    assert h["red_survive_beat"] == pytest.approx(4 / 12)


# -- vocals -----------------------------------------------------------------------


def test_vocal_features():
    from t2.schema import Chart, Note, NoteFlag, Span, SpanKind, TempoChange, TempoMap, Track

    tm = TempoMap(tempos=[TempoChange(time=0.0, bpm=120.0, tick=0)], resolution=RES)
    notes = [
        Note(onset=0.0, offset=0.5, pitch=60, tick=0, tick_end=RES),
        Note(onset=0.5, offset=1.0, pitch=72, tick=RES, tick_end=2 * RES, flags=(NoteFlag.SLIDE,)),
        Note(
            onset=2.0,
            offset=2.5,
            pitch=48,
            tick=4 * RES,
            tick_end=5 * RES,
            flags=(NoteFlag.PITCHLESS,),
        ),
    ]
    spans = [
        Span(SpanKind.PHRASE, 0.0, 1.0, tick=0, tick_end=2 * RES),
        Span(SpanKind.PHRASE, 2.0, 3.0, tick=4 * RES, tick_end=6 * RES),
    ]
    chart = Chart(tempo=tm, format="mid", tracks=[Track(part="vocals", notes=notes, spans=spans)])
    f = F.track_features(chart.tracks[0], F.make_ctx(chart))
    assert f["phrase_count"] == 2
    assert f["phrase_gap_s_mean"] == pytest.approx(1.0)
    assert f["talkie_share"] == pytest.approx(1 / 3)
    assert f["slide_share"] == pytest.approx(1 / 3)
    assert f["pitch_range"] == 12  # talkies are not pitched; 60..72


# -- song driver ------------------------------------------------------------------


def test_process_song_records_rows_and_ghl_skip(tmp_path):
    folder = tmp_path / "Song"
    folder.mkdir()
    extra = "\n[ExpertGHLGuitar]\n{\n  0 = N 0 0\n}"
    (folder / "notes.chart").write_text(
        chart_text(
            {"ExpertSingle": guitar(8), "HardSingle": guitar(4, 2 * RES)}, end=RES * 16, extra=extra
        ),
        encoding="utf-8",
    )
    (folder / "song.ini").write_text("[song]\nname = x\n", encoding="utf-8")
    job = {"id": "Songs/x", "path": str(folder), "chart_format": "chart", "tier": 1, "split": "train",
           "charter": "harmonix", "stem_files": "{}", "mode": "chart"}  # fmt: skip
    res = F.process_song(job)
    parts = {(r["part"], r["difficulty"]) for r in res["rows"]}
    assert (
        ("_song", "none") in parts and ("guitar", "expert") in parts and ("guitar", "hard") in parts
    )
    song = next(r for r in res["rows"] if r["part"] == "_song")
    assert "ghl" in song["skipped_tracks"]
    assert song["alias"] == F.alias_of("Songs/x")
    assert res["rows"][0]["tier"] == 1


def test_process_song_survives_a_bad_file(tmp_path):
    folder = tmp_path / "Bad"
    folder.mkdir()
    (folder / "notes.chart").write_text("not a chart", encoding="utf-8")
    res = F.process_song({"id": "Songs/bad", "path": str(folder), "chart_format": "chart", "tier": 2,
                          "split": "val", "charter": "", "stem_files": "{}", "mode": "chart"})  # fmt: skip
    assert res["rows"][0]["part"] == "_song" and res["rows"][0]["error"]


def test_assemble_writes_parquet(tmp_path):
    folder = tmp_path / "Song"
    folder.mkdir()
    (folder / "notes.chart").write_text(
        chart_text({"ExpertSingle": guitar(8)}, end=RES * 16), encoding="utf-8"
    )
    (folder / "song.ini").write_text("[song]\n", encoding="utf-8")
    res = F.process_song({"id": "Songs/x", "path": str(folder), "chart_format": "chart", "tier": 1,
                          "split": "train", "charter": "", "stem_files": "{}", "mode": "chart"})  # fmt: skip
    out = tmp_path / "features.parquet"
    F.assemble([res], [], out, out.with_name("features-sections.parquet"))
    df = pd.read_parquet(out)
    assert {"alias", "part", "difficulty", "density_per_s"} <= set(df.columns)
    assert len(df) == 2  # _song + guitar expert
    assert (tmp_path / "features-sections.parquet").exists()


# -- chart vs audio (section 3.6) -------------------------------------------------

SR = 22050


def click_track(times, length_s=20.0, freq=800.0) -> np.ndarray:
    y = np.zeros(int(length_s * SR), dtype=np.float32)
    n = int(0.03 * SR)
    burst = (np.hanning(n) * np.sin(2 * np.pi * freq * np.arange(n) / SR)).astype(np.float32)
    for t in times:
        i = int(t * SR)
        y[i : i + n] += burst
    return y


def audio_setup(tmp_path, chart_beats, audio_beats, shift_s=0.0):
    """Guitar chart on beat numbers `chart_beats`; a guitar stem clicking at `audio_beats` (+shift)."""
    chart = load(
        tmp_path,
        {"ExpertSingle": [f"{b * RES} = N {i % 5} 0" for i, b in enumerate(chart_beats)]},
        end=RES * 40,
    )
    stem = tmp_path / "guitar.wav"
    sf.write(stem, click_track([b * 0.5 + shift_s for b in audio_beats]), SR)
    return chart, {"guitar": [str(stem)]}


def test_audio_recall_precision_and_offset(tmp_path):
    audio_beats = list(range(2, 38, 2))  # 18 clicks
    chart_beats = audio_beats[:9]  # chart only the first half
    chart, stems = audio_setup(tmp_path, chart_beats, audio_beats, shift_s=0.04)
    ctx = F.make_ctx(chart)
    onsets = {("guitar", "expert"): F.track_onsets(chart.track("guitar", "expert"))}
    out = aa.audio_features(chart, ctx, onsets, tmp_path, stems)
    r = out[("guitar", "expert")]
    assert r["aud_n_audio_onsets"] == pytest.approx(18, abs=1)
    assert r["aud_recall"] == pytest.approx(0.5, abs=0.07)
    assert r["aud_precision"] == pytest.approx(1.0, abs=0.01)
    assert r["aud_sync_offset_ms"] == pytest.approx(
        40.0, abs=25.0
    )  # audio is 40 ms later than the chart


def test_audio_skip_characteristics_and_energy(tmp_path):
    audio_beats = list(range(2, 38, 2))
    chart, stems = audio_setup(tmp_path, audio_beats[::2], audio_beats, shift_s=0.0)
    ctx = F.make_ctx(chart)
    onsets = {("guitar", "expert"): F.track_onsets(chart.track("guitar", "expert"))}
    r = aa.audio_features(chart, ctx, onsets, tmp_path, stems)[("guitar", "expert")]
    assert 0.0 <= r["aud_skipped_strength_pct"] <= 1.0
    assert r["aud_skipped_offbeat_share"] == pytest.approx(0.0, abs=0.01)  # all on the beat
    assert math.isnan(r["aud_skipped_masked_share"])  # no other stem to mask it
    assert "aud_density_energy_corr" in r


def test_audio_without_stem_is_skipped(tmp_path):
    chart = load(tmp_path, {"ExpertSingle": guitar(8)}, end=RES * 16)
    ctx = F.make_ctx(chart)
    onsets = {("guitar", "expert"): F.track_onsets(chart.track("guitar", "expert"))}
    assert aa.audio_features(chart, ctx, onsets, tmp_path, {}) == {}


def test_contour_agreement_known_answer(tmp_path):
    """Notes whose pitch rises with the lane agree 1.0; a reversed mapping agrees 0.0."""
    freqs = [220.0, 262.0, 330.0, 392.0, 523.0]
    sr = SR
    y = np.zeros(int(12 * sr), dtype=np.float32)
    for i, f0 in enumerate(freqs * 2):
        a = int((1 + i * 0.5) * sr)
        t = np.arange(int(0.4 * sr)) / sr
        y[a : a + len(t)] += (0.5 * np.sin(2 * np.pi * f0 * t)).astype(np.float32)
    stem = tmp_path / "guitar.wav"
    sf.write(stem, y, sr)
    times = [1 + i * 0.5 for i in range(10)]
    up = [i % 5 for i in range(10)]
    down = [4 - (i % 5) for i in range(10)]
    on_up = [
        F.Onset(tick=int(t * 2 * RES), time=t, lanes=(ln,)) for t, ln in zip(times, up, strict=True)
    ]
    on_dn = [
        F.Onset(tick=int(t * 2 * RES), time=t, lanes=(ln,))
        for t, ln in zip(times, down, strict=True)
    ]
    y22 = aa.load_audio([stem])
    f0 = aa.f0_curve(y22)
    assert aa.contour_agreement(on_up, f0)[0] > 0.9
    assert aa.contour_agreement(on_dn, f0)[0] < 0.1


def test_stem_loading_sums_multiple_files(tmp_path):
    a, b = tmp_path / "drums_1.wav", tmp_path / "drums_2.wav"
    sf.write(a, click_track([1.0], 3.0), SR)
    sf.write(b, click_track([2.0], 3.0), SR)
    y = aa.load_audio([a, b])
    assert abs(y[int(1.0 * SR) + 100]) > 0 and abs(y[int(2.0 * SR) + 100]) > 0
