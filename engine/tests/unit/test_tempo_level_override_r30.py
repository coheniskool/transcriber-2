"""R30: level target, octave flag, persisted per-song level override, Underoath x0.5."""

import json
import statistics
from pathlib import Path

import numpy as np
import pytest

from t2 import pipeline
from t2.detect import tempo_map
from t2.schema import io
from t2.schema.analysis import ReviewSpan
from t2.schema.events import Beat
from t2.tempo import beatmap as bm
from t2.tempo import level_override as lo
from t2.tempo import reconcile
from tests.unit.test_tempo_scale import make_analysis

UNDEROATH = {
    "mix": Path(r"F:\transcriber-2\out\r22\runs\mix\underoath-in-division"),
    "stems": Path(r"F:\transcriber-2\out\r22\runs\stems\underoath-in-division"),
}
CHART = Path(r"M:\_Organized\Songs\Underoath - In Division")
OFFSETS = Path(r"F:\transcriber-2\out\r22\tempo-locked\offsets.json")


def _beats(bpm: float, n: int = 160) -> list[Beat]:
    ibi = 60.0 / bpm
    return [Beat(time=round(1.0 + k * ibi, 6), downbeat=(k % 4 == 0)) for k in range(n)]


def _flags(beats: list[Beat], strum_bpm: float = 120.0) -> list[tuple[str, ...]]:
    grid = reconcile.StrumGrid(tempo_bpm=strum_bpm, phase_offset_ms=0.0)
    out = tempo_map._baseline_clamp_outputs(grid, beats)
    return [tuple(r["flags"]) for r in out["review"]]


# -- the octave flag -----------------------------------------------------------------------------


def test_flag_ignores_strum_even_when_strum_is_at_half_or_double() -> None:
    for strum in (60.0, 120.0, 240.0):
        assert _flags(_beats(120.0), strum) == []


def test_flag_fires_outside_the_level_band_and_on_a_split_level() -> None:
    assert _flags(_beats(176.0)) == [("tempo_level", "ambiguous")]
    assert _flags(_beats(50.0, 60)) == [("tempo_level", "ambiguous")]
    assert _flags(_beats(165.0)) == []  # inside the band
    # half the song at double rate: the dominant level covers well under 75%
    a = _beats(100.0, 60)
    t0 = a[-1].time
    b = [Beat(time=round(t0 + 0.3 * k, 6)) for k in range(1, 120)]
    assert ("tempo_level", "ambiguous") in _flags(a + b)


def test_beatmap_method_keeps_the_strum_trigger_but_baseline_clamp_does_not() -> None:
    grid = reconcile.StrumGrid(tempo_bpm=60.0, phase_offset_ms=0.0)
    kinds = lambda r: [x.flags for x in r.review]
    assert ("tempo_level", "ambiguous") in kinds(bm.build_map(_beats(120.0), strum=grid))
    assert kinds(bm.build_baseline_clamp(_beats(120.0), strum=grid)) == []
    assert tempo_map.STAGE_VERSION == "4"


# -- the override file ---------------------------------------------------------------------------


def test_seed_has_underoath_by_both_arm_hashes() -> None:
    seed = lo.load_file(lo.SEED)
    (u,) = [o for o in seed if o.id == "underoath-in-division"]
    assert u.factor == 0.5 and len(u.audio_sha256) == 2
    assert lo.find(seed, u.audio_sha256[1]) is u
    assert lo.find(seed, "0" * 64) is None


def test_user_file_wins_and_remember_adds_hashes(tmp_path: Path) -> None:
    f = tmp_path / "o.json"
    assert lo.load_file(f) == []
    lo.remember(f, "x", "a" * 64, 2.0, "note")
    lo.remember(f, "x", "b" * 64, 2.0)
    (x,) = lo.load_file(f)
    assert x.audio_sha256 == ("a" * 64, "b" * 64) and x.note == "note"
    lo.remember(f, "underoath-in-division", "c" * 64, 2.0)
    merged = {o.id: o for o in lo.load_all(f)}
    assert merged["underoath-in-division"].factor == 2.0  # user file replaces the seed entry
    f.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError):
        lo.load_file(f)
    f.write_text(
        json.dumps({"version": 1, "songs": [{"id": "q", "audio_sha256": "a", "factor": 3}]})
    )
    with pytest.raises(ValueError):
        lo.load_file(f)


def test_env_var_and_default_location(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv(lo.ENV, str(tmp_path / "e.json"))
    assert lo.user_path() == tmp_path / "e.json"
    assert lo.user_path(tmp_path / "x.json") == tmp_path / "x.json"
    monkeypatch.delenv(lo.ENV)
    monkeypatch.setenv("T2_DATA", str(tmp_path))
    assert lo.user_path() == tmp_path / lo.USER_NAME


# -- applying ------------------------------------------------------------------------------------


def _baseline_clamp_analysis(bpm: float):
    af = make_analysis()
    built = bm.build_baseline_clamp(_beats(bpm))
    af.source.audio_sha256 = "d" * 64
    af.song.tempo.value = built.tempo_map
    af.song.tempo.by.settings = {"method": "baseline_clamp"}
    af.review = list(built.review)
    return af, built


def test_apply_halves_an_interval_map_on_its_beats_and_clears_the_flag() -> None:
    af, built = _baseline_clamp_analysis(176.0)
    assert [tuple(r.flags) for r in af.review] == [("tempo_level", "ambiguous")]
    n_before = len(built.tempo_map.beats)
    ov = lo.LevelOverride("t", ("d" * 64,), 0.5)
    info = lo.apply_level_override(af, ov, "v")
    tm = af.song.tempo.value
    assert info["bpm_before"] == pytest.approx(176.0, abs=0.01)
    assert info["bpm_after"] == pytest.approx(88.0, abs=0.01)
    assert len(tm.beats) == pytest.approx(n_before / 2, abs=2)
    assert len(tm.tempos) == len(tm.beats) - 1  # still one event per interval
    lines = bm.map_beat_lines(tm, tm.beats[-1].time)
    assert lines[-len(tm.beats) :] == [b.time for b in tm.beats]  # events sit on the new beats
    assert af.song.tempo.by.source == "override"
    assert af.song.tempo.by.settings["level_override"]["factor"] == 0.5
    assert af.review == []
    assert io.validate(io.to_dict(af)) == []


def test_apply_doubles_and_keeps_other_review_spans() -> None:
    af, _ = _baseline_clamp_analysis(60.0)
    af.review.append(
        ReviewSpan("song.tempo", 1.0, 2.0, "t2.tempo.beatmap", 0.5, ("tempo_level", "switch"))
    )
    lo.apply_level_override(af, lo.LevelOverride("t", ("d" * 64,), 2.0))
    assert statistics.median(c.bpm for c in af.song.tempo.value.tempos) == pytest.approx(
        120.0, abs=0.01
    )
    assert [tuple(r.flags) for r in af.review] == [("tempo_level", "switch")]


def test_apply_on_a_non_ok_tempo_raises() -> None:
    af = make_analysis()
    af.song.tempo.status = "failed"
    with pytest.raises(ValueError):
        lo.apply_level_override(af, lo.LevelOverride("t", ("d" * 64,), 0.5))


def test_run_song_hook_applies_by_audio_hash_and_survives_a_bad_file(tmp_path: Path) -> None:
    f = tmp_path / "o.json"
    lo.remember(f, "t", "d" * 64, 0.5)
    af, _ = _baseline_clamp_analysis(176.0)
    pipeline._apply_level_override(af, f)
    assert af.song.tempo.by.source == "override"
    af2, _ = _baseline_clamp_analysis(176.0)
    f.write_text("{", encoding="utf-8")
    pipeline._apply_level_override(af2, f)  # warns, does not raise
    assert af2.song.tempo.by.source != "override"


# -- Underoath, real data ------------------------------------------------------------------------


@pytest.mark.skipif(not UNDEROATH["stems"].is_dir(), reason="needs F: R22 run of Underoath")
@pytest.mark.parametrize("arm", ["mix", "stems"])
def test_underoath_seed_override_gives_about_90_bpm(arm: str) -> None:
    af = io.load(UNDEROATH[arm] / "analysis.json")
    seed = lo.load_all(Path("nonexistent.json"))
    ov = lo.find(seed, af.source.audio_sha256)
    assert ov is not None and ov.factor == 0.5
    raw = [Beat(time=b.time, downbeat=b.downbeat) for b in af.song.tempo.value.beats]
    built = bm.build_baseline_clamp(raw)
    assert statistics.median(c.bpm for c in built.tempo_map.tempos) == pytest.approx(176, abs=5)
    assert [
        tuple(r.flags) for r in built.review if "ambiguous" in r.flags
    ]  # flagged before the fix
    af.song.tempo.value = built.tempo_map
    af.song.tempo.by.settings = {"method": "baseline_clamp"}
    af.review = list(built.review)
    info = lo.apply_level_override(af, ov, "t")
    assert info["bpm_after"] == pytest.approx(90.0, abs=4.0)  # chart is 90
    assert not [r for r in af.review if "ambiguous" in r.flags]


@pytest.mark.skipif(
    not (UNDEROATH["stems"].is_dir() and CHART.is_dir() and OFFSETS.is_file()),
    reason="needs F:/M: Underoath data",
)
def test_underoath_override_hit35_against_chart_beats() -> None:
    from t2.bench import tempo_bench as B
    from t2.bench import tempo_metrics as M

    offs = json.loads(OFFSETS.read_text(encoding="utf-8"))
    af = io.load(UNDEROATH["stems"] / "analysis.json")
    raw = [Beat(time=b.time, downbeat=b.downbeat) for b in af.song.tempo.value.beats]
    tm = bm.build_baseline_clamp(raw).tempo_map
    half = lo.rebuild_at_level(raw, 0.5)
    key = str(CHART)
    ref_drums = B.read_chart_part(CHART, "drums").times
    off = B.get_offset(offs, key, ref_drums, UNDEROATH["stems"])["offset_s"]
    n_lo, n_hi = B.chart_note_extent(CHART)
    lo_s, hi_s = n_lo + off, min(n_hi + off, B.audio_duration(UNDEROATH["stems"]) or 1e9)
    ref = B.chart_beats(B.chart_tempo(CHART), hi_s + 5, off)

    def hit35(m) -> tuple[float, float, float]:
        lines = np.array([t for t in bm.map_beat_lines(m, m.beats[-1].time)])
        m = M.beat_metrics(lines, ref, lo_s, hi_s)
        return m["hit35"], m["prec35"], m["rate_ratio"]

    before, after = hit35(tm), hit35(half)  # (hit35, prec35, rate ratio)
    # beat-this is irregular on this song (IBIs 0.16 to 0.68 s), so the level is fixed but hit35 stays
    # near 0.7 (R22: 0.70 at double, folded 0.67); precision, which double-rate lines halve, recovers
    assert after[2] == pytest.approx(1.0, abs=0.05) and before[2] == pytest.approx(2.0, abs=0.1)
    assert after[1] > before[1] + 0.2 and after[0] >= before[0] - 0.05, (before, after)
