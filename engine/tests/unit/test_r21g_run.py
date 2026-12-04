"""R21g runner: pure helpers only (no GPU, no real songs)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from t2.jobs import cache_key

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "r21g_run.py"
_spec = importlib.util.spec_from_file_location("r21g_run", _SCRIPT)
R = importlib.util.module_from_spec(_spec)
sys.modules["r21g_run"] = R  # dataclasses looks the module up by name
_spec.loader.exec_module(R)  # type: ignore[union-attr]


def test_seventeen_dev_arms_and_filters():
    arms = R.all_arms()
    assert len(arms) == 17
    assert [a.arm for a in arms].count("stems") == 7 and [a.arm for a in arms].count("mix") == 7
    assert [a.arm for a in arms].count("t13d") == 3
    assert {a.name for a in R.select(arms, "blink182-stay-together", None)} == {
        "blink182-stay-together-stems",
        "blink182-stay-together-mix",
    }
    ab = R.select(arms, None, None, ab=True)
    assert len(ab) == 7 and {a.slug for a in ab} == set(R.AB_SLUGS)


def test_mix_arm_uses_summed_mix_never_song_opus(tmp_path):
    origin = tmp_path / "mix" / "kings"
    origin.mkdir(parents=True)
    (origin / "analysis.json").write_text("{}")
    song = origin / "song.opus"
    song.write_bytes(b"x")
    assert "song.opus" in R.check_input(R.Arm("kings", "mix", song, origin))
    mix = origin / "mix.flac"
    mix.write_bytes(b"x")
    assert R.check_input(R.Arm("kings", "mix", mix, origin)) is None
    # the real mix arms all point at mix.flac
    assert {a.src.name for a in R.all_arms() if a.arm == "mix"} == {"mix.flac"}


def test_check_input_reports_missing(tmp_path):
    a = R.Arm("x", "stems", tmp_path / "nope", tmp_path)
    assert "input missing" in R.check_input(a)
    (tmp_path / "nope").mkdir()
    assert "no analysis.json" in R.check_input(a)


def test_seed_cache_links_only_upstream_stages(tmp_path):
    origin, cache = tmp_path / "o", tmp_path / "c"
    for stage in ("ingest", "separate.htdemucs_ft", "detect.strum_tempo", "detect.drums", "detect.guitar"):
        e = origin / ".cache" / stage / "abc"
        e.mkdir(parents=True)
        (e / "f.json").write_text(stage)
    cache.mkdir()
    seeded = R.seed_cache(origin, cache)
    assert seeded == ["ingest", "separate.htdemucs_ft", "detect.strum_tempo"]
    assert (cache / "separate.htdemucs_ft" / "abc" / "f.json").read_text() == "separate.htdemucs_ft"
    assert not (cache / "detect.drums").exists() and not (cache / "detect.guitar").exists()
    assert R.seed_cache(origin, cache) == seeded  # idempotent


def test_circular_phase_wraps_and_averages():
    period = 60.0 / 120.0  # 500 ms
    times = [0.1 + k * period for k in range(40)]
    assert R.circular_phase_ms(times, 120.0) == pytest.approx(100.0, abs=0.5)
    wrap = [0.499 + k * period for k in range(20)] + [0.001 + k * period for k in range(20, 40)]
    assert R.circular_phase_ms(wrap, 120.0) in (pytest.approx(0.0, abs=2.0), pytest.approx(500.0, abs=2.0))


def test_override_changes_drums_cache_key_not_other_stages():
    base = {s.name: s for s in R.stage_subset(None)}
    over = {s.name: s for s in R.stage_subset({"bpm": 73.17, "phase_ms": 12.0})}
    assert base["detect.drums"].settings != over["detect.drums"].settings
    assert over["detect.drums"].settings["r21g_bpm"] == 73.17
    assert cache_key("h", base["detect.drums"], ["k"]) != cache_key("h", over["detect.drums"], ["k"])
    assert cache_key("h", base["ingest"], []) == cache_key("h", over["ingest"], [])
    assert set(base) == {"ingest", "separate.htdemucs_ft", "detect.strum_tempo", "detect.drums"}
    assert over["detect.drums"].version == "5"


def test_shift_stats_counts_only_onset_backed_hits():
    hits = [
        {"time": 1.000, "strum_time": 1.010, "confidence": 0.9},
        {"time": 2.000, "strum_time": 2.030, "confidence": 0.8},
        {"time": 3.000, "strum_time": 3.000, "confidence": None},  # rule-added
        {"time": 4.0, "confidence": 0.5},  # no strum_time (v4 record)
    ]
    s = R.shift_stats(hits)
    assert s["n"] == 2 and s["median_ms"] == pytest.approx(20.0) and s["max_ms"] == pytest.approx(30.0)
    assert R.shift_stats([]) == {"n": 0}


def test_r25_mde_reads_aggregate_or_none(tmp_path):
    assert R.r25_mde(tmp_path / "missing.json") is None
    p = tmp_path / "agg.json"
    p.write_text(json.dumps({"aggregate": {"drums": {"onset_f1_50": {"MDE": 0.0123}}}}))
    assert R.r25_mde(p) == pytest.approx(0.0123)
    p.write_text(json.dumps({"aggregate": {}}))
    assert R.r25_mde(p) is None


def test_run_one_skips_done_and_blocks_missing(tmp_path):
    origin = tmp_path / "origin"
    origin.mkdir()
    (origin / "analysis.json").write_text("{}")
    src = tmp_path / "in"
    src.mkdir()
    a = R.Arm("s", "stems", src, origin)
    out = tmp_path / "out"
    (out / "backfill" / a.name).mkdir(parents=True)
    (out / "backfill" / a.name / R.DONE).write_text("{}")
    row = R.run_one(a, "backfill", out, allow_separate=False, force=False)
    assert row["status"] == "skipped" and row["reason"] == "done"
    gone = R.Arm("s", "stems", tmp_path / "gone", origin)
    assert R.run_one(gone, "backfill", out, allow_separate=False, force=False)["status"] == "blocked"


def test_help_runs(capsys):
    with pytest.raises(SystemExit) as e:
        R.main(["--help"])
    assert e.value.code == 0
    assert "backfill" in capsys.readouterr().out
