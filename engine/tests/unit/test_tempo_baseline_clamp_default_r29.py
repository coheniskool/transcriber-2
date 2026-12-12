"""R29 (ADR-010): `baseline_clamp` is the `detect.tempo` default; one tempo event per clamped interval."""

import json
from pathlib import Path

import numpy as np
import pytest

from t2 import pipeline
from t2.bench import tempo_bench as B
from t2.detect import tempo_map
from t2.schema.events import Beat
from t2.tempo import beatmap as bm
from t2.tempo import reconcile

RUN_LIST = Path(r"F:\transcriber-2\out\r21i\final\tempo-bench.json")
OFFSETS = Path(r"F:\transcriber-2\out\r21i\offsets.json")
CHARTS = Path(r"M:\_Organized\Songs")


def _beats(n: int = 120, ibi: float = 0.5) -> list[Beat]:
    return [Beat(time=round(k * ibi, 6), downbeat=(k % 4 == 0)) for k in range(n)]


def test_default_is_baseline_clamp_and_strum_stays_selectable() -> None:
    assert tempo_map.DEFAULT_METHOD == "baseline_clamp"
    assert tempo_map.tempo_stage().settings["method"] == "baseline_clamp"
    assert tempo_map.tempo_stage("strum").settings["method"] == "strum"
    assert tempo_map.tempo_stage("beatmap").settings["method"] == "beatmap"
    assert "baseline_clamp" in tempo_map.BUILT_METHODS
    names = [s.name for s in pipeline.build_stages()]
    assert "detect.tempo" in names
    tempo = next(s for s in pipeline.build_stages() if s.name == "detect.tempo")
    assert tempo.settings["method"] == "baseline_clamp"


def test_stage_version_bumped_and_method_keys_the_cache() -> None:
    assert tempo_map.STAGE_VERSION == "3"
    a, b = tempo_map.tempo_stage(), tempo_map.tempo_stage("strum")
    assert a.settings != b.settings
    assert a.version == "3"


def test_one_event_per_clamped_interval_no_smoothing() -> None:
    beats = _beats()
    beats.insert(41, Beat(time=beats[40].time + 0.08))  # double-fire, dropped
    del beats[70:73]  # three missed beats, filled
    built = bm.build_baseline_clamp(beats)
    tm = built.tempo_map
    assert len(tm.beats) == 120
    assert len(tm.tempos) == len(tm.beats) - 1
    for ev, (a, b) in zip(tm.tempos, zip(tm.beats, tm.beats[1:], strict=False), strict=True):
        assert ev.time == a.time
        assert ev.bpm == pytest.approx(60.0 / (b.time - a.time))
    lines = bm.map_beat_lines(tm, tm.beats[-1].time)
    assert lines[-len(tm.beats) :] == [b.time for b in tm.beats]
    assert min(np.diff([b.time for b in tm.beats])) > 0.45


def test_stage_outputs_and_flags_do_not_crash() -> None:
    grid = reconcile.StrumGrid(tempo_bpm=120.0, phase_offset_ms=0.0)
    out = tempo_map._baseline_clamp_outputs(grid, _beats())
    assert out["method"] == "baseline_clamp"
    assert out["confidence"] == 1.0
    assert out["review"] == []  # clean 120 BPM song agrees with STRUM: no tempo_level flag
    half = reconcile.StrumGrid(tempo_bpm=60.0, phase_offset_ms=0.0)
    flags = [tuple(r["flags"]) for r in tempo_map._baseline_clamp_outputs(half, _beats())["review"]]
    assert flags == [("tempo_level", "ambiguous")]


@pytest.mark.skipif(
    not (RUN_LIST.is_file() and CHARTS.is_dir()), reason="needs F:/M: dev tempo data"
)
def test_map_roundtrip_keeps_hit35_on_the_dev_tempo_set() -> None:
    rows = json.loads(RUN_LIST.read_text(encoding="utf-8"))
    offs = json.loads(OFFSETS.read_text(encoding="utf-8"))
    n = 0
    for r in rows:
        chart = B.DEV_SONGS.get(r.get("slug", ""))
        if chart is None or "run" not in r:
            continue
        o = B.run_arm(
            r["arm"], r["slug"], CHARTS / chart, Path(r["run"]), offs,
            methods=("baseline_clamp", "baseline_clamp_map"),
        )  # fmt: skip
        assert abs(o["baseline_clamp_map"]["hit35"] - o["baseline_clamp"]["hit35"]) <= 0.01
        n += 1
    assert n >= 10
