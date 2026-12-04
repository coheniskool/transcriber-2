"""R21f: tempo-bench metrics on synthetic beat lines, plus the CLI wiring."""

from __future__ import annotations

import numpy as np
import pytest

from t2.bench import tempo_bench as tb
from t2.bench import tempo_metrics as M
from t2.cli import main
from t2.schema.events import TempoChange, TempoMap

REF = np.arange(0.0, 60.0, 0.5)  # 120 BPM quarter lines


def test_perfect_candidate():
    m = M.beat_metrics(REF.copy(), REF, 0.0, 59.0)
    assert m["hit35"] == 1.0 and m["prec35"] == 1.0
    assert m["octave"] == "ok" and m["windows_octave_wrong"] == 0
    assert m["worst10_hit35"] == 1.0 and m["median_abs_ms"] == 0.0


def test_jitter_inside_and_outside_window():
    assert M.beat_metrics(REF + 0.030, REF, 0.0, 59.0)["hit35"] == 1.0
    assert M.beat_metrics(REF + 0.040, REF, 0.0, 59.0)["hit35"] == 0.0


def test_double_rate_candidate_is_octave_error_with_folded_hit():
    cand = np.arange(0.0, 60.0, 0.25)
    m = M.beat_metrics(cand, REF, 0.0, 59.0)
    assert m["octave"] == "double"
    assert m["hit35"] == 1.0 and m["prec35"] == pytest.approx(0.5, abs=0.02)
    assert m["folded_hit35"] == 1.0
    assert m["windows_octave_wrong"] == m["windows"] > 0


def test_half_rate_candidate_folds_to_one_phase():
    m = M.beat_metrics(REF[::2], REF, 0.0, 59.0)
    assert m["octave"] == "half"
    assert m["hit35"] == pytest.approx(0.5, abs=0.02) and m["folded_hit35"] == 1.0


def test_worst10_finds_the_bad_window():
    cand = REF.copy()
    cand[(REF >= 20) & (REF < 30)] += 0.2  # ten seconds off the grid
    m = M.beat_metrics(cand, REF, 0.0, 59.0)
    assert m["worst10_hit35"] == 0.0
    assert 19.0 <= m["worst10_at_s"] <= 21.0
    assert 0.6 < m["hit35"] < 0.9


def test_octave_class_bins():
    assert [M.octave_class(r) for r in (1.0, 2.05, 0.5, 1.5, 0.667, 3.0)] == [
        "ok", "double", "half", "x1.5", "x0.67", "other",
    ]  # fmt: skip


def test_octave_summary_counts():
    rows = [
        {"octave": "ok", "windows_octave_wrong": 3},
        {"octave": "double", "windows_octave_wrong": 40},
    ]
    assert M.octave_summary(rows) == {"arms": 2, "arms_octave_not_ok": 1, "octave_seconds": 43}


def test_bad_spans_and_flag_seconds():
    cand = REF.copy()
    cand[(REF >= 20) & (REF < 30)] += 0.2
    truth = M.bad_spans(REF, cand, 0.0, 59.0)
    assert truth and M.union_len(truth) >= 8.0
    t0, t1 = truth[0]
    review = [
        {"start": t0, "end": t1, "flags": ["tempo_disagreement", "octave"]},
        {"start": 50.0, "end": 55.0, "flags": ["tempo_level"]},
    ]
    s = M.flag_scores(review, truth, 0.0, 59.0)
    assert s["all"]["recall"] > 0.8
    assert 0.0 < s["all"]["precision"] < 1.0  # the 50-55 s flag has no truth under it
    assert s["octave"]["flagged_s"] == pytest.approx(t1 - t0, abs=0.1)
    assert s["octave"]["precision"] == 1.0
    assert s["meter"]["flagged_s"] == 0.0 and s["meter"]["precision"] is None


def test_flag_scores_ignore_unrelated_flags():
    s = M.flag_scores([{"start": 0, "end": 9, "flags": ["low_confidence"]}], [(0.0, 9.0)], 0, 20)
    assert s["all"]["flagged_s"] == 0.0 and s["all"]["recall"] == 0.0


def test_grid_fit_on_grid_vs_half_step():
    lines = np.arange(0.0, 20.0, 0.5)
    g = M.subdivide(lines, 8)
    on = g[10:200:7]
    res = M.grid_fit_measure(on, lines)
    assert res["hit"] == 1.0 and res["median_dist_ms"] == 0.0
    assert res["grid_fit"] > 0.5  # chance is well below 1
    off = on + (g[1] - g[0]) / 2  # half a 32nd off: chance level
    assert M.grid_fit_measure(off, lines)["grid_fit"] < res["grid_fit"]


def test_grid_fit_empty():
    assert M.grid_fit_measure(np.array([]), REF)["grid_fit"] is None


def test_subdivide_counts():
    assert len(M.subdivide(np.array([0.0, 1.0, 2.0]), 8)) == 17
    assert M.grid32(np.array([0.0, 1.0]))[1] == pytest.approx(0.125)


def test_resnap_moves_to_nearest_line_and_keeps_rolls():
    grid = np.arange(0.0, 4.0, 0.125)
    hits = [
        {"time": 0.50 + 0.02, "lane": 1},
        {"time": 2.0 + 0.02, "lane": 1},
        {"time": 2.06, "lane": 1},
    ]
    out = M.resnap(hits, grid)
    assert out[0] == pytest.approx(0.5)
    assert out[1] == pytest.approx(2.02) and out[2] == pytest.approx(2.06)  # roll: untouched


def test_onset_f1_perfect_and_miss():
    t = np.arange(1.0, 5.0, 0.4)
    assert M.onset_f1(t, t) == (1.0, 0.0)
    assert M.onset_f1(t, t + 0.2)[0] == 0.0


def test_snare_pattern_backbeat():
    beats = np.arange(0.0, 40.0, 0.5)
    snare = beats[1:-1:2] + 0.001  # beats 1 and 3: two residues
    p = M.snare_pattern(snare, beats)
    assert (
        p["on_beat"] == 1.0
        and p["mod4_top2"] == 1.0
        and p["mod4_top1"] == pytest.approx(0.5, abs=0.03)
    )


def test_stub_map_beat_lines_follows_tempo_changes():
    tm = TempoMap(tempos=[TempoChange(0.0, 120.0), TempoChange(4.0, 60.0)])
    lines = tb._stub_map_beat_lines(tm, 8.0)
    assert lines[:9] == pytest.approx([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
    assert lines[8:12] == pytest.approx([4.0, 5.0, 6.0, 7.0])
    assert len(tb._stub_map_beat_lines(tm, 8.0, sub=2)) > len(lines)


def test_discover_arms_and_slugs(tmp_path):
    for rel in ("r6/stems/a", "r6/mix/a", "t13d/b", "t13d/zzz"):
        (tmp_path / rel).mkdir(parents=True)
        (tmp_path / rel / "analysis.json").write_text("{}")
    found = tb.discover([tmp_path / "r6", tmp_path / "t13d"], {"a": "A", "b": "B"})
    assert [(a, s, c) for a, s, c, _ in found] == [
        ("stems", "a", "A"), ("mix", "a", "A"), ("t13d", "b", "B"), ("t13d", "zzz", None),
    ]  # fmt: skip


def test_markdown_lists_blocked_methods():
    row = {
        "arm": "stems", "slug": "s", "methods": ["strum", "beatmap"],
        "strum": M.beat_metrics(REF.copy(), REF, 0.0, 59.0),
        "beatmap": {"blocked": "not built"},
    }  # fmt: skip
    md = tb.markdown([row, {"arm": "mix", "slug": "t", "blocked": "no analysis.json"}])
    assert "## strum" in md and "0/1 arms not ok" in md
    assert "beatmap: blocked, not built" in md and "no analysis.json" in md


def test_cli_rejects_unknown_method(tmp_path, capsys):
    rc = main(["bench", "tempo", "--runs", str(tmp_path), "--charts", str(tmp_path),
               "--methods", "nope", "--out", str(tmp_path / "o")])  # fmt: skip
    assert rc == 2 and "unknown methods" in capsys.readouterr().err


def test_cli_empty_runs_writes_outputs(tmp_path):
    out = tmp_path / "o"
    rc = main(
        ["bench", "tempo", "--runs", str(tmp_path), "--charts", str(tmp_path), "--out", str(out)]
    )
    assert rc == 0 and (out / "tempo-bench.json").read_text() == "[]"
    assert (out / "tempo-bench.md").is_file()
