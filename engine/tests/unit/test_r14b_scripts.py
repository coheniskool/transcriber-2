"""R14b scripts: they import, parse arguments, and their pure parts (tables, summaries) work. No GPU, no audio."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def fake_result(row, passed):
    return {
        "row": row,
        "song": f"Song {row}",
        "video_id": f"vid{row}",
        "release_s": 200.0,
        "chart_audio_s": 203.0,
        "length_diff_s": -3.0,
        "offset": {"a": 0.1234 if passed else None, "window_spread_s": 0.004},
        "waveform": {"min_corr": 0.5, "spread_s": 0.003, "prediction_error_s": 0.002},
        "passed": passed,
        "reasons": [] if passed else ["aligner: no peak"],
    }


def test_sepdrums_table_and_summary(tmp_path):
    mod = load("r14_sepdrums")
    assert set(mod.ROWS) == {"aimHMr-Ee4o", "lDKlE65PZp0", "utCKqswuu6c"}
    (tmp_path / "rows").mkdir()
    for r in (fake_result(2, False), fake_result(1, True)):
        (tmp_path / "rows" / f"{r['video_id']}.json").write_text(json.dumps(r))
    res = mod.summarize(tmp_path)
    assert [r["row"] for r in res] == [1, 2]
    summary = json.loads((tmp_path / "r14b-sepdrums.json").read_text())
    assert summary["n_pass"] == 1
    assert "PASS" in (tmp_path / "r14b-sepdrums.md").read_text()


def test_sepdrums_cpu_only_skips_missing_stem(tmp_path, capsys):
    mod = load("r14_sepdrums")
    align = tmp_path / "a.json"
    align.write_text(json.dumps({"rows": [{"video_id": v, "chart_dir": "x"} for v in mod.ROWS]}))
    assert mod.main(["--cpu-only", "--out", str(tmp_path / "o"), "--alignment", str(align)]) == 0
    assert "skipped (--cpu-only)" in capsys.readouterr().out


def test_redraw_table_and_candidates(tmp_path):
    mod = load("r14b_redraw")
    cands = mod.load_candidates()
    assert len(cands) >= 5
    assert len({c["video_id"] for c in cands}) == len(cands)
    assert all(c["url"].endswith(c["video_id"]) for c in cands)
    row = mod.result_row(
        {**fake_result(1, True), "waveform": {"min_corr": 0.5}, "offset": {"a": 0.1}}
    )
    assert row["passed"] and "PASS" in mod.table_md([row])
    assert mod.audio_path("abc", tmp_path) == tmp_path / "abc" / "audio.flac"
    with pytest.raises(SystemExit):
        mod.main(["--bogus"])
