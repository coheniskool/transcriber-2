"""R15 runner, R22 tempo set support and the R20t tap tool, on synthetic data (no GPU, no library)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from t2.bench import eval_report as rep
from t2.bench import sets, tempo_bench
from t2.bench import tempo_metrics as M
from t2.bench.canon import CanonTrack, Gem
from t2.bench.eval_run import shift_clock
from t2.bench.eval_v2 import score_part

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import r15_run
import r20t_tap

BEATS = np.arange(0.0, 60.0, 0.5)


# -- precision-aware worst10 ----------------------------------------------------------------------


def test_worst10_f_sees_the_double_rate_that_recall_misses():
    double = np.arange(0.0, 60.0, 0.25)
    m = M.beat_metrics(double, BEATS, 0.0, 59.5)
    assert m["worst10_hit35"] == 1.0
    assert m["worst10_f35"] == pytest.approx(2 / 3, abs=0.02)


def test_worst10_f_perfect_and_locates_a_doubled_stretch():
    assert M.beat_metrics(BEATS, BEATS, 0.0, 59.5)["worst10_f35"] == 1.0
    extra = np.sort(np.concatenate([BEATS, np.arange(30.25, 40.0, 0.5)]))
    m = M.beat_metrics(extra, BEATS, 0.0, 59.5)
    assert m["worst10_hit35"] == 1.0 and m["worst10_f35"] < 0.7
    assert 29.0 <= m["worst10_f35_at_s"] <= 31.0


def test_tap_level_ignores_delay_and_classes_the_rate():
    taps = BEATS[:80] + 0.18  # constant latency
    assert M.tap_level(BEATS, taps)["octave"] == "ok"
    assert M.tap_level(np.arange(0.0, 60.0, 0.25), taps)["octave"] == "double"
    assert M.tap_level(BEATS[::2], taps)["octave"] == "half"
    assert M.tap_level(BEATS, taps)["ok_share"] == 1.0


# -- t2 bench tempo --set -------------------------------------------------------------------------


def _manifest(tmp_path: Path, set_name: str) -> Path:
    m = sets.manifest("tempo", set_name, ["Songs/A - One", "Songs/B - Two (x)"])
    return sets.write_manifest(m, tmp_path / "sets")


def _run_dirs(tmp_path: Path, slugs) -> Path:
    for s in slugs:
        d = tmp_path / "runs" / "mix" / s
        d.mkdir(parents=True)
        (d / "analysis.json").write_text("{}", encoding="utf-8")
    return tmp_path / "runs"


def _taps(tmp_path: Path, ids) -> Path:
    for i in ids:
        r20t_tap.save(tmp_path / "taps" / f"{sets.slug(i)}.json", {"id": i, "audio": "x"},
                      {"taps": list(BEATS[:20]), "changes": []})  # fmt: skip
    return tmp_path / "taps"


def _bench(tmp_path: Path, manifest: Path, *extra: str) -> int:
    from t2.cli import main

    return main(["bench", "tempo", "--set", str(manifest), "--runs", str(tmp_path / "runs"),
                 "--charts", str(tmp_path), "--out", str(tmp_path / "out"), *extra])  # fmt: skip


def _log_args(tmp_path: Path) -> list[str]:
    return ["--locked-log", str(tmp_path / "log.jsonl"), "--run-id", "t1",
            "--purpose", "p", "--decision-rule", "d"]  # fmt: skip


def test_dev_set_scores_only_its_songs_and_lists_the_missing(tmp_path, monkeypatch):
    _run_dirs(tmp_path, ["a-one", "other-song"])
    seen = []
    monkeypatch.setattr(tempo_bench, "run_arm", lambda arm, slug, *a, **k: seen.append(slug) or
                        {"arm": arm, "slug": slug, "blocked": "stub"})  # fmt: skip
    assert _bench(tmp_path, _manifest(tmp_path, "dev")) == 0
    rows = json.loads((tmp_path / "out" / "tempo-bench.json").read_text())
    assert seen == ["a-one"]
    assert [r["slug"] for r in rows] == ["b-two-x", "a-one"]


def test_locked_set_refuses_without_taps_and_reads_nothing(tmp_path, monkeypatch, capsys):
    _run_dirs(tmp_path, ["a-one", "b-two-x"])
    monkeypatch.setattr(
        tempo_bench, "run_arm", lambda *a, **k: pytest.fail("a locked song was scored")
    )
    manifest = _manifest(tmp_path, "locked")
    taps = _taps(tmp_path, ["Songs/A - One"])
    for extra in ([], ["--taps", str(taps), *_log_args(tmp_path)]):
        assert _bench(tmp_path, manifest, *extra) == 3
    assert "no taps" in capsys.readouterr().err
    assert not (tmp_path / "out").exists() and not (tmp_path / "log.jsonl").exists()


def test_locked_set_with_taps_logs_then_scores_once(tmp_path, monkeypatch):
    _run_dirs(tmp_path, ["a-one", "b-two-x"])
    taps = _taps(tmp_path, ["Songs/A - One", "Songs/B - Two (x)"])
    got = {}
    monkeypatch.setattr(tempo_bench, "run_arm", lambda arm, slug, *a, **k:
                        got.update({slug: len(k["taps"])}) or {"arm": arm, "slug": slug, "blocked": "stub"})  # fmt: skip
    manifest = _manifest(tmp_path, "locked")
    args = ["--taps", str(taps), *_log_args(tmp_path)]
    assert _bench(tmp_path, manifest, "--taps", str(taps)) == 3  # no log arguments
    assert _bench(tmp_path, manifest, *args) == 0
    assert got == {"a-one": 20, "b-two-x": 20}
    assert len(rep.LockedRunLog(tmp_path / "log.jsonl").entries()) == 1
    assert _bench(tmp_path, manifest, *args) == 3  # already scored


# -- eval-v2: registered release offset, envelope, AC9 views ---------------------------------------


def test_registered_offset_moves_the_prediction_into_the_chart_clock():
    ref = CanonTrack("drums", "drums", [Gem(t, 0, None, t) for t in (1.0, 2.0, 3.5)])
    late = CanonTrack("drums", "drums", [Gem(g.time - 6.0, 0) for g in ref.gems])
    res = score_part(ref, shift_clock(late, -6.0), 0.0)
    assert res["onset"]["50"]["f1"] == 1.0 and res["searched"]["offset_s"] == pytest.approx(0.0)


def _row(song: str, arm: str, tp: int, env: bool = True) -> dict:
    return {"song": song, "instrument": "drums", "arm": arm, "in_envelope": env, "leakage_tag": "strum-holdout",
            "strum": {"tp": tp, "fp": 10 - tp, "fn": 10 - tp},
            "score": {"scored": True, "onset": {"50": {"f1": tp / 10, "p": tp / 10, "r": tp / 10}}}}  # fmt: skip


def test_ac9_counts_each_song_once_and_prefers_its_release():
    rows = [_row("a", "summed", 10), _row("b", "summed", 10), _row("a", "release", 5)]
    out = {
        r["arm"]: r for r in rep.t2_strum(rows, {"drums": 0.838}) if r["set"] == "holdout + unknown"
    }
    assert out["per song"]["n"] == 2 and out["per song"]["pooled_f1"] == pytest.approx(0.75)
    assert out["summed"]["pooled_f1"] == 1.0 and out["release"]["n"] == 1


def test_envelope_split():
    rows = [_row("a", "summed", 10), _row("b", "summed", 5, env=False)]
    out = {r["envelope"]: r["onset_f1_50"]["mean"] for r in rep.t1_envelope(rows)}
    assert out == {"in": 1.0, "out": 0.5}


# -- r15_run --------------------------------------------------------------------------------------


def _r15_sets(tmp_path: Path, set_name: str) -> Path:
    for part, ids, rel in (("drums", ["Songs/A - One", "Songs/B - Two"], ["Songs/A - One"]),
                           ("guitar", ["Songs/B - Two"], []), ("bass", ["Songs/A - One"], [])):  # fmt: skip
        sets.write_manifest(sets.manifest(part, set_name, ids, release_ids=rel), tmp_path / "sets")
    rows = tmp_path / "rows"
    rows.mkdir()
    (rows / "v.json").write_text(json.dumps({"passed": True, "chart_dir": str(tmp_path / "A - One"),
                                             "audio": "a.flac", "audio_sha256": "0",
                                             "offset": {"a": -2.0}}), encoding="utf-8")  # fmt: skip
    return tmp_path / "sets"


def test_plan_scores_each_instrument_only_on_its_set_and_release_ids(tmp_path):
    plan = r15_run.build_plan("locked", _r15_sets(tmp_path, "locked"), tmp_path / "rows")
    got = {(e["slug"], e["arm"]): e["parts"] for e in plan["entries"]}
    assert got == {("a-one", "summed"): ["drums", "bass"], ("a-one", "release"): ["drums"],
                   ("b-two", "summed"): ["drums", "guitar"]}  # fmt: skip


def test_locked_run_line_is_written_once(tmp_path):
    plan = r15_run.build_plan("locked", _r15_sets(tmp_path, "locked"), tmp_path / "rows")
    log = rep.LockedRunLog(tmp_path / "log.jsonl")
    with pytest.raises(ValueError, match="nothing to rerun"):
        r15_run.locked_entry(plan, log)
    log.start({"run_id": r15_run.RERUN_OF, "purpose": "run 1", "decision_rule": "AC9", "benchmark": "charts",
               "written_before_run": True, "milestone": "CP2", "manifest_sha256": plan["manifest_sha256"]})  # fmt: skip
    second = r15_run.locked_entry(plan, log)
    assert r15_run.locked_entry(plan, log) == second and len(log.entries()) == 2  # a resume logs nothing
    assert second["prior_locked_runs_on_set"] == 1 and second["rerun_of"] == r15_run.RERUN_OF
    assert second["rerun_reason"] and "rerun" in second["decision_rule"]
    assert second["n_songs"] == {"drums": 2, "guitar": 1, "bass": 1}
    with pytest.raises(ValueError):
        r15_run.locked_entry({**plan, "manifest_sha256": "other"}, log)


def test_first_runs_mix_is_reused_not_rebuilt(tmp_path):
    prior, dst = tmp_path / "r15", tmp_path / "r15b"
    prior.mkdir()
    dst.mkdir()
    r15_run.reuse_mix(prior, dst)
    assert not (dst / "mix.flac").exists()  # no first-run mix: `summed_mix` builds it
    (prior / "mix.flac").write_bytes(b"mix")
    r15_run.reuse_mix(prior, dst)
    assert (dst / "mix.flac").read_bytes() == b"mix"


def test_finished_needs_every_scored_detector(tmp_path):
    assert not r15_run.finished(tmp_path)
    parts = {p: {"status": "ok"} for p in r15_run.PARTS}
    parts["bass"]["status"] = "failed"
    (tmp_path / "analysis.json").write_text(json.dumps({"parts": parts}), encoding="utf-8")
    assert not r15_run.finished(tmp_path) and r15_run.finished(tmp_path, ("drums",))


def test_run_resumes_per_song_and_reports_a_failure(tmp_path, monkeypatch):
    plan = r15_run.build_plan("dev", _r15_sets(tmp_path, "dev"), tmp_path / "none")
    monkeypatch.setattr(
        r15_run, "chart_folders", lambda ids: {i: {"chart": str(tmp_path)} for i in ids}
    )
    monkeypatch.setattr(r15_run, "summed_mix", lambda chart, dst: dst / "mix.flac")
    calls = []

    def fake_run(audio, dst):
        calls.append(dst.name)
        status = "ok" if dst.name == "a-one" else "failed"
        (dst / "analysis.json").write_text(
            json.dumps({"parts": {p: {"status": status} for p in r15_run.PARTS}}), encoding="utf-8")  # fmt: skip
        return 0

    monkeypatch.setattr(r15_run, "t2_run", fake_run)
    assert r15_run.run(plan, tmp_path / "out", tmp_path / "log") == 1
    assert r15_run.run(plan, tmp_path / "out", tmp_path / "log") == 1
    assert calls == ["a-one", "b-two", "b-two"]
    assert not (tmp_path / "log").exists()  # dev runs are not logged


# -- r20t tap tool --------------------------------------------------------------------------------


class _Fake:
    """Clock and keyboard in one: each call to `key` advances 0.25 s and returns the next scripted key."""

    def __init__(self, script):
        self.script, self.now, self.played = list(script), 0.0, []
        self.idle = 0

    def key(self):
        self.now += 0.25
        if self.script:
            return self.script.pop(0)
        self.idle += 1  # past the script: play the song out, then quit at the next prompt
        return "q" if self.idle > 150 else None

    def clock(self):
        return self.now

    def play(self, path):
        self.played.append(path)

    def stop(self):
        pass


def _session(tmp_path: Path, script) -> _Fake:
    songs = [{"id": f"Songs/{n}", "slug": n, "audio": f"{n}.wav"} for n in ("one", "two", "three")]
    (tmp_path / "songs.json").write_text(json.dumps(songs), encoding="utf-8")
    f = _Fake(script)
    r20t_tap.session(tmp_path, f, f.key, clock=f.clock, say=lambda s: None, length=lambda p: 30.0)
    return f


def test_session_saves_taps_skips_and_resumes(tmp_path):
    taps = [" ", None] * 20
    _session(tmp_path, ["\r", *taps, "c", "\r", "s", "q"])
    rec = json.loads((tmp_path / "taps" / "one.json").read_text(encoding="utf-8"))
    assert len(rec["taps"]) == 20 and rec["changes"] and np.allclose(np.diff(rec["taps"]), 0.5)
    assert sorted(p.name for p in (tmp_path / "taps").iterdir()) == ["one.json"]
    again = _session(tmp_path, ["\r", *taps, "\r", "q"])  # "one" is done: the first prompt is "two"
    assert [str(p) for p in again.played] == ["two.wav"]
    assert (tmp_path / "taps" / "two.json").exists()


def test_session_end_of_song_with_too_few_taps_asks_again_and_restart_clears(tmp_path):
    f = _session(tmp_path, ["\r", " ", *[None] * 130, "\r", " ", "r", "\r", *[" ", None] * 18])
    assert len(f.played) == 3
    rec = json.loads((tmp_path / "taps" / "one.json").read_text(encoding="utf-8"))
    assert len(rec["taps"]) == 18
