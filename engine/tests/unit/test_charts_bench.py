"""T20b: the chart bench's sanity gates, AC9 verdicts, locked-run refusal and dev song selection."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pytest

from t2.bench import charts_bench as cb
from t2.bench import eval_report as rep
from t2.bench import sets
from t2.bench.canon import Gem, from_gems


def _ref():
    rng = np.random.default_rng(3)
    t = np.cumsum(rng.uniform(0.15, 0.6, 300))
    return from_gems("guitar", [Gem(float(x), int(rng.integers(5)), None, float(x)) for x in t])


def _controls(sabotage=None):
    song = {
        "slug": "s",
        "arm": "summed",
        "readback": [],
        "sanity": {"guitar": cb.sanity_part(_ref(), "uniform", sabotage)},
    }
    return cb.sanity_controls([song], [])


def test_sanity_checks_pass_on_a_good_reference():
    assert all(c["pass"] for c in _controls())


@pytest.mark.parametrize(
    "sabotage,word", [("self", "self"), ("shift", "shifted"), ("shuffle", "shuffled")]
)
def test_a_broken_sanity_check_fails_its_control(sabotage, word):
    failed = [c["check"] for c in _controls(sabotage) if not c["pass"]]
    assert len(failed) == 1 and word in failed[0]


def test_a_readback_gap_fails():
    song = {"slug": "s", "arm": "summed", "sanity": {}, "readback": ["bass: nothing"]}
    assert not cb.sanity_controls([song], [])[-1]["pass"]


def test_ioi_shuffle_keeps_count_and_span():
    ref, shuf = cb.shuffled_times([0.0, 1.0, 1.0, 1.5, 4.0], "ioi")
    assert len(shuf) == len(ref) and shuf[0] == ref[0] and shuf[-1] == ref[-1]


def test_default_shuffle_mode_is_uniform():
    root = argparse.ArgumentParser()
    cb.register(root.add_subparsers(dest="command", required=True))
    args = root.parse_args(["bench", "charts", "plan", "--out", "x"])
    assert args.shuffle == "uniform"
    assert cb.SHUFFLES == ("ioi", "uniform")


@pytest.mark.parametrize(
    "lo,hi,verdict",
    [(0.71, 0.8, "above"), (0.6, 0.7, "parity"), (0.5, 0.64, "SHORTFALL"), (None, None, "-")],
)
def test_ac9_verdict(lo, hi, verdict):
    mean = None if lo is None else (lo + hi) / 2
    assert cb.ac9_verdict(mean, lo, hi, 0.65)["verdict"] == verdict


def test_keys_dup_guitar():
    t = [float(i) for i in range(10)]
    assert cb.keys_dup_guitar(t, [x + 0.005 for x in t])
    assert not cb.keys_dup_guitar(t, [x + 0.05 for x in t])


def _plan():
    return {
        "manifests": dict(cb.MANIFESTS_R13),
        "manifest_sha256": "x",
        "entries": [{"id": "a", "arm": "summed", "parts": ["drums"]}],
    }


def test_locked_run_is_logged_once_and_a_second_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(rep, "_git", lambda args, cwd: "abc" if args[0] != "status" else "")
    log, out = rep.LockedRunLog(tmp_path / "log.jsonl"), tmp_path / "out"
    first = cb.locked_start(_plan(), log, out)
    assert first["run_id"] == "cp3-t20c-charts-locked-1"
    assert cb.locked_start(_plan(), log, out) == first  # resume
    with pytest.raises(cb.Refused):
        cb.locked_start(_plan(), log, tmp_path / "other")
    (out / "report").mkdir(parents=True)
    (out / "report" / "report.json").write_text("{}")
    with pytest.raises(cb.Refused):
        cb.locked_start(_plan(), log, out)
    assert len(log.entries()) == 1


def test_locked_run_refuses_other_manifests(tmp_path):
    plan = {**_plan(), "manifests": {"drums": "0"}}
    with pytest.raises(cb.Refused):
        cb.locked_start(plan, rep.LockedRunLog(tmp_path / "log.jsonl"), tmp_path)
    assert not (tmp_path / "log.jsonl").exists()


def test_dev_plan_takes_the_first_shared_songs_and_one_keys_song(tmp_path):
    ids = [f"Songs/{c}" for c in "abcde"]
    for p in cb.PARTS:
        m = sets.manifest(p, "dev", ["Songs/k1", "Songs/k2"] if p == "keys" else ids)
        (tmp_path / f"{p}-dev.json").write_text(json.dumps(m))
    plan = cb.build_plan("dev", tmp_path)
    assert [e["id"] for e in plan["entries"]] == ["Songs/a", "Songs/b", "Songs/c", "Songs/k1"]


def _args(*extra, out="x"):
    """Parse only: nothing is run."""
    ap = argparse.ArgumentParser()
    cb.register(ap.add_subparsers())
    return ap.parse_args(["bench", "charts", "run", "--out", str(out), *extra])


def test_locked_accepts_the_default_options():
    cb.check_options(_args("--set", "locked"))
    cb.check_options(_args("--set", "locked", "--shuffle", "uniform"))


@pytest.mark.parametrize(
    "extra",
    [["--shuffle", "ioi"], ["--only", "a"], ["--parts", "keys"], ["--sabotage", "shift"]],
)
def test_locked_refuses_dev_options(extra):
    with pytest.raises(cb.Refused, match="dev-only"):
        cb.check_options(_args("--set", "locked", *extra))


def test_the_locked_log_path_is_not_a_cli_option(capsys):
    with pytest.raises(SystemExit):
        _args("--locked-log", "x")
    assert "--locked-log" in capsys.readouterr().err


def _manifests(folder, set_name, ids):
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for p in cb.PARTS:
        m = sets.manifest(p, set_name, ids)
        (folder / f"{p}-{set_name}.json").write_text(json.dumps(m))
        out[p] = m["sha256"]
    return out


def test_locked_run_logs_to_the_injected_path(tmp_path, monkeypatch):
    """Synthetic manifests, no detector, no real data."""
    monkeypatch.setattr(cb, "MANIFESTS_R13", _manifests(tmp_path / "sets", "locked", ["Songs/a"]))
    monkeypatch.setattr(cb, "ROWS", tmp_path / "rows")
    monkeypatch.setattr(cb.config, "data_root", lambda: tmp_path / "data")
    monkeypatch.setattr(rep, "_git", lambda args, cwd: "abc" if args[0] != "status" else "")
    monkeypatch.setattr(cb, "code_fingerprint", lambda: "c")
    monkeypatch.setattr(cb, "run_detectors", lambda plan, out, reuse: [])
    a = _args("--set", "locked", "--sets", str(tmp_path / "sets"), out=tmp_path / "out")
    assert cb._run(a, log_path=tmp_path / "log.jsonl") == 0
    assert len(rep.LockedRunLog(tmp_path / "log.jsonl").entries()) == 1
    assert not (tmp_path / "data").exists()


@pytest.mark.parametrize("dev_id", ["Songs/locked", "Songs/other-version"])
def test_a_dev_run_with_a_locked_song_is_refused(tmp_path, monkeypatch, dev_id, capsys):
    real = tmp_path / "real"
    monkeypatch.setattr(cb, "MANIFESTS_R13", _manifests(real, "locked", ["Songs/locked"]))
    monkeypatch.setattr(cb, "SETS", real)
    keys = {"Songs/locked": "k|s", "Songs/other-version": "k|s", "Songs/free": "f|s"}
    monkeypatch.setattr(cb, "song_keys", lambda ids: {i: keys[i] for i in ids})
    ran = []
    monkeypatch.setattr(cb, "run_detectors", lambda *a: ran.append(1) or [])
    _manifests(tmp_path / "fake", "dev", [dev_id])
    a = _args("--sets", str(tmp_path / "fake"), out=tmp_path / "out")
    assert cb.run_cli(a) == 2 and not ran
    assert "locked" in capsys.readouterr().out
    _manifests(tmp_path / "clean", "dev", ["Songs/free"])
    assert cb.run_cli(_args("--sets", str(tmp_path / "clean"), out=tmp_path / "out2")) == 0 and ran


def test_dev_guard_refuses_without_the_real_locked_manifests(tmp_path, monkeypatch):
    monkeypatch.setattr(cb, "SETS", tmp_path)
    with pytest.raises(cb.Refused):
        cb.refuse_locked_songs(["Songs/a"])


def _fake_builder(seen, rc):
    class Builder:
        @staticmethod
        def main(argv):
            seen.extend(argv)
            dest = Path(argv[1])
            dest.with_name(dest.name + ".build.json").write_text(
                json.dumps({"scan": {"counts": {"error": rc}}})
            )
            return rc

    return lambda name: Builder


def test_the_build_gets_the_priors(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(cb, "_script", _fake_builder(seen, 0))
    cb.build_chart_folder(tmp_path / "run", tmp_path / "chart")
    assert seen[seen.index("--priors") + 1] == str(cb.PRIORS)


def test_a_non_zero_build_exit_fails_the_song(tmp_path, monkeypatch):
    monkeypatch.setattr(cb, "_script", _fake_builder([], 1))
    with pytest.raises(cb.BuildFailed, match="exit 1"):
        cb.build_chart_folder(tmp_path / "run", tmp_path / "chart")


def test_the_priors_file_and_modules_are_in_the_code_hash(tmp_path, monkeypatch):
    priors = tmp_path / "priors.json"
    priors.write_text("1")
    monkeypatch.setattr(cb, "PRIORS", priors)
    before = cb.code_fingerprint()
    priors.write_text("2")
    assert cb.code_fingerprint() != before
    names = {f.relative_to(cb.ENGINE).as_posix() for f in cb.code_files() if f != priors}
    assert {f"t2/style/{n}.py" for n in ("priors", "bins", "gameplay")} <= names


@pytest.mark.parametrize("n,blocked", [(10, False), (9, True)])
def test_failed_songs_block_only_their_arm(n, blocked):
    attempted = {"summed": n, "release": 5}
    failed = [{"arm": "summed", "slug": "s", "parts": ["drums"], "reason": "x"}]
    assert list(cb.blocked_arms(attempted, failed)) == (["summed"] if blocked else [])


def test_a_blocked_arm_loses_its_headline_and_verdict():
    line = {"instrument": "drums", "blocked": False}
    t2 = {"verdict": {"verdict": "parity"}, "headline_below_published": "no"}
    report = {
        "T0": {"headline_blocked": []},
        "T1": [{**line, "arm": "summed"}, {**line, "arm": "release"}],
        "T1_envelope": [{**line, "arm": "summed", "envelope": "in"}],
        "T2": [{**t2, "arm": a} for a in ("per song", "release", "summed")],
        "T10": [
            {"instrument": "drums", "arm": a, "errors": 0, "ac13": "ok"}
            for a in ("summed", "release")
        ],
    }
    failed = [{"arm": "summed", "slug": "s", "parts": ["drums"], "reason": "x"}]
    cb.apply_failures(report, failed, {"summed": "blocked (1/2 songs failed)"})
    assert [bool(r["blocked"]) for r in report["T1"]] == [True, False]
    assert report["T1_envelope"][0]["blocked"]
    assert report["T0"]["headline_blocked"] == ["drums/summed"]
    assert [r["verdict"]["verdict"][:7] for r in report["T2"]] == ["blocked", "parity", "blocked"]
    assert [r["ac13"][:15] for r in report["T10"]] == ["not established", "ok"]
    assert report["failed_songs"] == failed
    assert "songs failed" in report["blocked_arms"]["summed"]


def test_one_failing_song_does_not_block_the_report(tmp_path, monkeypatch):
    chart = tmp_path / "song"
    chart.mkdir()
    (chart / "notes.chart").write_text("x")
    entries = [{"id": s, "slug": s, "arm": "summed", "parts": ["drums"]} for s in ("bad", "good")]
    for e in entries:
        d = tmp_path / "out" / "runs" / "summed" / e["slug"]
        d.mkdir(parents=True)
        (d / "analysis.json").write_text("{}")
    meta = {"audio_match": "pass", "chart": str(chart)}
    monkeypatch.setattr(cb, "song_index", lambda ids: {i: meta for i in ids})

    class R15:
        finished = staticmethod(lambda run_dir, parts: True)
        model_provenance = staticmethod(lambda analyses: {})

    monkeypatch.setattr(cb, "_script", lambda name: R15)

    def fake_song(e, *a, **k):
        if e["slug"] == "bad":
            raise cb.BuildFailed("build exit 1")
        return {"rows": [{"arm": "summed"}], "sanity": {}, "readback": [], "excluded": [],
                "mix_check": None, "delay_ms": 0.0, "slug": "good", "arm": "summed"}  # fmt: skip

    monkeypatch.setattr(cb, "score_song", fake_song)
    ok = [{"check": "c", "expected": "", "got": "", "pass": True}]
    monkeypatch.setattr(cb, "sanity_controls", lambda songs, common: ok)
    monkeypatch.setattr(rep, "run_controls", lambda *a: [])
    monkeypatch.setattr(rep, "provenance", lambda **k: {"missing_provenance": []})
    monkeypatch.setattr(cb, "read_ceiling", dict)
    monkeypatch.setattr(cb, "sha256_file", lambda p: "0")
    seen = {}
    monkeypatch.setattr(cb, "assemble", lambda rows, *a, **k: seen.update(k) or {})
    monkeypatch.setattr(cb, "write_report", lambda r, out: {"md": "m", "sha256": "s"})
    plan = {"set": "dev", "manifest_sha256": "x", "manifests": {}, "entries": entries}
    rc = cb.score(plan, tmp_path / "out", tmp_path / "off", {}, log_path=tmp_path / "log",
                  mutation_suite=False)  # fmt: skip
    assert rc == 0
    assert [f["slug"] for f in seen["failed"]] == ["bad"]
    assert "build exit 1" in seen["failed"][0]["reason"]
    assert list(seen["blocked"]) == ["summed"]


def test_a_resume_after_a_code_change_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(rep, "_git", lambda args, cwd: "abc" if args[0] != "status" else "")
    log, out = rep.LockedRunLog(tmp_path / "log.jsonl"), tmp_path / "out"
    cb.locked_start(_plan(), log, out)
    monkeypatch.setattr(cb, "code_fingerprint", lambda: "changed")
    with pytest.raises(cb.Refused):
        cb.locked_start(_plan(), log, out)


def _fake_chopt(folder, code):
    """A stand-in CHOpt that logs its arguments and exits `code`."""
    exe = folder / ("chopt.cmd" if os.name == "nt" else "chopt.sh")
    log = folder / "calls.txt"
    if os.name == "nt":
        exe.write_text(f'@echo off\necho %*>>"{log}"\necho no path 1>&2\nexit /b {code}\n')
    else:
        exe.write_text(f'#!/bin/sh\necho "$@" >>"{log}"\necho no path >&2\nexit {code}\n')
        exe.chmod(0o755)
    return exe, log


def _ac13(sp):
    return {p: {"errors": 0, "warnings": 0, "codes": {}, "sp_written": p in sp} for p in cb.PARTS}


def _t10(ac13):
    rows = [{"instrument": p, "arm": "summed", "ac13": c} for p, c in ac13.items()]
    return {r["instrument"]: r for r in cb.t10_ac13(rows)}


def test_no_chopt_path_reports_as_before(monkeypatch):
    monkeypatch.delenv("T2_CHOPT", raising=False)
    assert _args().chopt is None
    cb.check_options(_args())
    r = _t10(_ac13({"guitar"}))["guitar"]
    assert r["chopt"] == cb.CHOPT_STATUS
    assert r["ac13"] == "scan-chart part measured; CHOpt part not measured"


@pytest.mark.parametrize("how", ["flag", "env"])
def test_a_missing_chopt_path_is_refused_before_anything_is_written(
    tmp_path, monkeypatch, capsys, how
):
    monkeypatch.setattr(cb, "MANIFESTS_R13", _manifests(tmp_path / "sets", "locked", ["Songs/a"]))
    monkeypatch.setattr(cb, "ROWS", tmp_path / "rows")
    monkeypatch.setattr(cb.config, "data_root", lambda: tmp_path / "data")
    missing = str(tmp_path / "CHOpt.exe")
    monkeypatch.setenv("T2_CHOPT", missing if how == "env" else "")
    extra = ["--chopt", missing] if how == "flag" else []
    a = _args("--set", "locked", "--sets", str(tmp_path / "sets"), *extra, out=tmp_path / "out")
    with pytest.raises(cb.Refused, match="not a file"):
        cb._run(a, log_path=tmp_path / "log.jsonl")
    assert cb.run_cli(a) == 2 and "CHOpt.exe" in capsys.readouterr().out
    assert [p.name for p in tmp_path.iterdir()] == ["sets"]


def test_chopt_path_from_the_environment_is_passed_to_score(tmp_path, monkeypatch):
    exe, _ = _fake_chopt(tmp_path, 0)
    monkeypatch.setenv("T2_CHOPT", str(exe))
    monkeypatch.setattr(cb, "build_plan", lambda *a: {"entries": []})
    monkeypatch.setattr(cb, "refuse_locked_songs", lambda ids: None)
    seen = {}
    monkeypatch.setattr(cb, "score", lambda *a, **k: seen.update(k) or 0)
    a = _args(out=tmp_path / "out")
    a.phase = "score"
    assert cb._run(a, log_path=tmp_path / "log") == 0 and seen["chopt"] == exe.resolve()


def test_a_passing_chopt_is_found_on_parts_with_star_power(tmp_path):
    exe, log = _fake_chopt(tmp_path, 0)
    ac13 = _ac13({"guitar", "drums", "vocals"})
    cb.add_chopt(ac13, tmp_path / "notes.mid", cb.PARTS, exe)
    assert ac13["guitar"]["chopt"] == ac13["drums"]["chopt"] == "ok"
    assert ac13["bass"]["chopt"] == "no SP written"
    assert ac13["vocals"]["chopt"].startswith("not checked")
    assert len(log.read_text().splitlines()) == 2  # guitar and drums only
    t10 = _t10(ac13)
    assert t10["guitar"]["chopt"] == "found 1, failed 0, not checked 0 (of 1 with SP)"
    assert t10["guitar"]["ac13"].startswith("PASS")
    assert t10["bass"]["chopt"] == "no SP written" and "PASS" not in t10["bass"]["ac13"]
    assert "not measured" in t10["vocals"]["ac13"] and "no such instrument" in t10["vocals"]["ac13"]


def test_a_failing_chopt_fails_ac13_and_stays_failed(tmp_path):
    exe, _ = _fake_chopt(tmp_path, 1)
    ac13 = _ac13({"guitar"})
    cb.add_chopt(ac13, tmp_path / "notes.mid", ["guitar"], exe)
    assert ac13["guitar"]["chopt"] == "failed: no path"
    r = _t10({"guitar": ac13["guitar"]})["guitar"]
    assert r["chopt"] == "found 0, failed 1, not checked 0 (of 1 with SP)"
    assert r["ac13"] == "FAIL (CHOpt failed on 1/1 charts with SP)"
    report = {"T0": {}, "T1": [], "T1_envelope": [], "T2": [], "T10": [r]}
    cb.apply_failures(report, [{"arm": "summed", "parts": ["guitar"]}], {})
    assert r["ac13"].startswith("FAIL")


def test_the_build_does_not_run_chopt_itself(tmp_path, monkeypatch):
    seen = []

    class Builder:
        @staticmethod
        def main(argv):
            seen.append(os.environ.get("T2_CHOPT"))
            dest = Path(argv[1])
            dest.with_name(dest.name + ".build.json").write_text("{}")
            return 0

    monkeypatch.setattr(cb, "_script", lambda name: Builder)
    monkeypatch.setenv("T2_CHOPT", "x")
    cb.build_chart_folder(tmp_path / "run", tmp_path / "chart")
    assert seen == [None] and os.environ["T2_CHOPT"] == "x"
