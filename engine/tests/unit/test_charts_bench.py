"""T20b: the chart bench's sanity gates, AC9 verdicts, locked-run refusal and dev song selection."""

import argparse
import json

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


def test_locked_refuses_dev_options(tmp_path, capsys):
    import argparse

    ap = argparse.ArgumentParser()
    cb.register(ap.add_subparsers())
    a = ap.parse_args(["bench", "charts", "score", "--set", "locked", "--out", str(tmp_path),
                       "--shuffle", "uniform"])  # fmt: skip
    assert a.func(a) == 2 and "dev-only" in capsys.readouterr().out


def test_a_resume_after_a_code_change_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(rep, "_git", lambda args, cwd: "abc" if args[0] != "status" else "")
    log, out = rep.LockedRunLog(tmp_path / "log.jsonl"), tmp_path / "out"
    cb.locked_start(_plan(), log, out)
    monkeypatch.setattr(cb, "code_fingerprint", lambda: "changed")
    with pytest.raises(cb.Refused):
        cb.locked_start(_plan(), log, out)
