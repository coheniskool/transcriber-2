"""R5: canon, stats, regression rule, baseline, offsets judgement, locked-run log, report, STRUM method."""

import json
from pathlib import Path

import numpy as np
import pytest

from t2.bench import eval_report as rep
from t2.bench import eval_stats as st
from t2.bench.canon import Gem, canonicalise, from_gems
from t2.bench.eval_v2 import pooled_f1, score_part, strum_method
from t2.bench.offsets import (
    OffsetCache,
    OffsetRecord,
    SignalSpec,
    cache_key,
    estimate_independent,
    headline_blocked,
    judge,
)
from t2.overrides.align import AlignResult
from t2.schema.events import DrumHit, Note, NoteFlag, Track


def _res(**kw):
    base = {
        "offset_s": 0.01, "xcorr_offset_s": 0.01, "method_gap_s": 0.001, "ncc": 0.6, "peak_ratio": 1.5, "n_ref": 200,
        "n_matched": 190, "match_rate": 0.95, "residual_median_s": 0.002, "residual_p90_s": 0.01,
        "n_audio_onsets": 300, "window_spread_s": 0.004, "ok": True,
    }  # fmt: skip
    base.update(kw)
    return AlignResult(**base)


def test_canon_drops_double_kick_collapses_prediction_duplicates_and_trims_sustains():
    t = Track(
        "drums",
        hits=[DrumHit(1.0, 0), DrumHit(1.0005, 0), DrumHit(2.0, 0, flags=(NoteFlag.DOUBLE_KICK,))],
    )
    c = canonicalise(t, side="prediction")
    assert [g.time for g in c.gems] == [1.0]
    assert c.dropped == {"double_kick": 1, "duplicates": 1}
    g = Track(
        "guitar",
        notes=[
            Note(1.0, 1.5, lane=0, tick=0),
            Note(1.52, 1.52, lane=1, tick=1),
            Note(2.0, 2.05, lane=2, tick=2),
        ],
    )
    n = canonicalise(g).notes
    assert n[0].offset == pytest.approx(1.48)  # 40 ms kept before the next onset
    assert n[2].offset == n[2].onset  # 50 ms is a tap


def test_timing_bias_sign_early_is_negative():
    g = [Gem(1 + i * 0.5, 0) for i in range(40)]
    res = score_part(
        from_gems("guitar", g), from_gems("guitar", [Gem(x.time - 0.02, 0) for x in g]), 0.0
    )
    assert res["timing"]["bias_ms"] == pytest.approx(-20)
    assert res["timing"]["median_abs_ms"] == pytest.approx(20)


def test_five_lane_drums_are_flagged_and_left_out_of_per_lane():
    g = [Gem(1 + i * 0.5, 5 if i % 2 else 1, None) for i in range(20)]
    ref = from_gems("drums", g, five_lane=True)
    res = score_part(ref, ref, 0.0)
    assert "five_lane_drums" in res["flags"] and "per_lane" not in res


def test_bootstrap_has_no_interval_below_eight_and_is_reproducible():
    assert st.bootstrap_mean([0.5] * 7)["lo"] is None
    v = list(np.linspace(0.4, 0.8, 12))
    a, b = st.bootstrap_mean(v), st.bootstrap_mean(v)
    assert a == b and a["lo"] < a["mean"] < a["hi"]


def test_regression_rule_classes():
    base = {f"s{i}": 0.80 for i in range(12)}
    worse = {k: v - 0.05 for k, v in base.items()}
    assert st.verdict(worse, base, noise_f=0.005, point=0.01)["verdict"] == "regression"
    assert st.verdict(base, base, noise_f=0.005, point=0.01)["verdict"] == "no change"
    better = {k: v + 0.05 for k, v in base.items()}
    assert st.verdict(better, base, noise_f=0.005, point=0.01)["verdict"] == "improvement"
    mixed = {k: v + (0.08 if i % 2 else -0.08) for i, (k, v) in enumerate(base.items())}
    assert st.verdict(mixed, base, noise_f=0.005, point=0.01)["verdict"] == "inconclusive"
    e0, e1 = {k: 10.0 for k in base}, {k: 15.0 for k in base}  # error metric: an increase is worse
    assert (
        st.verdict(e1, e0, noise_f=0.5, point=1.0, higher_is_better=False)["verdict"]
        == "regression"
    )
    tiny = {k: v - 0.004 for k, v in base.items()}  # consistent but under the 1-point minimum
    assert st.verdict(tiny, base, noise_f=0.0, point=0.01)["verdict"] != "regression"


def test_noise_floor_and_baseline_only_through_accept(tmp_path):
    runs = [0.80, 0.81, 0.79, 0.80, 0.80]
    assert st.noise_floor(runs)["F"] == pytest.approx(np.std(runs, ddof=1))
    p = tmp_path / "baseline.json"
    with pytest.raises(ValueError):
        st.write_baseline(
            p, {}, protocol="eval-v2", commit="x", provenance={}, accepted_by="", reason=""
        )
    st.accept_baseline(
        p, {"drums": {"onset_f1_50": {"a": 0.5}}}, protocol="eval-v2", commit="c", provenance={},
        who="aaron", reason="first",
    )  # fmt: skip
    b = st.load_baseline(p)
    assert b["accepted_by"] == "aaron" and b["scores"]["drums"]["onset_f1_50"] == {"a": 0.5}


def test_pooled_bootstrap_matches_pooled_counts():
    rows = [{"tp": 80, "fp": 20, "fn": 20}] * 10
    r = st.bootstrap_pooled(rows)
    assert r["f1"] == pytest.approx(0.8) and r["lo"] == pytest.approx(0.8) == r["hi"]
    assert pooled_f1(rows) == pytest.approx(0.8)


def test_judge_follows_the_r4_table():
    assert judge(_res())[:2] == (True, "aligned_within")
    ok, _, flags = judge(_res(peak_ratio=1.02))
    assert ok and "offset_ambiguous_accepted" in flags
    ok, rule, flags = judge(
        _res(drift_tested=False, drift_note="too few hits to test drift (10 < 16)", n_ref=10)
    )
    assert ok and rule == "drift_untested" and "drift_untested" in flags
    assert not judge(_res(residual_median_s=0.03))[0]
    assert not judge(_res(ok=False, reason="ambiguous between beat multiples"))[0]
    ok, _, flags = judge(_res(xcorr_offset_s=1.49))
    assert not ok and "align_edge" in flags
    assert "pm25_sensitive" in judge(_res(window_spread_s=0.015))[2]


def _sigs(tmp_path):
    f = tmp_path / "a.wav"
    f.write_bytes(b"x")
    return [
        SignalSpec("drums_stems", [1.0] * 10, [f]),
        SignalSpec("mix", [1.0] * 10, [f]),
        SignalSpec("non_drum:guitar", [1.0] * 10, [f], non_drum=True),
    ]


def test_estimate_independent_first_accepted_no_fitted_fallback(tmp_path):
    sigs = _sigs(tmp_path)
    results = {
        "drums_stems": _res(ok=False, reason="ambiguous between beat multiples"),
        "mix": _res(offset_s=0.012),
        "non_drum:guitar": _res(offset_s=0.03),
    }
    rec = estimate_independent(sigs, runner=lambda s: results[s.name])
    assert rec.a == 0.012 and rec.offset_signal == "mix" and rec.flags == []
    assert rec.reasons[0].startswith("drums_stems")
    results["mix"] = _res(ok=False, reason="no clear correlation peak")
    rec = estimate_independent(sigs, runner=lambda s: results[s.name])
    assert rec.a == 0.03 and "offset_non_drum" in rec.flags
    results["non_drum:guitar"] = _res(ok=False, reason="x")
    rec = estimate_independent(sigs, runner=lambda s: results[s.name])
    assert rec.a is None and not rec.available and len(rec.reasons) == 3


def test_signal_dependence_recorded_when_two_signals_accepted(tmp_path):
    sigs = _sigs(tmp_path)[:2]
    results = {"drums_stems": _res(offset_s=0.0032), "mix": _res(offset_s=0.0056)}
    rec = estimate_independent(sigs, runner=lambda s: results[s.name], record_alternates=True)
    assert rec.a == 0.0032 and rec.offset_signal == "drums_stems"
    assert rec.signal_dependence_s == pytest.approx(0.0024)


def test_offset_cache_roundtrip_and_headline_block(tmp_path):
    c = OffsetCache(tmp_path / "o.jsonl")
    k = cache_key("chart", ["a", "b"], "summed")
    assert c.get(k) is None
    c.put(k, OffsetRecord(a=0.004, source="drums_stems"))
    assert OffsetCache(tmp_path / "o.jsonl").get(k).a == 0.004
    assert k != cache_key("chart", ["a", "c"], "summed")
    assert headline_blocked(20, 3) and not headline_blocked(20, 2) and not headline_blocked(0, 0)


def test_locked_run_log_rules(tmp_path):
    log = rep.LockedRunLog(tmp_path / "l.jsonl")
    e = {
        "run_id": "r1", "purpose": "CP2 headline", "decision_rule": "AC9", "written_before_run": True,
        "milestone": "CP2", "benchmark": "charts", "manifest_sha256": "m",
    }  # fmt: skip
    with pytest.raises(ValueError):
        log.start({**e, "purpose": ""})
    with pytest.raises(ValueError):
        log.start({**e, "written_before_run": False})
    assert log.start(e)["prior_locked_runs_on_set"] == 0
    with pytest.raises(ValueError):
        log.start({**e, "run_id": "r2"})  # a second run needs a reason
    log.start(
        {**e, "run_id": "r2", "rerun_of": "r1", "rerun_reason": "offset blocked, fixed on dev"}
    )
    with pytest.raises(ValueError):
        log.start({**e, "run_id": "r3", "rerun_of": "r1", "rerun_reason": "again"})
    assert [x["run_id"] for x in log.entries()] == ["r1", "r2"]


def _row(song, inst, f1, tag="strum-holdout", arm="summed", offset=True):
    g = [Gem(1 + i * 0.4, i % 3) for i in range(30)]
    ref = from_gems("guitar", g)
    pred = from_gems("guitar", [Gem(x.time, x.lane) for x in g[: int(30 * f1)]])
    rec = OffsetRecord(a=0.0 if offset else None, source="drums_stems")
    return {
        "song": song, "instrument": inst, "arm": arm, "leakage_tag": tag,
        "artist_in_strum_train": False, "in_envelope": True, "offset": rec.to_dict(),
        "score": score_part(ref, pred, 0.0 if offset else None), "strum": strum_method(ref, pred),
    }  # fmt: skip


def test_report_tables_gates_and_strum_rows():
    rows = [_row(f"s{i}", "guitar", 0.5 + i * 0.04) for i in range(10)]
    rows += [_row("x", "guitar", 0.9, tag="in-strum-train")]
    prov = rep.provenance(
        set_name="dev", manifest_sha256=None, arms=["summed"], cache={"a": "cache"}
    )
    controls = [{"check": "c", "expected": "e", "got": "g", "pass": True}]
    r = rep.build_report(rows, prov, controls, strum_published={"guitar": 0.5})
    t1 = r["T1"][0]
    assert t1["instrument"] == "guitar" and t1["onset_f1_50"]["n"] == 11
    assert t1["onset_f1_50"]["lo"] is not None
    assert [x["set"] for x in r["T2"]] == ["holdout + unknown", "holdout only"]
    assert r["T2"][0]["n"] == 10  # in-strum-train is never used
    assert r["T2"][0]["pass"] in (True, False)
    assert "leakage screened by name" in r["footnotes"]["strum"]
    assert r["T0"]["valid"] and not r["T0"]["bench_fails"]
    md = rep.render_markdown(r)
    for h in ("## T1", "## T2", "## T3", "## T4", "## T5", "## T6", "## T9"):
        assert h in md


def test_unavailable_offset_is_listed_and_blocks_the_headline_over_ten_percent():
    rows = [_row(f"s{i}", "guitar", 0.8, offset=i > 2) for i in range(10)]
    t1 = rep.t1_headline(rows)[0]
    assert t1["no_offset"] == 3 and t1["blocked"]
    assert len(rep.t3_offsets(rows)) == 10


def test_regression_table_gates_only_drums_and_guitar():
    rows = [_row(f"s{i}", "guitar", 0.4) for i in range(10)]
    rows += [_row(f"s{i}", "bass", 0.4) for i in range(10)]
    good = [{**r, "score": _row(r["song"], r["instrument"], 0.9)["score"]} for r in rows]
    t7 = rep.t7_regression(rows, {"scores": rep.baseline_scores(good)})
    assert rep.bench_fails(t7)
    assert any(
        v["instrument"] == "bass" and v["verdict"] == "regression" and not v["gated"] for v in t7
    )


def test_strum_method_is_imported_from_vendor():
    rng = np.random.default_rng(3)
    g = [Gem(float(t), 0) for t in 1 + np.cumsum(rng.uniform(0.3, 0.9, 30))]
    m = strum_method(
        from_gems("guitar", g), from_gems("guitar", [Gem(x.time + 0.03, 0) for x in g])
    )
    assert (
        m["tp"] == 30 and m["fp"] == 0 and m["fn"] == 0
    )  # tolerance 100 ms: the offset search is a tie here
    assert "offset_s" in m
    assert strum_method(from_gems("guitar", g), from_gems("guitar", [])) is None


def test_missing_provenance_invalidates_a_locked_run():
    prov = rep.provenance(
        set_name="locked", manifest_sha256=None, arms=["summed"], cache={"a": "b"}
    )
    assert "manifest_sha256" in prov["missing_provenance"]
    assert not rep.build_report([], prov, [])["T0"]["valid"]
    assert json.dumps(prov, default=str)


def test_controls_pass_on_the_synthetic_chart_and_fail_on_a_delayed_mix():
    ctl = rep.run_controls()
    assert all(c["pass"] for c in ctl), ctl
    bad = rep.run_controls([{"mix": str(Path("m.flac")), "lag_samples": 219}])
    assert not all(c["pass"] for c in bad)
