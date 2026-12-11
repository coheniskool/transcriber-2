"""R13 calibration: re-applied thresholds must agree with the checks, and the fit / test rules of SPEC 6.5-6.6."""

from __future__ import annotations

import pytest
from gate_synth import make_song

from t2.gate import calibrate as cal
from t2.gate import mutate
from t2.gate.config import load_thresholds
from t2.gate.runner import run_checks
from t2.gate.status import assemble


@pytest.fixture(scope="module")
def thr():
    return load_thresholds()


@pytest.fixture(scope="module")
def case(tmp_path_factory, thr):
    folder = tmp_path_factory.mktemp("synth") / "song"
    make_song(folder, seed=3)
    c = mutate.load_case(folder, "drums", thr, "synth/3")
    c.base = run_checks(c.ev, c.info, c.sig, thr)
    return c


def _extreme(thr, low: bool):
    out = thr
    for p in cal.DRUM_PARAMS:
        strict = min(p.grid) if p.lenient_up else max(p.grid)
        loose = max(p.grid) if p.lenient_up else min(p.grid)
        out = cal.with_value(out, p, strict if low else loose)
    return out


def _variants(case):
    import numpy as np

    rng = np.random.default_rng(mutate.SEED)
    a = case.base.a
    return {
        "none": case.ev,
        "deleted20": mutate.delete_section(case.ev, case.sig, a, 0.20, rng, case.thr["missing"]),
        "inserted25": mutate.insert_far(case.ev, case.sig, a, 0.25, rng)[0],
        "swap": mutate.swap_kick_snare(case.ev),
        "lanes50": mutate.random_lane_swaps(case.ev, 0.5, 0),
        "step120": mutate.step(case.ev, rng, 0.120),
        "drift1": mutate.drift(case.ev, 0.01),
    }


@pytest.mark.parametrize("which", ["default", "strict", "loose"])
def test_rederive_matches_the_checks(case, thr, which):
    """Codes from stored values under moved thresholds == codes from re-running the checks."""
    t = {"default": thr, "strict": _extreme(thr, True), "loose": _extreme(thr, False)}[which]
    for name, ev in _variants(case).items():
        assert ev is not None, name
        ck = run_checks(ev, case.info, case.sig, t)
        want_status, want_fails, want_unt = assemble(ck.results, "drums")
        # values measured once under the DEFAULT thresholds, re-judged under t
        codes0, unt0, vals0 = cal.full_values(run_checks(ev, case.info, case.sig, thr))
        st, fails, unt = cal.rederive(vals0, codes0, unt0, t, "drums")
        assert st == want_status, (name, which, fails, want_fails)
        assert sorted(cal.base_code(c) for c in fails) == sorted(
            cal.base_code(c) for c in want_fails
        ), name
        assert sorted(cal.base_code(c) for c in unt) == sorted(
            cal.base_code(c) for c in want_unt
        ), name


def test_rederive_keeps_fixed_codes_and_rating(thr):
    st, fails, _ = cal.rederive({"n_ok": 10, "offset_ok": True}, ["three_hand"], [], thr, "drums")
    assert st == "rejected" and fails == ["three_hand"]
    st, fails, _ = cal.rederive({"n_ok": 10, "offset_ok": True}, [], [], thr, "drums", rating="no")
    assert st == "rejected" and fails == ["rating_no"]
    assert (
        cal.rederive({"n_ok": 10, "offset_ok": True}, [], [], thr, "drums", rating="yes")[0]
        == "verified"
    )
    # an unaccepted offset turns a phantom fail into untestable
    v = {"offset_ok": False, "P": 0.5, "phantom_run": 0, "silent_run": 0}
    st, fails, unt = cal.rederive(v, [], ["sync_ambiguous"], thr, "drums")
    assert st == "untestable" and not fails and "phantom_share:offset_unaccepted" in unt


def test_kick_stem_is_not_the_sparse_snare_stem():
    """gate-v2: a snare stem that is silent most of the time must not win the lowest-centroid vote."""
    import numpy as np

    from t2.gate.audiosig import SR
    from t2.gate.lanes import active_centroid

    rng = np.random.default_rng(0)
    n = SR * 20
    t = np.arange(int(0.2 * SR)) / SR
    kick, snare = np.zeros(n), np.zeros(n)
    for s in np.arange(0, 20, 0.5):  # kick every half second: 60 Hz thump
        i = int(s * SR)
        kick[i : i + len(t)] += np.sin(2 * np.pi * 60 * t) * np.exp(-t / 0.08)
    for s in np.arange(0.25, 20, 4.0):  # snare rarely: noise burst, silent > 95 % of the time
        i = int(s * SR)
        snare[i : i + len(t)] += rng.standard_normal(len(t)) * np.exp(-t / 0.03)
    kick += 1e-4 * rng.standard_normal(
        n
    )  # a little bleed so the kick stem is never digital silence
    assert active_centroid(kick) < active_centroid(snare)


# ── fit and test rules on hand-made values ────────────────────────────────────────────────────


def _vals(**kw):
    v = {"offset_ok": True, "n_ok": 12, "dev_run": 0, "n_dev": 0, "drift_total": 5.0, "refused_share": 0.0,
         "P": 0.0, "phantom_run": 0.0, "silent_run": 0.0, "U": 1.0, "sparse_run": 0.0,
         "n_K": 200, "n_S": 200, "n_C": 0, "n_T": 0, "auc_ks": 0.99, "auc_ct": None, "c_ks": None}  # fmt: skip
    v.update(kw)
    return v


def _rated(code, kind="real", damage="", half="A", trust="yes", items=5, **vals):
    rc = cal.Rated(code, f"Songs/{code}", kind, damage, half, 1, False, trust,
                   {k: items for k in ("sync", "completeness", "kit_mapping", "pattern_feel", "playability")})  # fmt: skip
    rc.values = _vals(**vals)
    return rc


PH = next(p for p in cal.DRUM_PARAMS if p.name == "phantom_share")
UN = next(p for p in cal.DRUM_PARAMS if p.name == "uncharted_s")


def test_fit_keeps_start_when_no_trusted_chart_is_rejected(thr):
    half = [_rated("R1"), _rated("R2", P=0.01)]
    r = cal.fit_param(PH, half, [], thr)
    assert r.chosen == 0.06 and r.lenient == 0.10 and not r.trusted_rejected[0.06]


def test_fit_moves_least_far_to_keep_a_trusted_chart(thr):
    half = [_rated("R1", P=0.065), _rated("R2")]
    r = cal.fit_param(PH, half, [], thr)
    assert r.chosen == 0.07  # 0.07 is the nearest value that passes R1 (P >= limit fails)
    assert r.trusted_rejected[0.06] == ["R1"]


def test_fit_must_still_reject_the_damaged_chart(thr):
    half = [_rated("R1", U=9.5), _rated("D1", kind="damaged", damage="delete_15pct", U=10.5)]
    r = cal.fit_param(UN, half, [], thr)
    assert r.chosen == 10  # passes R1 (9.5 < 10) and still fails the deletion (10.5 >= 10)
    half = [_rated("D1", kind="damaged", damage="delete_15pct", U=5.0)]
    r = cal.fit_param(UN, half, [], thr)
    assert r.conflict and r.chosen == r.start


def test_fit_respects_mutation_catches(thr):
    must = {"song_id": "m1", "mutation": "deleted_section", "dose": "10%", "seed": 0, "target": "catch",
            "expect": "missing", "verdict": "caught", "codes": ["missing_section"], "values": _vals(U=9.0)}  # fmt: skip
    half = [_rated("R1", U=9.5)]
    r = cal.fit_param(UN, half, [must], thr)
    assert 10 not in r.feasible and r.chosen == 8  # freeing R1 would lose the caught deletion


def test_confusion_and_decision_rule(thr):
    half = [_rated("R1", half="B"), _rated("R2", half="B", U=20.0),
            _rated("D1", kind="damaged", damage="drift_1pct", half="B", drift_total=80.0)]  # fmt: skip
    tab = cal.confusion(half, thr)
    assert tab["overall"] == {"pass|yes": 1, "fail|yes": 1}
    assert tab["rule"] == {"all_damaged_rejected": True, "trusted_real_rejected": 1, "pass": True}
    assert tab["by_family"]["missing"] == {"pass|yes": 1, "fail|yes": 1}
    half.append(_rated("R3", half="B", P=0.5))
    assert cal.confusion(half, thr)["rule"]["pass"] is False


def test_load_rated_folds_the_repeat(tmp_path):
    (tmp_path / "plays.csv").write_text(
        "code,kind,id,damage,repeat_of,tier,five_lane\n"
        "R01,real,Songs/a,,,2,0\nR02,damaged,Songs/b,drift_1pct,,1,1\nR03,repeat,Songs/a,,R01,2,0\n",
        encoding="utf-8")  # fmt: skip
    head = "code,sync,completeness,kit_mapping,pattern_feel,playability,trust\n"
    (tmp_path / "r.csv").write_text(
        head + "R01,5,5,5,5,5,yes\nR02,5,4,5,5,5,yes\nR03,5,5,5,5,5,yes\n", encoding="utf-8"
    )
    (tmp_path / "s.csv").write_text("code,half\nR01,A\nR02,B\nR03,A\n", encoding="utf-8")
    got = cal.load_rated(tmp_path / "plays.csv", tmp_path / "r.csv", tmp_path / "s.csv")
    assert [g.code for g in got] == ["R01", "R02"]
    assert got[0].plays == ("R01", "R03") and got[1].five_lane and got[1].half == "B"
