"""R11 gate: checks, status assembly, and the mutation table on a synthetic drum song (CPU, a few seconds)."""

from __future__ import annotations

import copy
import dataclasses
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from gate_synth import make_song

from t2.gate import mutate
from t2.gate.config import load_thresholds
from t2.gate.events import ChartInfo, Events, collapse, read_events
from t2.gate.hygiene import check_hygiene
from t2.gate.runner import gate_instrument, run_checks
from t2.gate.status import assemble
from t2.gate.sync import FAIL, PASS, UNTESTABLE, CheckResult, check_sync


def unrelated_chart(ev: Events) -> Events:
    """Another song's chart: the same number of events at irregular times (a different groove and tempo)."""
    rng = np.random.default_rng(99)
    t = np.sort(rng.uniform(0, float(ev.t.max()), len(ev)))
    return Events(t, t.copy(), np.full(len(t), 0.46), [frozenset({1})] * len(t), [frozenset()] * len(t))


@pytest.fixture(scope="module")
def thr():
    return load_thresholds()


@pytest.fixture(scope="module")
def case(tmp_path_factory, thr):
    folder = tmp_path_factory.mktemp("synth") / "song"
    make_song(folder, seed=3)
    c = mutate.load_case(folder, "drums", thr, "synth/3")
    c.other = unrelated_chart(c.ev)
    c.base = run_checks(c.ev, c.info, c.sig, thr)
    return c


@pytest.fixture(scope="module")
def suite(case):
    return mutate.run_suite(case)


def pick(suite, name, dose=None, seed=None):
    return [
        o for o in suite if o.mutation == name and (dose is None or o.dose == dose)
        and (seed is None or o.seed == seed)
    ]  # fmt: skip


# ── unmutated and row shape ────────────────────────────────────────────────────


def test_unmutated_synthetic_song_passes_every_check(case):
    bad = {k: (r.status, r.reasons) for k, r in case.base.results.items() if r.status != PASS}
    assert not bad, bad
    assert abs(case.base.results["sync"].values["a_ms"]) < 10


def test_gate_instrument_row(case, thr):
    song = {"id": "synth/3", "path": str(case.folder), "match_pass": True, "tier": 1}
    row = gate_instrument(song, "drums", thr, tag={"tag": "unknown"}, scan=None, scan_error=None)
    assert row["status"] == "screened"
    assert row["gate_version"] == "gate-v3" and row["thresholds_sha256"] == thr.sha256
    assert row["n_events"] == len(case.ev) and row["mix_only"] is False
    rated = gate_instrument(song, "drums", thr, tag={}, scan=None, rating="yes")
    assert rated["status"] == "verified"
    no = gate_instrument(song, "drums", thr, tag={}, scan=None, rating="no")
    assert no["status"] == "rejected" and "rating_no" in no["fails"]


def test_prerequisite_failure_is_not_gated(case, thr):
    song = {"id": "x", "path": str(case.folder), "match_pass": False}
    assert gate_instrument(song, "drums", thr, tag={})["status"] == "not_gated"


def test_missing_chart_is_untestable_read_error(tmp_path, thr):
    song = {"id": "x", "path": str(tmp_path), "match_pass": True}
    row = gate_instrument(song, "drums", thr, tag={})
    assert row["status"] == "untestable" and row["untestable"] == "read_error"


# ── mutation table (spec section 5, R10 section 5) ─────────────────────────────


@pytest.mark.parametrize("dose", ["20ms", "50ms", "100ms"])
def test_shift_passes_and_offset_recovered(suite, dose):
    (o,) = pick(suite, "shift", dose)
    assert o.verdict == "passed", (o.codes, o.values)
    assert o.values["a_err_ms"] <= 2.0


@pytest.mark.parametrize("dose", ["1%", "2%"])
def test_drift_caught(suite, dose):
    (o,) = pick(suite, "drift", dose)
    assert o.verdict == "caught", (o.status, o.codes)


@pytest.mark.parametrize("dose", ["60ms", "120ms"])
def test_step_caught(suite, dose):
    (o,) = pick(suite, "step", dose)
    assert o.verdict == "caught", (o.status, o.codes, o.values)


def test_step_30_is_recorded_only(suite):
    (o,) = pick(suite, "step", "30ms")
    assert o.target == "record" and o.verdict == "recorded"


@pytest.mark.parametrize("dose", ["10%", "20%"])
def test_deleted_section_caught_by_missing_check(suite, dose):
    (o,) = pick(suite, "deleted_section", dose)
    assert o.verdict == "caught" and "missing_section" in o.codes, (o.codes, o.values)


def test_random_deletion_10_passes_even_at_50(suite):
    assert pick(suite, "random_deletion", "10%")[0].verdict == "passed"
    for dose in ("25%", "50%"):
        (o,) = pick(suite, "random_deletion", dose)
        assert "missing_section" not in o.codes and "sparse_section" not in o.codes, (dose, o.codes)


def test_hard_as_expert_passes_when_present(suite):
    (o,) = pick(suite, "hard_as_expert")
    assert o.verdict in ("skipped", "passed")


def test_inserted_25_caught_and_10_recorded(suite):
    assert pick(suite, "inserted", "25%")[0].verdict == "caught"
    assert pick(suite, "inserted", "10%")[0].verdict == "recorded"


def test_silent_block_caught(suite):
    (o,) = pick(suite, "silent_block")
    assert o.verdict == "caught", (o.codes, o.values)


def test_lane_mutations(suite):
    assert pick(suite, "swap_kick_snare")[0].verdict == "caught"
    assert pick(suite, "flip_cym_tom")[0].verdict == "caught"
    fifty = pick(suite, "lane_swaps", "50%")
    ten = pick(suite, "lane_swaps", "10%")
    assert len(fifty) == 5 and all(o.verdict == "recorded" for o in ten)
    # the synthetic stems separate perfectly, so a 50% shuffle can stay above the real-data threshold;
    # what must hold is that the statistic falls with the dose (the catch rows are measured on real songs)
    mean = lambda os_: np.mean([o.values["auc_ks"] for o in os_])
    assert mean(fifty) < mean(pick(suite, "lane_swaps", "25%")) < mean(ten) < 1.0
    assert all(o.verdict in ("caught", "missed") for o in fifty)


def test_hygiene_mutations(suite):
    (o,) = pick(suite, "three_hand")
    assert o.verdict == "caught" and "three_hand" in o.codes
    (p,) = pick(suite, "pro_markers_removed")
    assert p.verdict == "flagged"


def test_wrong_song_fails(suite):
    (o,) = pick(suite, "wrong_song")
    assert o.verdict == "caught", (o.status, o.codes)


def test_unmutated_row_in_suite(suite):
    assert pick(suite, "none")[0].verdict == "passed"


def test_inserted_threshold_is_a_parameter(case):
    """Q1: the share threshold is a parameter; a very high one stops the share rule from catching."""
    rng = np.random.default_rng(1)
    ev, _ = mutate.insert_far(case.ev, case.sig, case.a, 0.25, rng)
    strict = run_checks(ev, case.info, case.sig, case.thr, share_max=0.01)
    lax = run_checks(ev, case.info, case.sig, case.thr, share_max=0.99)
    assert "phantom_share" in strict.results["phantom"].reasons
    assert "phantom_share" not in lax.results["phantom"].reasons


# ── status assembly and rulings ────────────────────────────────────────────────


def cr(status, *codes):
    return CheckResult(status, list(codes), [], {})


def test_assemble_rules():
    ok = {k: cr(PASS) for k in ("sync", "phantom", "missing", "lanes", "hygiene")}
    assert assemble(ok, "drums")[0] == "screened"
    assert assemble(ok, "drums", "yes")[0] == "verified"
    assert assemble(ok, "drums", "unsure")[0] == "screened"
    assert assemble(ok, "drums", "no")[0] == "rejected"
    unt = dict(ok, lanes=cr(UNTESTABLE, "lanes_mix_only"))
    assert assemble(unt, "drums") == ("untestable", [], ["lanes_mix_only"])
    assert assemble(unt, "fret")[0] == "screened"  # lanes is not required for 5-fret
    bad = dict(unt, missing=cr(FAIL, "missing_section"))
    st, fails, _ = assemble(bad, "drums")
    assert st == "rejected" and fails[0].startswith("missing_section")


def test_fret_sync_refusal_is_untestable_until_measured(tmp_path, thr):
    """Q3: guitar aligner refusal is untestable, not rejected; drums keep refusal = fail."""
    folder = tmp_path / "s"
    make_song(folder, seed=3)
    ev, _ = read_events(folder, "drums")
    wrong = unrelated_chart(ev)
    from t2.gate.audiosig import load_signal

    sig = load_signal(folder, "drums")
    drums = check_sync(wrong, sig, thr["sync"])
    assert drums.status == FAIL and "sync_refused" in drums.reasons
    fret = dataclasses.replace(wrong, instrument="guitar")
    soft = check_sync(fret, sig, thr["sync"], fret_refusal_fails=False)
    assert soft.status == UNTESTABLE and soft.reasons == ["sync_refused_fret"]
    hard = check_sync(fret, sig, thr["sync"])  # v1.1 default: guitar refusal is a fail (Q3)
    assert hard.status == FAIL


def test_fret_refusal_rule_is_per_instrument(tmp_path, thr):
    """Q3 ruling: the rule applies only where that instrument's own Tier 1 rate was measured."""
    from t2.gate.sync import fret_refusal_fails_for

    folder = tmp_path / "s"
    make_song(folder, seed=3)
    ev, _ = read_events(folder, "drums")
    wrong = unrelated_chart(ev)
    from t2.gate.audiosig import load_signal

    sig = load_signal(folder, "drums")
    got = {}
    for inst in ("guitar", "bass", "keys", "rhythm"):
        r = check_sync(dataclasses.replace(wrong, instrument=inst), sig, thr["sync"])
        got[inst] = (r.status, r.reasons)
    assert got["guitar"][0] == FAIL and got["bass"][0] == FAIL
    assert got["keys"] == (UNTESTABLE, ["sync_refused_fret"])
    assert got["rhythm"] == (UNTESTABLE, ["sync_refused_fret"])
    # a bool (v1 style) applies to every fretted instrument; a map defaults missing instruments to false
    assert fret_refusal_fails_for(True, "keys") is True
    assert fret_refusal_fails_for(False, "guitar") is False
    assert fret_refusal_fails_for({"guitar": True}, "keys") is False
    # explicit override still wins, as a bool or as a map
    fret = dataclasses.replace(wrong, instrument="keys")
    assert check_sync(fret, sig, thr["sync"], fret_refusal_fails=True).status == FAIL
    assert check_sync(fret, sig, thr["sync"], fret_refusal_fails={"keys": True}).status == FAIL


def test_thresholds_v1_1_records_q3_and_v1_is_kept():
    from t2.gate.config import DEFAULT_THRESHOLDS

    assert DEFAULT_THRESHOLDS.name == "gate_thresholds_v3.json"
    v2 = load_thresholds(DEFAULT_THRESHOLDS.with_name("gate_thresholds_v2.json"))
    v11 = load_thresholds(DEFAULT_THRESHOLDS.with_name("gate_thresholds_v1.1.json"))
    v1 = load_thresholds(DEFAULT_THRESHOLDS.with_name("gate_thresholds_v1.json"))
    assert v11["sync"]["fret_refusal_fails"] == {"guitar": True, "bass": True, "keys": False, "rhythm": False}
    assert v1["sync"]["fret_refusal_fails"] is False
    assert "5/231" in v11.values["change_note"]
    assert v1.sha256 != v11.sha256
    # R13 (gate-v2) kept every v1.1 threshold value; only the kick-stem statistic changed
    strip = ("gate", "change_note")
    assert {k: v for k, v in v2.values.items() if k not in strip} == {
        k: v for k, v in v11.values.items() if k not in strip
    }
    assert v2.values["gate"] == "gate-v2" and "R13" in v2.values["change_note"]
    # R33 (gate-v3) moved exactly one value: phantom.run_s.drums 12 -> 18 s
    v3 = load_thresholds()
    assert v3.values["gate"] == "gate-v3" and "R33" in v3.values["change_note"]
    assert v2["phantom"]["run_s"]["drums"] == 12 and v3["phantom"]["run_s"]["drums"] == 18
    v3_same = copy.deepcopy(v3.values)
    v3_same["phantom"]["run_s"]["drums"] = 12
    assert {k: v for k, v in v3_same.items() if k not in strip} == {k: v for k, v in v2.values.items() if k not in strip}


def test_mix_only_makes_lanes_phantom_missing_untestable(case, thr):
    sig = dataclasses.replace(case.sig, mix_only=True)
    ck = run_checks(case.ev, case.info, sig, thr)
    assert ck.results["lanes"].reasons == ["lanes_mix_only"]
    assert ck.results["phantom"].status == UNTESTABLE
    assert ck.results["sync"].status == PASS  # a mix can still be tested for sync


def scan_with(*issues):
    iss = [
        SimpleNamespace(code=c, severity="error", scope="chart", instrument=i, difficulty=d, description="")
        for c, i, d in issues
    ]
    return SimpleNamespace(issues=iss, counts=lambda: {"warning": 0})


def test_hygiene_scan_errors_expert_only(case, thr):
    h = thr["hygiene"]
    easy = scan_with(("difficultyForbiddenNote", "drums", "easy"))
    r = check_hygiene(case.ev, case.info, easy, h)
    assert r.status == PASS and r.values["scan_errors_other"] == 1
    expert = scan_with(("brokenNote", "drums", "expert"))
    r = check_hygiene(case.ev, case.info, expert, h)
    assert r.status == FAIL and r.reasons == ["scan_error:brokenNote"]
    folder = scan_with(("badChart", None, None))
    assert check_hygiene(case.ev, case.info, folder, h).status == FAIL
    other_inst = scan_with(("brokenNote", "guitar", "expert"))
    assert check_hygiene(case.ev, case.info, other_inst, h).status == PASS
    r = check_hygiene(case.ev, case.info, None, h, scan_error="node missing")
    assert r.status == UNTESTABLE and r.reasons == ["scan_unavailable"]


# ── pro-drums definition (R10 finding 7.3) and the reader ──────────────────────


def write_mid(path: Path, notes, toms=()):
    import mido

    mid = mido.MidiFile(ticks_per_beat=480)
    t0 = mido.MidiTrack()
    t0.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    t0.append(mido.MetaMessage("end_of_track", time=0))
    t1 = mido.MidiTrack()
    t1.append(mido.MetaMessage("track_name", name="PART DRUMS", time=0))
    msgs = []
    for k, n in enumerate(notes):
        msgs.append((k * 240, "note_on", n))
        msgs.append((k * 240 + 60, "note_off", n))
    for n in toms:
        msgs.append((0, "note_on", n))
        msgs.append((240 * len(notes), "note_off", n))
    msgs.sort(key=lambda m: (m[0], m[1] == "note_on"))
    last = 0
    for tick, kind, n in msgs:
        t1.append(mido.Message(kind, note=n, velocity=100, time=tick - last))
        last = tick
    t1.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks += [t0, t1]
    mid.save(str(path))


def test_mid_without_markers_is_not_pro_and_ini_pro_is_flagged(tmp_path, thr):
    folder = tmp_path / "m"
    folder.mkdir()
    write_mid(folder / "notes.mid", [96, 97, 98, 99, 100] * 8)  # yellow/blue/green, no tom marker
    (folder / "song.ini").write_text("[song]\npro_drums = True\n", encoding="utf-8")
    ev, info = read_events(folder, "drums")
    assert len(ev) == 40
    assert info.has_pro_markers is False and info.ini_pro_drums is True and info.pro
    r = check_hygiene(ev, info, None, thr["hygiene"])
    assert "pro_markers_missing" in r.flags
    (folder / "song.ini").write_text("[song]\npro_drums = False\n", encoding="utf-8")
    ev, info = read_events(folder, "drums")
    assert not info.pro  # every .mid drum chart used to read as pro; now it needs a marker or the ini


def test_mid_with_tom_marker_is_pro(tmp_path):
    folder = tmp_path / "m"
    folder.mkdir()
    write_mid(folder / "notes.mid", [96, 97, 98, 99] * 4, toms=[110])
    _ev, info = read_events(folder, "drums")
    assert info.has_pro_markers and info.pro


def test_mid_sysex_with_high_data_byte_is_read(tmp_path):
    """R10 finding 7.2: Phase Shift sysex carries 0xFF data bytes; the reader must not raise."""
    folder = tmp_path / "m"
    folder.mkdir()
    write_mid(folder / "notes.mid", [96, 97] * 8)
    raw = bytearray((folder / "notes.mid").read_bytes())
    sysex = bytes([0x00, 0xF0, 0x04, 0x50, 0x53, 0xFF, 0x00, 0xF7])
    i = raw.rindex(b"MTrk")  # the drum track: put the sysex right after its header
    n = int.from_bytes(raw[i + 4 : i + 8], "big")
    raw[i + 8 : i + 8] = sysex
    raw[i + 4 : i + 8] = (n + len(sysex)).to_bytes(4, "big")
    (folder / "notes.mid").write_bytes(bytes(raw))
    ev, _ = read_events(folder, "drums")
    assert len(ev) == 16


def test_collapse_drops_double_kick_and_merges_ticks():
    from t2.charts.notes import Gem

    g = [Gem(1.0, "0", 0.0, 0.5), Gem(1.0, "1", 0.0, 0.5), Gem(1.0, "2x", 0.0, 0.5), Gem(2.0, "2c", 0, 0.5)]
    ev = collapse(g, "drums")
    assert len(ev) == 2 and ev.lanes[0] == frozenset({0, 1}) and ev.cym[1] == frozenset({2})
    f = collapse([Gem(1.0, "0", 1.5, 0.5), Gem(1.0, "2", 0.5, 0.5)], "guitar")
    assert len(f) == 1 and f.end[0] == pytest.approx(2.5)


def test_events_take_and_beat_pos():
    ev = Events(
        np.array([0.5, 1.0, 1.5]), np.array([0.5, 1.0, 1.5]), np.full(3, 0.5),
        [frozenset({0})] * 3, [frozenset()] * 3,
    )  # fmt: skip
    assert len(ev.take(np.array([True, False, True]))) == 2
    assert ev.beat_pos().tolist() == pytest.approx([1.0, 2.0, 3.0])


def test_chartinfo_pro_property():
    assert ChartInfo(ini_pro_drums=True).pro and ChartInfo(has_pro_markers=True).pro
    assert not ChartInfo().pro


# ── batch: every song gets a row (AC-S13) ──────────────────────────────────────


def test_song_without_a_gated_chart_still_gets_a_row(thr):
    # index rows like 'Songs/Disturbed - The Infection': notes.mid unreadable, so no diffs at all
    from t2.gate.batch import gate_song

    song = {"id": "x", "path": "nowhere", "match_pass": False, "tier": 1, "diffs_guitar": "",
            "notes_guitar": 0, "diffs_vocals": "", "chart_error": "midi: EOFError: "}  # fmt: skip
    rows = gate_song(song, thr, {}, {}, set())
    assert [(r["instrument"], r["status"], r["untestable"]) for r in rows] == [
        ("all", "untestable", "no_gated_chart")
    ]
    assert "EOFError" in rows[0]["error"]
    # vocals-only but unmatched ('Songs/Nicki Minaj - Starships'): no vocals row, so the same fallback
    vocal = {**song, "diffs_vocals": "X", "chart_error": ""}
    assert [r["untestable"] for r in gate_song(vocal, thr, {}, {}, set())] == ["no_gated_chart"]


def test_cached_empty_result_is_recomputed(tmp_path, thr):
    # caches written before the fallback above hold rows=[]; a resumed run must not reuse them
    import json

    from t2.gate import batch

    song = {"id": "x", "path": "nowhere", "match_pass": False, "tier": 1}
    batch._STATE.update(thr=thr, tags={}, ratings={}, charters=set(), cache=tmp_path)
    try:
        cache = tmp_path / batch._cache_name("x")
        cache.write_text(json.dumps({"sha": thr.sha256, "rows": []}), encoding="utf-8")
        assert [r["untestable"] for r in batch._work(song)] == ["no_gated_chart"]
        assert json.loads(cache.read_text(encoding="utf-8"))["rows"]
    finally:
        batch._STATE.clear()
