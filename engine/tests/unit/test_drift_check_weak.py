"""R16b boss ruling: the 10 ms sparse drift threshold stays; parts with < 96 hits carry drift_check_weak."""

import numpy as np

from t2.bench import eval_report as rep
from t2.bench.offsets import OffsetRecord, judge
from t2.overrides import align
from t2.overrides.align import AlignResult

SR = align.SR


def bursts(times, dur, seed=0):
    rng = np.random.default_rng(seed)
    y = np.zeros(int((dur + 0.5) * SR))
    n = int(0.12 * SR)
    k = np.arange(n) / SR
    for t in times:
        i = round(t * SR)
        y[i : i + n] += (rng.standard_normal(n) * np.exp(-k / 0.03))[: len(y) - i]
    return y.astype(np.float32)


def _part(n):
    ref = np.cumsum(np.random.default_rng(11).uniform(0.2, 0.6, n))
    return align.estimate_offset(ref, bursts(ref + 0.01, ref[-1] + 1), max_lag_s=1.0)


def test_default_false_and_serialised():
    d = AlignResult(0.0, 0.0, 0.0, 0.0, 1.0, 0, 0, 0.0, 0.0, 0.0, 0).to_dict()
    assert d["drift_check_weak"] is False


def test_95_hits_flags_96_does_not():
    assert align.DENSE_HITS == 96
    r95, r96 = _part(95), _part(96)
    assert r95.n_ref == 95 and r95.drift_check_weak
    assert r95.to_dict()["drift_check_weak"] is True
    assert r96.n_ref == 96 and not r96.drift_check_weak


def test_judge_carries_the_flag_for_accepted_sparse_parts():
    ok, _, flags = judge(_part(95))
    assert ok and "drift_check_weak" in flags
    ok, _, flags = judge(_part(96))
    assert ok and "drift_check_weak" not in flags


def _row(song, flags):
    rec = OffsetRecord(a=0.0, source="drums_stems", flags=flags)
    return {"song": song, "instrument": "guitar", "arm": "summed", "offset": rec.to_dict()}


def test_report_lists_weak_parts_and_empty_list_when_none():
    prov = rep.provenance(set_name="dev", manifest_sha256=None, arms=["summed"], cache={"a": "c"})
    r = rep.build_report([_row("s0", []), _row("s1", [])], prov, [])
    assert r["drift_check_weak"] == []
    assert "## drift_check_weak" in rep.render_markdown(r)
    r = rep.build_report([_row("s0", []), _row("s1", ["drift_check_weak"])], prov, [])
    assert r["drift_check_weak"] == [{"song": "s1", "instrument": "guitar", "arm": "summed"}]
    assert "s1 / guitar" in rep.render_markdown(r).split("## drift_check_weak")[1]
