"""Mutation suite for the gate (SPEC-chart-gate.md section 5): damage a real chart, keep its real audio,
and see which check catches it. Targets: catch / pass / record / flag (and the Q1 / Q3 / Q4 rulings).

Every mutation is a pure function of the unmutated `Events` and a seeded generator; the checks then run on the
unchanged audio, so they see their real signal. Random mutations use seeds 20261201 + 0..4.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from t2.gate.audiosig import Signal
from t2.gate.config import Thresholds
from t2.gate.events import ChartInfo, Events, drum_classes, read_events
from t2.gate.lanes import LaneFeatures
from t2.gate.runner import Checks, run_checks
from t2.gate.sync import FAIL, PASS, UNTESTABLE, nearest_diff

SEED = 20261201
INSERT_MIN_GAP_S = 0.100


@dataclass
class Case:
    """One song and instrument with everything a mutation run needs, loaded once."""

    song_id: str
    instrument: str
    ev: Events
    info: ChartInfo
    sig: Signal
    thr: Thresholds
    folder: object = None
    base: Checks | None = None
    hard: Events | None = None
    other: Events | None = None  # another song's chart, for the wrong-song row
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)

    @property
    def a(self) -> float:
        return float(self.base.a) if self.base else 0.0


@dataclass
class Outcome:
    song_id: str
    instrument: str
    mutation: str
    dose: str
    seed: int
    target: str  # catch / pass / record / flag / n/a
    expect: str  # check family expected to react ("" when none)
    verdict: str  # caught / missed / untestable / passed / failed / recorded / flagged / skipped
    status: str
    codes: list[str]
    values: dict = field(default_factory=dict)


# ── Mutations (Events -> Events) ───────────────────────────────────────────────


def _rebuild(ev: Events, t, end, beat_s, lanes, cym) -> Events:
    order = np.argsort(t, kind="stable")
    return Events(
        np.asarray(t)[order], np.asarray(end)[order], np.asarray(beat_s)[order],
        [lanes[i] for i in order], [cym[i] for i in order], ev.instrument,
    )  # fmt: skip


def shift(ev: Events, d: float) -> Events:
    return ev.with_times(ev.t + d, ev.end + d)


def drift(ev: Events, r: float) -> Events:
    return dataclasses.replace(ev, t=ev.t * (1 + r), end=ev.end * (1 + r), beat_s=ev.beat_s * (1 + r))


def step(ev: Events, rng: np.random.Generator, d: float) -> Events:
    t0 = rng.uniform(0.3, 0.7) * float(ev.t.max())
    m = ev.t >= t0
    return dataclasses.replace(ev, t=np.where(m, ev.t + d, ev.t), end=np.where(m, ev.end + d, ev.end))


def delete_section(ev: Events, sig: Signal, a: float, frac: float, rng, th: dict) -> Events | None:
    """Delete a contiguous stretch of `frac` of the duration where the stem is active."""
    dur = float(ev.t.max() - ev.t.min())
    span = frac * dur
    act = sig.active(th["floor_db"])
    for _ in range(200):
        s0 = rng.uniform(float(ev.t.min()), float(ev.t.max()) - span)
        i0, i1 = int((s0 + a) / 0.1), int((s0 + span + a) / 0.1)
        if i1 <= len(act) and act[i0:i1].mean() > 0.8 and ((ev.t >= s0) & (ev.t < s0 + span)).mean() > 0.8 * frac:
            return ev.take((ev.t < s0) | (ev.t >= s0 + span))
    return None


def random_delete(ev: Events, rng, frac: float) -> Events:
    return ev.take(rng.random(len(ev)) >= frac)


def insert_far(ev: Events, sig: Signal, a: float, frac: float, rng) -> tuple[Events, np.ndarray]:
    """Insert `frac` x len(ev) notes at random times, each over 100 ms from any aligner onset."""
    n_add = int(frac * len(ev))
    cand = rng.uniform(float(ev.t.min()), float(ev.t.max()), n_add * 30)
    cand = cand[np.abs(nearest_diff(cand + a, sig.onsets)) > INSERT_MIN_GAP_S][:n_add]
    return _add(ev, cand, rng), cand


def _add(ev: Events, times: np.ndarray, rng) -> Events:
    n = len(times)
    if ev.kind == "drums":
        new = [frozenset({int(rng.choice([0, 1, 2]))}) for _ in range(n)]
    else:
        new = [frozenset({int(rng.integers(0, 5))}) for _ in range(n)]
    beat = np.interp(times, ev.t, ev.beat_s)
    return _rebuild(
        ev, np.concatenate([ev.t, times]), np.concatenate([ev.end, times]),
        np.concatenate([ev.beat_s, beat]), ev.lanes + new, ev.cym + [frozenset()] * n,
    )  # fmt: skip


def silent_block(ev: Events, sig: Signal, a: float, rng) -> Events | None:
    """A 10 s block of notes (one per 0.25 s) over a stretch of at least 10 s quiet by 40 dB."""
    quiet = sig.rms < sig.loud * 10 ** (-40 / 20)
    run = 0
    for i, q in enumerate(quiet):
        run = run + 1 if q else 0
        if run >= 100:
            start = (i - 99) * 0.1 - a
            if start > 0:
                return _add(ev, np.arange(start, start + 10, 0.25), rng)
            run = 0
    return None


def swap_kick_snare(ev: Events) -> Events:
    sw = {0: 1, 1: 0}
    return ev.with_lanes([frozenset(sw.get(x, x) for x in ls) for ls in ev.lanes], ev.cym)


def flip_cym_tom(ev: Events) -> Events:
    lanes, cym = [], []
    for ls, cs in zip(ev.lanes, ev.cym, strict=True):
        c2 = frozenset(x for x in ls if x in (2, 3, 4) and x not in cs)
        lanes.append(ls)
        cym.append(c2)
    return ev.with_lanes(lanes, cym)


def random_lane_swaps(ev: Events, frac: float, seed: int) -> Events:
    g = np.random.default_rng(SEED + seed)
    lanes, cym = [], []
    for ls, cs in zip(ev.lanes, ev.cym, strict=True):
        nl = set()
        for x in ls:
            if g.random() < frac:
                x = int(g.choice([o for o in range(5) if o != x]))
            nl.add(x)
        lanes.append(frozenset(nl))
        cym.append(frozenset(cs & nl))
    return ev.with_lanes(lanes, cym)


def three_hand(ev: Events, rng, n: int = 5) -> Events:
    idx = rng.choice(len(ev), size=min(n, len(ev)), replace=False)
    lanes = list(ev.lanes)
    cym = list(ev.cym)
    for i in idx:
        lanes[i] = frozenset({1, 2, 3})
        cym[i] = frozenset()
    return ev.with_lanes(lanes, cym)


def mirror_frets(ev: Events) -> Events:
    mp = {0: 4, 4: 0, 1: 3, 3: 1}
    return ev.with_lanes([frozenset(mp.get(x, x) for x in ls) for ls in ev.lanes], ev.cym)


# ── Running ────────────────────────────────────────────────────────────────────

TIME_MOVING = {"shift", "drift", "step", "wrong_song"}
CHECK_OF = {"sync": "sync", "phantom": "phantom", "missing": "missing", "lanes": "lanes", "hygiene": "hygiene"}


def _summary(ck: Checks) -> tuple[str, list[str], dict]:
    codes = [c for r in ck.results.values() if r.status == FAIL for c in r.reasons]
    unt = [c for r in ck.results.values() if r.status == UNTESTABLE for c in r.reasons]
    status = "rejected" if codes else ("untestable" if unt else "screened")
    vals: dict = {}
    for r in ck.results.values():
        vals.update({k: v for k, v in r.values.items() if v is not None})
    flags = [f for r in ck.results.values() for f in r.flags]
    vals["flags"] = ";".join(flags)
    vals["untestable_codes"] = ";".join(unt)
    return status, codes, vals


def judge(target: str, expect: str, ck: Checks) -> str:
    fam = ck.results.get(expect)
    any_fail = any(r.status == FAIL for r in ck.results.values())
    if target == "catch":
        if fam is not None and fam.status == FAIL:
            return "caught"
        return "untestable" if fam is not None and fam.status == UNTESTABLE else "missed"
    if target == "pass":
        return "failed" if any_fail else "passed"
    if target == "flag":
        return "flagged" if fam is not None and expect in ck.results and fam.flags else "missed"
    return "recorded"


def run_one(
    case: Case, name: str, dose: str, seed: int, target: str, expect: str, ev: Events | None,
    *, info: ChartInfo | None = None, lane_feats: LaneFeatures | None = None, share_max=None,
    flag: str = "",
) -> Outcome:
    if ev is None:
        return Outcome(case.song_id, case.instrument, name, dose, seed, target, expect, "skipped", "", [])
    # Mutations that do not move notes in time keep the song's offset (R10 probe did the same): they test
    # the check under test, not whether the aligner still accepts the damaged chart.
    known = name not in TIME_MOVING
    ck = run_checks(
        ev, info or case.info, case.sig, case.thr, lane_feats=lane_feats, share_max=share_max,
        a_override=case.a if known else None,
    )  # fmt: skip
    status, codes, vals = _summary(ck)
    verdict = judge(target, expect, ck)
    if target == "flag":
        verdict = "flagged" if flag in vals["flags"].split(";") else "missed"
    return Outcome(case.song_id, case.instrument, name, dose, seed, target, expect, verdict, status, codes, vals)


def qualifies_cym_tom(case: Case, base_vals: dict) -> bool:
    """Q4: the flip must be caught only on a pro song with >= 20 C and >= 20 T events whose low band is informative."""
    cl = drum_classes(case.ev)
    unin = abs((base_vals.get("auc_ks") or 0.5) - 0.5) < case.thr["lanes"]["uninformative"]
    return bool(case.info.pro and cl["C"].sum() >= 20 and cl["T"].sum() >= 20 and not unin)


def run_suite(case: Case, *, share_max: float | None = None, log: Callable[[str], None] | None = None) -> list[Outcome]:
    """The whole section-5 table for one case."""
    say = log or (lambda s: None)
    thr = case.thr
    out: list[Outcome] = []
    rng = np.random.default_rng(SEED)
    ev, sig, a = case.ev, case.sig, case.a
    drums = ev.kind == "drums"
    fret = not drums
    base = case.base or run_checks(ev, case.info, sig, thr, share_max=share_max)
    case.base = base
    a = base.a
    feats = base.lane_feats
    _s, _c, base_vals = _summary(base)

    def add(name, dose, seed, target, expect, mev, **kw):
        say(f"{case.song_id} {name} {dose} s{seed}")
        out.append(run_one(case, name, dose, seed, target, expect, mev, share_max=share_max, **kw))

    out.append(
        Outcome(case.song_id, case.instrument, "none", "", 0, "pass", "",
                "failed" if _c else "passed", _s, _c, base_vals)
    )  # fmt: skip
    for d in (0.020, 0.050, 0.100):
        add("shift", f"{d*1000:g}ms", 0, "pass", "sync", shift(ev, d), lane_feats=None)
        o = out[-1]
        res_a = o.values.get("a_ms")
        if res_a is not None:
            err = abs(float(res_a) - (a * 1000 - d * 1000))
            o.values["a_err_ms"] = round(err, 2)
            if o.verdict == "passed" and err > 2.0:
                o.verdict = "failed"
    for r in (0.0025, 0.005, 0.01, 0.02):
        add("drift", f"{r*100:g}%", 0, "catch" if r >= 0.01 else "record", "sync", drift(ev, r))
    for d in (0.030, 0.060, 0.120):
        add("step", f"{d*1000:g}ms", 0, "catch" if d >= 0.060 else "record", "sync", step(ev, rng, d))
    for f in (0.10, 0.20):
        add("deleted_section", f"{f:.0%}", 0, "catch", "missing", delete_section(ev, sig, a, f, rng, thr["missing"]))
    for f, tg in ((0.10, "pass"), (0.25, "record"), (0.50, "record")):
        add("random_deletion", f"{f:.0%}", 0, tg, "missing", random_delete(ev, rng, f))
    if case.hard is not None and len(case.hard):
        add("hard_as_expert", "", 0, "pass", "missing", case.hard)
    else:
        add("hard_as_expert", "", 0, "pass", "missing", None)
    for f, tg in ((0.10, "record"), (0.25, "catch")):
        mev, _cand = insert_far(ev, sig, a, f, rng)
        add("inserted", f"{f:.0%}", 0, tg, "phantom", mev)
    add("silent_block", "10s", 0, "catch", "phantom", silent_block(ev, sig, a, rng))
    if drums:
        add("swap_kick_snare", "", 0, "catch", "lanes", swap_kick_snare(ev), lane_feats=feats)
        add("flip_cym_tom", "", 0, "catch" if qualifies_cym_tom(case, base_vals) else "record", "lanes",
            flip_cym_tom(ev) if case.info.pro else None, lane_feats=feats)  # fmt: skip
        for f, tg in ((0.10, "record"), (0.25, "record"), (0.50, "catch")):
            for sd in case.seeds:
                add("lane_swaps", f"{f:.0%}", sd, tg, "lanes", random_lane_swaps(ev, f, sd), lane_feats=feats)
        add("three_hand", "5", 0, "catch", "hygiene", three_hand(ev, rng))
        nomark = dataclasses.replace(case.info, has_pro_markers=False, ini_pro_drums=True)
        add("pro_markers_removed", "", 0, "flag", "hygiene", ev.with_lanes(ev.lanes, [frozenset()] * len(ev)),
            info=nomark, lane_feats=feats, flag="pro_markers_missing")  # fmt: skip
    if fret:
        add("mirrored_frets", "", 0, "record", "", mirror_frets(ev))
    add("wrong_song", "", 0, "catch", "sync", case.other)
    return out


def diagnose_insertion(case: Case, frac: float = 0.25, seed_offset: int = 0) -> dict:
    """Why an inserted-notes run was or was not caught: how many inserted notes carry real evidence."""
    from t2.gate.phantom import evidence_track, note_evidence
    from t2.overrides import align

    rng = np.random.default_rng(SEED + seed_offset)
    ev, sig, a = case.ev, case.sig, case.a
    mev, cand = insert_far(ev, sig, a, frac, rng)
    mx = evidence_track(sig, case.thr["phantom"]["nbr_s"])
    half = int(case.thr["phantom"]["win_s"] / 2 / align.FRAME_S)
    at = cand + a
    e = note_evidence(mx, at)
    fi = np.clip(np.round(at / align.FRAME_S).astype(int), 0, len(mx) - 1)
    q25 = np.array([np.percentile(mx[max(0, i - half) : i + half], 25) for i in fi])
    carrying = e > q25
    real_e = note_evidence(mx, ev.t + a)
    d_on = np.abs(nearest_diff(at, sig.onsets))
    # local onset density within +-1 s of each inserted note vs the song's median density
    dens = np.array([((sig.onsets > t - 1) & (sig.onsets < t + 1)).sum() / 2.0 for t in at])
    song_dens = len(sig.onsets) / max(sig.duration, 1.0)
    return {
        "n_inserted": int(len(cand)),
        "placed_share": round(len(cand) / max(1, int(frac * len(ev))), 3),
        "carrying_share": round(float(carrying.mean()), 3) if len(cand) else None,
        "median_dist_to_onset_ms": round(float(np.median(d_on)) * 1000, 0) if len(cand) else None,
        "carrying_within_200ms": round(float((d_on[carrying] < 0.2).mean()), 3) if carrying.any() else None,
        "local_onset_density_ratio": round(float(np.median(dens) / max(song_dens, 1e-6)), 2),
        "carrying_e_vs_real_median": round(float(np.median(e[carrying]) / max(np.median(real_e), 1e-9)), 3)
        if carrying.any() else None,
        "onsets_per_s_song": round(song_dens, 2),
    }


def load_case(folder, instrument, thr: Thresholds, song_id: str, sig: Signal | None = None) -> Case:
    from t2.gate.audiosig import load_signal

    ev, info = read_events(folder, instrument)
    sig = sig or load_signal(folder, instrument)
    case = Case(song_id, instrument, ev, info, sig, thr, folder=folder)
    try:
        h, _ = read_events(folder, instrument, "H")
        case.hard = h
    except Exception:  # noqa: BLE001
        case.hard = None
    return case
