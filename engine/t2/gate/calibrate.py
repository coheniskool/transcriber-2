"""R13: calibrate gate thresholds on rating half A, test them on half B (SPEC-chart-gate.md section 6).

Three parts, all CPU:

1. `gate_rated` runs the gate on the rated charts (real charts from the library, damaged charts from the
   rating folder Aaron played) and keeps every measured value, not only the CSV columns, so a threshold can
   be moved without re-reading the audio.
2. `rederive` re-applies the threshold comparisons of checks 2 to 5 to those stored values. It must give the
   same codes as the checks themselves; `tests/unit/test_gate_calibrate.py` holds it to that on a real
   synthetic run at default and moved thresholds.
3. `fit` picks one value per tunable threshold on one half (section 6.5) under the mutation constraints
   (R11's `mutation.jsonl`), and `confusion` scores the frozen thresholds on the other half (section 6.6).

The rater sampled the songs instead of playing them through (`ratings/r12/r12-rating-method-note.md`), so
"trust yes" is weak evidence. A real trusted chart the gate rejects is listed for a full play, not counted
as a gate error until that play is done.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from t2.gate.config import Thresholds
from t2.gate.status import REQUIRED

# ── Tunable thresholds (R10 section 2: "calibrate (R13)" values and their ranges) ──────────────────


@dataclass(frozen=True)
class Param:
    """One tunable threshold: where it lives, the grid R10 allows, and which way is lenient."""

    name: str
    section: str
    key: str
    sub: str | None  # "drums" / "fret" for per-kind tables
    grid: tuple[float, ...]
    lenient_up: bool  # True: a larger value rejects fewer charts
    family: str  # check family it belongs to
    codes: tuple[str, ...]  # fail codes it drives


def _rng(lo: float, hi: float, step: float) -> tuple[float, ...]:
    n = round((hi - lo) / step)
    return tuple(round(lo + i * step, 4) for i in range(n + 1))


#: Drums only: the ratings are drums only (SPEC Q5), so fret thresholds are not calibrated here.
#: Fixed and not swept: D (`dev_ms`, needs the window offsets, not stored), `dev_count` (no range in R10),
#: `piece_contrast` (not monotone in leniency: it decides which rule judges kick/snare).
DRUM_PARAMS: tuple[Param, ...] = (
    Param("dev_run", "sync", "dev_run", None, (2, 3), True, "sync", ("drift_jump",)),
    Param("drift_total_ms", "sync", "drift_total_ms", None, _rng(30, 60, 5), True, "sync", ("drift_slope",)),
    Param("refused_share", "sync", "refused_share", None, _rng(0.15, 0.40, 0.05), True, "sync", ("window_refusals",)),
    Param("phantom_share", "phantom", "share_max", "drums", _rng(0.04, 0.10, 0.01), True, "phantom", ("phantom_share",)),
    Param("phantom_run_s", "phantom", "run_s", "drums", _rng(10, 30, 2), True, "phantom", ("phantom_run",)),
    Param("silent_run_s", "phantom", "silent_run_s", None, _rng(3, 10, 1), True, "phantom", ("notes_over_silence",)),
    Param("uncharted_s", "missing", "uncharted_s", "drums", _rng(6, 12, 1), True, "missing", ("missing_section",)),
    Param("sparse_run_s", "missing", "sparse_run_s", "drums", _rng(16, 40, 4), True, "missing", ("sparse_section",)),
    Param("auc_ks_min", "lanes", "auc_ks_min", None, _rng(0.65, 0.85, 0.05), False, "lanes", ("lanes_kick_snare",)),
    Param("auc_ct_min", "lanes", "auc_ct_min", None, _rng(0.25, 0.45, 0.05), False, "lanes", ("lanes_cym_tom",)),
)  # fmt: skip

#: damage kind -> check family that must catch it (SPEC 6.5 / R10 section 6)
DAMAGE_FAMILY = {"drift_1pct": "sync", "delete_15pct": "missing", "swap_kick_snare": "lanes"}

FAMILY_OF_CODE = {
    "sync_refused": "sync", "drift_jump": "sync", "drift_slope": "sync", "window_refusals": "sync",
    "phantom_share": "phantom", "phantom_run": "phantom", "notes_over_silence": "phantom",
    "missing_section": "missing", "sparse_section": "missing",
    "lanes_kick_snare": "lanes", "lanes_cym_tom": "lanes", "three_hand": "hygiene",
}  # fmt: skip


def get(thr: Thresholds, p: Param):
    v = thr[p.section][p.key]
    return v[p.sub] if p.sub else v


def with_value(thr: Thresholds, p: Param, value) -> Thresholds:
    cur = thr[p.section][p.key]
    if p.sub:
        cur = {**cur, p.sub: value}
        return thr.with_override(p.section, p.key, cur)
    return thr.with_override(p.section, p.key, value)


def base_code(code: str) -> str:
    return code.split("[")[0].split(":")[0] if not code.startswith("scan_error") else "scan_error"


# ── Re-applying thresholds to stored values ──────────────────────────────────────────────────────

_RECOMPUTED_UNT = ("drift_untested", "lanes_few_events", "lanes_uninformative")
_FIXED_FAILS = ("sync_refused", "three_hand", "scan_error")


def _sync(v: dict, th: dict) -> tuple[list[str], list[str]]:
    if "n_ok" not in v:  # offset refused: nothing tunable applies
        return [], []
    fails = []
    if v.get("dev_run", 0) >= th["dev_run"] or v.get("n_dev", 0) >= th["dev_count"]:
        fails.append("drift_jump")
    if v.get("drift_total", 0) >= th["drift_total_ms"]:
        fails.append("drift_slope")
    if v.get("refused_share", 0) > th["refused_share"]:
        fails.append("window_refusals")
    unt = [] if fails or v["n_ok"] >= th["min_ok_windows"] else ["drift_untested"]
    return fails, unt


def _phantom(v: dict, th: dict, kind: str) -> list[str]:
    if "P" not in v:
        return []
    out = []
    if v["P"] >= th["share_max"][kind]:
        out.append("phantom_share")
    if v.get("phantom_run", 0) >= th["run_s"][kind]:
        out.append("phantom_run")
    if v.get("silent_run", 0) >= th["silent_run_s"]:
        out.append("notes_over_silence")
    return out


def _missing(v: dict, th: dict, kind: str) -> list[str]:
    if "U" not in v:
        return []
    out = []
    if v["U"] >= th["uncharted_s"][kind]:
        out.append("missing_section")
    if v.get("sparse_run", 0) >= th["sparse_run_s"][kind]:
        out.append("sparse_section")
    return out


def _lanes(v: dict, th: dict) -> tuple[list[str], list[str]]:
    """Mirror of `lanes.check_lanes` on its stored statistics."""
    if "n_K" not in v:
        return [], []
    c_ks, ak, act = v.get("c_ks"), v.get("auc_ks"), v.get("auc_ct")
    if c_ks is not None and abs(c_ks) >= th["piece_contrast"]:
        if c_ks <= -th["piece_contrast"]:
            return ["lanes_kick_snare"], []
    else:
        if ak is None or not (v["n_K"] >= th["min_ks"] and v["n_S"] >= th["min_ks"]):
            return [], ["lanes_few_events"]
        if abs(ak - 0.5) < th["uninformative"]:
            return [], ["lanes_uninformative"]
        if ak < th["auc_ks_min"]:
            return ["lanes_kick_snare"], []
    if (
        act is not None
        and v["n_C"] >= th["min_ct"]
        and v["n_T"] >= th["min_ct"]
        and act < th["auc_ct_min"]
    ):
        return ["lanes_cym_tom"], []
    return [], []


def rederive(
    values: dict,
    codes: Iterable[str],
    unt: Iterable[str],
    thr: Thresholds,
    kind: str,
    rating: str | None = None,
) -> tuple[str, list[str], list[str]]:
    """(status, fail codes, untestable codes) for stored `values` under `thr`.

    `codes` / `unt` are the run's own fail and untestable codes: the ones no tunable threshold drives
    (aligner refusal, three-hand chords, scan-chart errors, mix-only, sync ambiguity) are carried over.
    An offset the aligner did not accept turns phantom, missing and lane fails into untestable codes, as
    `runner.run_checks` does."""
    fixed = [c for c in codes if base_code(c) in _FIXED_FAILS]
    keep_unt = [
        u
        for u in unt
        if base_code(u) not in _RECOMPUTED_UNT and not u.endswith(":offset_unaccepted")
    ]
    s_fail, s_unt = _sync(values, thr["sync"])
    other = _phantom(values, thr["phantom"], kind) + _missing(values, thr["missing"], kind)
    l_fail, l_unt = _lanes(values, thr["lanes"]) if kind == "drums" else ([], [])
    other += l_fail
    sync_untestable = any(base_code(u).startswith("sync_") for u in keep_unt)
    unreliable = sync_untestable and not values.get("offset_ok", True)
    if unreliable:
        keep_unt += [f"{c}:offset_unaccepted" for c in other]
        other = []
    fails = fixed + s_fail + other
    if rating == "no":
        fails.append("rating_no")
    unt_out = keep_unt + s_unt + l_unt
    required = REQUIRED[kind]
    if fails:
        return "rejected", fails, unt_out
    if any(u for u in unt_out if _unt_family(u) in required):
        return "untestable", [], unt_out
    return ("verified" if rating == "yes" else "screened"), [], unt_out


def _unt_family(code: str) -> str:
    c = base_code(code)
    if c.startswith(("sync", "drift")):
        return "sync"
    if c.startswith("lanes"):
        return "lanes"
    if c.startswith("phantom"):
        return "phantom"
    if c.startswith("missing"):
        return "missing"
    return FAMILY_OF_CODE.get(c, "hygiene")


def families(codes: Iterable[str]) -> set[str]:
    return {FAMILY_OF_CODE.get(base_code(c), "hygiene") for c in codes}


# ── Rated charts ─────────────────────────────────────────────────────────────────────────────────


@dataclass
class Rated:
    """One rated chart (the repeat play is folded into its original)."""

    code: str
    song_id: str
    kind: str  # real / damaged
    damage: str
    half: str
    tier: int
    five_lane: bool
    trust: str
    items: dict
    status: str = ""
    codes: tuple[str, ...] = ()
    unt: tuple[str, ...] = ()
    values: dict | None = None
    plays: tuple[str, ...] = ()


def _read_csv(path: Path) -> list[dict]:
    with Path(path).open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def load_rated(plays_csv: Path, ratings_csv: Path, split_csv: Path) -> list[Rated]:
    """Join the private play list, the ingested ratings and the A/B split; one entry per chart."""
    plays = _read_csv(plays_csv)
    rates = {r["code"]: r for r in _read_csv(ratings_csv)}
    halves = {r["code"]: r["half"] for r in _read_csv(split_csv)}
    items = ("sync", "completeness", "kit_mapping", "pattern_feel", "playability")
    out: dict[str, Rated] = {}
    for p in plays:
        r = rates[p["code"]]
        if p["kind"] == "repeat":
            out[p["repeat_of"]].plays += (p["code"],)
            continue
        out[p["code"]] = Rated(
            code=p["code"], song_id=p["id"], kind=p["kind"], damage=p["damage"], half=halves[p["code"]],
            tier=int(p["tier"]), five_lane=p["five_lane"] == "1", trust=r["trust"],
            items={k: int(r[k]) for k in items}, plays=(p["code"],),
        )  # fmt: skip
    return list(out.values())


def full_values(ck) -> tuple[list[str], list[str], dict]:
    """Fail codes, untestable codes and every measured value of one `Checks`."""
    from t2.gate.sync import FAIL, UNTESTABLE

    codes = [c for r in ck.results.values() if r.status == FAIL for c in r.reasons]
    unt = [c for r in ck.results.values() if r.status == UNTESTABLE for c in r.reasons]
    vals: dict = {}
    for r in ck.results.values():
        vals.update({k: v for k, v in r.values.items() if v is not None})
    vals["flags"] = sorted({f for r in ck.results.values() for f in r.flags})
    return codes, unt, vals


def gate_folder(
    folder: Path, instrument: str, thr: Thresholds, *, charters: set[str] | None = None
) -> dict:
    """Run checks 2 to 6 on one chart folder and return codes plus every value (no rating applied)."""
    from t2.gate.audiosig import load_signal
    from t2.gate.batch import _scan
    from t2.gate.events import read_events
    from t2.gate.runner import run_checks

    ev, info = read_events(folder, instrument)
    sig = load_signal(folder, instrument)
    scan, scan_error = _scan(folder)
    ck = run_checks(ev, info, sig, thr, scan=scan, scan_error=scan_error, charters=charters)
    codes, unt, vals = full_values(ck)
    vals.update(five_lane_flag="five_lane" in vals["flags"], pro=bool(info.pro), n_events=len(ev))
    return {"codes": codes, "unt": unt, "values": vals}


# ── Fitting (SPEC 6.5) ───────────────────────────────────────────────────────────────────────────


def mutation_rows(path: Path, kind: str = "drums") -> list[dict]:
    """R11's mutation outcomes for one instrument kind, flattened (`mutation.jsonl`, kind == suite)."""
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if rec.get("kind") != "suite" or (rec.get("instrument") == "drums") != (kind == "drums"):
            continue
        out += rec["rows"]
    return out


def _mut_unt(row: dict) -> list[str]:
    return [u for u in str(row["values"].get("untestable_codes", "")).split(";") if u]


def mutation_verdict(row: dict, thr: Thresholds, kind: str = "drums") -> str:
    """caught / missed / untestable / passed / failed under `thr`, judged like `mutate.judge`."""
    _status, fails, unt = rederive(row["values"], row["codes"], _mut_unt(row), thr, kind)
    fam = families(fails)
    if row["target"] == "catch":
        if row["expect"] in fam:
            return "caught"
        return "untestable" if any(_unt_family(u) == row["expect"] for u in unt) else "missed"
    if row["target"] == "pass":
        return "failed" if fails else "passed"
    return row["verdict"]


def mutation_ok(
    rows: Sequence[dict], thr: Thresholds, base: Thresholds, kind: str = "drums"
) -> tuple[bool, list[str]]:
    """Constraint (a): every must-catch row caught under `base` stays caught (inserted 25 %: caught on at
    least 4 songs, Q1), and every must-pass row that passed under `base` still passes."""
    problems: list[str] = []
    ins_caught: set[str] = set()
    for r in rows:
        if r["target"] not in ("catch", "pass") or r["verdict"] == "skipped":
            continue
        now, before = mutation_verdict(r, thr, kind), mutation_verdict(r, base, kind)
        if r["mutation"] == "inserted" and r["dose"] == "25%":
            if now == "caught":
                ins_caught.add(r["song_id"])
            continue
        if before == "caught" and now != "caught":
            problems.append(f"{r['song_id']} {r['mutation']} {r['dose']} s{r['seed']}: {now}")
        if before == "passed" and now != "passed":
            problems.append(f"{r['song_id']} {r['mutation']} {r['dose']}: must pass, now {now}")
    n_ins = len({r["song_id"] for r in rows if r["mutation"] == "inserted" and r["dose"] == "25%"})
    if n_ins and len(ins_caught) < min(4, n_ins):
        problems.append(f"inserted 25%: caught on {len(ins_caught)} of {n_ins} songs (Q1 needs 4)")
    return (not problems), problems


def chart_status(rc: Rated, thr: Thresholds) -> tuple[str, list[str], list[str]]:
    """Gate status of a rated chart under `thr`, without the rating (the rating is what is being tested)."""
    assert rc.values is not None
    return rederive(rc.values, rc.codes, rc.unt, thr, "drums")


@dataclass
class FitResult:
    param: str
    start: float
    chosen: float
    lenient: float | None  # spec-literal: most lenient value meeting (a) and (b)
    feasible: list[float]
    trusted_rejected: dict  # value -> codes of trusted real charts the check rejects
    conflict: str = ""


def fit_param(
    p: Param,
    half: Sequence[Rated],
    muts: Sequence[dict],
    thr: Thresholds,
    *,
    count_trusted: bool = True,
) -> FitResult:
    """Section 6.5 for one threshold, all others at `thr`.

    (a) mutation constraint; (b) every damaged chart of `half` whose damage this family should catch is
    failed by this family, and every chart with the matching rating item <= 2 is rejected. Among values
    meeting both, the fewest trusted real charts rejected by this parameter's codes; ties go to the value
    nearest the start (R10's value), because the trust labels come from sampled play and cannot show
    that a looser value is safe. `lenient` records the spec-literal most lenient feasible value.

    `count_trusted=False` is the "pending" rule (Aaron, 2026-12-10): a trusted chart the gate rejects waits
    for a full play before it counts against the gate, so it cannot pull a threshold either; the value
    nearest the start that meets (a) and (b) is chosen."""
    start = get(thr, p)
    item_for = {"sync": ("sync",), "missing": ("completeness",), "lanes": ("kit_mapping",),
                "phantom": ("completeness", "sync")}[p.family]  # fmt: skip
    feasible, trej = [], {}
    for val in p.grid:
        t = with_value(thr, p, val)
        ok_a, _ = mutation_ok(muts, t, thr)
        ok_b = True
        rej = []
        for rc in half:
            _st, fails, _u = chart_status(rc, t)
            mine = {base_code(c) for c in fails} & set(p.codes)
            fam_fail = p.family in families(fails)
            if rc.kind == "damaged" and DAMAGE_FAMILY.get(rc.damage) == p.family and not fam_fail:
                ok_b = False
            if rc.kind == "real" and any(rc.items[i] <= 2 for i in item_for) and not fam_fail:
                ok_b = False
            if rc.kind == "real" and rc.trust == "yes" and mine:
                rej.append(rc.code)
        trej[val] = rej
        if ok_a and ok_b:
            feasible.append(val)
    if not feasible:
        return FitResult(
            p.name, start, start, None, [], trej, "no value meets (a) and (b); start kept"
        )
    least = min(len(trej[v]) for v in feasible) if count_trusted else None
    best = [v for v in feasible if least is None or len(trej[v]) == least]
    chosen = min(best, key=lambda v: (abs(v - start), v if p.lenient_up else -v))
    lenient = max(feasible) if p.lenient_up else min(feasible)
    return FitResult(p.name, start, chosen, lenient, feasible, trej)


def fit(
    half: Sequence[Rated],
    muts: Sequence[dict],
    thr: Thresholds,
    params=DRUM_PARAMS,
    *,
    count_trusted: bool = True,
) -> tuple[Thresholds, list[FitResult]]:
    """Fit every parameter one at a time against `thr` (SPEC: "for each check"), then apply all."""
    results = [fit_param(p, half, muts, thr, count_trusted=count_trusted) for p in params]
    out = thr
    for p, r in zip(params, results, strict=True):
        if r.chosen != get(out, p):
            out = with_value(out, p, r.chosen)
    return out, results


# ── Testing (SPEC 6.6) ───────────────────────────────────────────────────────────────────────────


def confusion(half: Sequence[Rated], thr: Thresholds, *, include_five_lane: bool = True) -> dict:
    """Gate pass/fail x trust, overall and per check family; damaged charts counted on their own."""
    tab: dict = {"overall": {}, "by_family": {}, "damaged": [], "trusted_rejected": [], "rows": []}
    for rc in half:
        if rc.five_lane and not include_five_lane:
            continue
        st, fails, unt = chart_status(rc, thr)
        gate = "fail" if st == "rejected" else ("untestable" if st == "untestable" else "pass")
        tab["rows"].append({"code": rc.code, "kind": rc.kind, "damage": rc.damage, "trust": rc.trust,
                            "five_lane": rc.five_lane, "status": st, "fails": fails, "untestable": unt})  # fmt: skip
        if rc.kind == "damaged":
            tab["damaged"].append({"code": rc.code, "damage": rc.damage, "rejected": st == "rejected",
                                   "by": sorted(families(fails))})  # fmt: skip
            continue
        key = f"{gate}|{rc.trust}"
        tab["overall"][key] = tab["overall"].get(key, 0) + 1
        for fam in ("sync", "phantom", "missing", "lanes", "hygiene"):
            fk = "fail" if fam in families(fails) else "pass"
            d = tab["by_family"].setdefault(fam, {})
            d[f"{fk}|{rc.trust}"] = d.get(f"{fk}|{rc.trust}", 0) + 1
        if st == "rejected" and rc.trust == "yes":
            tab["trusted_rejected"].append({"code": rc.code, "fails": fails})
    dmg = tab["damaged"]
    tab["rule"] = {
        "all_damaged_rejected": all(d["rejected"] for d in dmg) if dmg else None,
        "trusted_real_rejected": len(tab["trusted_rejected"]),
        "pass": bool(dmg) and all(d["rejected"] for d in dmg) and len(tab["trusted_rejected"]) <= 1,
    }
    return tab


def thresholds_json(thr: Thresholds, note: str) -> str:
    v = dict(thr.values)
    v["change_note"] = note
    return json.dumps(v, indent=1) + "\n"
