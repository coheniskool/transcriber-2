"""S4b: mine rule support and classify candidates (SPEC-chart-style section 4, amended by A1).

Input (`mining_input`): the S1 gold set (already artist-capped, one version per song), train split only,
and per instrument only charts the chart-quality gate passed (AC-S13). Every published rule and every
`kind: rule` / `kind: feature_threshold` template combination is counted per song x part x difficulty
(opportunities, passes, one passing and one failing time), cached per song, then aggregated.

Classification (`classify`), on Tier 1:
- a chart complies when it breaks no opportunity; the 97 % / 80 % bands are shares of complying charts;
- rule: >= 97 % of charts, >= 200 opportunities, Wilson 95 % lower bound (opportunities) >= 0.95, >= 97 % in
  every era with >= 30 charts, and the same band separately for Harmonix (`rock_band`) and Neversoft
  (`guitar_hero`);
- guideline: >= 80 % of charts, >= 100 opportunities, lower bound >= 0.75, in both lineages;
- a band reached in one lineage only is that lineage's convention; under 100 opportunities is
  "insufficient data"; anything else is a prior;
- a level read on fewer than 30 Tier 1 charts is "insufficient data" too.
`level_by_opportunity` reports the same bands read on opportunity compliance, for S4d.

Tier 2 is counted and reported, never used to classify. Published rules keep their strength and status:
mining only adds `support` and real examples. No timestamps go into any output, so a rerun is identical.

Run: `t2 style mine` (`register`). CPU only.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from t2.style import bins, contexts, rules
from t2.style.compiled import compile_expr
from t2.style.features import VOCAL_PARTS, _read, alias_of
from t2.style.index import check_gold, load_tiers

LINEAGES = ("rock_band", "guitar_hero")  # the two that must each hold
MIN_ERA_CHARTS = 30
MIN_LEVEL_CHARTS = 30  # P2 (Aaron, 2026-12-14): fewer Tier 1 charts behind a level: no level
RULE_MIN_OPPS, RULE_MIN_LB, RULE_SHARE = 200, 0.95, 0.97
GUIDE_MIN_OPPS, GUIDE_MIN_LB, GUIDE_SHARE = 100, 0.75, 0.80
RANK = {"insufficient data": 0, "prior": 1, "guideline": 2, "rule": 3}
SEED = 20261212
N_EXAMPLES = 3
PASSING = ("screened", "verified")
_CYMBAL_NAMES = ("has_cymbal", "between_timekeeping", "cymbal_eighth_run", "toms")
_LANES = ("G", "R", "Y", "B", "O")


# ── Checks ──────────────────────────────────────────────────────────────────────


@dataclass
class Check:
    """One published rule or one template combination."""

    key: str
    scope: str
    instruments: tuple[str, ...]
    difficulties: tuple[str, ...]
    applies_when: str | None
    check: str
    params: dict[str, float]
    template: str = ""
    combo: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        text = f"{self.applies_when or ''} {self.check}"
        self.needs_cymbals = any(re.search(rf"\b{n}\b", text) for n in _CYMBAL_NAMES)
        self.when = compile_expr(self.applies_when, self.params) if self.applies_when else None
        self.test = compile_expr(self.check, self.params)


def _skip_combo(template: Mapping[str, Any], combo: Mapping[str, Any]) -> bool:
    """Lane pairs of the shape template: only a < b in G,R,Y,B,O order."""
    if template["id"] != "chord_shape_by_difficulty":
        return False
    return _LANES.index(combo["a"]) >= _LANES.index(combo["b"])


def build_checks(rule_set: rules.RuleSet, templates: list[dict[str, Any]]) -> list[Check]:
    out = [
        Check(
            r["id"],
            r["scope"],
            tuple(r["instrument"]),
            tuple(r["difficulty"]),
            r.get("applies_when"),
            r["check"],
            dict(r.get("params") or {}),
        )
        for r in rule_set.rules
    ]
    for t in templates:
        if t["kind"] != "rule":
            continue
        for combo in rules._combos(t["sweep"]):
            if _skip_combo(t, combo):
                continue
            when = t.get("applies_when")
            key = f"{t['id']}[" + ",".join(f"{k}={v}" for k, v in combo.items()) + "]"
            out.append(
                Check(
                    key,
                    t["scope"],
                    tuple(t["instrument"]),
                    tuple(t["difficulty"]),
                    when.format(**combo) if when else None,
                    t["expression"].format(**combo),
                    {},
                    template=t["id"],
                    combo=combo,
                )
            )
    return out


def count_chart(chart, checks: list[Check], parts_ok: set[str] | None) -> dict[str, list]:
    """`{"key|part|difficulty": [opportunities, passes, first pass s, first fail s]}` for one chart.

    `parts_ok` is the set of gate instruments that passed (None: all); song-level rules need any.
    """
    out: dict[str, list] = {}
    cymbals = contexts.has_cymbal_info(chart)
    by_target: dict[tuple[str, str, str], list[Check]] = {}
    for c in checks:
        for part in c.instruments:
            for diff in c.difficulties:
                by_target.setdefault((part, diff, c.scope), []).append(c)
    for (part, diff, scope), opps in contexts.contexts(chart).items():
        if parts_ok is not None:
            passed = parts_ok if part == "song" else gate_instrument_of(part) in parts_ok
            if not passed:
                continue
        for c in by_target.get((part, diff, scope), ()):
            if c.needs_cymbals and not cymbals:
                continue
            n = ok = 0
            first_pass = first_fail = None
            when, test = c.when, c.test
            try:
                for t, ctx in opps:
                    if when is not None and not when(ctx):
                        continue
                    n += 1
                    if test(ctx):
                        ok += 1
                        if first_pass is None:
                            first_pass = round(t, 3)
                    elif first_fail is None:
                        first_fail = round(t, 3)
            except KeyError as e:  # the engine gives this part no such name: a bug, not a bad chart
                raise rules.RuleError([f"{c.key}: no value for {e} on {part} {scope}"]) from e
            if n:
                out[f"{c.key}|{part}|{diff}"] = [n, ok, first_pass, first_fail]
    return out


# ── Input selection (AC-S11, AC-S13) ────────────────────────────────────────────


def gate_instrument_of(part: str) -> str:
    """Gate instrument whose verdict covers `part` (`guitar_coop` has none, so it is never mined)."""
    return "vocals" if part in VOCAL_PARTS else part


def lineage_of(song: Mapping[str, Any]) -> str:
    if song.get("tier") != 1:
        return "custom"
    charter = str(song.get("charter", "")).strip().lower()
    return "guitar_hero" if charter == "neversoft" else "rock_band"


def era_of(song: Mapping[str, Any], strata: Mapping[str, Any]) -> str:
    era = strata["era"]
    if str(song.get("charter", "")).strip().lower() == "neversoft":
        return era["neversoft"]
    return era["from_icon"].get(str(song.get("icon", "")).strip().lower(), era["otherwise"])


def read_gate(path: Path) -> dict[str, dict[str, dict[str, str]]]:
    """`{song id: {instrument: row}}` from a `chart-gate.csv` of the current gate version."""
    import csv

    from t2.gate.config import GATE_VERSION

    out: dict[str, dict[str, dict[str, str]]] = {}
    with Path(path).open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["gate_version"] != GATE_VERSION:
                raise ValueError(f"gate rows are {r['gate_version']}, need {GATE_VERSION}: {path}")
            out.setdefault(r["id"], {})[r["instrument"]] = r
    return out


def check_mining_input(songs: list[dict[str, Any]], cap: int) -> list[str]:
    """AC-S11 on the mining input: artist cap, one split per song and version. Empty = sound."""
    problems = check_gold(songs, cap)
    seen: dict[str, str] = {}
    for s in songs:
        for v in s.get("version_ids") or [s["id"]]:
            if seen.setdefault(v, s["split"]) != s["split"]:
                problems.append(f"version {v!r} in two splits")
    return problems


def mining_input(
    gold: list[dict[str, Any]],
    gate: Mapping[str, Mapping[str, Mapping[str, str]]],
    cap: int,
    *,
    partial: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """(songs to mine, with `gate_ok`; rejected charts with reasons).

    Raises when AC-S11 does not hold on the gold set, or (unless `partial`) a train song has no gate row.
    """
    bad = check_mining_input(gold, cap)
    if bad:
        raise ValueError(f"AC-S11 fails on the gold set ({len(bad)}): {bad[:5]}")
    train = sorted((s for s in gold if s["split"] == "train"), key=lambda s: s["id"])
    ungated = [s["id"] for s in train if s["id"] not in gate]
    if ungated and not partial:
        raise ValueError(
            f"AC-S13: {len(ungated)} of {len(train)} train songs have no gate row, e.g. {ungated[:3]}"
        )
    songs, rejected = [], []
    for s in train:
        rows = gate.get(s["id"], {})
        ok = sorted(i for i, r in rows.items() if r["status"] in PASSING)
        rejected += [
            {
                "alias": alias_of(s["id"]),
                "instrument": i,
                "status": r["status"],
                "fails": r.get("fails", ""),
            }
            for i, r in sorted(rows.items())
            if r["status"] not in PASSING
        ]
        if ok:
            songs.append({**s, "gate_ok": ok})
    return songs, rejected


# ── Aggregation and classification ──────────────────────────────────────────────


def wilson(ok: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score 95 % interval of ok/n."""
    if n <= 0:
        return 0.0, 1.0
    p = ok / n
    mid = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    den = 1 + z * z / n
    return max(0.0, (mid - half) / den), min(1.0, (mid + half) / den)


@dataclass
class Stat:
    opps: int = 0
    ok: int = 0
    charts: int = 0
    charts_ok: int = 0

    def add(self, opps: int, ok: int) -> None:
        self.opps += opps
        self.ok += ok
        self.charts += 1
        self.charts_ok += opps == ok

    def share(self, by: str) -> float:
        """Share of complying charts (`by="chart"`) or opportunities; 0 when there are none."""
        num, den = (self.charts_ok, self.charts) if by == "chart" else (self.ok, self.opps)
        return num / den if den else 0.0

    def report(self) -> dict[str, Any]:
        lo, hi = wilson(self.ok, self.opps)
        return {
            "opportunities": self.opps,
            "passes": self.ok,
            "compliance": round(self.share("opp"), 6),
            "wilson95": [round(lo, 6), round(hi, 6)],
            "charts": self.charts,
            "charts_ok": self.charts_ok,
            "chart_compliance": round(self.share("chart"), 6),
        }


def band(stat: Stat, *, by: str = "chart") -> str:
    """The section 4 band of one stratum (`by`: which compliance the 97 % / 80 % shares are read on)."""
    if stat.opps < GUIDE_MIN_OPPS:
        return "insufficient data"
    share, lb = stat.share(by), wilson(stat.ok, stat.opps)[0]
    if stat.opps >= RULE_MIN_OPPS and share >= RULE_SHARE and lb >= RULE_MIN_LB:
        return "rule"
    return "guideline" if share >= GUIDE_SHARE and lb >= GUIDE_MIN_LB else "prior"


def classify(
    pooled: Stat, lineages: Mapping[str, Stat], eras: Mapping[str, Stat], *, by: str = "chart"
) -> dict[str, str]:
    """{level, lineage, note}: the amended section 4 table (module docstring)."""
    total = band(pooled, by=by)
    each = {k: band(lineages.get(k, Stat()), by=by) for k in LINEAGES}
    holding = [k for k in LINEAGES if RANK[each[k]] >= RANK["guideline"]]
    note = ", ".join(f"{k}: {v}" for k, v in each.items())
    lineage = "all"
    if total == "insufficient data":
        level = total
    elif len(holding) == 2:
        level = min((total, *each.values()), key=RANK.__getitem__)
    elif len(holding) == 1:
        lineage = holding[0]
        level = each[lineage]
    else:
        short = "insufficient data" in each.values()
        level = "insufficient data" if short and RANK[total] >= RANK["guideline"] else "prior"
    if level == "rule":
        for era, st in sorted(eras.items()):
            if st.charts < MIN_ERA_CHARTS:
                continue
            # a lineage convention is only held to its own lineage's eras
            if lineage != "all" and (era == "gh") != (lineage == "guitar_hero"):
                continue
            if st.share(by) < RULE_SHARE:
                level, note = "guideline", f"{note}; era {era} at {st.share(by):.3f}"
                break
    # the charts the level was read on: the pooled set, or the one lineage that holds it
    backing = pooled if lineage == "all" else lineages[lineage]
    if backing.charts < MIN_LEVEL_CHARTS:
        level = "insufficient data"
    return {"level": level, "lineage": lineage, "note": note}


def _order(alias: str, key: str) -> str:
    return hashlib.sha1(f"{SEED}|{key}|{alias}".encode()).hexdigest()


def aggregate(
    records: Iterable[tuple[Mapping[str, Any], Mapping[str, list]]], strata: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    """`records`: (song meta with alias/tier/charter/icon, counts). One result per `key|part|difficulty`.

    `eras` counts Tier 1 only (both lineages); `examples` come from Tier 1 and 2, Tier 1 first.
    """
    acc: dict[str, dict[str, Any]] = {}
    for song, counts in sorted(records, key=lambda r: r[0]["alias"]):
        lineage, era = lineage_of(song), era_of(song, strata)
        for full, (n, ok, t_pass, t_fail) in counts.items():
            a = acc.setdefault(
                full, {"tiers": {}, "lineages": {}, "eras": {}, "pass": [], "fail": []}
            )
            a["tiers"].setdefault(f"tier{song['tier']}", Stat()).add(n, ok)
            if song["tier"] == 1:
                a["lineages"].setdefault(lineage, Stat()).add(n, ok)
                a["eras"].setdefault(era, Stat()).add(n, ok)
            rank = (song["tier"], _order(song["alias"], full))
            for kind, t in (("pass", t_pass), ("fail", t_fail)):
                if t is not None:
                    a[kind] = sorted([*a[kind], (rank, song["alias"], t)])[:N_EXAMPLES]
    out = {}
    for full, a in sorted(acc.items()):
        pooled = a["tiers"].get("tier1", Stat())
        out[full] = {
            **classify(pooled, a["lineages"], a["eras"]),
            "level_by_opportunity": classify(pooled, a["lineages"], a["eras"], by="opp")["level"],
            "tiers": {k: v.report() for k, v in sorted(a["tiers"].items())},
            "lineages": {k: v.report() for k, v in sorted(a["lineages"].items())},
            "eras": {k: v.report() for k, v in sorted(a["eras"].items())},
            "examples": {
                kind: [{"song": s, "time_s": t} for _, s, t in a[kind]] for kind in ("pass", "fail")
            },
        }
    return out


def feature_counts(rows, templates: list[dict[str, Any]], songs: Mapping[str, Mapping]) -> dict:
    """{alias: counts} for `feature_threshold` templates on features.parquet rows of the mined songs.

    One row is one opportunity; a row has no time, so its example time is 0.
    """
    out: dict[str, dict[str, list]] = {}
    for t in templates:
        if t["kind"] != "feature_threshold":
            continue
        feature = t["features"][0]
        sel = rows[rows.alias.isin(songs) & rows[feature].notna()]
        for alias, part, diff, value in sel[["alias", "part", "difficulty", feature]].itertuples(
            index=False
        ):
            if part not in t["instrument"] or diff not in t["difficulty"]:
                continue
            if gate_instrument_of(part) not in songs[alias]["gate_ok"]:
                continue
            for limit in t["sweep"]["value"]:
                ok = bool(value >= limit if t["op"] == ">=" else value <= limit)
                out.setdefault(alias, {})[f"{t['id']}[value={limit}]|{part}|{diff}"] = [
                    1,
                    int(ok),
                    0.0 if ok else None,
                    None if ok else 0.0,
                ]
    return out


# ── Records ─────────────────────────────────────────────────────────────────────


def _slug(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).lower()).strip("_")


def _real(examples: Mapping[str, list], kind: str, prefix: str = "") -> list[dict[str, Any]]:
    note = prefix + ("complies" if kind == "pass" else "breaks the rule")
    return [{"kind": "real", **e, "note": note} for e in examples[kind]]


def mined_records(results: Mapping[str, Any], checks: list[Check]) -> list[dict[str, Any]]:
    """Rule records (S4a's schema) for template combinations that reach rule or guideline."""
    by_key = {c.key: c for c in checks}
    out = []
    for full, r in results.items():
        key, part, diff = full.split("|")
        c = by_key.get(key)
        if c is None or not c.template or r["level"] not in ("rule", "guideline"):
            continue
        combo = "_".join(f"{k}_{_slug(v)}" for k, v in c.combo.items())
        # a lineage convention was classified on its own lineage, so its threshold comes from there too
        held = r["tiers"]["tier1"] if r["lineage"] == "all" else r["lineages"][r["lineage"]]
        rec: dict[str, Any] = {
            "id": f"mined.{c.template}.{part}_{diff}.{combo}",
            "statement": f"{part} {diff}: {c.check}"
            + (f" (when {c.applies_when})" if c.applies_when else ""),
            "instrument": [part],
            "difficulty": [diff],
            "scope": c.scope,
            "check": c.check,
            "threshold": {"min_compliance": held["chart_compliance"]},
            "severity": "warning" if r["level"] == "rule" else "info",
            "strength": "mined" if r["level"] == "rule" else "guideline",
            "status": "settled",
            "lineage": r["lineage"],
            "source": [{"ref": "mined"}],
            "support": {k: r[k] for k in ("tiers", "lineages", "eras")},
            "examples": _real(r["examples"], "pass"),
            "template": c.template,
            "notes": r["note"],
        }
        if c.applies_when:
            rec["applies_when"] = c.applies_when
        out.append(rec)
    return out


def published_with_support(data: Mapping[str, Any], results: Mapping[str, Any]) -> dict[str, Any]:
    """The published file with `support` and real examples filled; strength and status are untouched."""
    out = copy.deepcopy(dict(data))
    for rule in out["rules"]:
        support, passing, failing = {}, [], []
        for full, r in results.items():
            key, part, diff = full.split("|")
            if key != rule["id"]:
                continue
            support[f"{part}/{diff}"] = {
                k: r[k]
                for k in ("level", "lineage", "level_by_opportunity", "tiers", "lineages", "eras")
            }
            passing += _real(r["examples"], "pass", f"{part} {diff}: ")
            failing += _real(r["examples"], "fail", f"{part} {diff}: ")
        rule["support"] = support or None
        synthetic = [e for e in rule["examples"] if e["kind"] == "synthetic"]
        rule["examples"] = [*synthetic, *passing[:N_EXAMPLES], *failing[:N_EXAMPLES]]
    return out


def _dump(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    tmp.replace(path)


def write_outputs(
    out: Path,
    results: dict[str, Any],
    checks: list[Check],
    rejected: list[dict[str, str]],
    summary: dict[str, Any],
) -> dict[str, Any]:
    published = yaml.safe_load(rules.PUBLISHED_PATH.read_text(encoding="utf-8"))
    mined = {"version": 1, "sources": published["sources"], "rules": mined_records(results, checks)}
    filled = published_with_support(published, results)
    for name, data in (("mined", mined), ("published-support", filled)):
        errs = rules.validate_file(data) if data["rules"] else []
        if errs:
            raise rules.RuleError(errs)
        text = yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=110)
        _dump(out / f"{name}.yaml", text)
    levels: dict[str, int] = {}
    for r in results.values():
        levels[r["level"]] = levels.get(r["level"], 0) + 1
    summary = {
        **summary,
        "candidates": len(results),
        "levels": dict(sorted(levels.items())),
        "mined_records": len(mined["rules"]),
    }
    _dump(out / "support.json", json.dumps(results, sort_keys=True, indent=1))
    _dump(out / "gate-rejected.json", json.dumps(rejected, sort_keys=True, indent=1))
    _dump(out / "summary.json", json.dumps(summary, sort_keys=True, indent=1))
    return summary


# ── Run ─────────────────────────────────────────────────────────────────────────

_CHECKS: list[Check] = []


def all_checks() -> list[Check]:
    """Every check, built once per process."""
    if not _CHECKS:
        rule_set = rules.load_rules()
        dims = bins.load_bins()["dimensions"]
        _CHECKS.extend(
            build_checks(rule_set, rules.load_templates(rules=rule_set, dimensions=dims))
        )
    return _CHECKS


def signature() -> str:
    """Changes when the rules, the templates or the counting code change, so stale cache lines are redone."""
    h = hashlib.sha256()
    here = Path(__file__)
    code = [here.with_name(n) for n in ("mine.py", "contexts.py", "compiled.py", "features.py")]
    for p in (rules.PUBLISHED_PATH, rules.TEMPLATES_PATH, *code):
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def count_song(job: Mapping[str, Any]) -> dict[str, Any]:
    """One song's counts; a bad chart is recorded, not raised."""
    head = {"id": job["id"], "gate_ok": job["gate_ok"]}
    checks = all_checks()
    try:
        chart, _ = _read(Path(job["path"]), str(job.get("chart_format", "")))
        return {**head, "counts": count_chart(chart, checks, set(job["gate_ok"]))}
    except rules.RuleError:
        raise  # a bug in the engine, never a property of one chart
    except Exception as e:  # noqa: BLE001 - one bad file must not stop a 3,000-song run
        return {**head, "counts": {}, "error": f"{type(e).__name__}: {e}"[:300]}


def _count_all(
    jobs: list[dict[str, Any]], cache: Path, workers: int, resume: bool
) -> dict[str, dict]:
    from concurrent.futures import ProcessPoolExecutor

    from t2.emit import emit

    sig = signature()
    want = {j["id"]: j for j in jobs}
    done: dict[str, dict] = {}
    if resume and cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue  # a run killed mid-line
            j = want.get(d["id"])
            if j and d.get("sig") == sig and d["gate_ok"] == j["gate_ok"] and "error" not in d:
                done[d["id"]] = d
    todo = [j for j in jobs if j["id"] not in done]
    emit(type="progress", command="style mine", total=len(jobs), cached=len(done), todo=len(todo))
    with cache.open("a" if resume else "w", encoding="utf-8") as fh:
        if fh.tell():
            fh.write("\n")
        pool = ProcessPoolExecutor(workers) if workers > 1 and len(todo) > 1 else None
        try:
            results = pool.map(count_song, todo, chunksize=2) if pool else map(count_song, todo)
            for n, res in enumerate(results, 1):
                res["sig"] = sig
                fh.write(json.dumps(res, separators=(",", ":")) + "\n")
                done[res["id"]] = res
                if n % 100 == 0:
                    fh.flush()
                    emit(type="progress", command="style mine", done=n, of=len(todo))
        finally:
            if pool:
                pool.shutdown()
    return done


def run_mine(
    *,
    out: Path | None = None,
    gate_csv: Path | None = None,
    gold_path: Path | None = None,
    index_path: Path | None = None,
    features_path: Path | None = None,
    limit: int | None = None,
    workers: int = 3,
    resume: bool = True,
    partial_gate: bool = False,
) -> dict[str, Any]:
    """`t2 style mine`: count every candidate over the mining input and write the outputs to `out`."""
    import pandas as pd

    from t2 import config
    from t2.emit import emit

    root = config.data_root()
    out = Path(out or root / "style" / "mining")
    out.mkdir(parents=True, exist_ok=True)
    gold_path = Path(gold_path or root / "style" / "gold-set.json")
    gold = json.loads(gold_path.read_text(encoding="utf-8"))
    index = pd.read_parquet(index_path or root / "datasets" / "ch-index.parquet").set_index("id")
    gate = read_gate(Path(gate_csv or out / "chart-gate-train.csv"))
    cap = int(load_tiers()["gold"]["cap_per_artist"])
    songs, rejected = mining_input(gold, gate, cap, partial=partial_gate)
    if limit:  # a smoke run: a seeded sample across tiers
        sample = sorted(songs, key=lambda s: _order(s["id"], "limit"))[:limit]
        songs = sorted(sample, key=lambda s: s["id"])
    if not songs:
        raise ValueError("no song passes the gate: nothing to mine")
    jobs = [
        {
            "id": s["id"],
            "path": str(index.loc[s["id"], "path"]),
            "chart_format": str(index.loc[s["id"], "chart_format"]),
            "gate_ok": s["gate_ok"],
        }
        for s in songs
    ]
    done = _count_all(jobs, out / "counts.jsonl", workers, resume)
    errors = sorted(alias_of(s["id"]) for s in songs if "error" in done[s["id"]])
    if len(errors) > max(2, len(songs) // 100):
        first = next(d["error"] for d in done.values() if "error" in d)
        raise RuntimeError(f"{len(errors)} of {len(songs)} songs failed to mine, e.g. {first}")

    meta = {alias_of(s["id"]): {**s, "alias": alias_of(s["id"])} for s in songs}
    counts = {alias_of(s["id"]): dict(done[s["id"]]["counts"]) for s in songs}
    rows = pd.read_parquet(features_path or root / "style" / "features.parquet")
    for alias, extra in feature_counts(rows, rules.load_templates(), meta).items():
        counts[alias].update(extra)
    strata = bins.load_bins()["strata"]
    results = aggregate(((meta[a], c) for a, c in counts.items()), strata)
    tiers = [s["tier"] for s in songs]
    summary = {
        "signature": signature(),
        "songs": len(songs),
        "songs_per_tier": {f"tier{t}": tiers.count(t) for t in sorted(set(tiers))},
        "rejected_charts": len(rejected),
        "song_errors": errors,
        "partial_gate": partial_gate,
        "limit": limit,
    }
    summary = write_outputs(out, results, all_checks(), rejected, summary)
    emit(type="done", command="style mine", out=str(out), songs=len(songs), candidates=len(results))
    return summary


def register(ss: Any) -> None:
    p = ss.add_parser("mine", help="S4b: mine rule support and classify candidates (CPU only)")
    p.add_argument("--out", type=Path, help="default: T2_DATA/style/mining")
    p.add_argument("--gate-csv", type=Path, help="default: <out>/chart-gate-train.csv")
    p.add_argument("--limit", type=int, help="smoke run on a seeded sample of this many songs")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--no-resume", dest="resume", action="store_false")
    p.add_argument(
        "--partial-gate", action="store_true", help="smoke runs: skip songs with no gate row"
    )
    p.set_defaults(func=_cmd)


def _cmd(args: Any) -> int:
    run_mine(
        out=args.out,
        gate_csv=args.gate_csv,
        limit=args.limit,
        workers=args.workers,
        resume=args.resume,
        partial_gate=args.partial_gate,
    )
    return 0
