"""S4d: the complete rule file and the conflicts document (SPEC-chart-style section 4, AC-S5, AC-S8, AC-S14).

Reads, never writes, S4b's mining output and S6a's held-out output under `<data>/style/`:
  mining/{published-support.yaml, support.json, summary.json}; s6a/{published-demoted.yaml, mined-demoted.yaml, demotions.json,
  table.json, summary.json}; `mining/cp25-recounts.json` (scripts/cp25_recounts.py); and `gold-set.json` for
  song names.
Writes:
  engine/t2/charts/rules/complete.yaml  every published and mined rule with support, real examples (passing and
                                        failing), S6a demotions applied as strength / severity changes with
                                        their reason and how much the 31-song test split can carry, and a
                                        pointer to each open conflict. Validated with `rules.validate_file`.
  docs/chart-style-conflicts.md         rendered from `t2/style/conflicts.yaml` with the mining numbers.
Changes severity or strength only where S6a demoted or where Aaron answered a conflict (`apply` in the spec,
AC-S8). Mined records on fewer than 30 Tier 1 charts are left out and such cells read "insufficient data" (P2).

    python scripts/s4d_rules.py [--data DIR] [--check]
`--check` fails if either output differs from what the inputs give (reproducibility).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from t2 import config
from t2.style import mine, rules
from t2.style.features import alias_of

ENGINE = Path(__file__).resolve().parents[1]
OUT_RULES = ENGINE / "t2" / "charts" / "rules" / "complete.yaml"
OUT_DOC = ENGINE.parent / "docs" / "chart-style-conflicts.md"
SPEC = ENGINE / "t2" / "style" / "conflicts.yaml"
MIN_CHARTS = 30  # section 4: eras and lineages count from 30 charts
RULE_SHARE = mine.RULE_SHARE
S3_LIMIT = 0.03  # AC-S3 false-positive limit
LINEAGE_NAMES = {"rock_band": "Rock Band", "guitar_hero": "Guitar Hero"}


# mine.py changes that touch classification only leave the counts as they are: {signature of the code now:
# signature of the mining run it may read}. Any other change to the hashed files still stops the script.
CLASSIFY_ONLY = {"5ea65753d1bcf25e": "5e39540040ac8838"}  # P2 chart floor


# ── Inputs ──────────────────────────────────────────────────────────────────────


def _json(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def _yaml(p: Path) -> Any:
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def load_inputs(data: Path) -> dict[str, Any]:
    mining, s6a = data / "style" / "mining", data / "style" / "s6a"
    sm, ss = _json(mining / "summary.json"), _json(s6a / "summary.json")
    problems = []
    if sm.get("limit") is not None or sm.get("partial_gate"):
        problems.append("mining output is a smoke or partial run")
    if ss.get("smoke"):
        problems.append("S6a output is a smoke run")
    if sm["signature"] != ss["signature"]:
        problems.append(f"S6a ran on other rules ({ss['signature']} vs {sm['signature']})")
    now = mine.signature()
    if CLASSIFY_ONLY.get(now, now) != sm["signature"]:
        problems.append("rules, templates or counting code changed since mining; rerun S4b and S6a")
    if problems:
        raise SystemExit("s4d: " + "; ".join(problems))
    gold = _json(data / "style" / "gold-set.json")
    return {
        "support": _json(mining / "support.json"),
        "mining_summary": sm,
        "s6a_summary": ss,
        "published": _yaml(s6a / "published-demoted.yaml"),
        "published_support": _yaml(mining / "published-support.yaml"),
        "mined": _yaml(s6a / "mined-demoted.yaml"),
        "demotions": _json(s6a / "demotions.json"),
        "table": {r["rule"]: r for r in _json(s6a / "table.json")},
        "names": {alias_of(s["id"]): f"{s['artist']} - {s['title']}" for s in gold},
        "spec": _yaml(SPEC),
        "recounts": _json(mining / "cp25-recounts.json"),
    }


def mined_keys(support: Mapping[str, Any]) -> dict[str, str]:
    """{mined rule id: support.json key}, with the id formula of `mine.mined_records`."""
    out = {}
    for c in mine.all_checks():
        if not c.template:
            continue
        combo = "_".join(f"{k}_{mine._slug(v)}" for k, v in c.combo.items())
        for part in c.instruments:
            for diff in c.difficulties:
                key = f"{c.key}|{part}|{diff}"
                if key in support:
                    out[f"mined.{c.template}.{part}_{diff}.{combo}"] = key
    return out


# ── S6a evidence ────────────────────────────────────────────────────────────────


def demotion_evidence(row: Mapping[str, Any]) -> tuple[str, str]:
    """("weak" | "firm", detail) for one S6a table row with a demote verdict.

    AC-S2 is weak when train compliance lies inside the Wilson 95 % interval of test compliance, AC-S3 when the
    Wilson lower bound of the false-positive rate is at or under the 3 % limit. Weak overall when every reason
    is weak. "One chart" is said when the whole difference is a single chart.
    """
    n, weak, parts = row["test_charts"], True, []
    for reason in row["reasons"]:
        if reason.startswith("AC-S2"):
            k = round(row["test"] * n)
            lo, hi = mine.wilson(k, n)
            inside = lo <= row["train"] <= hi
            shift = abs(row["test"] - row["train"]) * n
            one = " (one chart)" if shift <= 1.0 + 1e-9 else ""
            parts.append(
                f"AC-S2 gap of {shift:.1f} test charts{one}; train {row['train']:.1%} is "
                f"{'inside' if inside else 'outside'} the test interval {lo:.1%}-{hi:.1%}"
            )
            weak &= inside
        elif reason.startswith("AC-S3"):
            fp = row["false_positives"]
            lo = mine.wilson(fp, n)[0]
            one = " (one chart)" if fp == 1 else ""
            parts.append(f"AC-S3 fires on {fp} of {n} charts{one}; lower bound {lo:.1%}")
            weak &= lo <= S3_LIMIT
    return ("weak" if weak else "firm"), "; ".join(parts)


def _target(change: str, field: str) -> str | None:
    m = re.search(rf"{field} \w+ -> (\w+)", change)
    return m.group(1) if m else None


# ── The complete rule file ──────────────────────────────────────────────────────


def _match(rule: Mapping[str, Any], m: Mapping[str, Any]) -> bool:
    if "any" in m:
        return any(_match(rule, x) for x in m["any"])
    t1 = rule["support"]["tiers"].get("tier1", {})
    other = {"rock_band": "guitar_hero", "guitar_hero": "rock_band"}.get(rule.get("lineage", "all"))
    tests = {
        "instrument": lambda v: v in rule["instrument"],
        "difficulty": lambda v: v in rule["difficulty"],
        "template": lambda v: rule.get("template") == v,
        "check": lambda v: re.search(v, rule["check"]) is not None,
        "lineage": lambda v: rule.get("lineage") == v,
        "id": lambda v: re.search(v, rule["id"]) is not None,
        "max_charts": lambda v: t1.get("charts", 0) <= v,
        "other_lineage": lambda v: other is not None and not rule["support"]["lineages"].get(other),
    }
    return all(tests[k](v) for k, v in m.items())


def _real(
    examples: list[dict[str, Any]], kind: str, names: Mapping[str, str]
) -> list[dict[str, Any]]:
    note = "complies" if kind == "pass" else "breaks the rule"
    return [
        {"kind": "real", "song": e["song"], "time_s": e["time_s"],
         "note": f"{note}: {names.get(e['song'], 'unknown song')}"}
        for e in examples
    ]  # fmt: skip


def _add_note(rule: dict[str, Any], text: str) -> None:
    rule["notes"] = f"{rule['notes']}\n{text}" if rule.get("notes") else text


# ── The 30-chart floor (P2) ─────────────────────────────────────────────────────


def backing_charts(lineage: str, support: Mapping[str, Any]) -> int:
    """Tier 1 charts a level was read on: the pooled set, or the lineage that holds it."""
    if lineage == "all":
        return support["tiers"].get("tier1", {}).get("charts", 0)
    return support["lineages"].get(lineage, {}).get("charts", 0)


def floor_cells(cells: Mapping[str, Any]) -> tuple[dict[str, Any], int]:
    """(cells with thin levels set to "insufficient data", number of cells changed)."""
    out, changed = {}, 0
    for key, v in cells.items():
        if backing_charts(v["lineage"], v) < mine.MIN_LEVEL_CHARTS:
            new = {**v, **dict.fromkeys(("level", "level_by_opportunity"), "insufficient data")}
            changed += new != v
            v = new
        out[key] = v
    return out, changed


# ── Aaron's answers ─────────────────────────────────────────────────────────────


def _restrict(rule: dict[str, Any], parts: list[str], diffs: list[str]) -> None:
    """Narrow a published record to these parts and difficulties, with their support and examples."""
    rule["instrument"], rule["difficulty"] = parts, diffs
    cells = {f"{p}/{d}" for p in parts for d in diffs}
    rule["support"] = {k: v for k, v in rule["support"].items() if k in cells}
    rule["examples"] = [
        e
        for e in rule["examples"]
        if e["kind"] != "real" or e["note"].split(":")[0].replace(" ", "/") in cells
    ]


def _cell_examples(rule: Mapping[str, Any], inp: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Synthetic examples plus three passing and three failing real ones from the rule's own cells."""
    real: dict[str, list] = {"pass": [], "fail": []}
    for cell in rule["support"]:
        part, diff = cell.split("/")
        ex = inp["support"][f"{rule['id_from']}|{part}|{diff}"]["examples"]
        for kind, found in real.items():
            for e in _real(ex[kind], kind, inp["names"]):
                verdict, name = e["note"].split(": ", 1)
                found.append({**e, "note": f"{part} {diff}: {verdict}: {name}"})
    synthetic = [e for e in rule["examples"] if e["kind"] == "synthetic"]
    return [*synthetic, *real["pass"][:3], *real["fail"][:3]]


def _set(rule: dict[str, Any], severity: str, who: str) -> bool:
    if rule["severity"] == severity:
        return False
    _add_note(rule, f"{who}: severity {rule['severity']} -> {severity}.")
    rule["severity"] = severity
    return True


def apply_answers(
    published: list[dict[str, Any]], mined: list[dict[str, Any]], inp: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], set[str]]:
    """(published records, ids changed) after each conflict's `apply` list."""
    spec, changed = inp["spec"], set()
    by_id = {r["id"]: r for r in published}
    for c in spec["conflicts"]:
        who = f"Aaron {spec['answered']} {c['id']} ({c['answer']})"
        for op in c.get("apply", []):
            if "mined" in op:  # "as priors": never lint, so a mined rule becomes a guideline
                for r in mined:
                    if _match(r, op["mined"]) and _set(r, op["severity"], who):
                        changed.add(r["id"])
                        if r["strength"] == "mined":
                            r["strength"] = "guideline"
                continue
            for rid in op["rules"]:
                r = by_id[rid]
                if split := op.get("split"):
                    other = json.loads(json.dumps(r))
                    other["id"], other["id_from"] = split["id"], rid
                    _restrict(other, r["instrument"], split["difficulty"])
                    other["examples"] = _cell_examples(other, inp)
                    del other["id_from"]
                    _set(other, split["severity"], who)
                    rest = [d for d in r["difficulty"] if d not in split["difficulty"]]
                    _restrict(r, r["instrument"], rest)
                    r["id_from"] = rid
                    r["examples"] = _cell_examples(r, inp)
                    del r["id_from"]
                    published.insert(published.index(r) + 1, other)
                    by_id[other["id"]] = other
                    _add_note(r, f"{who}: Hard is `{other['id']}`.")
                    changed |= {rid, other["id"]}
                if drop := op.get("drop_instrument"):
                    _restrict(r, [p for p in r["instrument"] if p not in drop], r["difficulty"])
                    _add_note(r, f"{who}: no longer applies to {', '.join(drop)}.")
                    changed.add(rid)
                if "severity" in op and _set(r, op["severity"], who):
                    changed.add(rid)
    return published, changed


def _recount_note(recounts: Mapping[str, Any]) -> str:
    c = recounts["cells"]["drums|expert"]
    t1, rb, t2 = c["tier1"], c["rock_band"], c["tier2"]
    return (
        f"C06 re-count (strict overlap, abutting allowed): Tier 1 charts complying "
        f"{_pct(t1['overlap']['chart_compliance'])} of {t1['overlap']['charts']} (touching: "
        f"{_pct(t1['touch']['chart_compliance'])}), Rock Band {_pct(rb['overlap']['chart_compliance'])} "
        f"({_pct(rb['touch']['chart_compliance'])}), Tier 2 {_pct(t2['overlap']['chart_compliance'])} "
        f"({_pct(t2['touch']['chart_compliance'])}); phrases {_pct(t1['overlap']['compliance'])} "
        f"({_pct(t1['touch']['compliance'])}). The Guitar Hero share is empty: its drums have no fills."
    )


def build_rules(inp: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """(complete rule file, report numbers)."""
    support, names, spec = inp["support"], inp["names"], inp["spec"]
    data = json.loads(json.dumps(inp["published"]))  # deep copy, plain types
    # S6a's copy carries the demotions, S4b's the support and real examples; nothing else may differ
    filled = {r["id"]: r for r in inp["published_support"]["rules"]}
    for r in data["rules"]:
        f = filled[r["id"]]
        diff = [
            k
            for k in {*r, *f} - {"support", "examples", "strength", "severity", "notes"}
            if r.get(k) != f.get(k)
        ]
        if diff:
            raise SystemExit(
                f"s4d: {r['id']} differs between S4b and S6a outputs in {sorted(diff)}"
            )
        r["support"], r["examples"] = f["support"], f["examples"]
    mined = json.loads(json.dumps(inp["mined"]["rules"]))
    for r in data["rules"]:
        cells = r["support"]
        r["support"] = floor_cells(cells)[0]
    thin = {
        r["id"] for r in mined if backing_charts(r["lineage"], r["support"]) < mine.MIN_LEVEL_CHARTS
    }
    mined = [r for r in mined if r["id"] not in thin]
    keys = mined_keys(support)
    missing = [r["id"] for r in mined if r["id"] not in keys]
    if missing:
        raise SystemExit(f"s4d: mined rules without a support.json key: {missing[:3]}")
    for r in mined:  # S4b gives mined rules passing examples only; add failing ones
        ex = support[keys[r["id"]]]["examples"]
        r["examples"] = _real(ex["pass"], "pass", names) + _real(ex["fail"], "fail", names)
    for r in data["rules"]:
        r["examples"] = [
            {**e, "note": f"{e['note']}: {names.get(e['song'], 'unknown song')}"}
            if e["kind"] == "real"
            else e
            for e in r["examples"]
        ]
    by_id = {r["id"]: r for r in [*data["rules"], *mined]}

    # S6a demotions are already applied in the demoted copies: check each, then say how much it carries
    n_songs = inp["s6a_summary"]["songs_gate_passed"]
    evidence: Counter[str] = Counter()
    for d in inp["demotions"]:
        if d["rule"] in thin:
            continue
        r = by_id[d["rule"]]
        for field in ("strength", "severity"):
            want = _target(d["change"], field)
            if want and r[field] != want:
                raise SystemExit(f"s4d: {r['id']} {field} is {r[field]}, S6a says {want}")
        label, detail = demotion_evidence(inp["table"][d["rule"]])
        evidence[label] += 1
        _add_note(r, f"S4d: S6a evidence {label} ({n_songs} test songs, noisy): {detail}.")

    data["rules"], changed = apply_answers(data["rules"], mined, inp)
    by_id = {r["id"]: r for r in [*data["rules"], *mined]}
    overridden = sum(
        (want := _target(d["change"], "severity")) is not None
        and d["rule"] in by_id
        and by_id[d["rule"]]["severity"] != want
        for d in inp["demotions"]
    )
    _add_note(by_id["pub.drums.all.sp_not_touching_fill"], _recount_note(inp["recounts"]))

    # answered conflicts (pointers) and artefact readings (notes only)
    for c in spec["conflicts"]:
        for rid in [*c["rules"], *(_mined_id(keys, k) for k in c.get("mined_rules", []))]:
            r = by_id[rid]
            r.setdefault("conflicts", []).append(
                {"with": f"docs/chart-style-conflicts.md#{c['id'].lower()}",
                 "note": f"{c['id']} answered {spec['answered']} ({c['answer']}): {c['title']}."}
            )  # fmt: skip
    artefacts = {}
    for a in spec["artefacts"]:
        hit = [r for r in mined if _match(r, a["match"])]
        artefacts[a["id"]] = hit
        for r in hit:
            _add_note(r, f"S4d {a['id']}: looks like an artefact ({a['title']}); not changed.")

    data["rules"] = [*data["rules"], *mined]
    errs = rules.validate_file(data)
    if errs:
        raise SystemExit("s4d: complete rule file fails the validator:\n" + "\n".join(errs[:20]))
    gaps = [
        r["id"]
        for r in data["rules"]
        if not r["support"] or not any(e["kind"] == "real" for e in r["examples"])
    ]
    if gaps:
        raise SystemExit(f"s4d: rules without support or a real example: {gaps[:10]}")
    report = {
        "evidence": evidence, "artefacts": artefacts, "keys": keys, "changed": changed,
        "thin_records": len(thin), "thin_cells": floor_cells(support)[1],
        "thin_demotions": sum(d["rule"] in thin for d in inp["demotions"]), "overridden": overridden,
    }  # fmt: skip
    return data, report


def _mined_id(keys: Mapping[str, str], support_key: str) -> str:
    for rid, k in keys.items():
        if k == support_key:
            return rid
    raise SystemExit(f"s4d: {support_key} is not a mined record")


class _Flow(dict):
    """A mapping written on one line."""


class _Dumper(yaml.SafeDumper):
    pass


_Dumper.add_representer(
    _Flow, lambda d, v: d.represent_mapping("tag:yaml.org,2002:map", v, flow_style=True)
)


def _flow(obj: Any) -> Any:
    if isinstance(obj, dict):
        inner = {k: _flow(v) for k, v in obj.items()}
        return _Flow(inner) if "opportunities" in obj or obj.get("kind") == "real" else inner
    if isinstance(obj, list):
        return [_flow(v) for v in obj]
    return obj


def dump_rules(data: Mapping[str, Any], inp: Mapping[str, Any]) -> str:
    sm, ss = inp["mining_summary"], inp["s6a_summary"]
    head = (
        "# Complete chart-style rule file (S4d): published + mined rules, generated by scripts/s4d_rules.py.\n"
        "# Do not edit: change published.yaml, the templates or t2/style/conflicts.yaml and rerun S4b/S6a/S4d.\n"
        "# Aaron's checkpoint 2.5 answers are applied (notes say where); mined levels need 30 Tier 1 charts.\n"
        f"# Mining signature {sm['signature']}: {sm['songs']} train songs ({sm['songs_per_tier']['tier1']} Tier 1).\n"
        f"# S6a demotions applied (strength/severity, reasons in notes). S6a used only {ss['songs_gate_passed']}\n"
        "# gate-passed Tier 1 test songs (R13 locked songs excluded), so its numbers are noisy: each demotion's note\n"
        "# says whether its evidence is weak (consistent with noise) or firm.\n"
        "# Conflicts and Aaron's answers: docs/chart-style-conflicts.md (AC-S8).\n"
        "# Real examples: song alias and time in seconds; feature-threshold examples have time 0.\n"
    )
    body = yaml.dump(_flow(data), Dumper=_Dumper, sort_keys=False, allow_unicode=True, width=120)
    return head + body


# ── The conflicts document ──────────────────────────────────────────────────────


def _pct(x: float) -> str:
    return f"{100 * x:.1f} %" if x < 0.9995 or x == 1 else f"{100 * x:.2f} %"


def _st(s: Mapping[str, Any] | None) -> str:
    if not s:
        return "-"
    return f"{_pct(s['chart_compliance'])} of {s['charts']}"


def _time(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:04.1f}"


def _cell_label(key: str) -> str:
    rule, part, diff = key.split("|")
    return f"`{rule}` {part} {diff}"


def _cell_row(key: str, v: Mapping[str, Any]) -> str:
    t1, lin = v["tiers"].get("tier1", {}), v["lineages"]
    eras = ", ".join(
        f"{e} {100 * s['chart_compliance']:.0f} %"
        for e, s in sorted(v["eras"].items())
        if s["charts"] >= MIN_CHARTS
    )
    opp = f"{_pct(t1['compliance'])} (LB {_pct(t1['wilson95'][0])})" if t1 else "-"
    level = v["level"] + ("" if v["lineage"] == "all" else f" ({v['lineage']})")
    return (
        f"| {_cell_label(key)} | {level} | {_st(t1)} | {_st(lin.get('rock_band'))} | "
        f"{_st(lin.get('guitar_hero'))} | {eras or '-'} | {opp} | {_st(v['tiers'].get('tier2'))} |"
    )


_HEAD = (
    "| cell | level | Tier 1 charts complying | Rock Band | Guitar Hero | eras (30+ charts) | "
    "onsets complying (Wilson LB) | Tier 2 |\n|---|---|---|---|---|---|---|---|"
)


def _examples(
    keys: list[str], support: Mapping[str, Any], names: Mapping[str, str], n: int = 3
) -> list[str]:
    out = []
    for key in keys:
        if not key.startswith("pub."):
            continue
        _, part, diff = key.split("|")
        for e in support[key]["examples"]["fail"][:1]:
            out.append(f"- {names.get(e['song'], 'unknown song')} (`{e['song']}`), {part} {diff}, "
                       f"at {_time(e['time_s'])}")  # fmt: skip
        if len(out) >= n:
            break
    return out


def _s6a_line(rid: str, table: Mapping[str, Any], dem: Mapping[str, Any]) -> str:
    row = table.get(rid)
    if not row or row["test_charts"] == 0:
        return f"- `{rid}`: no test charts."
    line = (
        f"- `{rid}`: test {_pct(row['test'])} of {row['test_charts']} charts (train {_pct(row['train'])}), "
        f"fires on {row['false_positives']}; verdict {row['verdict']}"
    )
    if rid in dem:
        label, detail = demotion_evidence(row)
        line += f" ({dem[rid]['change']}; evidence {label}: {detail})"
    return line + "."


def published_cells(inp: Mapping[str, Any]) -> list[str]:
    return [k for k in inp["support"] if k.startswith("pub.")]


def _lowest(v: Mapping[str, Any]) -> float:
    vals = [v["tiers"]["tier1"]["chart_compliance"]]
    vals += [s["chart_compliance"] for s in v["lineages"].values() if s["charts"] >= MIN_CHARTS]
    return min(vals)


def render_doc(inp: Mapping[str, Any], report: Mapping[str, Any], data: Mapping[str, Any]) -> str:
    support, names, spec, table = inp["support"], inp["names"], inp["spec"], inp["table"]
    sm, ss = inp["mining_summary"], inp["s6a_summary"]
    dem = {d["rule"]: d for d in inp["demotions"]}
    pub = {r["id"]: r for r in data["rules"] if r["strength"] == "published"}
    conflicts = spec["conflicts"]
    for c in conflicts:
        for k in c["cells"]:
            if k not in support:
                raise SystemExit(f"s4d: {c['id']} names unknown support key {k}")
    covered = {rid for c in conflicts for rid in c["rules"]}
    thin = sorted(
        k
        for k in published_cells(inp)
        if support[k]["tiers"].get("tier1", {}).get("charts", 0) < MIN_CHARTS
    )
    near = sorted(
        k for k in published_cells(inp)
        if k not in thin and k.split("|")[0] not in covered and _lowest(support[k]) < RULE_SHARE
    )  # fmt: skip
    n_near = len({k.split("|")[0] for k in near})
    by_cons = Counter(c["consequence"] for c in conflicts)
    cosmetic = sum(1 for c in conflicts if c.get("cosmetic"))
    L: list[str] = []
    w = L.append
    w("# Chart style conflicts (S4d)\n")
    w("Generated by `engine/scripts/s4d_rules.py` from `engine/t2/style/conflicts.yaml` and the mining output "
      f"(signature `{sm['signature']}`). Edit the spec and rerun; do not edit this file by hand.\n")  # fmt: skip
    w(f"**All answered by Aaron on {spec['answered']}** (checkpoint 2.5, AC-S8) and applied to "
      "`engine/t2/charts/rules/complete.yaml`; `published.yaml` is unchanged. Each conflict keeps its question and "
      "recommendation, followed by the answer. Rule severities under \"Rules\" are the ones now in force.\n")  # fmt: skip
    w("Other answers from the same sitting:\n")
    for a in spec["other_answers"]:
        w(f"- **{a['id']} = {a['answer']}.** {a['text']}")
    w(f"\n30-chart floor (P2): {report['thin_records']} mined records left out of `complete.yaml` and "
      f"{report['thin_cells']} mining cells now read \"insufficient data\". Answers changed "
      f"{len(report['changed'])} rule records.\n")  # fmt: skip
    w("Open follow-ups:\n")
    for c in conflicts:
        if c.get("follow_up"):
            w(f"- {c['id']}: {c['follow_up']}")
    w("")
    w(f"**{len(conflicts)} conflicts:** {by_cons['high']} high, {by_cons['medium']} medium, {by_cons['low']} "
      f"low consequence, ranked by how much the answer changes the writer, the reducer (S7) or the lint (T19) "
      f"on every generated chart. {cosmetic} of them {'is' if cosmetic == 1 else 'are'} cosmetic, and so are "
      f"the {len(near)} near-miss cells ({n_near} rules) at the end (one blanket question). {len(thin)} published cells have fewer than {MIN_CHARTS} Tier 1 "
      "charts and are not conflicts.\n")  # fmt: skip
    w("## How to read the numbers\n")
    w(
        f"- Mining: {sm['songs']} gate-passed train songs ({sm['songs_per_tier']['tier1']} Tier 1, "
        f"{sm['songs_per_tier']['tier2']} Tier 2), artist-capped, one version per song. Only Tier 1 classifies."
    )
    w(
        "- A **cell** is one rule or mined pattern on one part and difficulty. **Charts complying** is the share "
        "of charts with no violation (the section 4 bands: rule at 97 %, guideline at 80 %); **onsets "
        "complying** is per opportunity with its Wilson 95 % lower bound (AC-S14)."
    )
    w(
        "- **Rock Band** is every Tier 1 chart not by Neversoft (Harmonix and its eras rb1 to rb4); **Guitar "
        "Hero** is Neversoft. Guitar Hero has only about 55 guitar, 55 bass and 51 drum Tier 1 charts and no "
        "keys, so its numbers are coarse."
    )
    w(
        f"- **S6a** held-out numbers come from only {ss['songs_gate_passed']} gate-passed Tier 1 test songs "
        f"(R13 locked songs excluded: {ss['locked_excluded']}). One chart moves a rule by 3 to 5 points, so they "
        "are noisy; each demotion is labelled weak (consistent with noise: train inside the test interval, or "
        "a false-positive rate whose lower bound is under 3 %) or firm. A demotion that rests on one chart is "
        "never strong evidence."
    )
    w(
        "- Examples are real Tier 1 or Tier 2 train charts that break the rule (song, alias, time). Open them "
        "in Moonscraper to check a reading.\n"
    )
    w("## Summary\n")
    w("| id | conflict | consequence | kind | recommendation | answer |\n|---|---|---|---|---|---|")
    for c in conflicts:
        cons = c["consequence"] + (", cosmetic" if c.get("cosmetic") else "")
        w(f"| [{c['id']}](#{c['id'].lower()}) | {c['title']} | {cons} | {c['kind']} | "
          f"{c['short']} | {c['answer']} |")  # fmt: skip
    w(f"| [N](#near-misses) | {len(near)} near-miss cells in {n_near} rules | low, cosmetic | official charts break a rule in "
      f"a few charts | Keep the rules; treat the official breaks as slips. | {spec['near_misses_answer']} |\n")  # fmt: skip
    for c in conflicts:
        w(f'<a id="{c["id"].lower()}"></a>\n')
        w(f"## {c['id']} {c['title']}\n")
        w(
            f"Consequence **{c['consequence']}**{', cosmetic' if c.get('cosmetic') else ''}; {c['kind']}.\n"
        )
        w("Rules:")
        for rid in c["rules"]:
            r = pub[rid]
            src = r["source"][0]
            w(f"- `{rid}` (severity {r['severity']}, {r['status']}, source lineage "
              f"{r.get('lineage', 'all')}): {r['statement']} "
              f"Source {src['ref']}: \"{_short(src.get('quote', ''))}\"")  # fmt: skip
        for k in c.get("mined_rules", []):
            w(f"- mined `{_mined_id(report['keys'], k)}` ({_mined_level(k, support)})")
        w("")
        w(c["reading"].strip() + "\n")
        w(_HEAD)
        for k in c["cells"]:
            w(_cell_row(k, support[k]))
        w("")
        ex = _examples(c["cells"], support, names)
        if ex:
            w("Examples that break the published rule:")
            L.extend(ex)
            w("")
        w(f"Held-out test (S6a, {ss['songs_gate_passed']} songs, noisy):")
        for rid in c["rules"]:
            w(_s6a_line(rid, table, dem))
        w("")
        w(f"**Question.** {c['question'].strip()}\n")
        w(f"**Recommendation.** {c['recommendation'].strip()}\n")
        if c["id"] == "C06":
            L.extend(_c06_table(inp["recounts"]))
        if c["id"] == "C13":
            L.extend(_c13_table(inp["recounts"]))
        w(f"**Aaron's answer ({spec['answered']}):** {c['answer']}. {c['applied']}"
          + (f" Follow-up: {c['follow_up']}" if c.get("follow_up") else "") + "\n")  # fmt: skip
    w('<a id="near-misses"></a>\n')
    w("## Near misses (cosmetic)\n")
    w(f"Published cells (at least {MIN_CHARTS} Tier 1 charts, rule not in a conflict above) where the pooled "
      f"Tier 1 share or a lineage with {MIN_CHARTS}+ charts is under 97 %: official charts break the rule in "
      "a small share of charts.\n")  # fmt: skip
    w("| rule | cells | severity | Tier 1 (lowest cell) | Rock Band (lowest) | Guitar Hero (lowest) | example that "
      "breaks it |\n|---|---|---|---|---|---|---|")  # fmt: skip
    groups: dict[str, list[str]] = {}
    for k in near:
        groups.setdefault(k.split("|")[0], []).append(k)
    for rid, ks in groups.items():
        low = min(ks, key=lambda k: _lowest(support[k]))
        v = support[low]
        cells = (
            ", ".join(" ".join(k.split("|")[1:]) for k in ks)
            if len(ks) <= 3
            else f"{len(ks)} cells"
        )
        lin = {
            name: min((support[k]["lineages"].get(name) for k in ks if support[k]["lineages"].get(name)),
                      key=lambda s: s["chart_compliance"], default=None)
            for name in ("rock_band", "guitar_hero")
        }  # fmt: skip
        ex = v["examples"]["fail"][:1]
        exs = f"{names.get(ex[0]['song'], '?')} at {_time(ex[0]['time_s'])}" if ex else "-"
        w(f"| `{rid}` | {cells} | {pub[rid]['severity']} | {_st(v['tiers']['tier1'])} | "
          f"{_st(lin['rock_band'])} | {_st(lin['guitar_hero'])} | {exs} |")  # fmt: skip
    w("")
    w(
        "**Question.** Keep each of these rules as written (lint on generated charts at its current severity) and "
        "read the official breaks as charting slips or lineage habits?\n"
    )
    w("**Recommendation.** Yes. In each the official charts follow the rule in nearly every chart; a "
      "Guitar Hero share under 97 % rests on about 50 charts. `pub.vocals.phrase_capital` on harm2 is the "
      "exception worth a look: harmony lyrics that continue a HARM1 phrase may not start with a capital, so "
      "the low share may be the reading, not the charts.\n")  # fmt: skip
    w(f"**Aaron's answer ({spec['answered']}):** {spec['near_misses_answer']}. Rules kept at their current "
      "severity.\n")  # fmt: skip
    w("## Not in conflict\n")
    errs = [r for r in pub.values() if r["severity"] == "error"]
    for r in errs:
        cells = [k for k in published_cells(inp) if k.startswith(r["id"] + "|") and k not in thin]
        worst = min(support[k]["tiers"]["tier1"]["chart_compliance"] for k in cells)
        w(f"- Error rule `{r['id']}`: lowest Tier 1 share {_pct(worst)} over {len(cells)} cells, so it fires on "
          "no official chart (AC-S3 for errors holds on train).")  # fmt: skip
    w(
        f"- {len(thin)} published cells have fewer than {MIN_CHARTS} Tier 1 charts (mostly `rhythm`, one chart, "
        "and solo or keys slices): insufficient data, not conflicts."
    )
    w(
        "- STRUM's claims (`strum_claims` in `published.yaml`) are claims to test, not published rules; their "
        "verdicts are recorded there and are not repeated here.\n"
    )
    w("## Mined rules that look like artefacts\n")
    w(
        "Read against known Clone Hero, Rock Band and Guitar Hero conventions (S4d step 3). Each matching record "
        "carries a note in `complete.yaml`; none is changed. Counts are mined records (rule or guideline) after "
        "S6a.\n"
    )
    seen: set[str] = set()
    for a in spec["artefacts"]:
        hit = report["artefacts"][a["id"]]
        cnt = Counter(r["strength"] for r in hit)
        w(f"### {a['id']} {a['title']}\n")
        w(f"{len(hit)} records ({', '.join(f'{v} {k}' for k, v in sorted(cnt.items())) or 'none'}). "
          f"{a['reading'].strip()}\n")  # fmt: skip
        shown = [r for r in hit if r["id"] not in seen] or hit
        seen |= {r["id"] for r in hit}
        if hit:
            w("E.g. " + ", ".join(f"`{r['id']}`" for r in shown[:3]) + ".\n")
        w(f"Suggestion: {a['suggestion'].strip()}\n")
    ev = report["evidence"]
    w("## S6a demotions: how much they carry\n")
    w(f"{len(inp['demotions']) - report['thin_demotions']} demotions applied in `complete.yaml` "
      f"({report['thin_demotions']} more were on records the 30-chart floor removed; {report['overridden']} "
      f"severity demotions are overridden by Aaron's answers): {ev['weak']} weak, {ev['firm']} firm "
      f"(definitions above). The {ev['weak']} weak ones are still applied, as briefed, but should not be read as "
      "evidence that the rule fails on new songs; a larger test split (with `reducer-locked` songs released, or "
      "the next gold-set intake) would settle them.\n")  # fmt: skip
    return "\n".join(L).rstrip() + "\n"


def _c06_table(recounts: Mapping[str, Any]) -> list[str]:
    cells = recounts["cells"]
    same = all(v == cells["drums|expert"] for v in cells.values())
    out = [
        (
            f"**Re-count** ({recounts['drum_songs']} gate-passed train drum songs"
            f"{'; the same on all four difficulties' if same else '; Expert'}). Touching counts a shared "
            "boundary, overlap needs a shared span."
        ),
        "",
        (
            "| group | charts | charts clean, touching | charts clean, overlap | phrases clean, touching | "
            "phrases clean, overlap |"
        ),
        "|---|---|---|---|---|---|",
    ]
    for g, v in cells["drums|expert"].items():
        t, o = v["touch"], v["overlap"]
        out.append(
            f"| {g} | {t['charts']} | {_pct(t['chart_compliance'])} | {_pct(o['chart_compliance'])} | "
            f"{_pct(t['compliance'])} | {_pct(o['compliance'])} |"
        )
    return [
        *out,
        "",
        (
            "Guitar Hero drums have no fills, so its share says nothing. Under either reading Rock Band charts "
            "stay under the 97 % rule band."
        ),
        "",
    ]


def _c13_table(recounts: Mapping[str, Any]) -> list[str]:
    names = {
        "as_mined": "HARM2's own first note (as mined)",
        "with_harm1": "only starts shared with HARM1",
    }
    out = [
        "**Re-read** of HARM2 phrase starts:",
        "",
        "| reading | tier | charts | charts all capital | phrase starts capital |",
        "|---|---|---|---|---|",
    ]
    for reading, tiers in recounts["harm2_capitals"].items():
        for tier, v in tiers.items():
            out.append(
                f"| {names[reading]} | {tier} | {v['charts']} | {_pct(v['chart_compliance'])} | "
                f"{v['passes']} of {v['opportunities']} ({_pct(v['compliance'])}) |"
            )
    return [*out, ""]


def _short(q: str, n: int = 140) -> str:
    q = " ".join(q.split()).replace("|", "/")
    return q if len(q) <= n else q[: n - 3] + "..."


def _mined_level(key: str, support: Mapping[str, Any]) -> str:
    v = support[key]
    return f"{v['level']}, {v['lineage']}"


# ── Main ────────────────────────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--data", type=Path, default=None, help="default: T2_DATA (config.data_root())")
    ap.add_argument("--check", action="store_true", help="fail if the outputs are not up to date")
    args = ap.parse_args(argv)
    inp = load_inputs(args.data or config.data_root())
    data, report = build_rules(inp)
    inp["support"] = floor_cells(inp["support"])[0]  # the document shows the floored levels
    outputs = {OUT_RULES: dump_rules(data, inp), OUT_DOC: render_doc(inp, report, data)}
    if args.check:
        stale = [
            p
            for p, text in outputs.items()
            if not p.exists() or p.read_text(encoding="utf-8") != text
        ]
        if stale:
            print("stale: " + ", ".join(str(p) for p in stale))
            return 1
    else:
        for p, text in outputs.items():
            p.write_text(text, encoding="utf-8", newline="\n")
    rules.load_rules(OUT_RULES)  # reload and validate what is on disk
    n = Counter(r["strength"] for r in data["rules"])
    print(
        f"{len(data['rules'])} rules ({dict(sorted(n.items()))}); demotion evidence {dict(report['evidence'])}"
    )
    print(f"artefacts: { {k: len(v) for k, v in report['artefacts'].items()} }")
    print(
        f"answers changed {len(report['changed'])} records; 30-chart floor: {report['thin_records']} mined "
        f"records left out, {report['thin_cells']} cells now insufficient data"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
