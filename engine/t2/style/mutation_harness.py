"""S6c: run `mutations.yaml` (AC-S4): every published and mined lint rule, and every claimed scan-chart code.

Lint: no failing opportunity on the base chart, at least one on the mutated chart, on every
(part, difficulty) of a mined rule and on the entry's pair of a published rule. Scan: each claimed code is
absent on base and present on mutated. Synthetic charts only; no library song is read.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from t2.style import mine, mutations, rules
from t2.style.features import _read


def _check(rule: Mapping[str, Any]) -> mine.Check:
    return mine.Check(
        rule["id"],
        rule["scope"],
        tuple(rule["instrument"]),
        tuple(rule["difficulty"]),
        rule.get("applies_when"),
        rule["check"],
        dict(rule.get("params") or {}),
    )


def _violations(folder: Path, fmt: str, check: mine.Check, part: str, diff: str) -> int:
    chart, _ = _read(folder, fmt)
    got = mine.count_chart(chart, [check], None).get(f"{check.key}|{part}|{diff}")
    return 0 if got is None else got[0] - got[1]


def lint_row(
    rule: Mapping[str, Any],
    entry: Mapping[str, Any],
    targets: Sequence[tuple[str, str]],
    combo: Mapping[str, Any] | None,
    spec: Mapping[str, Any],
    work: Path,
) -> dict[str, Any]:
    """One rule over its (part, difficulty) targets; `caught` when every target is clean then broken."""
    fmt = entry.get("format", "chart")
    check = _check(rule)
    failures = []
    for part, diff in targets:
        kw = {"part": part, "difficulty": diff, "combo": combo, "spec": spec}
        base = mutations.materialise(entry, "base", work / "base", **kw)
        bad = mutations.materialise(entry, "mutated", work / "bad", **kw)
        b, m = _violations(base, fmt, check, part, diff), _violations(bad, fmt, check, part, diff)
        if b or not m:
            failures.append(f"{part}/{diff}: base {b}, mutated {m}")
    return {
        "rule": rule["id"],
        "severity": rule.get("severity"),
        "targets": len(targets),
        "caught": bool(targets) and not failures,
        "failures": failures,
    }


def _guard(rule_id: str, fn: Any) -> dict[str, Any]:
    try:
        return fn()
    except Exception as e:  # noqa: BLE001 - a broken recipe is a result row, not a crash
        return {"rule": rule_id, "targets": 0, "caught": False, "failures": [f"{type(e).__name__}: {e}"]}  # fmt: skip


def run_published(spec: Mapping[str, Any], work: Path) -> list[dict[str, Any]]:
    by_id = rules.load_rules().by_id()
    rows = []
    for e in spec["published"]:
        target = [(e["part"], e.get("difficulty", "none"))]
        rows.append(
            _guard(
                e["rule"], lambda e=e, t=target: lint_row(by_id[e["rule"]], e, t, None, spec, work)
            )
        )
    return rows


def run_mined(
    records: Sequence[Mapping[str, Any]], spec: Mapping[str, Any], work: Path
) -> list[dict[str, Any]]:
    rows = []
    for r in records:

        def one(r: Mapping[str, Any] = r) -> dict[str, Any]:
            targets = [(p, d) for p in r["instrument"] for d in r["difficulty"]]
            combo = mutations.combo_of(r)
            return lint_row(r, mutations.entry_for(r, spec), targets, combo, spec, work)

        rows.append(_guard(r["id"], one))
    return rows


def run_scan(spec: Mapping[str, Any], work: Path) -> list[dict[str, Any]]:
    """One row per (entry, claimed scan-chart code). Needs `t2.charts.scan.TOOLS_DIR` installed."""
    from t2.charts.scan import scan_chart_folder

    rows = []
    entries = [*spec["published"], *spec["scan"]]
    for e in (x for x in entries if x.get("scan")):
        name = e.get("rule") or e["id"]
        try:
            codes = {}
            for which in ("base", "mutated"):
                folder = mutations.materialise(e, which, work / which, spec=spec)
                codes[which] = set(scan_chart_folder(folder).by_code())
        except Exception as exc:  # noqa: BLE001
            rows += [
                {"entry": name, "code": c, "caught": False, "failures": [str(exc)[:300]]}
                for c in e["scan"]
            ]
            continue
        for c in e["scan"]:
            failures = []
            if c in codes["base"]:
                failures.append("present on the base chart")
            if c not in codes["mutated"]:
                failures.append(f"absent on the mutated chart (got {sorted(codes['mutated'])})")
            rows.append({"entry": name, "code": c, "caught": not failures, "failures": failures})
    return rows


def summarise(result: Mapping[str, Any]) -> dict[str, dict[str, int]]:
    return {
        side: {"total": len(result[side]), "caught": sum(r["caught"] for r in result[side])}
        for side in ("published", "mined", "scan")
    }


def markdown(result: Mapping[str, Any]) -> str:
    lines = ["# S6c: mutation harness (AC-S4)", "", "| Side | Total | Caught |", "|---|---|---|"]
    lines += [f"| {k} | {v['total']} | {v['caught']} |" for k, v in summarise(result).items()]
    lines += ["", "## Misses", ""]
    misses = [
        f"- {side}: {r.get('rule') or r['entry'] + ' ' + r['code']}: {'; '.join(r['failures'])}"
        for side in ("published", "mined", "scan")
        for r in result[side]
        if not r["caught"]
    ]
    lines += misses or ["none"]
    lines += ["", "## Published rules", "", "| Rule | Severity | Caught |", "|---|---|---|"]
    lines += [
        f"| {r['rule']} | {r.get('severity')} | {'yes' if r['caught'] else 'NO'} |"
        for r in result["published"]
    ]
    lines += ["", "## Mined rules", "", "| Rule | Targets | Caught |", "|---|---|---|"]
    lines += [
        f"| {r['rule']} | {r['targets']} | {'yes' if r['caught'] else 'NO'} |"
        for r in result["mined"]
    ]
    lines += ["", "## scan-chart", "", "| Entry | Code | Caught |", "|---|---|---|"]
    lines += [
        f"| {r['entry']} | {r['code']} | {'yes' if r['caught'] else 'NO'} |" for r in result["scan"]
    ]
    return "\n".join(lines) + "\n"
