"""T19 (AC13): `t2 lint`: the validated rules and scan-chart on a generated song folder.

The rules are `complete.yaml` (published and mined, severities as answered), read on the written chart
(`notes.mid`, else `notes.chart`), so what is linted is what the game loads. Counts go into the folder's
chart report, `<folder>.build.json` (key `lint`) and `<folder>.build.md`, next to the folder and never
inside it. Lint only reads the folder: it never touches `analysis.json` or the chart's notes.

The two checks are isolated from each other and from the caller: a check that cannot run is listed in
`errors` and nothing is raised.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from t2.charts import scan as scan_mod
from t2.charts.builder import check_published, failing_by_severity
from t2.emit import emit
from t2.schema.events import Chart

_ORDER = ("error", "warning", "info")


def lint_chart(chart: Chart, rule_set=None) -> dict:
    """The rules on every part and difficulty: failing counts by severity and the failing rules."""
    results = check_published(chart, rule_set)
    return {
        "failing_by_severity": failing_by_severity(results),
        "failing_rules": [
            {
                "rule": r.rule,
                "severity": r.severity,
                "part": r.part,
                "difficulty": r.difficulty,
                "failures": r.failures,
            }
            for r in results
            if r.failures
        ],
    }


def scan_summary(scan: scan_mod.ScanResult) -> dict:
    return {"parsed": scan.parsed, "counts": scan.counts(), "by_code": scan.by_code()}


def lint_folder(folder: Path, *, rule_set=None, scan: scan_mod.ScanResult | None = None) -> dict:
    """Lint one song folder; `scan` reuses a scan the caller already ran. Never raises."""
    folder = Path(folder)
    out: dict[str, Any] = {"chart": None, "errors": []}
    try:
        from t2.style.features import _read  # pulls numpy/pandas

        chart, path = _read(folder, "mid")
        out["chart"] = path.name
        out |= lint_chart(chart, rule_set)
    except Exception as e:  # noqa: BLE001 - lint must never break chart generation
        out["errors"].append(f"rules: {type(e).__name__}: {e}"[:400])
    try:
        out["scan"] = scan_summary(scan or scan_mod.scan_chart_folder(folder))
    except Exception as e:  # noqa: BLE001
        out["errors"].append(f"scan: {type(e).__name__}: {e}"[:400])
    return out


def clean(result: dict) -> bool:
    """Both checks ran, scan-chart parsed the chart, and neither found an error."""
    scan = result.get("scan") or {}
    return bool(
        not result["errors"]
        and scan.get("parsed")
        and not scan["counts"].get("error")
        and not result["failing_by_severity"]["error"]
    )


def markdown(folder: Path, result: dict) -> str:
    lines = [f"# Chart report: {Path(folder).name}", "", f"Lint of `{result['chart']}`.", ""]
    rules, scan = result.get("failing_by_severity"), result.get("scan")
    lines += ["| Check | " + " | ".join(_ORDER) + " |", "|---|---|---|---|"]
    for name, counts in (
        ("rules (failing places)", rules),
        ("scan-chart", (scan or {}).get("counts")),
    ):
        cells = [str(counts.get(s, 0)) if counts is not None else "not run" for s in _ORDER]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    if result["errors"]:
        lines += ["", "## Could not run", ""] + [f"- {e}" for e in result["errors"]]
    if result.get("failing_rules"):
        lines += ["", "## Failing rules", "", "| Severity | Rule | Part | Difficulty | Places |"]
        lines.append("|---|---|---|---|---|")
        for r in sorted(result["failing_rules"], key=lambda r: _ORDER.index(r["severity"])):
            lines.append(
                f"| {r['severity']} | {r['rule']} | {r['part']} | {r['difficulty']} | {r['failures']} |"
            )
    if scan and scan["by_code"]:
        lines += ["", "## scan-chart codes", "", "| Code | Count |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in sorted(scan["by_code"].items())]
    return "\n".join(lines) + "\n"


def report_paths(folder: Path) -> tuple[Path, Path]:
    folder = Path(folder).resolve()
    return tuple(folder.with_name(f"{folder.name}.build.{ext}") for ext in ("json", "md"))


def lint_into_report(
    folder: Path,
    report: dict | None = None,
    *,
    rule_set=None,
    scan: scan_mod.ScanResult | None = None,
) -> dict:
    """Lint `folder` and write the result into its chart report (json and md); returns the result.

    `report` is the caller's report dict (changed in place); without it the existing json is read and its
    other keys kept. Never raises: a report that cannot be read or written is listed in `errors`."""
    result = lint_folder(folder, rule_set=rule_set, scan=scan)
    try:
        json_path, md_path = report_paths(folder)
        if report is None:
            report = json.loads(json_path.read_text("utf-8")) if json_path.is_file() else {}
        report["lint"] = result
        json_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        md_path.write_text(markdown(folder, result), encoding="utf-8")
    except Exception as e:  # noqa: BLE001
        result["errors"].append(f"report: {type(e).__name__}: {e}"[:400])
    return result


def register(sub: Any) -> None:
    p = sub.add_parser("lint", help="rules and scan-chart on a generated song folder (AC13)")
    p.add_argument("folder", type=Path, help="song folder with notes.mid or notes.chart")
    p.add_argument("--scan-tools", type=Path, help="tools/scan with node_modules")
    p.set_defaults(func=_cmd)


def _cmd(args: argparse.Namespace) -> int:
    """0: clean; 1: errors found or a check could not run; 2: no chart folder."""
    if not any((args.folder / n).is_file() for n in ("notes.mid", "notes.chart")):
        emit(type="error", message=f"no notes.mid / notes.chart in {args.folder}")
        return 2
    if args.scan_tools:
        scan_mod.TOOLS_DIR = args.scan_tools
    result = lint_into_report(args.folder)
    emit(
        type="done",
        command="lint",
        report=str(report_paths(args.folder)[0]),
        rules=result.get("failing_by_severity"),
        scan=(result.get("scan") or {}).get("counts"),
        errors=result["errors"],
    )
    return 0 if clean(result) else 1
