"""Check 6: hygiene (R10 section 2.6): scan-chart errors on Expert, 3-hand drum chords, pro markers,
five-lane and auto-generation flags. Reads the chart and `t2.charts.scan` only, never audio."""

from __future__ import annotations

import itertools
import re
from pathlib import Path

import numpy as np

from t2.gate.events import ChartInfo, Events, load_sections
from t2.gate.sync import FAIL, PASS, UNTESTABLE, CheckResult

FOLDER_FATAL = {"noChart", "invalidChart", "badChart"}


def norm_charter(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]*>", "", s)).strip().lower()


def load_charter_list(path: Path | None) -> set[str]:
    if path is None or not Path(path).is_file():
        return set()
    return {
        norm_charter(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    }


def base_name(name: str) -> str:
    return re.sub(r"[\s_]*(\d+|ii|iii|iv)$", "", name.strip().lower()).strip()


def section_pattern(ev: Events, sections: list[tuple[float, str]]) -> dict:
    """Bar-level lane-pattern Jaccard (1/16 grid) between repeated sections: mean, min and pair count."""
    if len(ev) == 0 or len(sections) < 2:
        return {"mean": None, "min": None, "pairs": 0}
    pos = ev.beat_pos()
    secs = sorted(sections)
    sets: list[tuple[str, frozenset]] = []
    for i, (s, name) in enumerate(secs):
        e = secs[i + 1][0] if i + 1 < len(secs) else float(ev.t.max()) + 1.0
        m = (ev.t >= s) & (ev.t < e)
        if m.sum() < 4:
            continue
        b0 = float(np.interp(s, ev.t, pos))
        items = frozenset(
            (round((pos[k] - b0) * 4), ln) for k in np.flatnonzero(m) for ln in ev.lanes[k]
        )
        sets.append((base_name(name), items))
    js = []
    by: dict[str, list[frozenset]] = {}
    for n, s in sets:
        by.setdefault(n, []).append(s)
    for group in by.values():
        for x, y in itertools.combinations(group, 2):
            u = len(x | y)
            if u:
                js.append(len(x & y) / u)
    if not js:
        return {"mean": None, "min": None, "pairs": 0}
    return {"mean": float(np.mean(js)), "min": float(np.min(js)), "pairs": len(js)}


def grid_share(ev: Events) -> tuple[float | None, bool]:
    """(share of events on the 1/16 grid, single tempo). Beat = t / beat_s is exact for one tempo."""
    if len(ev) == 0:
        return None, False
    single = bool(np.allclose(ev.beat_s, ev.beat_s[0], rtol=1e-6))
    beat = ev.t / ev.beat_s
    off = np.abs(beat * 4 - np.round(beat * 4))
    return float((off < 0.05).mean()), single


def check_hygiene(
    ev: Events,
    info: ChartInfo,
    scan,
    th: dict,
    *,
    charters: set[str] | None = None,
    scan_error: str | None = None,
) -> CheckResult:
    fails: list[str] = []
    flags: list[str] = []
    vals: dict = {}
    if scan is None:
        if scan_error:
            return CheckResult(UNTESTABLE, ["scan_unavailable"], [], {"scan_error": scan_error[:120]})
    else:
        _scan_findings(scan, ev.instrument, fails, vals)
    if ev.kind == "drums":
        _drum_hands_and_flags(ev, info, th, fails, flags, vals)
    if charters and norm_charter(info.charter) in charters:
        flags.append("autogen_charter")
    share = _section_findings(ev, info, th, flags, vals)
    vals["grid_share"] = None if share is None else round(share, 4)
    return CheckResult(FAIL if fails else PASS, fails, flags, vals)


def _scan_findings(scan, instrument: str, fails: list[str], vals: dict) -> None:
    """scan-chart errors: those on this instrument's Expert (or the whole folder) fail."""
    recorded = 0
    for i in scan.issues:
        # invalidChord stays fatal here whatever its lint severity: gate-v3 is frozen (R13).
        if i.severity != "error" and i.code != "invalidChord":
            continue
        if i.code == "invalidChart" and "is not named" in (i.description or ""):
            # A stray extra .mid/.chart (original.mid, a backup) beside the real chart: not a defect of it.
            vals["stray_chart_files"] = int(vals.get("stray_chart_files", 0)) + 1
            continue
        folder_fatal = i.code in FOLDER_FATAL
        diff = (i.difficulty or "").lower()
        same = (i.instrument or "").lower() == instrument
        if folder_fatal or (same and diff == "expert"):
            code = f"scan_error:{i.code}"
            if code not in fails:
                fails.append(code)
        else:
            recorded += 1
    vals["scan_errors_other"] = recorded
    vals["scan_warnings"] = scan.counts().get("warning", 0)


def _drum_hands_and_flags(
    ev: Events, info: ChartInfo, th: dict, fails: list[str], flags: list[str], vals: dict
) -> None:
    three = sum(1 for lanes in ev.lanes if len(lanes - {0}) > 2)
    vals["three_hand"] = three
    if three > th["three_hand_max"]:
        fails.append("three_hand")
    if info.ini_pro_drums and not info.has_pro_markers:
        flags.append("pro_markers_missing")
    if info.five_lane:
        flags.append("five_lane")


def _section_findings(
    ev: Events, info: ChartInfo, th: dict, flags: list[str], vals: dict
) -> float | None:
    """Auto-generation and section-pattern flags; returns the grid share."""
    sections = None
    share, single = grid_share(ev)
    if share is not None and share >= th["autogen_grid_share"] and single:
        sections = load_sections(info) if info.path is not None else []
        pat = section_pattern(ev, sections)
        vals["pattern_mean"] = None if pat["mean"] is None else round(pat["mean"], 3)
        if pat["pairs"] >= 3 and pat["min"] >= th["autogen_pattern"]:
            flags.append("autogen_grid")
    if ev.kind == "drums":
        if sections is None:
            sections = load_sections(info) if info.path is not None else []
        pat = section_pattern(ev, sections)
        vals["pattern_mean"] = None if pat["mean"] is None else round(pat["mean"], 3)
        if pat["mean"] is not None and pat["mean"] < 0.5:
            flags.append("section_pattern")
    return share
