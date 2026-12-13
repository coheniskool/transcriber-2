"""S6a: mined rules on held-out songs (AC-S2) and lint false positives on Tier 1 (AC-S3).

Input: S4b's `mined.yaml`, `support.json` and `summary.json`, and the gold set's test split, Tier 1 only, minus
every song of an R13 locked set (by id, version id and song_key). Those songs get their own chart-gate rows in
`<out>/chart-gate-test.csv` (the train CSV is only S4b's) and are counted with S4b's per-song counter.

A chart is one song x part x difficulty with at least one opportunity; lint fires on it when it breaks more
than `max_violations` opportunities (0 for mined rules).
- AC-S2, mined and guideline records: chart compliance on test within 3 points of train, either way. A
  lineage convention is compared on its own lineage.
- AC-S3, lint checks (published rules and mined rules; a guideline is not a lint check, SPEC section 4):
  fires on at most 3 % of charts, and an error rule on none.

Failing rules are demoted in copies (`mined-demoted.yaml`, `published-demoted.yaml`); the inputs are not
rewritten. A mined rule drops one strength (mined -> guideline -> prior) and to severity info; a published rule
keeps its strength and drops one severity (error -> warning -> info).
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from t2.style import mine, rules
from t2.style.features import alias_of

MAX_DRIFT = 0.03
MAX_FP = 0.03


def locked_ids(folder: Path) -> set[str]:
    """Every song id in the R13 locked manifests; none at all is an error, not an empty set."""
    files = sorted(Path(folder).glob("*-locked.json"))
    if not files:
        raise ValueError(f"no locked-set manifests in {folder}")
    return {i for f in files for i in json.loads(f.read_text(encoding="utf-8"))["ids"]}


def held_out(
    gold: list[dict[str, Any]], locked: set[str], locked_keys: set[str], split: str = "test"
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(Tier 1 songs of `split` to use, those excluded as locked with what matched)."""
    keep, out = [], []
    for s in sorted(gold, key=lambda s: s["id"]):
        if s["split"] != split or s["tier"] != 1:
            continue
        by = []
        if {s["id"], *(s.get("version_ids") or [])} & locked:
            by.append("id")
        if s["song_key"] in locked_keys:
            by.append("song_key")
        if by:
            out.append({"id": s["id"], "song_key": s["song_key"], "matched": by})
        else:
            keep.append(s)
    return keep, out


def gate(ids: list[str], out: Path, workers: int) -> None:
    """Chart-gate rows for `ids` into `out` (resumable); raises when songs crash the gate."""
    from t2.gate import batch

    batch.run_cli(
        argparse.Namespace(
            split="test", ids=ids, limit=None, seed=mine.SEED, out=str(out), cache=None,
            resume=True, thresholds=None, ratings=None, charters=None, workers=workers,
        )
    )  # fmt: skip
    with out.open(encoding="utf-8", newline="") as f:
        crashed = [r["id"] for r in csv.DictReader(f) if "gate_exception" in str(r)]
    if len(crashed) > max(2, len(ids) // 100):
        cache = out.parent / (out.stem + "-cache")
        for i in crashed:  # so a rerun retries them
            (cache / batch._cache_name(i)).unlink(missing_ok=True)
        raise RuntimeError(f"{len(crashed)} of {len(ids)} songs crashed the gate")


def mined_keys(mined: list[dict], support: Mapping[str, Any]) -> dict[str, str]:
    """{mined record id: its `key|part|difficulty` in support.json}."""
    checks = mine.all_checks()
    by_id = {
        rec["id"]: full
        for full, r in support.items()
        for rec in mine.mined_records({full: r}, checks)
    }
    missing = [r["id"] for r in mined if r["id"] not in by_id]
    if missing:
        raise ValueError(f"mined.yaml and support.json disagree, e.g. {missing[:3]}")
    return {r["id"]: by_id[r["id"]] for r in mined}


def measure(
    rule: Mapping[str, Any],
    keys: list[str],
    lineage: str,
    support: Mapping[str, Any],
    records: list[tuple[Mapping[str, Any], Mapping[str, list]]],
) -> dict[str, Any]:
    """One table row: train and test chart compliance, false positives, verdict and reasons."""
    charts = ok = 0
    for k in keys:
        strata = support.get(k, {})
        got = strata.get("tiers", {}).get("tier1") if lineage == "all" else None
        if lineage != "all":
            got = strata.get("lineages", {}).get(lineage)
        if got:
            charts, ok = charts + got["charts"], ok + got["charts_ok"]
    allowed = rule["threshold"].get("max_violations", 0)
    n = fired = 0
    for song, counts in records:
        if lineage != "all" and mine.lineage_of(song) != lineage:
            continue
        for k in keys:
            if k in counts:
                n += 1
                fired += counts[k][0] - counts[k][1] > allowed
    train = ok / charts if charts else None
    test = 1 - fired / n if n else None
    is_mined = rule["strength"] != "published"
    lint = rule["strength"] != "guideline"
    reasons = []
    if n:
        if is_mined and train is not None and abs(test - train) > MAX_DRIFT + 1e-9:
            reasons.append(
                f"AC-S2: {test:.1%} of {n} test charts comply, train {train:.1%} "
                f"({(test - train) * 100:+.1f} points)"
            )
        if rule["severity"] == "error" and fired:
            reasons.append(f"AC-S3: error rule fires on {fired} of {n} Tier 1 test charts")
        elif lint and fired / n > MAX_FP + 1e-9:
            reasons.append(
                f"AC-S3: fires on {fired} of {n} Tier 1 test charts ({fired / n:.1%}, limit 3%)"
            )
    return {
        "rule": rule["id"],
        "lineage": lineage,
        "strength": rule["strength"],
        "severity": rule["severity"],
        "train_charts": charts,
        "train": None if train is None else round(train, 6),
        "test_charts": n,
        "test": None if test is None else round(test, 6),
        "false_positives": fired,
        "fp_rate": round(fired / n, 6) if n else None,
        "verdict": "demote" if reasons else "pass" if n else "no test data",
        "reasons": reasons,
    }


def demote(rule: dict[str, Any], reasons: list[str]) -> str:
    """Demote `rule` in place, write the reasons into its notes, and say what changed."""
    before = (rule["strength"], rule["severity"])
    if rule["strength"] == "published":
        rule["severity"] = {"error": "warning", "warning": "info"}.get(rule["severity"], "info")
    else:
        rule["strength"] = {"mined": "guideline"}.get(rule["strength"], "prior")
        rule["severity"] = "info"
    change = (
        ", ".join(
            f"{name} {a} -> {b}"
            for name, a, b in zip(
                ("strength", "severity"), before, (rule["strength"], rule["severity"]), strict=True
            )
            if a != b
        )
        or "none (already info)"
    )
    note = f"S6a demotion ({change}): " + "; ".join(reasons)
    rule["notes"] = f"{rule['notes']}\n{note}" if rule.get("notes") else note
    return change


def _table(rows: list[dict], head: str) -> str:
    def pct(x: float | None) -> str:
        return "-" if x is None else f"{x:.1%}"

    lines = [
        head,
        "",
        "| rule | strength | severity | lineage | train (charts) | test (charts) | false positives | verdict |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['rule']} | {r['strength']} | {r['severity']} | {r['lineage']} "
            f"| {pct(r['train'])} ({r['train_charts']}) | {pct(r['test'])} ({r['test_charts']}) "
            f"| {r['false_positives']} ({pct(r['fp_rate'])}) | {r['verdict']} |"
        )
    return "\n".join(lines) + "\n"


def run(
    *,
    mining: Path | None = None,
    out: Path | None = None,
    gold_path: Path | None = None,
    index_path: Path | None = None,
    locked_dir: Path | None = None,
    gate_csv: Path | None = None,
    split: str = "test",
    limit: int | None = None,
    workers: int = 2,
    resume: bool = True,
) -> dict[str, Any]:
    """Gate, count, judge and write the table, the demotions and the demoted copies to `out`.

    `split` other than test, or a `limit`, makes a smoke run (and accepts smoke mining output).
    `gate_csv` uses existing rows instead of running the gate.
    """
    import pandas as pd

    from t2 import config

    root = config.data_root()
    mining = Path(mining or root / "style" / "mining")
    out = Path(out or root / "style" / "s6a")
    smoke = split != "test" or bool(limit)

    def load(name: str) -> Any:
        return json.loads((mining / name).read_text(encoding="utf-8"))

    mining_summary, support = load("summary.json"), load("support.json")
    if mining_summary["signature"] != mine.signature():
        raise ValueError("rules or counting code changed since mining: rerun `t2 style mine`")
    if not smoke and (mining_summary["limit"] or mining_summary["partial_gate"]):
        raise ValueError(f"{mining} holds a smoke mining run, not the full one")
    mined = yaml.safe_load((mining / "mined.yaml").read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)

    gold = json.loads(Path(gold_path or root / "style" / "gold-set.json").read_text("utf-8"))
    index = pd.read_parquet(index_path or root / "datasets" / "ch-index.parquet").set_index("id")
    locked = locked_ids(locked_dir or root / "sets" / "r13")
    unknown = sorted(locked - set(index.index))
    if unknown:  # their song_key cannot be checked
        raise ValueError(f"{len(unknown)} locked songs are not in the index")
    songs, excluded = held_out(gold, locked, {index.loc[i, "song_key"] for i in locked}, split)
    if limit:
        songs = sorted(songs, key=lambda s: mine._order(s["id"], "limit"))[:limit]
        songs = sorted(songs, key=lambda s: s["id"])
    mine._dump(out / "locked-excluded.json", json.dumps(excluded, indent=1))
    print(f"{split} Tier 1: {len(songs)} songs, {len(excluded)} excluded as R13 locked", flush=True)
    if not songs:
        raise ValueError("no held-out song left")

    if gate_csv is None:
        gate_csv = out / f"chart-gate-{split}.csv"
        gate([s["id"] for s in songs], gate_csv, workers)
    verdicts = mine.read_gate(Path(gate_csv))
    jobs = []
    for s in songs:
        ok = sorted(i for i, r in verdicts.get(s["id"], {}).items() if r["status"] in mine.PASSING)
        if ok:
            jobs.append(
                {
                    "id": s["id"],
                    "path": str(index.loc[s["id"], "path"]),
                    "chart_format": str(index.loc[s["id"], "chart_format"]),
                    "gate_ok": ok,
                }
            )
    if not jobs:
        raise ValueError("no held-out song passes the gate")
    done = mine._count_all(jobs, out / f"counts-{split}.jsonl", workers, resume)
    errors = sorted(alias_of(j["id"]) for j in jobs if "error" in done[j["id"]])
    if len(errors) > max(2, len(jobs) // 100):
        raise RuntimeError(f"{len(errors)} of {len(jobs)} songs failed to count")
    meta = {s["id"]: s for s in songs}
    records = [(meta[j["id"]], done[j["id"]]["counts"]) for j in jobs]

    published = yaml.safe_load(rules.PUBLISHED_PATH.read_text(encoding="utf-8"))
    keys = mined_keys(mined["rules"], support)
    everything = sorted(set(support) | {k for _, counts in records for k in counts})
    rows, demotions = [], []
    copies = {"mined-demoted": copy.deepcopy(mined), "published-demoted": copy.deepcopy(published)}
    for name, data in copies.items():
        for rule in data["rules"]:
            if name == "mined-demoted":
                mine_keys, lineage = [keys[rule["id"]]], rule.get("lineage", "all")
            else:  # a published rule is one lint check over all its parts, on every lineage
                mine_keys = [k for k in everything if k.split("|")[0] == rule["id"]]
                lineage = "all"
            row = measure(rule, mine_keys, lineage, support, records)
            rows.append(row)
            if row["reasons"]:
                change = demote(rule, row["reasons"])
                demotions.append({"rule": row["rule"], "change": change, "reasons": row["reasons"]})
        errs = rules.validate_file(data) if data["rules"] else []
        if errs:
            raise rules.RuleError(errs)
        text = yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=110)
        mine._dump(out / f"{name}.yaml", text)

    summary = {
        "split": split,
        "smoke": smoke,
        "signature": mine.signature(),
        "songs": len(songs),
        "songs_gate_passed": len(jobs),
        "locked_excluded": len(excluded),
        "song_errors": errors,
        "rules": len(rows),
        "verdicts": {
            v: sum(r["verdict"] == v for r in rows) for v in ("pass", "demote", "no test data")
        },
    }
    head = (
        f"# S6a: Tier 1 {split} songs\n\n"
        + ("**Smoke run: these numbers mean nothing.**\n\n" if smoke else "")
        + f"{len(jobs)} of {len(songs)} songs pass the gate; {len(excluded)} excluded as R13 locked. "
        + "A chart is one song x part x difficulty."
    )
    mine._dump(out / "table.md", _table(rows, head))
    mine._dump(out / "table.json", json.dumps(rows, indent=1))
    mine._dump(out / "demotions.json", json.dumps(demotions, indent=1))
    mine._dump(out / "summary.json", json.dumps(summary, indent=1, sort_keys=True))
    print(json.dumps(summary), flush=True)
    return summary
