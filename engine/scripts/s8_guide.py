"""S8: the chart style guide (SPEC-chart-style AC-S5, AC-S7, AC-S10).

Reads, never writes, the complete rule file (S4d), `conflicts.yaml`, priors and charter profiles (S4c),
the gold set and the library index (song names and folders) and the S7d default reducer. Writes:
  docs/chart-style-guide.md           published rules, mined rules and guidelines per instrument and difficulty,
                                      priors, charter profiles, open conflicts, five spot checks
  docs/chart-style-guide-appendix.md  mined rules that carry little weight: priors, redundant, low evidence

    python scripts/s8_guide.py [--data DIR] [--check]
`--check` fails if either file differs from what the inputs give (reproducibility).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from t2 import config
from t2.style.features import alias_of

ENGINE = Path(__file__).resolve().parents[1]
DOCS = ENGINE.parent / "docs"
GUIDE = DOCS / "chart-style-guide.md"
APPENDIX = DOCS / "chart-style-guide-appendix.md"
SEED = 20261214
MIN_CHARTS = 30  # SPEC-chart-style section 4: below this a mined level says little
PARTS = ("guitar", "bass", "drums", "keys", "vocals")
DIFFS = ("expert", "hard", "medium", "easy")
VOCAL_PARTS = ("vocals", "harm1", "harm2", "harm3")
# artefact classes of conflicts.yaml that move a rule out of the main guide
LOW_EVIDENCE = {"A1", "A2"}
TRIVIAL = {"A3": "implied by a published rule", "A4": "implied by no chords on Easy",
           "A5": "parser cutoff", "A6": "game capability, not style", "A7": "encoding effect"}  # fmt: skip
PRIOR_FEATURES = {
    "guitar": ("density_per_s", "chord_rate", "sustain_share", "hopo_share", "grid_8th", "grid_16th", "lanes_used"),
    "drums": ("density_per_s", "hands2_share", "kick_per_beat", "grid_8th", "grid_16th", "fill_count_per_min"),
    "vocals": ("density_per_s", "notes_per_phrase", "phrase_len_s_mean", "pitch_range", "talkie_share"),
}  # fmt: skip
PRIOR_FEATURES["bass"] = PRIOR_FEATURES["keys"] = PRIOR_FEATURES["guitar"]


def cell_text(s: str) -> str:
    return " ".join(str(s).split()).replace("|", "\\|")


def clock(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:04.1f}"


def artefacts(rule: dict[str, Any]) -> set[str]:
    return set(re.findall(r"S4d (A\d+)", rule.get("notes") or ""))


def real_examples(rule: dict[str, Any], part: str, diff: str) -> list[tuple[str, dict[str, Any]]]:
    """[(verdict, example)] for one cell, else for any cell of the rule. Breaking examples first."""
    out = []
    for e in rule["examples"]:
        if e["kind"] != "real":
            continue
        m = re.match(r"(?:(\w+) (\w+): )?(complies|breaks the rule): (.*)", e["note"], re.DOTALL)
        cell, verdict, name = (m[1], m[2]), m[3], m[4]
        out.append(
            (
                cell not in ((part, diff), (None, None)),
                verdict == "complies",
                verdict,
                name,
                cell,
                e,
            )
        )
    out.sort(key=lambda x: x[:2])
    return [(v, {**e, "name": n, "cell": c}) for _, _, v, n, c, e in out]


def example_text(rule: dict[str, Any], part: str, diff: str) -> str:
    verdict, e = real_examples(rule, part, diff)[0]
    other = e["cell"] not in ((part, diff), (None, None))
    where = f" [{e['cell'][0]} {e['cell'][1]}]" if other else ""
    at = f" at {clock(e['time_s'])}" if e["time_s"] > 0 else " (whole chart)"
    return cell_text(
        f"{'breaks' if verdict != 'complies' else 'ok'}: {e['name']} `{e['song']}`{at}{where}"
    )


def tier1(rule: dict[str, Any], part: str, diff: str) -> dict[str, Any] | None:
    s = rule["support"]
    if "tiers" not in s:  # published rules are keyed by cell
        keys = [f"{p}/{diff}" for p in (VOCAL_PARTS if part == "vocals" else (part,))]
        s = next((s[k] for k in keys if k in s), None)
    return s and s["tiers"].get("tier1")


def numbers(rule: dict[str, Any], part: str, diff: str) -> str:
    t = tier1(rule, part, diff)
    if not t:
        return "no Tier 1 data"
    return f"{t['chart_compliance']:.1%} of {t['charts']} charts; {t['compliance']:.2%} of places"


def statement(rule: dict[str, Any]) -> str:
    s = rule["statement"]
    if rule["id"].startswith("mined."):
        s = "`" + s.split(": ", 1)[1] + "`"
    tags = []
    if "A8" in artefacts(rule):
        tags.append("Rock Band only, no Guitar Hero data")
    elif rule["id"].startswith("mined.") and rule["lineage"] != "all":
        tags.append(f"{rule['lineage'].replace('_', ' ')} convention")
    if rule["status"] == "unclear":
        tags.append("reading unclear")
    m = re.search(r"S4d: S6a evidence (weak|firm)", rule.get("notes") or "")
    if m:
        tags.append(f"S6a demoted, {m[1]} evidence")
    ids = sorted(
        {x for c in rule.get("conflicts") or [] for x in re.findall(r"#(c\d\d)", c["with"])}
    )
    tags += [f"[{i.upper()}](chart-style-conflicts.md#{i}) answered" for i in ids]
    return cell_text(s) + (f" _({'; '.join(tags)})_" if tags else "")


def source(rule: dict[str, Any]) -> str:
    return ", ".join(dict.fromkeys(s["ref"] for s in rule["source"]))


def table(rows: list[dict[str, Any]], part: str, diff: str) -> list[str]:
    out = ["| rule | severity | source | Tier 1 compliance | example |", "|---|---|---|---|---|"]
    for r in rows:
        out.append(
            f"| {statement(r)}<br><sub>`{r['id']}`</sub> | {r['severity']} | {source(r)} |"
            f" {numbers(r, part, diff)} | {example_text(r, part, diff)} |"
        )
    return out + [""]


def applies(rule: dict[str, Any], part: str, diff: str) -> bool:
    parts = VOCAL_PARTS if part == "vocals" else (part,)
    return bool(set(parts) & set(rule["instrument"])) and diff in rule["difficulty"]


def bucket(rule: dict[str, Any], part: str, diff: str) -> str:
    """published | rule | guideline | prior | trivial | thin (mined rules only past the first)."""
    if not rule["id"].startswith("mined."):
        return "published"
    t = tier1(rule, part, diff)
    a = artefacts(rule)
    if a & LOW_EVIDENCE or not t or t["charts"] < MIN_CHARTS:
        return "thin"
    if a & set(TRIVIAL):
        return "trivial"
    return {"mined": "rule", "guideline": "guideline", "prior": "prior"}[rule["strength"]]


def priors_table(priors: dict[str, Any], part: str, diffs: tuple[str, ...]) -> list[str]:
    out = [
        "Priors, pooled Tier 1: median (p10 to p90).",
        "",
        "| feature | " + " | ".join(diffs) + " |",
        "|---|" + "---|" * len(diffs),
    ]
    cells = [priors["parts"][part][d]["pooled"] for d in diffs]
    out.append("| songs | " + " | ".join(str(c["n_songs"]) for c in cells) + " |")
    for f in PRIOR_FEATURES[part]:
        vals = []
        for c in cells:
            v = c["features"].get(f)  # [n, mean, p10, p25, p50, p75, p90]
            vals.append(f"{v[4]:.3g} ({v[2]:.3g} to {v[6]:.3g})" if v else "-")
        out.append(f"| {f} | " + " | ".join(vals) + " |")
    return out + [""]


def gameplay_table(priors: dict[str, Any]) -> list[str]:
    out = [
        "## Star power, fills and sections (pooled Tier 1)",
        "",
        "| part | songs | measure: median (p10 to p90) |",
        "|---|---|---|",
    ]
    for part, g in sorted(priors["gameplay"].items()):
        p = g["pooled"]
        vals = "; ".join(
            f"{k} {v[4]:.3g} ({v[2]:.3g} to {v[6]:.3g})"
            for k, v in p["features"].items()
            if k != "has_bre"
        )
        thin = " (one song, ignore)" if p["n_songs"] < MIN_CHARTS else ""
        out.append(f"| {part} | {p['n_songs']}{thin} | {vals} |")
    return out + [""]


def profiles_section(profiles: dict[str, Any]) -> list[str]:
    out = [
        "## Charter profiles (AC-S7)",
        "",
        (
            f"{len(profiles['charters'])} charters have {profiles['min_charts']} or more Tier 1-2 charts. {profiles['gate']}."
            " The 5 features that most separate each from everyone else (Cliff's delta, -1 to 1; value is the"
            " charter's median against the others' median)."
        ),
        "",
        "| charter | charts | 1 | 2 | 3 | 4 | 5 |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, c in sorted(profiles["charters"].items()):
        tops = c["top_features"]
        if len(tops) != 5:
            raise SystemExit(f"s8: {name} has {len(tops)} profile features, AC-S7 asks for 5")
        cols = [
            f"{t['part']} {t['difficulty']} {t['feature']}: {t['median']:.3g} vs {t['others_median']:.3g}"
            f" ({t['delta']:+.2f})"
            for t in tops
        ]
        out.append(f"| {name} | {c['charts']} | " + " | ".join(cols) + " |")
    return out + [""]


def spot_checks(rules: list[dict[str, Any]], paths: dict[str, str]) -> list[str]:
    """Five seeded rules that have a timed real example on a playable instrument."""
    pool = []
    for r in rules:
        part, diff = r["instrument"][0], r["difficulty"][0]
        if part not in ("guitar", "bass", "drums", "keys"):
            continue
        if bucket(r, part, diff) not in ("published", "rule", "guideline"):
            continue
        timed = [x for x in real_examples(r, part, diff) if x[1]["time_s"] > 0]
        if timed:
            pool.append((r, timed[0]))
    pool.sort(key=lambda x: x[0]["id"])
    out = [
        "## Spot checks for Moonscraper",
        "",
        (
            f"Seed {SEED}, drawn from {len(pool)} rules (published, mined rule or guideline; guitar, bass, drums or"
            " keys; with a timed example). Times are seconds of chart time. Open the folder's chart, pick the track,"
            " jump to the time."
        ),
        "",
    ]
    for i, (r, (verdict, e)) in enumerate(random.Random(SEED).sample(pool, 5), 1):
        cell = e["cell"] if e["cell"][0] else (r["instrument"][0], r["difficulty"][0])
        look = (
            "the rule is BROKEN here: confirm you see the break"
            if verdict != "complies"
            else "the rule HOLDS here: confirm notes around this time obey it"
        )
        out += [
            f"{i}. `{r['id']}`: {statement(r)}",
            f"   - Song: {e['name']}; folder `{paths[e['song']]}`",
            f"   - Track: {cell[0]} {cell[1]}, at {clock(e['time_s'])}",
            f"   - Look for: {look}.",
        ]
    return out + [""]


def build(data: Path) -> dict[Path, str]:
    rules_file = yaml.safe_load(
        (ENGINE / "t2/charts/rules/complete.yaml").read_text(encoding="utf-8")
    )
    rules = rules_file["rules"]
    spec = yaml.safe_load((ENGINE / "t2/style/conflicts.yaml").read_text(encoding="utf-8"))
    reducer = json.loads((ENGINE / "t2/style/reducer_default.json").read_text(encoding="utf-8"))
    priors = json.loads((data / "style/s4c/priors.json").read_text(encoding="utf-8"))
    profiles = json.loads((data / "style/s4c/profiles.json").read_text(encoding="utf-8"))
    gold = json.loads((data / "style/gold-set.json").read_text(encoding="utf-8"))
    index = pd.read_parquet(data / "datasets/ch-index.parquet", columns=["id", "path"])
    by_id = dict(zip(index.id, index.path, strict=True))
    paths = {alias_of(s["id"]): by_id[s["id"]] for s in gold}

    unbacked = [r["id"] for r in rules if not any(e["kind"] == "real" for e in r["examples"])]
    if unbacked:
        raise SystemExit(f"s8: rules without a real example: {unbacked[:3]}")

    head = [
        "# Chart style guide (S8)",
        "",
        (
            "Generated by `engine/scripts/s8_guide.py`; do not edit by hand. Machine-readable rules:"
            " `engine/t2/charts/rules/complete.yaml`. Conflicts and Aaron's answers: [chart-style-conflicts.md](chart-style-conflicts.md)."
            " Thin and redundant mined rules: [chart-style-guide-appendix.md](chart-style-guide-appendix.md)."
        ),
        "",
        "## How to read this",
        "",
        "- **Published rules** come from an authoring reference (see Sources), with Aaron's conflict answers applied to severity and scope.",
        "- **Mined rules** hold in at least 97 % of official (Tier 1 train) charts; **guidelines** in 80 to 97 % and are priors, not lint.",
        "- **Tier 1 compliance**: share of charts with no violation, and share of places (opportunities) that comply.",
        "- Examples: `ok` complies, `breaks` violates the rule, on a real chart (song, alias, chart time).",
        (
            "- Lanes are G R Y B O. Mined rules are written as the lint check: `ioi_prev_beats` is the gap to the previous onset in beats,"
            " `held_gems` the gems sounding at once, `sustain_beats` the tail length."
        ),
        "- Held-out demotions rest on only 31 test songs, so they are noisy.",
        "",
        f"## Conflicts (answered by Aaron, {spec['answered']})",
        "",
        "| id | consequence | question area | answer |",
        "|---|---|---|---|",
    ]
    head += [
        f"| [{c['id']}](chart-style-conflicts.md#{c['id'].lower()}) | {c['consequence']} | {c['title']} | {c['answer']} |"
        for c in spec["conflicts"]
    ]
    verdicts = [
        f"{p} {d}: {m}" for p, v in reducer.items() if isinstance(v, dict) for d, m in v.items()
    ]
    head += [
        "",
        "## Difficulty reducer default (AC-S10)",
        "",
        "`engine/t2/style/reducer_default.json`, decided per cell on the locked set (tables: `tasks/findings/S7d.md`)."
        " Cells using the learned reducer: "
        + (", ".join(v.split(":")[0] for v in verdicts if v.endswith("learned")) or "none")
        + "; all other cells use STRUM's reducer. EasyChartGenerator is not a separate comparison: STRUM's easy rules stand for it (S7a section 8).",
        "",
    ]

    body: list[str] = []
    appendix = [
        "# Chart style guide: appendix",
        "",
        (
            "Mined records that carry little weight, one line each. Generated by `engine/scripts/s8_guide.py`."
            " Main guide: [chart-style-guide.md](chart-style-guide.md)."
        ),
        "",
        "- **prior**: below guideline level (often after an S6a demotion); measured tendency only.",
        "- **redundant**: true by another rule, the parser, or what a game can express.",
        f"- **low evidence**: fewer than {MIN_CHARTS} Tier 1 charts (for example rhythm: one chart).",
        "",
    ]
    for part in PARTS:
        body += [f"## {part.capitalize()}", ""]
        if part == "vocals":
            body += [
                (
                    "Clone Hero vocals have one chart and no difficulty levels: these apply to Expert, Hard, Medium and"
                    " Easy alike. Harmony parts are included."
                ),
                "",
            ]
        diffs = ("none",) if part == "vocals" else DIFFS
        for diff in diffs:
            by = {k: [] for k in ("published", "rule", "guideline", "prior", "trivial", "thin")}
            for r in rules:
                if applies(r, part, diff):
                    by[bucket(r, part, diff)].append(r)
            title = "all difficulties" if part == "vocals" else diff.capitalize()
            body += [f"### {part.capitalize()}, {title}", ""]
            for key, label in (
                ("published", "Published rules"),
                ("rule", "Mined rules"),
                ("guideline", "Guidelines"),
            ):
                if by[key]:
                    body += [f"**{label}** ({len(by[key])})", ""] + table(by[key], part, diff)
            rest = {"prior": by["prior"], "redundant": by["trivial"], "low evidence": by["thin"]}
            if any(rest.values()):
                body += [
                    "In the appendix: "
                    + ", ".join(f"{len(v)} {k}" for k, v in rest.items() if v)
                    + ".",
                    "",
                ]
                appendix += [f"## {part}, {title}", ""]
                appendix += [
                    "| kind | rule | source | Tier 1 compliance | example |",
                    "|---|---|---|---|---|",
                ]
                for kind, rows in rest.items():
                    appendix += [
                        f"| {kind} | {statement(r)}<br><sub>`{r['id']}`</sub> | {source(r)} |"
                        f" {numbers(r, part, diff)} | {example_text(r, part, diff)} |"
                        for r in rows
                    ]
                appendix.append("")
        body += priors_table(priors, part, diffs)

    song = [r for r in rules if "song" in r["instrument"]]
    body += ["## Whole song", "", f"**Published rules** ({len(song)})", ""] + table(
        song, "song", "none"
    )

    other = [
        r
        for r in rules
        if not any(applies(r, p, d) for p in PARTS for d in (*DIFFS, "none")) and r not in song
    ]
    appendix += ["## rhythm and other parts (not one of the five instruments)", ""]
    appendix += ["| rule | source | Tier 1 compliance | example |", "|---|---|---|---|"]
    for r in other:
        p, d = r["instrument"][0], r["difficulty"][0]
        appendix.append(
            f"| {statement(r)}<br><sub>`{r['id']}`</sub> | {source(r)} | {numbers(r, p, d)} | {example_text(r, p, d)} |"
        )
    appendix.append("")

    tail = gameplay_table(priors)
    tail += [
        (
            "Priors are also sliced by genre and tempo in `priors.json` (`<data>/style/s4c/`); a slice with fewer than"
            f" {priors['min_songs']} songs falls back to the pooled numbers."
        ),
        "",
    ]
    tail += profiles_section(profiles)
    tail += spot_checks(rules, paths)
    tail += ["## Sources", "", "| ref | title | url | revision |", "|---|---|---|---|"]
    tail += [
        f"| {k} | {cell_text(v.get('title', ''))} | {v.get('url', '')} | {v.get('revision', '')} |"
        for k, v in rules_file["sources"].items()
    ]
    tail.append(
        "| mined | this project's mining of Tier 1 train charts (S4b, signature in complete.yaml) | | |"
    )

    return {
        GUIDE: "\n".join(head + body + tail) + "\n",
        APPENDIX: "\n".join(appendix).rstrip() + "\n",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="S8: chart style guide")
    ap.add_argument("--data", type=Path, default=config.data_root())
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    bad = []
    for path, text in build(a.data).items():
        if a.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != text:
                bad.append(path.name)
        else:
            path.write_text(text, encoding="utf-8", newline="\n")
        print(f"{path.name}: {len(text.splitlines())} lines, {len(text) // 1024} KB")
    if bad:
        print(f"differs from the inputs: {', '.join(bad)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
