"""R28s: score tempo methods per section from EXISTING runs. CPU only; no detector, no GPU, no tuning.

Re-scores each arm with `tempo_bench.run_arm` (the bench's own code and defaults), captures every method's beat
lines by wrapping `tempo_metrics.beat_metrics`, then scores hit35 / prec35 against the chart beats per section.

Units: `analysis` = the arm's own `song.sections` (STRUM's labels; class = name without the trailing number);
`win30` = fixed 30 s windows from the start of the evaluation span, class = first / mid / last third of the span.
Sections or windows with fewer than MIN_REF chart beats are skipped.

Usage (cwd = engine/):  PYTHONPATH=. .venv/Scripts/python.exe scripts/r28s_sections.py --out <dir>
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

from t2.bench import sets
from t2.bench import tempo_bench as TB
from t2.bench import tempo_metrics as M

METHODS = ("strum", "beat_this_raw", "baseline", "baseline_clamp", "beatmap", "refit")
KEYS = {"beat_this_raw": "beat_this"}  # bench row key
LOCKED = Path(r"F:\transcriber-2\out\r22\tempo-locked")
DEV_BENCH = Path(
    r"F:\transcriber-2\out\r21j\final"
)  # strum..beatmap (R21j code); refit from R21h's run
DEV_REFIT = Path(r"F:\transcriber-2\out\r21h\tempo-dev")
MANIFEST = Path(r"F:\transcriber-2\sets\r13\tempo-locked.json")
CHARTS = Path(r"M:\_Organized\Songs")
MIN_REF = 8
WIN = 30.0
MARGIN = 0.05  # a section "counts" for/against a method when its F differs from baseline_clamp by more than this
TOL = 0.005


def capture(row: dict, chart: Path, offsets: dict, cache: Path) -> dict:
    """Re-run the bench's arm scoring, return {method: (cand, ref, lo, hi)} and the new bench row."""
    got: list[tuple] = []
    orig = M.beat_metrics

    def rec(cand, ref, lo, hi):
        got.append((np.asarray(cand), np.asarray(ref), lo, hi))
        return orig(cand, ref, lo, hi)

    M.beat_metrics = rec
    try:
        new = TB.run_arm(row["arm"], row["slug"], chart, Path(row["run"]), offsets, methods=METHODS,
                         span=row["span_mode"], cache_dir=cache)  # fmt: skip
    finally:
        M.beat_metrics = orig
    # lines dict order in run_arm: strum, beat_this_raw, beatmap, baseline, baseline_clamp, refit
    order = [m for m in ("strum", "beat_this_raw", "beatmap", "baseline", "baseline_clamp", "refit")
             if m in METHODS and not (m in ("beatmap", "refit") and "blocked" in new.get(m, {}))]  # fmt: skip
    return {"lines": dict(zip(order, got[: len(order)], strict=True)), "row": new}


def seg_score(cand, ref, lo, hi, a, b):
    """hit35 and prec35 of beats inside [a, b), cand taken over the same 0.5 s margin as the bench."""
    a, b = max(a, lo), min(b, hi)
    c = cand[(cand >= lo - 0.5) & (cand <= hi + 0.5)]
    r = ref[(ref >= a) & (ref < b)]
    if len(r) < MIN_REF:
        return None
    cs = c[(c >= a) & (c < b)]
    hit = float(np.mean(M.nearest_abs(r, c) * 1000 <= M.HIT_MS))
    prec = float(np.mean(M.nearest_abs(cs, ref) * 1000 <= M.HIT_MS)) if len(cs) else 0.0
    f = 2 * hit * prec / (hit + prec) if hit + prec else 0.0
    return {"hit35": hit, "prec35": prec, "f": f, "n_ref": len(r)}


def units(row: dict, lo: float, hi: float) -> list[tuple[str, str, float, float]]:
    """(unit kind, class, start, end) for one arm."""
    out = []
    af = json.loads((Path(row["run"]) / "analysis.json").read_text(encoding="utf-8"))
    secs = af["song"]["sections"].get("value") or []
    if len(secs) >= 2:  # a single "Intro" spanning the song is no section
        for s in secs:
            e = s.get("end") or hi
            out.append(("analysis", re.sub(r"\s+\d+$", "", s["name"]), s["start"], e))
    t, n = lo, 0
    while t < hi:
        out.append(("win30", "", t, min(t + WIN, hi)))
        n += 1
        t += WIN
    thirds = lo + (hi - lo) * np.array([1 / 3, 2 / 3])
    return [(k, c or ("first" if a < thirds[0] else "mid" if a < thirds[1] else "last"), a, b)
            for k, c, a, b in out]  # fmt: skip


def boot(vals: dict[str, float], n: int = 4000, seed: int = 28) -> list[float]:
    """95% bootstrap interval of the mean over songs."""
    v = np.array(list(vals.values()))
    rng = np.random.default_rng(seed)
    m = v[rng.integers(0, len(v), (n, len(v)))].mean(axis=1)
    return [round(float(np.percentile(m, 2.5)), 3), round(float(np.percentile(m, 97.5)), 3)]


def whole_check(rows, news) -> list[str]:
    bad = []
    for old, new in zip(rows, news, strict=True):
        for m in METHODS:
            ko = KEYS.get(m, m)
            if ko not in old or "blocked" in old.get(ko, {}):
                continue
            for met in ("hit35", "prec35"):
                a, b = old[ko].get(met), new.get(ko, {}).get(met)
                if a is None or b is None or abs(a - b) > TOL:
                    bad.append(f"{old['arm']} {old['slug']} {m} {met}: stored {a} vs rescored {b}")
    return bad


def process(label, rows, charts, offsets, cache, refit_rows=None):
    """Per arm: rescore and section-score. Returns (records, mismatches)."""
    recs, news, used = [], [], []
    for row in rows:
        if "blocked" in row or row["slug"] not in charts:
            continue
        cap = capture(row, charts[row["slug"]], offsets, cache)
        news.append(cap["row"])
        used.append(row)
        lo, hi = row["eval_span_s"]
        for kind, cls, a, b in units(row, lo, hi):
            for m, (cand, ref, lo2, hi2) in cap["lines"].items():
                sc = seg_score(cand, ref, lo2, hi2, a, b)
                if sc:
                    recs.append({"set": label, "arm": row["arm"], "slug": row["slug"], "kind": kind,
                                 "cls": cls, "start": round(a, 1), "end": round(b, 1), "method": m, **sc})  # fmt: skip
    return recs, whole_check(used, news)


def summarize(recs):
    """Per (set, arm, kind, class, method): mean F/hit/prec over songs, and paired diff vs baseline_clamp."""
    out = []
    keys = sorted({(r["set"], r["arm"], r["kind"], r["cls"]) for r in recs})
    for s, arm, kind, cls in keys:
        sub = [r for r in recs if (r["set"], r["arm"], r["kind"], r["cls"]) == (s, arm, kind, cls)]
        base = {(r["slug"], r["start"]): r for r in sub if r["method"] == "baseline_clamp"}
        for m in METHODS:
            mine = {(r["slug"], r["start"]): r for r in sub if r["method"] == m}
            if not mine:
                continue
            keysb = [k for k in mine if k in base]
            per_song: dict[str, list[float]] = {}
            for k in keysb:
                per_song.setdefault(k[0], []).append(mine[k]["f"] - base[k]["f"])
            sd = {k: float(np.mean(v)) for k, v in per_song.items()}
            diffs = [mine[k]["f"] - base[k]["f"] for k in keysb]
            ent = {"set": s, "arm": arm, "kind": kind, "cls": cls, "method": m, "n_units": len(mine),
                   "n_songs": len(per_song),
                   "hit35": round(float(np.mean([r["hit35"] for r in mine.values()])), 3),
                   "prec35": round(float(np.mean([r["prec35"] for r in mine.values()])), 3),
                   "f": round(float(np.mean([r["f"] for r in mine.values()])), 3)}  # fmt: skip
            if m != "baseline_clamp" and sd:
                ent.update(dF=round(float(np.mean(list(sd.values()))), 3), ci=boot(sd),
                           wins=sum(d > MARGIN for d in diffs), losses=sum(d < -MARGIN for d in diffs),
                           ties=sum(abs(d) <= MARGIN for d in diffs))  # fmt: skip
            out.append(ent)
    return out


def table(summ) -> str:
    lines = []
    for (s, arm, kind), grp in _group(summ, ("set", "arm", "kind")):
        lines += [f"\n### {s} / {arm} / {kind}\n",
                  "| class | method | units | songs | hit35 | prec35 | F | dF vs clamp [95% CI over songs] | wins/ties/losses (>0.05 F) |",
                  "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for e in sorted(grp, key=lambda e: (e["cls"], METHODS.index(e["method"]))):
            d = "" if "dF" not in e else f"{e['dF']:+.3f} [{e['ci'][0]:+.3f}, {e['ci'][1]:+.3f}]"
            w = "" if "dF" not in e else f"{e['wins']}/{e['ties']}/{e['losses']}"
            lines.append(f"| {e['cls']} | {e['method']} | {e['n_units']} | {e['n_songs']} | {e['hit35']:.3f} | "
                         f"{e['prec35']:.3f} | {e['f']:.3f} | {d} | {w} |")  # fmt: skip
    return "\n".join(lines)


def _group(rows, keys):
    seen: dict[tuple, list] = {}
    for r in rows:
        seen.setdefault(tuple(r[k] for k in keys), []).append(r)
    return sorted(seen.items())


def winners(summ):
    """Rows where a method beats baseline_clamp with a CI over songs excluding 0."""
    return [e for e in summ if "ci" in e and e["ci"][0] > 0 and e["n_songs"] >= 3]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", choices=["locked", "dev"])
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    allrecs, mism = [], []
    if a.only in (None, "locked"):
        man = sets.load_manifest(MANIFEST)
        charts = {sets.slug(i): CHARTS / i.split("/", 1)[-1] for i in man["ids"]}
        rows = json.loads((LOCKED / "tempo-bench.json").read_text())
        offs = json.loads((LOCKED / "offsets.json").read_text())
        r, mm = process("locked", rows, charts, offs, LOCKED / "onsets")
        allrecs += r
        mism += mm
    if a.only in (None, "dev"):
        charts = {k: CHARTS / v for k, v in TB.DEV_SONGS.items()}
        rows = json.loads((DEV_BENCH / "tempo-bench.json").read_text())
        offs = json.loads((DEV_BENCH / "offsets.json").read_text())
        r, mm = process("dev", rows, charts, offs, DEV_REFIT / "onsets")
        allrecs += r
        mism += mm
    summ = summarize(allrecs)
    (a.out / "sections.json").write_text(json.dumps({"records": allrecs, "summary": summ,
                                                      "whole_song_mismatches": mism}, indent=1))  # fmt: skip
    (a.out / "sections.md").write_text(table(summ), encoding="utf-8")
    print(f"records {len(allrecs)}; whole-song mismatches (> {TOL}): {len(mism)}")
    for m in mism[:30]:
        print("  ", m)
    w = winners(summ)
    print(f"cells with CI above 0 vs baseline_clamp: {len(w)}")
    for e in w:
        print(
            "  ",
            e["set"],
            e["arm"],
            e["kind"],
            e["cls"],
            e["method"],
            e["dF"],
            e["ci"],
            e["wins"],
            e["losses"],
        )
    return 0 if not mism else 1


if __name__ == "__main__":
    sys.exit(main())
