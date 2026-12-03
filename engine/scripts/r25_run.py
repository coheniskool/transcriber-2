"""R25 noise floor and regression baseline: repeat runs of the unchanged pipeline, scoring, aggregate.

Baseline label: "provisional: Set 1, re-baseline on R13 dev set".

Songs are the 7 R6 Set 1 slugs (`r6_run.SONGS`). Arm `stems` (default) runs `t2 run` on R6's stems-input folder
(`<r6>/stems-input/<slug>`): no separation, so the repeat noise measured is the detectors' (GPU nondeterminism).
Arm `mix` runs the summed mix (`<r6>/mix/<slug>/mix.flac`, Foolin' and Kings and Queens use the corrected
mix built by the R6 mix-fix) and so also exercises separation; `t2 run` reads its separation from the global
songs cache keyed by audio hash, so unless that cache is cleared the separation is REUSED across repeats and only
the detectors are re-drawn. Each repeat has its own empty `.cache` (a fresh `rep<N>/<slug>` folder), so every
detector stage is recomputed in every repeat.

Layout: <out>/rep<N>/<slug>/analysis.json (+ `r25-done.json` marker after `t2 run` returns 0),
        <out>/rep<N>/scores.json, <out>/r25-aggregate.{json,md}, <out>/r25-baseline-candidate.json.

Usage (from engine/, PYTHONPATH=.):
    python scripts/r25_run.py run   --out F:\\transcriber-2\\out\\r25 --reps 1 2 3 4 5 [--arm stems] [--only SLUG]
    python scripts/r25_run.py score --out F:\\transcriber-2\\out\\r25 [--reps 1 2 3 4 5]   # CPU only
    python scripts/r25_run.py aggregate --out F:\\transcriber-2\\out\\r25 [--accept-baseline --who W --reason R]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

LABEL = "provisional: Set 1, re-baseline on R13 dev set"
R6_OUT = Path(r"F:\transcriber-2\out\r6")
DONE = "r25-done.json"
PARTS = ("drums", "guitar")  # drums and guitar first; bass is scored too by score_pair but not reported as a headline


def songs() -> list[tuple[str, str]]:
    from r6_run import SONGS  # same folder

    return [(slug, name) for slug, name, _ in SONGS]


def input_for(arm: str, slug: str, r6: Path) -> Path:
    if arm == "stems":
        return r6 / "stems-input" / slug
    return r6 / "mix" / slug / "mix.flac"


def run_rep(out: Path, rep: int, arm: str, r6: Path, only: str | None, force: list[str]) -> int:
    engine = Path(__file__).resolve().parents[1]
    bad = 0
    for slug, _name in songs():
        if only and slug != only:
            continue
        dst = out / f"rep{rep}" / slug
        if (dst / DONE).exists():
            print(f"skip rep{rep} {slug} (done)", flush=True)
            continue
        src = input_for(arm, slug, r6)
        if not src.exists():
            print(f"MISSING input {src}", flush=True)
            bad += 1
            continue
        dst.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "t2.cli", "run", str(src), "--out", str(dst)]
        if force:
            cmd += ["--force", *force]
        print("RUN", " ".join(cmd), flush=True)
        rc = subprocess.run(cmd, cwd=engine, check=False).returncode
        if rc == 0 and (dst / "analysis.json").exists():
            (dst / DONE).write_text(json.dumps({"rep": rep, "arm": arm, "slug": slug, "src": str(src)}))
        else:
            print(f"FAILED rep{rep} {slug} rc={rc}", flush=True)
            bad += 1
    return 1 if bad else 0


def score_rep(out: Path, rep: int, cache_path: Path) -> Path | None:
    from r6_run import chart_dir

    from t2.bench.eval_report import baseline_scores
    from t2.bench.eval_run import score_pair
    from t2.bench.offsets import OffsetCache

    cache = OffsetCache(cache_path)  # offsets depend on chart and audio only, so shared by all repeats
    rows: list[dict] = []
    for slug, name in songs():
        analysis = out / f"rep{rep}" / slug / "analysis.json"
        if not (out / f"rep{rep}" / slug / DONE).exists() or not analysis.exists():
            print(f"rep{rep} {slug}: no finished analysis, not scored", flush=True)
            continue
        pair = {"id": slug, "chart": str(chart_dir(name)), "analysis": str(analysis)}
        rows += score_pair(pair, cache=cache, use_strum=False)
    if not rows:
        return None
    dst = out / f"rep{rep}" / "scores.json"
    dst.write_text(json.dumps(baseline_scores(rows), indent=1), encoding="utf-8")
    print("wrote", dst, flush=True)
    return dst


def fmt(x: float | None, nd: int = 4) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def render_md(agg: dict, checks: list[dict], reps: list[int]) -> str:
    note = f"Repeats: {reps}. F = SD of per-repeat means; MDE = 2.8 x paired SD / sqrt(n); T = max(2F, point)."
    L = [f"# R25 noise floor ({LABEL})", "", note, "",
         "| Instrument | Metric | n songs | runs | mean | F | max pair | within-song SD | paired SD | MDE | T |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for inst, ms in agg.items():
        for m, c in ms.items():
            L.append(f"| {inst} | {m} | {c['n_songs']} | {c['n_runs']} | {fmt(c['mean'])} | {fmt(c['F'], 5)} | "
                     f"{fmt(c['max_pair'], 5)} | {fmt(c['within_song_sd'], 5)} | {fmt(c['paired_sd'], 5)} | "
                     f"{fmt(c['MDE'], 5)} | {fmt(c['T'], 5)} |")
    L += ["", "## Regression-rule controls", "",
          "| Instrument | Metric | degraded by | degraded verdict | unchanged repeats flagged regression |",
          "|---|---|---|---|---|"]
    for r in checks:
        L.append(f"| {r['instrument']} | {r['metric']} | {r['degraded_amount']:.4f} | {r['degraded_verdict']} | "
                 f"{r['unchanged_false_regressions']} of {len(r['unchanged_verdicts'])} |")
    return "\n".join(L) + "\n"


def do_aggregate(out: Path, reps: list[int], accept: bool, who: str | None, reason: str | None) -> int:
    from t2.bench import eval_stats as st
    from t2.bench import noise_floor as nf

    have, scores = [], []
    for r in reps:
        p = out / f"rep{r}" / "scores.json"
        if p.exists():
            have.append(r)
            scores.append(json.loads(p.read_text(encoding="utf-8")))
    if len(scores) < 2:
        print(f"need at least 2 scored repeats, have {have}", file=sys.stderr)
        return 2
    agg = nf.aggregate(scores)
    checks = nf.rule_check(scores, agg)
    doc = {"label": LABEL, "reps": have, "aggregate": agg, "rule_check": checks,
           "degraded_all_regression": all(c["degraded_is_regression"] or c["degraded_floored_at_zero"] for c in checks),
           "false_regressions": sum(c["unchanged_false_regressions"] for c in checks)}
    (out / "r25-aggregate.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    (out / "r25-aggregate.md").write_text(render_md(agg, checks, have), encoding="utf-8")
    cand = nf.baseline_from(scores)
    cpath = out / "r25-baseline-candidate.json"
    cpath.write_text(json.dumps({"label": LABEL, "reps": have, "scores": cand}, indent=1), encoding="utf-8")
    print("wrote", out / "r25-aggregate.md", "and", cpath, flush=True)
    if accept:
        if not (who and reason):
            print("--accept-baseline needs --who and --reason", file=sys.stderr)
            return 2
        from t2.bench.eval_report import PROTOCOL

        st.accept_baseline(out / "baseline.json", cand, protocol=PROTOCOL, commit="", who=who,
                           reason=f"{LABEL}: {reason}", provenance={"label": LABEL, "reps": have})
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "score", "aggregate"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reps", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--arm", choices=["stems", "mix"], default="stems")
    ap.add_argument("--r6", type=Path, default=R6_OUT)
    ap.add_argument("--only", default=None)
    ap.add_argument("--force", nargs="+", default=[], help="stages for `t2 run --force` (e.g. separate.htdemucs)")
    ap.add_argument("--accept-baseline", action="store_true")
    ap.add_argument("--who", default=None)
    ap.add_argument("--reason", default=None)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "run":
        rc = 0
        for r in a.reps:
            rc |= run_rep(a.out, r, a.arm, a.r6, a.only, a.force)
        return rc
    if a.cmd == "score":
        for r in a.reps:
            score_rep(a.out, r, a.out / "offsets.jsonl")
        return 0
    return do_aggregate(a.out, a.reps, a.accept_baseline, a.who, a.reason)


if __name__ == "__main__":
    sys.exit(main())
