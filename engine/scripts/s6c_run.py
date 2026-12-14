"""S6c: priors effect on test songs (AC-S6). See `t2/style/priors_effect.py` and `t2/style/apply_priors.py`.

    plan    pick the songs (gold set, gate-v2 rows, R13 manifests, library index; opens no chart) -> <out>/plan.json
    run     per song: summed mix of the chart folder's music, then `t2 run` (GPU, through nightq). Resumable.
    score   raw vs with-priors report from the cached outputs (CPU) -> <out>/report.{json,md}

Usage (cwd = engine/):  PYTHONPATH=. .venv/Scripts/python.exe scripts/s6c_run.py plan|run|score
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from r15_run import chart_folders, finished, summed_mix, t2_run

from t2 import config
from t2.bench import sets
from t2.style import priors_effect

OUT = Path(r"F:\transcriber-2\out\s6c")


def plan(args: argparse.Namespace) -> int:
    import pandas as pd

    data = config.data_root()
    gold = json.loads((data / "style" / "gold-set.json").read_text(encoding="utf-8"))
    with (data / "out" / "r13" / "chart-gate-v2.csv").open(encoding="utf-8") as fh:
        gate = list(csv.DictReader(fh))
    used: set[str] = set()
    manifests = sorted((data / "sets" / "r13").glob("*.json"))
    if not manifests:
        raise SystemExit("no R13 manifests: cannot exclude locked songs")
    for m in manifests:
        used |= set(json.loads(m.read_text(encoding="utf-8"))["ids"])
    ids = priors_effect.select(gold, gate, used, args.songs)
    if len(ids) < priors_effect.MIN_SONGS:
        raise SystemExit(f"only {len(ids)} songs qualify, need {priors_effect.MIN_SONGS}")
    index = pd.read_parquet(config.datasets_dir() / "ch-index.parquet").set_index("id")
    folders = chart_folders(ids)
    entries = [
        {
            "id": i,
            "slug": sets.slug(i),
            "chart": folders[i]["chart"],
            "chart_format": str(index.loc[i, "chart_format"]),
            "genre": str(index.loc[i, "genre"] or ""),
            "leakage_tag": folders[i]["leakage_tag"],
        }
        for i in ids
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "plan.json").write_text(
        json.dumps({"entries": entries}, indent=1), encoding="utf-8"
    )
    print(f"{len(entries)} songs -> {args.out / 'plan.json'}")
    return 0


def _plan(args: argparse.Namespace) -> list[dict]:
    path = args.plan or args.out / "plan.json"
    entries = json.loads(path.read_text(encoding="utf-8"))["entries"]
    for e in entries:
        e.setdefault("analysis", str(args.out / "runs" / e["slug"] / "analysis.json"))
        e.setdefault("mix", str(args.out / "runs" / e["slug"] / "mix.flac"))
    return entries


def run(args: argparse.Namespace) -> int:
    if not (args.out / "plan.json").is_file() and not args.plan:
        plan(args)
    failed = []
    entries = _plan(args)
    for n, e in enumerate(entries, 1):
        dst = args.out / "runs" / e["slug"]
        if finished(dst):
            print(f"[{n}/{len(entries)}] {e['slug']}: done already", flush=True)
            continue
        print(f"[{n}/{len(entries)}] {e['slug']}", flush=True)
        try:
            dst.mkdir(parents=True, exist_ok=True)
            if t2_run(summed_mix(Path(e["chart"]), dst), dst) or not finished(dst):
                failed.append(e["slug"])
        except Exception as exc:  # noqa: BLE001 - one bad song must not stop the run
            print(f"FAILED {e['slug']}: {type(exc).__name__}: {exc}", flush=True)
            failed.append(e["slug"])
    print(f"failed: {len(failed)} {failed}")
    return 1 if len(entries) - len(failed) < priors_effect.MIN_SONGS else 0


def score(args: argparse.Namespace) -> int:
    from t2.bench.offsets import OffsetCache

    data = config.data_root()
    priors = json.loads((data / "style" / "s4c" / "priors.json").read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    cache = OffsetCache(args.out / "offsets.jsonl")
    results, skipped = [], {}
    for e in _plan(args):
        try:
            results.append(priors_effect.evaluate_song(e, priors, cache=cache))
            d = results[-1]["distance"]
            print(f"{e['id']}: raw {d['raw']:.3f} priors {d['priors']:.3f}", flush=True)
        except Exception as exc:  # noqa: BLE001 - reported, and `enough_songs` guards the count
            skipped[e["id"]] = f"{type(exc).__name__}: {exc}"[:300]
            print(f"SKIPPED {e['id']}: {skipped[e['id']]}", flush=True)
    if not results:
        print("no song could be scored")
        return 1
    rep = {**priors_effect.aggregate(results), "skipped": skipped, "priors_gate": priors["gate"]}
    (args.out / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    note = f"Skipped: {len(skipped)} {sorted(skipped)}.\n" if skipped else ""
    (args.out / "report.md").write_text(priors_effect.markdown(rep, note), encoding="utf-8")
    print(f"passes={rep['passes']} {rep['checks']} -> {args.out / 'report.md'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("step", choices=("plan", "run", "score"))
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--plan", type=Path, help="default: <out>/plan.json")
    ap.add_argument("--songs", type=int, default=priors_effect.N_SONGS)
    args = ap.parse_args(argv)
    return {"plan": plan, "run": run, "score": score}[args.step](args)


if __name__ == "__main__":
    sys.exit(main())
