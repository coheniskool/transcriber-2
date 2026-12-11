"""R13 gate calibration on Aaron's R12 ratings (SPEC-chart-gate.md section 6). CPU only.

    run    gate the 19 rated charts (16 real from the library, read only; 3 damaged from the rating folder
           Aaron played) and store every measured value      -> <out>/rated-gate.json   (about 3 minutes)
    fit    fit thresholds on half A, test on half B, swap check, five-lane split
                                                              -> <out>/calibration.json

Usage (cwd = engine/):  PYTHONPATH=. .venv/Scripts/python.exe scripts/r13_calibrate.py run
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

RATINGS = Path(r"F:\transcriber-2\ratings")
PLAYS = RATINGS / "r12" / "private" / "plays.csv"
RATED_CSV = RATINGS / "r12" / "r12-ratings.csv"
SPLIT = RATINGS / "r12-split.csv"
PLAYED = RATINGS / "r12" / "for-aaron" / "Songs"
MUTATIONS = Path(r"F:\transcriber-2\out\r13\mutation-v2.jsonl")  # R11 suite re-run on gate-v2
OUT = Path(r"F:\transcriber-2\out\r13")


def _one(job: tuple[str, str]) -> tuple[str, dict]:
    from t2.gate import calibrate
    from t2.gate.config import load_thresholds

    code, folder = job
    try:
        return code, calibrate.gate_folder(Path(folder), "drums", load_thresholds())
    except Exception as e:  # noqa: BLE001 - recorded, never silently dropped
        return code, {"error": repr(e)[:300]}


def run(out: Path, workers: int) -> None:
    import pandas as pd

    from t2 import config
    from t2.gate import calibrate

    rated = calibrate.load_rated(PLAYS, RATED_CSV, SPLIT)
    idx = pd.read_parquet(config.datasets_dir() / "ch-index.parquet").set_index("id")
    jobs = []
    for rc in rated:
        folder = PLAYED / rc.code if rc.kind == "damaged" else Path(idx.loc[rc.song_id, "path"])
        jobs.append((rc.code, str(folder)))
    res: dict[str, dict] = {}
    with ProcessPoolExecutor(workers) as ex:
        for code, got in ex.map(_one, jobs):
            res[code] = {**got, "folder": dict(jobs)[code]}
            print(
                code,
                got.get("codes"),
                got.get("unt"),
                got.get("error", ""),
                file=sys.stderr,
                flush=True,
            )
    out.mkdir(parents=True, exist_ok=True)
    (out / "rated-gate.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


def _attach(out: Path):
    from t2.gate import calibrate

    rated = calibrate.load_rated(PLAYS, RATED_CSV, SPLIT)
    got = json.loads((out / "rated-gate.json").read_text(encoding="utf-8"))
    for rc in rated:
        g = got[rc.code]
        if "error" in g:
            raise SystemExit(f"{rc.code}: gate error {g['error']}")
        rc.codes, rc.unt, rc.values = tuple(g["codes"]), tuple(g["unt"]), g["values"]
    return rated


def fit_cmd(out: Path) -> None:
    from t2.gate import calibrate
    from t2.gate.config import load_thresholds

    thr0 = load_thresholds()
    rated = _attach(out)
    muts = calibrate.mutation_rows(MUTATIONS)
    A = [r for r in rated if r.half == "A"]
    B = [r for r in rated if r.half == "B"]
    report: dict = {"thresholds_start_sha256": thr0.sha256, "n_mutation_rows": len(muts)}
    report["start_on_A"] = calibrate.confusion(A, thr0)
    report["start_on_B"] = calibrate.confusion(B, thr0)
    runs = [
        (f"{d}_{rule}", fh, th, rule)
        for d, fh, th in (("A_to_B", A, B), ("B_to_A", B, A))
        for rule in ("pending", "nearest")
    ]
    for name, fit_half, test_half, rule in runs:
        thr, fits = calibrate.fit(fit_half, muts, thr0, count_trusted=rule == "nearest")
        report[name] = {
            "thresholds_sha256": thr.sha256,
            "changed": {f.param: [f.start, f.chosen] for f in fits if f.chosen != f.start},
            "fits": [dataclasses.asdict(f) for f in fits],
            "on_fit_half": calibrate.confusion(fit_half, thr),
            "on_test_half": calibrate.confusion(test_half, thr),
            "on_test_half_no_five_lane": calibrate.confusion(
                test_half, thr, include_five_lane=False
            ),
            "values": thr.values,
        }
    report["per_chart"] = {
        rc.code: {"half": rc.half, "kind": rc.kind, "damage": rc.damage, "tier": rc.tier,
                  "five_lane": rc.five_lane, "trust": rc.trust, "codes": rc.codes, "unt": rc.unt,
                  **{k: rc.values.get(k) for k in ("a_ms", "n_ok", "dev_run", "n_dev", "drift_total",
                     "refused_share", "ambiguous_share", "max_dev_ms", "P", "phantom_run", "silent_run",
                     "U", "sparse_run", "auc_ks", "auc_ct", "c_ks", "n_K", "n_S", "n_C", "n_T", "refusal",
                     "ncc", "pro")}}
        for rc in rated
    }  # fmt: skip
    report["mutations_at_start"] = calibrate.mutation_ok(muts, thr0, thr0)
    (out / "calibration.json").write_text(
        json.dumps(report, indent=1, default=str), encoding="utf-8"
    )
    print(json.dumps({n: report[n]["changed"] for n, *_ in runs}, indent=1))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "fit"])
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run(Path(a.out), a.workers)
    else:
        fit_cmd(Path(a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
