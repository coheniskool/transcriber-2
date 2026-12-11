"""R13: re-run R11's drum mutation suite (SPEC-chart-gate.md section 5) after the gate-v2 kick-stem fix. CPU only.

Same 5 drum dev songs and seeds as R11 (`F:\\transcriber-2\\out\\r11\\mutation.jsonl`); the wrong-song row uses the
next song's chart in the list. Output has R11's format, so `t2.gate.calibrate.mutation_rows` reads either file.

Usage (cwd = engine/):  PYTHONPATH=. .venv/Scripts/python.exe scripts/r13_mutations.py   (about 10 minutes)
"""

from __future__ import annotations

import dataclasses
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

R11 = Path(r"F:\transcriber-2\out\r11\mutation.jsonl")
OUT = Path(r"F:\transcriber-2\out\r13\mutation-v2.jsonl")


def songs() -> list[tuple[str, int]]:
    out = []
    for line in R11.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("kind") == "suite" and r["instrument"] == "drums":
            out.append((r["id"], r["tier"]))
    return out


def _one(job) -> str:
    import pandas as pd

    from t2 import config
    from t2.gate import mutate
    from t2.gate.config import load_thresholds
    from t2.gate.events import read_events

    (sid, tier), other_id = job
    idx = pd.read_parquet(config.datasets_dir() / "ch-index.parquet").set_index("id")
    t0 = time.time()
    case = mutate.load_case(Path(idx.loc[sid, "path"]), "drums", load_thresholds(), sid)
    case.other, _ = read_events(Path(idx.loc[other_id, "path"]), "drums")
    rows = [dataclasses.asdict(o) for o in mutate.run_suite(case)]
    rec = {"kind": "suite", "id": sid, "instrument": "drums", "tier": tier, "seconds": round(time.time() - t0, 1),
           "rows": rows}  # fmt: skip
    return json.dumps(rec, default=str)


def main() -> int:
    s = songs()
    jobs = [(s[i], s[(i + 1) % len(s)][0]) for i in range(len(s))]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(len(jobs)) as ex, OUT.open("w", encoding="utf-8") as fh:
        for line in ex.map(_one, jobs):
            fh.write(line + "\n")
            fh.flush()
            print("done", json.loads(line)["id"], file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
