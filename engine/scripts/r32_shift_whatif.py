"""R32: re-score the R15 guitar/bass/drum predictions with the prediction shifted by a constant (CPU only).

Reads R15's report.json (offsets) and analysis.json files; never runs a detector. Prints, per instrument and arm,
the pooled signed error of matched pairs (+-100 ms) and onset F1 at +-50 ms for each extra shift of the predictions.
"""

from __future__ import annotations

import json
import statistics as stat
import sys
from pathlib import Path

from t2.bench.canon import canonicalise
from t2.bench.eval_run import load_pred_track
from t2.bench.onset_f1 import match_pairs, match_times
from t2.overrides.chart_ref import read_chart_part

SHIFTS_MS = [-30, -25, -20, -15, -10, -5, 0, 5, 10]
ROOT = Path("M:/_Organized")


def main(report: Path) -> None:
    rep = json.loads(report.read_text(encoding="utf-8"))
    per: dict = {}
    for e in rep["T8"]:
        a = e["offset"].get("a")
        if (
            a is None
            or not e["score"].get("scored")
            or e["instrument"] not in ("drums", "guitar", "bass")
        ):
            continue
        ref = canonicalise(
            read_chart_part(ROOT / e["song"], e["instrument"], raw_sustains=True).track
        ).times
        tr = load_pred_track(Path(e["analysis"]), e["instrument"])
        # the scorer subtracts the offset `a` from prediction times; same here
        pred = [g - a for g in canonicalise(tr, side="prediction").times] if tr else []
        pred = sorted(pred)
        ref = sorted(ref)
        per.setdefault((e["instrument"], e["arm"]), []).append((e["song"], ref, pred))
    for (inst, arm), songs in sorted(per.items()):
        errs = [d for _, r, p in songs for _, _, d in match_pairs(r, p, 0.1)]
        med = {
            s: stat.median([d for _, _, d in match_pairs(r, p, 0.1)] or [0]) * 1000
            for s, r, p in songs
        }
        line = f"{inst:7s} {arm:8s} n={len(songs):2d} pooled median signed {stat.median(errs) * 1000:6.1f} ms | F1@50 by shift "
        for sh in SHIFTS_MS:
            f = []
            for _, r, p in songs:
                tp, _ = match_times(r, p, 0.05, sh / 1000)
                P, R = tp / max(len(p), 1), tp / max(len(r), 1)
                f.append(2 * P * R / (P + R) if P + R else 0.0)
            line += f"{sh:+d}:{stat.mean(f):.3f} "
        print(line)
        vals = sorted(med.values())
        print(
            f"   per-song median signed ms: min {vals[0]:.1f} q1 {vals[len(vals) // 4]:.1f} med {stat.median(vals):.1f} q3 {vals[3 * len(vals) // 4]:.1f} max {vals[-1]:.1f}"
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
