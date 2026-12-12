"""R31 design diagnostic, dev songs only (R25 rep1 = R6 Set 1 stems arm). Read-only, CPU."""
import itertools
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from t2.bench.a2_metrics import pair_notes, sweep_pairs
from t2.overrides.chart_ref import read_chart_part
from t2.schema.events import Note

R25 = Path(r"F:\transcriber-2\out\r25\rep1")
CH = Path(r"M:\_Organized\Songs")
SONGS = {
    "blink182-stay-together": "Blink-182 - Stay Together for the Kids",
    "bon-jovi-lay-your-hands": "Bon Jovi - Lay Your Hands on Me",
    "brmc-weapon-of-choice": "Black Rebel Motorcycle Club - Weapon of Choice",
    "direct-johnny": "Di-Rect - Johnny",
    "doors-when-im-gone": "3 Doors Down - When I'm Gone",
    "def-leppard-foolin": "Def Leppard - Foolin'",
    "kings-and-queens-neversoft": "30 Seconds to Mars - Kings and Queens (Neversoft)",
}
TOL = 0.05


def best_offset(ref, pred):
    rt = [n.onset for n in ref]
    best = (-1, 0.0)
    for off in np.arange(-0.15, 0.1501, 0.005):
        k = len(sweep_pairs(rt, [n.onset - off for n in pred], TOL))
        if k > best[0]:
            best = (k, float(off))
    return best[1]


def lane_acc(ref, pred, off):
    pairs, n1 = pair_notes(ref, pred, TOL, off)
    return (n1 / len(pairs) if pairs else float("nan")), pairs


def main(part):
    rng = random.Random(0)
    rows = []
    conf = np.zeros((8, 5), int)
    for slug, name in SONGS.items():
        a = json.loads((R25 / slug / "analysis.json").read_text(encoding="utf-8"))
        v = a["parts"][part]["value"]
        if not v:
            continue
        pred = sorted((Note(n["onset"], n["offset"], lane=n["lane"]) for n in v["notes"]), key=lambda n: n.onset)
        ref = sorted((n for n in read_chart_part(CH / name, part).track.notes if n.lane is not None), key=lambda n: n.onset)
        off = best_offset(ref, pred)
        acc, pairs = lane_acc(ref, pred, off)
        # one-stage (lane-blind) pairing: lane accuracy without the same-lane-first boost
        rt, pt = [n.onset for n in ref], [n.onset - off for n in pred]
        blind = sweep_pairs(rt, pt, TOL)
        acc_blind = np.mean([ref[i].lane == pred[j].lane for i, j in blind]) if blind else float("nan")
        for i, j in blind:
            conf[min(ref[i].lane, 7), pred[j].lane] += 1
        # null: shuffle predicted lanes within song (keeps marginals), two-stage pairing, 20 draws
        nulls = []
        for _ in range(20):
            lanes = [n.lane for n in pred]
            rng.shuffle(lanes)
            sp = [Note(n.onset, n.offset, lane=l) for n, l in zip(pred, lanes, strict=True)]
            nulls.append(lane_acc(ref, sp, off)[0])
        # best constant lane shift (pred+k clipped) on blind pairs
        shift = {}
        for k in range(-2, 3):
            shift[k] = np.mean([ref[i].lane == min(4, max(0, pred[j].lane + k)) for i, j in blind])
        # rank-correlation of lanes on blind pairs (monotone relation, any shift)
        from scipy.stats import spearmanr
        rl = [ref[i].lane for i, j in blind if ref[i].lane != 7]
        pl = [pred[j].lane for i, j in blind if ref[i].lane != 7]
        rho = spearmanr(rl, pl).correlation if len(set(pl)) > 1 else float("nan")
        rows.append(dict(slug=slug, n_ref=len(ref), n_pred=len(pred), off_ms=round(off * 1000),
                         acc2=round(acc, 3), null2=round(float(np.mean(nulls)), 3),
                         acc1=round(float(acc_blind), 3), best_shift=max(shift, key=shift.get),
                         acc_shift=round(float(max(shift.values())), 3), spearman=round(float(rho), 3),
                         ref_marg=[round(c / len(ref), 2) for c in np.bincount([min(n.lane, 5) for n in ref], minlength=6)],
                         pred_marg=[round(c / len(pred), 2) for c in np.bincount([n.lane for n in pred], minlength=5)]))
    for r in rows:
        print(json.dumps(r))
    keys = ["acc2", "null2", "acc1", "acc_shift", "spearman"]
    print(part, "MEAN", {k: round(float(np.nanmean([r[k] for r in rows])), 3) for k in keys})
    print("confusion ref(rows G R Y B O .. open=7) x pred(cols G..O), lane-blind pairs:")
    for i in (0, 1, 2, 3, 4, 7):
        print(i, conf[i].tolist())


if __name__ == "__main__":
    main(sys.argv[1])
