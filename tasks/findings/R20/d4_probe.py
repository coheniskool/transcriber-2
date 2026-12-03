"""R20 evidence script: does a backbeat rule (D4) pick the chart's quarter-note level? CPU only.

Prototype of the rule R20.md specifies (section D4), run on the same song-arms as measure_existing.py.
Not the R21 implementation. For each song-arm: base beats = beat-this beats from analysis.json; levels
x0.5 (every other beat, both phases scored, the better one counts), x1, x2 (midpoints added); kick and snare hits from
(a) STRUM's drum part and (b) the chart itself (oracle drums, to test the rule apart from the detector).
The truth is the level whose rate is within 8% of the chart's quarter-note rate.

    cd engine
    PYTHONPATH=. .venv/Scripts/python.exe ../tasks/findings/R20/d4_probe.py --measure <dir>/r20-measure.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import measure_existing as me

from t2.overrides.chart_ref import read_chart_part
from t2.schema.events import KICK, SNARE

ON = 0.12  # a hit is on a beat when within 12% of a beat period of it
AMBIGUOUS = 1.15  # best level score must beat the runner-up by this factor


def positions(times: np.ndarray, beats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(beat index, fractional position 0..1) of each time inside the beat sequence."""
    t = times[(times > beats[0]) & (times < beats[-1])]
    k = np.searchsorted(beats, t) - 1
    return k, (t - beats[k]) / (beats[k + 1] - beats[k])


def level_features(beats: np.ndarray, kick: np.ndarray, snare: np.ndarray) -> dict:
    kk, kf = positions(kick, beats)
    sk, sf = positions(snare, beats)
    k_on = np.where(kf > 1 - ON, kk + 1, kk)[(kf < ON) | (kf > 1 - ON)]
    s_on = np.where(sf > 1 - ON, sk + 1, sk)[(sf < ON) | (sf > 1 - ON)]
    s_half = np.abs(sf - 0.5) < ON
    n_beats = len(beats) - 1
    occ = len(set(k_on) | set(s_on)) / max(n_beats, 1)
    # alternation in 4-beat windows, parity chosen per window (robust to beat-index slips)
    num = den = 0
    for w in range(0, n_beats - 3, 4):
        ks = k_on[(k_on >= w) & (k_on < w + 4)] - w
        ss = s_on[(s_on >= w) & (s_on < w + 4)] - w
        if len(ks) + len(ss) == 0:
            continue
        best = max(np.sum(ss % 2 == p) + np.sum(ks % 2 != p) for p in (0, 1))
        num += best
        den += len(ks) + len(ss)
    alt = num / den if den else 0.0
    on_share = len(s_on) / max(len(sf), 1)
    half_share = float(s_half.mean()) if len(sf) else 0.0
    too_slow = half_share > on_share
    score = 0.0 if too_slow else alt * occ
    return {
        "occ": round(occ, 3),
        "alt": round(alt, 3),
        "snare_on": round(on_share, 3),
        "snare_half": round(half_share, 3),
        "score": round(score, 3),
    }


def decide(beats: np.ndarray, kick: np.ndarray, snare: np.ndarray) -> dict:
    """x0.5 is scored on both phases (every other beat from beat 0 or from beat 1); the better one counts."""
    mids = (beats[:-1] + beats[1:]) / 2
    halves = [level_features(beats[p::2], kick, snare) for p in (0, 1)]
    feats = {
        0.5: max(halves, key=lambda f: f["score"]),
        1.0: level_features(beats, kick, snare),
        2.0: level_features(np.sort(np.concatenate([beats, mids])), kick, snare),
    }
    ranked = sorted(feats, key=lambda lv: feats[lv]["score"], reverse=True)
    best, second = ranked[0], ranked[1]
    sb, s2 = feats[best]["score"], feats[second]["score"]
    ambiguous = sb == 0 or (s2 > 0 and sb / s2 < AMBIGUOUS)
    return {"choice": 1.0 if ambiguous else best, "ambiguous": ambiguous, "features": feats}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--measure", type=Path, required=True)
    a = ap.parse_args()
    rows = json.loads(a.measure.read_text())
    out = []
    for r in rows:
        if "blocked" in r:
            continue
        af = json.loads((Path(r["run"]) / "analysis.json").read_text(encoding="utf-8"))
        name = (me.R6_SONGS | me.T13D_SONGS)[r["slug"]]
        bt = np.array(sorted(b["time"] for b in af["song"]["tempo"]["value"]["beats"]))
        truth_level = 1.0 / r["beat_this"]["rate_ratio"]  # chart rate / beat-this rate
        truth = min((0.5, 1.0, 2.0), key=lambda lv: abs(lv / truth_level - 1))
        hits = af["parts"]["drums"]["value"]["hits"]
        det = {
            "kick": np.array(sorted(h["time"] for h in hits if h["lane"] == KICK)),
            "snare": np.array(sorted(h["time"] for h in hits if h["lane"] == SNARE)),
        }
        ch = read_chart_part(me.CH / name, "drums").track.hits
        off = r["offset"]["offset_s"]
        orc = {
            "kick": np.array(sorted(h.time + off for h in ch if h.lane == KICK)),
            "snare": np.array(sorted(h.time + off for h in ch if h.lane == SNARE)),
        }
        row = {"arm": r["arm"], "slug": r["slug"], "truth_level": truth}
        for src, d in (("strum_drums", det), ("chart_drums", orc)):
            dec = decide(bt, d["kick"], d["snare"])
            row[src] = {**dec, "correct": dec["choice"] == truth}
        out.append(row)
        f = row["strum_drums"]
        print(
            f"{r['arm']:5} {r['slug'][:24]:24} truth x{truth:<3} strum-drums -> x{f['choice']:<3}"
            f"{' (ambiguous)' if f['ambiguous'] else ''} {'OK' if f['correct'] else 'WRONG'} | chart-drums -> "
            f"x{row['chart_drums']['choice']:<3}{' (ambiguous)' if row['chart_drums']['ambiguous'] else ''} "
            f"{'OK' if row['chart_drums']['correct'] else 'WRONG'} | scores "
            + " ".join(f"x{lv}:{v['score']}" for lv, v in f["features"].items())
        )
    a.measure.with_name("r20-d4-probe.json").write_text(json.dumps(out, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
