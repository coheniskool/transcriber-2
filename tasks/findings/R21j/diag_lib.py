"""Shared loader for the R21j scripts: the 17 R21i arms' beat lines (reference, raw, folded, kept)."""

import json
from pathlib import Path

import numpy as np

from t2.bench import tempo_bench as B
from t2.bench import tempo_metrics as M
from t2.tempo import beatmap as bm

HERE = Path(__file__).parent
bench = [x for x in json.load(open(HERE.parent / "R21i" / "tempo-bench.json")) if "baseline_clamp" in x]
offs = json.load(open(r"F:\transcriber-2\out\r21i\offsets.json"))
charts = Path(r"M:\_Organized\Songs")
HIT = M.HIT_MS / 1000.0


def arm_data(x, lines_fn=None):
    """Reference beats, raw beat-this, baseline (folded) and baseline_clamp (kept) lines for one arm."""
    slug = x["slug"]
    folder = charts / B.DEV_SONGS[slug]
    tm = B.chart_tempo(folder)
    off = offs[str(folder)]["offset_s"]
    lo, hi = x["eval_span_s"]
    ref_all = B.chart_beats(tm, hi + 5, off)
    af = json.loads((Path(x["run"]) / "analysis.json").read_text(encoding="utf-8"))
    raw = sorted(B._beats_from_analysis(af["song"]["tempo"]["value"]["beats"]), key=lambda b: b.time)
    folded, lvl, nd, ni = lines_fn(raw) if lines_fn else bm.baseline(raw)
    kept, cdrop, cfill = bm.clamp_beats(folded)
    return {
        "ref_all": ref_all, "lo": lo, "hi": hi, "off": off, "folder": folder,
        "raw": np.array([b.time for b in raw]),
        "folded": np.array([b.time for b in folded]),
        "kept": np.array([b.time for b in kept]),
        "lvl": lvl, "switches": [(s.start, s.end, s.factor) for s in lvl.switches],
        "dropped": nd, "inserted": ni, "cdrop": cdrop, "cfill": cfill,
    }


def win_stats(cand, ref, t0, t1):
    """Hit share of the ref beats in [t0, t1) and how the candidate beats sit against the reference grid."""
    r = ref[(ref >= t0) & (ref < t1)]
    if len(r) == 0:
        return None
    hit = float(np.mean(M.nearest_abs(r, cand) <= HIT))
    period = float(np.median(np.diff(r))) if len(r) > 1 else float("nan")
    cw = cand[(cand >= t0) & (cand < t1)]
    if len(cw):
        frac = M.nearest_abs(cw, ref) / period  # 0 = on a reference beat, 0.5 = halfway between two
        off = float(np.mean(frac >= 0.3))
        med_abs = float(np.median(frac))
    else:
        off = med_abs = float("nan")
    cint = float(np.median(np.diff(cw))) if len(cw) > 2 else float("nan")
    return {
        "hit": round(hit, 3), "n_ref": len(r), "n_cand": len(cw), "ref_period_s": round(period, 3),
        "cand_period_s": round(cint, 3), "off_share": round(off, 3), "median_abs_frac": round(med_abs, 3),
    }


def classify(d, t0, t1):
    """Class of a window where baseline_clamp ("kept") fails; raw = raw beat-this on the same window."""
    ref = d["ref_all"]
    sk = win_stats(d["kept"], ref, t0, t1)
    sr = win_stats(d["raw"], ref, t0, t1)
    sf = win_stats(d["folded"], ref, t0, t1)
    in_switch = any(s < t1 and e > t0 for s, e, _ in d["switches"])
    ratio = sr["cand_period_s"] / sr["ref_period_s"]
    if sk["hit"] >= 0.5:
        cls = "ok"
    elif sr["hit"] >= 0.5:
        # the tracker has the reference beats; the fold/clamp output does not
        if sk["off_share"] >= 0.6 and in_switch:
            cls = "wrong parity after fold"
        else:
            cls = "fold/clamp loss (other)"
    elif sr["off_share"] >= 0.6 and 0.85 <= ratio <= 1.15:
        cls = "half-beat phase shift (tracker)"
    elif abs(ratio - 0.5) < 0.1 or abs(ratio - 2) < 0.2:
        cls = "tracker octave in window"
    else:
        cls = "tracker miss"
    return cls, sk, sr, sf, in_switch


def window_hits(cand, ref, lo, hi):
    """(start, hit share) for every window M.beat_metrics would count."""
    r = ref[(ref >= lo) & (ref <= hi)]
    c = cand[(cand >= lo - 0.5) & (cand <= hi + 0.5)]
    rd = M.nearest_abs(r, c) * 1000
    res = []
    t = lo
    while t + M.WIN_S <= hi + 1e-9:
        m = (r >= t) & (r < t + M.WIN_S)
        if m.sum() >= M.WIN_MIN_BEATS:
            res.append((round(t, 2), float(np.mean(rd[m] <= M.HIT_MS))))
        t += M.HOP_S
    return res
