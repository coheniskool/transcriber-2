"""Per-song, per-part scoring for `eval-v2` (R4 sections 2-4).

`score_part(ref, pred, a)` compares two `CanonTrack`s. `a` is the independent offset (`audio = chart + a`, so the
prediction is compared as `pred - a`); `a=None` means the offset is unavailable: the primary cells are None and
only the secondary columns (F1 at 0 ms, F1 at the searched offset) are filled.

Fixed choices (R4 section 2.2): one-to-one earliest-first matching, inclusive at the boundary; unit = gem; onset
F1 lane-agnostic at 25, 50 and 100 ms (headline 50); lane-correct F1 at the same three; timing error from the
lane-agnostic pairs at 100 ms, signed `(pred - a) - ref`; empty reference = not scored; no predictions = recall 0,
F1 0, precision None.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from t2.bench import a2_metrics as a2
from t2.bench.canon import CanonTrack, Gem
from t2.bench.onset_f1 import match_pairs, search_offset
from t2.schema.events import OPEN, Note

TOLS_S = (0.025, 0.050, 0.100)
HEADLINE_S = 0.050
TIMING_TOL_S = 0.100
SEARCH_EDGE_S = 0.180
SEARCH_DISAGREE_S = 0.020
DRUM_LANES = {0: "kick", 1: "snare", 2: "yellow", 3: "blue", 4: "green"}
FRET_LANES = {0: "green", 1: "red", 2: "yellow", 3: "blue", 4: "orange", OPEN: "open"}


def _ms(tol: float) -> str:
    return str(round(tol * 1000))


def _by_lane(gems: Sequence[Gem], key: Callable[[Gem], object] = lambda g: g.lane) -> dict:
    out: dict = {}
    for g in gems:
        out.setdefault(key(g), []).append(g.time)
    for v in out.values():
        v.sort()
    return out


def _cell(tp: int, n_ref: int, n_pred: int) -> dict:
    p = a2.prf(tp, n_ref, n_pred)
    return {"p": p.precision, "r": p.recall, "f1": p.f1, "tp": tp, "n_ref": n_ref, "n_pred": n_pred}


def _tp(ref: dict, pred: dict, tol: float, off: float) -> int:
    return sum(len(match_pairs(ref[k], pred.get(k, []), tol, off)) for k in ref)


def _per_label(ref: dict, pred: dict, tol: float, off: float) -> dict:
    out = {}
    for k in sorted(set(ref) | set(pred), key=str):
        r, p = ref.get(k, []), pred.get(k, [])
        out[str(k)] = _cell(len(match_pairs(r, p, tol, off)), len(r), len(p))
    return out


def _as_notes(gems: Sequence[Gem], label: Callable[[Gem], object] = lambda g: g.lane) -> list[Note]:
    return [Note(g.time, g.time, lane=label(g)) for g in sorted(gems, key=lambda g: g.time)]  # type: ignore[arg-type]


def _drum_label(g: Gem) -> str:
    if g.lane == 0:
        return "K"
    if g.lane == 1:
        return "S"
    return "?" if g.cymbal is None else ("C" if g.cymbal else "T")


def score_part(
    ref: CanonTrack,
    pred: CanonTrack,
    a: float | None,
    *,
    beat_of: Callable[[float], float] | None = None,
    tols: Sequence[float] = TOLS_S,
    search: bool = True,
) -> dict:
    """All `eval-v2` metrics for one song and part (module docstring). Returns a JSON-ready dict."""
    if not ref.gems:
        return {
            "scored": False,
            "reason": "no reference gems",
            "n_ref": 0,
            "n_pred": len(pred.gems),
        }
    rt, pt = ref.times, pred.times
    res: dict = {
        "scored": True,
        "kind": ref.kind,
        "n_ref": len(rt),
        "n_pred": len(pt),
        "offset_s": a,
        "five_lane": ref.five_lane,
        "flags": [],
    }
    if ref.five_lane:
        res["flags"].append("five_lane_drums")
    off = -a if a is not None else None  # onset_f1 adds the offset to the prediction
    ref_l, pred_l = _by_lane(ref.gems), _by_lane(pred.gems)

    # secondary: raw chart clock, then the searched offset
    res["f1_at_0"] = _cell(len(match_pairs(rt, pt, HEADLINE_S, 0.0)), len(rt), len(pt))["f1"]
    if search:
        sr = search_offset([(t, None) for t in rt], [(t, None) for t in pt], tolerance_s=HEADLINE_S)
        s_off = sr.best_offset_s
        res["searched"] = {
            "offset_s": s_off,
            "f1": sr.micro.f1,
            "flags": (["search_edge"] if abs(s_off) >= SEARCH_EDGE_S - 1e-9 else [])
            + (
                ["search_disagrees"]
                if a is not None and abs(s_off - off) > SEARCH_DISAGREE_S + 1e-9
                else []
            ),
        }
    if a is None:
        res["onset"] = res["lane_correct"] = res["timing"] = None
        res["flags"].append("offset_unavailable")
        return res

    res["onset"] = {_ms(t): _cell(len(match_pairs(rt, pt, t, off)), len(rt), len(pt)) for t in tols}
    res["lane_correct"] = {
        _ms(t): _cell(_tp(ref_l, pred_l, t, off), len(rt), len(pt)) for t in tols
    }
    if "searched" in res:
        res["searched"]["gain"] = res["searched"]["f1"] - (
            res["onset"][_ms(HEADLINE_S)]["f1"] or 0.0
        )

    # timing error from the lane-agnostic pairs at 100 ms
    errs = np.array([d for _, _, d in match_pairs(rt, pt, TIMING_TOL_S, off)])
    res["timing"] = (
        {
            "median_abs_ms": float(np.median(np.abs(errs)) * 1000),
            "bias_ms": float(np.median(errs) * 1000),
            "p90_abs_ms": float(np.percentile(np.abs(errs), 90) * 1000),
            "n": len(errs),
        }
        if len(errs)
        else {"median_abs_ms": None, "bias_ms": None, "p90_abs_ms": None, "n": 0}
    )

    # lanes (two-stage pairs at 50 ms)
    rn, pn = _as_notes(ref.gems), _as_notes(pred.gems)
    pairs, n1 = a2.pair_notes(rn, pn, HEADLINE_S, a)
    res["lane_accuracy"] = {"value": n1 / len(pairs) if pairs else None, "n_pairs": len(pairs)}
    if not (ref.kind == "drums" and ref.five_lane):
        res["per_lane"] = _per_label(ref_l, pred_l, HEADLINE_S, off)

    if ref.kind == "fret":
        ff = a2.five_fret_metrics(ref.notes, pred.notes, offset_s=a)
        res["direction"] = {
            "agreement": ff.direction_agreement,
            "chance": ff.direction_chance,
            "n": ff.direction_n,
        }
        res["lane_stats"] = a2.lane_stats(ref.notes, pred.notes, offset_s=a)
        res["chord"] = {
            "agreement": ff.chord_agreement,
            "share_ref": ff.chord_share_ref,
            "share_pred": ff.chord_share_pred,
        }
        if beat_of is not None:
            res["sustain"] = a2.score_sustains(ref.notes, pred.notes, beat_of, a).to_dict()
    elif ref.has_pro and not ref.five_lane:
        res["ktsc"] = _per_label(
            _by_lane(ref.gems, _drum_label), _by_lane(pred.gems, _drum_label), HEADLINE_S, off
        )
        agree = n = 0
        for i, j, _ in match_pairs(rt, pt, HEADLINE_S, off):
            g, h = ref.gems[i], pred.gems[j]
            if (
                2 <= g.lane <= 4
                and 2 <= h.lane <= 4
                and g.cymbal is not None
                and h.cymbal is not None
            ):
                n += 1
                agree += g.cymbal == h.cymbal
        res["tom_cymbal"] = {"accuracy": agree / n if n else None, "n": n}
    return res


# ── STRUM's own method (AC9, R4 section 2.3) ────────────────────────────────────

_STRUM_SCRIPT = (
    Path(__file__).resolve().parents[3] / "vendor" / "strum" / "scripts" / "eval_benchmark.py"
)
_strum_mod = None


def _strum():
    """STRUM's `eval_benchmark` imported from `vendor/`, not copied."""
    global _strum_mod
    if _strum_mod is None:
        spec = importlib.util.spec_from_file_location("strum_eval_benchmark", _STRUM_SCRIPT)
        mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
        _strum_mod = mod
    return _strum_mod


def strum_method(ref: CanonTrack, pred: CanonTrack, tol_s: float = 0.100) -> dict | None:
    """STRUM's `onset_f1` with its `_search_best_offset` (per song, per instrument), tolerance `tol_s`.

    Opens are left out of the reference, as STRUM's guitar filter (notes 96-100) does. Returns tp/fp/fn for
    pooling, or None when either side is empty (STRUM skips the part).
    """
    gt = [(g.time, g.lane) for g in ref.gems if g.lane != OPEN]
    pr = [(g.time, g.lane) for g in pred.gems]
    if not gt or not pr:
        return None
    mod = _strum()
    off, m = mod._search_best_offset(gt, pr, tol_s)
    return {"offset_s": off, "tp": m["tp"], "fp": m["fp"], "fn": m["fn"], "f1": m["f1"]}


def pooled_f1(rows: Sequence[dict]) -> float | None:
    """Pooled (micro over songs) F1 from rows with tp/fp/fn, as STRUM's `aggregate`."""
    tp = sum(r["tp"] for r in rows)
    fp = sum(r["fp"] for r in rows)
    fn = sum(r["fn"] for r in rows)
    return 2 * tp / (2 * tp + fp + fn) if (tp + fp + fn) else None
