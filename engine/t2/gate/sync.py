"""Check 2: sync and drift (R10 section 2.2).

Whole-song alignment on the own stem (then the mix if refused), then 20 s windows with a 10 s hop whose
offset is searched within min(half a beat, 150 ms) of the whole-song offset (150 ms cap: boss ruling Q5).
A constant offset is recorded and never fails.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from t2.gate.audiosig import Signal
from t2.gate.events import Events
from t2.overrides import align

PASS, FAIL, UNTESTABLE = "pass", "fail", "untestable"


@dataclass
class CheckResult:
    status: str
    reasons: list[str] = field(default_factory=list)  # fail / untestable codes
    flags: list[str] = field(default_factory=list)
    values: dict = field(default_factory=dict)


def nearest_diff(ev: np.ndarray, ons: np.ndarray) -> np.ndarray:
    """Signed difference (onset - event) to the nearest onset, any shape; inf when there are none."""
    if len(ons) == 0:
        return np.full(ev.shape, np.inf)
    flat = ev.ravel()
    j = np.searchsorted(ons, flat)
    lo = ons[np.clip(j - 1, 0, len(ons) - 1)]
    hi = ons[np.clip(j, 0, len(ons) - 1)]
    d = np.where(np.abs(lo - flat) <= np.abs(hi - flat), lo - flat, hi - flat)
    return d.reshape(ev.shape)


def theil_sen(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 3:
        return None
    i, j = np.triu_indices(len(x), 1)
    dx = x[j] - x[i]
    ok = dx > 0
    if not ok.any():
        return None
    return float(np.median((y[j] - y[i])[ok] / dx[ok]))


def refusal_kind(res: align.AlignResult) -> str:
    """`ambiguous` (R16b: may be a right chart whose offset is unknown), `few` or `refused`."""
    if res.ok:
        return "ok"
    if "ambiguous between beat multiples" in res.reason:
        return "ambiguous"
    if "reference hits" in res.reason and res.reason.startswith("only"):
        return "few"
    return "refused"


def _plateau_centre(at_max: np.ndarray) -> int:
    """Index at the centre of the longest run of grid points that reach the best count. With +-25 ms
    matching, a clean window has a plateau about 50 ms wide; taking its first point (argmax) would put
    the window's own plateau edge at 40 ms from "the best shift" and read it as a rival (R11 finding)."""
    best_len, best_start, i, n = 0, 0, 0, len(at_max)
    while i < n:
        if not at_max[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and at_max[j + 1]:
            j += 1
        if j - i + 1 > best_len:
            best_len, best_start = j - i + 1, i
        i = j + 1
    return best_start + (best_len - 1) // 2


def drift_windows(ev: Events, sig: Signal, a: float, th: dict) -> list[dict]:
    """Per window: {mid, n, dev (s or None), status: few | refused | ambiguous | ok}."""
    t = ev.t
    if not len(t):
        return []
    tol, step = th["match_tol_s"], 0.002
    out = []
    s = float(t.min())
    t1 = float(t.max())
    while s < t1:
        m = (t >= s) & (t < s + th["win_s"])
        mid = s + th["win_s"] / 2
        sel = t[m]
        s += th["hop_s"]
        if len(sel) < th["min_events"]:
            out.append({"mid": mid, "n": len(sel), "dev": None, "status": "few"})
            continue
        beat = float(np.interp(mid, t, ev.beat_s))
        h = min(0.5 * beat, th["search_cap_s"])
        grid = np.arange(-h, h + 1e-9, step)
        d = nearest_diff(sel[:, None] + a + grid[None, :], sig.onsets)
        counts = (np.abs(d) <= tol).sum(axis=0)
        best = int(counts.max())
        b = _plateau_centre(counts == best)
        far = np.abs(grid - grid[b]) >= th["alias_min_s"]
        rival = int(counts[far].max()) if far.any() else 0
        db = d[:, b]
        okm = np.abs(db) <= tol
        dev = float(grid[b] + np.median(db[okm])) if okm.any() else float(grid[b])
        if best / len(sel) < th["refuse_rate"]:
            st = "refused"
        elif rival >= th["alias_ratio"] * best:
            st = "ambiguous"
        else:
            st = "ok"
        out.append({"mid": mid, "n": len(sel), "dev": dev, "status": st})
    return out


def window_stats(wins: list[dict], span_s: float, th: dict) -> dict:
    tested = [w for w in wins if w["status"] != "few"]
    ok = [w for w in tested if w["status"] == "ok"]
    dev_lim = th["dev_ms"] / 1000.0
    run = best = n_dev = 0
    for w in tested:
        if w["status"] != "ok":
            continue  # a window that is not ok neither extends nor breaks a run
        if abs(w["dev"]) > dev_lim:
            run += 1
            n_dev += 1
            best = max(best, run)
        else:
            run = 0
    slope = None
    if len(ok) >= 3:
        x = np.array([w["mid"] for w in ok]) / 60.0
        y = np.array([w["dev"] for w in ok]) * 1000.0
        slope = theil_sen(x, y)
    return {
        "n_tested": len(tested),
        "n_ok": len(ok),
        "refused_share": (sum(w["status"] == "refused" for w in tested) / len(tested))
        if tested
        else 0.0,
        "ambiguous_share": (sum(w["status"] == "ambiguous" for w in tested) / len(tested))
        if tested
        else 0.0,
        "dev_run": best,
        "n_dev": n_dev,
        "slope": slope,
        "drift_total": abs(slope) * span_s / 60.0 if slope is not None else 0.0,
        "max_dev_ms": max((abs(w["dev"]) * 1000 for w in ok), default=0.0),
    }


def fret_refusal_fails_for(value, instrument: str) -> bool:
    """Q3: does an aligner refusal fail this fretted instrument? `value` is the thresholds entry: a bool
    (v1: one answer for every fretted instrument) or a per-instrument map (v1.1: only instruments whose
    own Tier 1 refusal rate was measured; a missing instrument is untestable)."""
    if isinstance(value, dict):
        return bool(value.get(instrument, False))
    return bool(value)


def check_sync(
    ev: Events, sig: Signal, th: dict, *, fret_refusal_fails: bool | dict | None = None
) -> CheckResult:
    """`th` is the `sync` section of the thresholds."""
    kind = ev.kind
    if fret_refusal_fails is None:
        fret_refusal_fails = th.get("fret_refusal_fails", False)
    fret_refusal_fails = fret_refusal_fails_for(fret_refusal_fails, ev.instrument)
    res = align.estimate_offset(ev.t, env=sig.env)
    used, sync_signal = sig, "stem" if not sig.mix_only else "mix"
    kinds = [refusal_kind(res)]
    if not res.ok and sig.mix_loader is not None:
        try:
            mix = sig.mix_loader()
        except Exception:  # noqa: BLE001 - the mix is a fallback only
            mix = None
        if mix is not None:
            res2 = align.estimate_offset(ev.t, env=mix.env)
            kinds.append(refusal_kind(res2))
            res, used, sync_signal = res2, mix, "mix"
    vals: dict = {
        "sync_signal": sync_signal,
        "aligner_version": ALIGNER_VERSION,
        "a_ms": round(res.offset_s * 1000, 2),
        "ncc": round(res.ncc, 3),
        "refusal": res.reason[:80],
        "offset_s": res.offset_s,
        "offset_ok": res.ok,
    }
    if not res.ok:
        last = kinds[-1]
        if last == "ambiguous":
            return CheckResult(UNTESTABLE, ["sync_ambiguous"], [], vals)
        if last == "few":
            return CheckResult(UNTESTABLE, ["sync_too_few_events"], [], vals)
        if kind == "fret" and not fret_refusal_fails:
            return CheckResult(UNTESTABLE, ["sync_refused_fret"], [], vals)
        return CheckResult(FAIL, ["sync_refused"], [], vals)
    a = res.offset_s
    flags = []
    if abs(a) * 1000 > th["large_offset_ms"]:
        flags.append("large_offset")
    if not align.aligned_within(res, 0.020):
        flags.append("aligner_spread")
    if used.mix_only and not sig.mix_only:
        flags.append("sync_signal_mix")
    wins = drift_windows(ev, used, a, th)
    span_s = float(ev.t.max() - ev.t.min())
    ws = window_stats(wins, span_s, th)
    vals.update(
        n_ok=ws["n_ok"],
        dev_run=ws["dev_run"],
        n_dev=ws["n_dev"],
        slope=None if ws["slope"] is None else round(ws["slope"], 2),
        drift_total=round(ws["drift_total"], 1),
        refused_share=round(ws["refused_share"], 3),
        ambiguous_share=round(ws["ambiguous_share"], 3),
        max_dev_ms=round(ws["max_dev_ms"], 1),
    )
    fails = []
    if ws["dev_run"] >= th["dev_run"] or ws["n_dev"] >= th["dev_count"]:
        fails.append("drift_jump")
    if ws["drift_total"] >= th["drift_total_ms"]:
        fails.append("drift_slope")
    if ws["refused_share"] > th["refused_share"]:
        fails.append("window_refusals")
    if fails:
        return CheckResult(FAIL, fails, flags, vals)
    if ws["n_ok"] < th["min_ok_windows"]:
        return CheckResult(UNTESTABLE, ["drift_untested"], flags, vals)
    vals["tempo_usable"] = True
    return CheckResult(PASS, [], flags, vals)


def _aligner_version() -> str:
    return getattr(align, "ALIGNER_VERSION", "t15+r16b")


ALIGNER_VERSION = _aligner_version()
