"""Check 3: phantom notes (R10 section 2.3), chance-corrected (boss ruling Q6).

A note's evidence e(n) is the largest flattened-envelope value within +-25 ms of its audio time. It is
compared with the evidence a note would get at a random time in the same stretch of audio (the background).
A note dropped at a random time has a share of 0.25 below the 25th percentile by construction; a note on a
real hit has a share near 0. `share_max` is a parameter (R13 tunes it; Q1 is decided on the mutation songs).
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d

from t2.gate.audiosig import FRAME_RMS_S, Signal
from t2.gate.events import Events
from t2.gate.sync import FAIL, PASS, CheckResult
from t2.overrides import align

FRAME_S = align.FRAME_S


def union_run(intervals: list[tuple[float, float]]) -> float:
    """Longest union of overlapping intervals, in seconds."""
    if not intervals:
        return 0.0
    iv = sorted(intervals)
    best, cs, ce = 0.0, iv[0][0], iv[0][1]
    for s, e in iv[1:]:
        if s <= ce:
            ce = max(ce, e)
        else:
            best = max(best, ce - cs)
            cs, ce = s, e
    return float(max(best, ce - cs))


def evidence_track(sig: Signal, nbr_s: float) -> np.ndarray:
    """Per envelope frame, the evidence a note placed there would get."""
    w = max(1, int(round(2 * nbr_s / FRAME_S)) + 1)
    return maximum_filter1d(sig.env_f, size=w, mode="nearest")


def note_evidence(mx: np.ndarray, audio_t: np.ndarray) -> np.ndarray:
    fi = np.clip(np.round(audio_t / FRAME_S).astype(int), 0, len(mx) - 1)
    return mx[fi]


def phantom_stats(ev_t: np.ndarray, a: float, sig: Signal, th: dict) -> dict:
    """Share P, the phantom-window run (s) and the silent-note run (s) for events at `ev_t` (chart time)."""
    if len(ev_t) == 0 or len(sig.env_f) == 0:
        return {"P": 0.0, "phantom_run": 0.0, "silent_run": 0.0, "n_windows": 0}
    mx = evidence_track(sig, th["nbr_s"])
    at = ev_t + a
    e = note_evidence(mx, at)
    half = int(th["win_s"] / 2 / FRAME_S)
    fi = np.clip(np.round(at / FRAME_S).astype(int), 0, len(mx) - 1)
    q = th["share_pct"]
    below = np.empty(len(at), bool)
    for k, (i, ek) in enumerate(zip(fi, e, strict=True)):
        bg = mx[max(0, i - half) : i + half]
        below[k] = ek <= np.percentile(bg, q)
    p_share = float(below.mean())
    # windows: 10 s long, 2 s hop, over the audio span of the events
    wins: list[tuple[float, float]] = []
    s = float(at.min()) - 0.0
    end = float(at.max())
    n_win = 0
    while s < end:
        m = (at >= s) & (at < s + th["win_s"])
        s0 = s
        s += th["hop_s"]
        if m.sum() < th["min_events"]:
            continue
        n_win += 1
        i0, i1 = int(s0 / FRAME_S), int((s0 + th["win_s"]) / FRAME_S)
        bg = mx[max(0, i0) : max(i0 + 1, i1)]
        if (e[m] <= np.median(bg)).mean() >= 0.5:
            wins.append((s0, s0 + th["win_s"]))
    # notes over silence: 100 ms frames more than 30 dB under the loud level
    run = _silent_run(at, sig, th)
    return {"P": p_share, "phantom_run": union_run(wins), "silent_run": run, "n_windows": n_win}


def _silent_run(at: np.ndarray, sig: Signal, th: dict) -> float:
    if len(sig.rms) == 0:
        return 0.0
    silent_frame = ~sig.active(-30.0)
    fr = np.clip((at / FRAME_RMS_S).astype(int), 0, len(silent_frame) - 1)
    flags = silent_frame[fr]
    best, start = 0.0, None
    for i, f in enumerate(flags):
        if f and start is None:
            start = i
        if (not f or i == len(flags) - 1) and start is not None:
            last = i if f else i - 1
            if last - start + 1 >= th["silent_min_events"]:
                best = max(best, float(at[last] - at[start]))
            start = None
    return best


def check_phantom(
    ev: Events, a: float, sig: Signal, th: dict, *, share_max: float | None = None
) -> CheckResult:
    kind = ev.kind
    st = phantom_stats(ev.t, a, sig, th)
    limit = th["share_max"][kind] if share_max is None else share_max
    fails = []
    if st["P"] >= limit:
        fails.append("phantom_share")
    if st["phantom_run"] >= th["run_s"][kind]:
        fails.append("phantom_run")
    if st["silent_run"] >= th["silent_run_s"]:
        fails.append("notes_over_silence")
    vals = {
        "P": round(st["P"], 4),
        "phantom_run": round(st["phantom_run"], 1),
        "silent_run": round(st["silent_run"], 1),
    }
    return CheckResult(FAIL if fails else PASS, fails, [], vals)
