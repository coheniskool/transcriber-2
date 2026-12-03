"""R20 evidence script: tempo metrics on runs that already exist (CPU only, no detector is run).

Not the R21 bench. It fixes the metric definitions R20.md states so R21's `t2 bench tempo` can be
checked against it on the same songs (same numbers to 3 decimals is the acceptance check).

    cd engine
    PYTHONPATH=. .venv/Scripts/python.exe ../tasks/findings/R20/measure_existing.py --out <dir>

Inputs: `analysis.json` of the R6 stems arm (7 songs), the R6 mix arm (5 songs) and T13d (3 songs),
and each song's CH chart under M:\\_Organized\\Songs. Writes `<out>/r20-measure.json` and prints a summary.
"""

from __future__ import annotations

import argparse
import bisect
import json
import statistics
import sys
from pathlib import Path

import numpy as np

from t2.bench.onset_f1 import match_times
from t2.charts.midi_meta import read_midi_meta
from t2.overrides import align
from t2.overrides.chart_ref import read_chart_part
from t2.schema.events import SNARE, TempoChange, TempoMap
from t2.tempo import reconcile

CH = Path(r"M:\_Organized\Songs")
OUT = Path(r"F:\transcriber-2\out")
R6_SONGS = {
    "blink182-stay-together": "Blink-182 - Stay Together for the Kids",
    "bon-jovi-lay-your-hands": "Bon Jovi - Lay Your Hands on Me",
    "brmc-weapon-of-choice": "Black Rebel Motorcycle Club - Weapon of Choice",
    "direct-johnny": "Di-Rect - Johnny",
    "doors-when-im-gone": "3 Doors Down - When I'm Gone",
    "def-leppard-foolin": "Def Leppard - Foolin'",
    "kings-and-queens-neversoft": "30 Seconds to Mars - Kings and Queens (Neversoft)",
}
T13D_SONGS = {
    "wolfmother-back-round": "Wolfmother - Back Round",
    "garbage-why-do-you-love-me": "Garbage - Why Do You Love Me",
    "no-doubt-bathwater": "No Doubt - Bathwater",
}

HIT_MS = 35.0  # beat hit window (follow-ups §D)
GRID_FIT_MS = 5.0  # drum grid fit: hit within 5 ms of a 32nd line (R19 method)
OCT_TOL = 0.08  # same tolerance as reconcile.Thresholds.octave_tol
WIN_S, HOP_S, WIN_MIN_BEATS = 10.0, 1.0, 4
BAD_RUN = 4  # consecutive wrong reference beats that make a "truly bad" span


# -- chart --------------------------------------------------------------------------------------


def chart_tempo(folder: Path) -> TempoMap:
    mid = folder / "notes.mid"
    if mid.is_file():
        return read_midi_meta(mid).tempo
    text = (folder / "notes.chart").read_text(encoding="utf-8-sig", errors="replace")
    res, bpms, sec = 192, [], ""
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("["):
            sec = s.strip("[]")
            continue
        k, _, v = s.partition("=")
        if sec == "Song" and k.strip().lower() == "resolution":
            res = int(v.strip())
        if sec == "SyncTrack":
            parts = v.split()
            if len(parts) == 2 and parts[0] == "B":
                bpms.append((int(k.strip()), int(parts[1]) / 1000.0))
    tm = TempoMap(resolution=res, tempos=[TempoChange(0.0, b, t) for t, b in sorted(bpms)])
    for c in tm.tempos:
        c.time = tm.seconds_at(c.tick)
    return tm


def chart_beats(tm: TempoMap, end_s: float, offset: float, per_beat: int = 1) -> np.ndarray:
    """Chart quarter-note (per_beat=1) or subdivision lines in audio seconds, to end_s."""
    res = tm.resolution or 480
    out, k = [], 0
    while True:
        tick = round(k * res / per_beat)
        t = tm.seconds_at(tick) + offset
        if t > end_s:
            break
        out.append(t)
        k += 1
    return np.asarray(out)


def chart_bpm_at(tm: TempoMap, t_chart: float) -> float:
    ts = sorted(tm.tempos, key=lambda c: c.time)
    i = max(bisect.bisect_right([c.time for c in ts], t_chart) - 1, 0)
    return ts[i].bpm


# -- metrics ------------------------------------------------------------------------------------


def nearest_abs(q: np.ndarray, ref: np.ndarray) -> np.ndarray:
    if len(ref) == 0:
        return np.full(len(q), np.inf)
    i = np.searchsorted(ref, q)
    lo = np.abs(q - ref[np.clip(i - 1, 0, len(ref) - 1)])
    hi = np.abs(q - ref[np.clip(i, 0, len(ref) - 1)])
    return np.minimum(lo, hi)


def octave_class(ratio: float) -> str:
    """ratio = candidate rate / reference rate."""
    for name, lv in (("ok", 1.0), ("double", 2.0), ("half", 0.5), ("x1.5", 1.5), ("x0.67", 2 / 3)):
        if abs(ratio / lv - 1) <= OCT_TOL:
            return name
    return "other"


def rate_ratio(cand: np.ndarray, ref: np.ndarray) -> float:
    ci, ri = np.diff(cand), np.diff(ref)
    if len(ci) < 2 or len(ri) < 2:
        return float("nan")
    return float(np.median(ri) / np.median(ci))


def beat_metrics(cand: np.ndarray, ref: np.ndarray, lo: float, hi: float) -> dict:
    c = cand[(cand >= lo - 0.5) & (cand <= hi + 0.5)]
    r = ref[(ref >= lo) & (ref <= hi)]
    rd = nearest_abs(r, c) * 1000
    cd = nearest_abs(c[(c >= lo) & (c <= hi)], r) * 1000
    ratio = rate_ratio(c, r)
    # folded hit share: reference lines at the candidate's level (phase error without octave error)
    cls = octave_class(ratio)
    folded = None
    if cls == "double":
        mids = (r[:-1] + r[1:]) / 2
        rr = np.sort(np.concatenate([r, mids]))
        folded = float(np.mean(nearest_abs(rr, c) * 1000 <= HIT_MS))
    elif cls == "half":
        folded = max(float(np.mean(nearest_abs(r[p::2], c) * 1000 <= HIT_MS)) for p in (0, 1))
    elif cls == "ok":
        folded = float(np.mean(rd <= HIT_MS))
    # worst 10 s window (hit share of reference beats)
    worst, worst_at, wins_oct_bad = 1.0, None, 0
    n_win = 0
    t = lo
    while t + WIN_S <= hi + 1e-9:
        m = (r >= t) & (r < t + WIN_S)
        if m.sum() >= WIN_MIN_BEATS:
            n_win += 1
            h = float(np.mean(rd[m] <= HIT_MS))
            if h < worst:
                worst, worst_at = h, round(t, 1)
            cw = c[(c >= t) & (c < t + WIN_S)]
            if octave_class(rate_ratio(cw, r[m])) != "ok":
                wins_oct_bad += 1
        t += HOP_S
    return {
        "hit35": round(float(np.mean(rd <= HIT_MS)), 3),
        "prec35": round(float(np.mean(cd <= HIT_MS)), 3) if len(cd) else None,
        "median_abs_ms": round(float(np.median(rd)), 1),
        "rate_ratio": round(ratio, 3),
        "octave": cls,
        "folded_hit35": None if folded is None else round(folded, 3),
        "worst10_hit35": round(worst, 3),
        "worst10_at_s": worst_at,
        "windows": n_win,
        "windows_octave_wrong": wins_oct_bad,
        "n_ref_beats": len(r),
    }


def bad_spans(ref: np.ndarray, cand: np.ndarray, lo: float, hi: float) -> list[tuple[float, float]]:
    """Truth for flag scoring: runs of >= BAD_RUN reference beats where the candidate map is wrong.

    Wrong = no candidate beat within 35 ms, or the candidate's local rate (10 s around the beat) is
    not within 8% of the reference's (octave or other rate error even when every beat is hit).
    """
    r = ref[(ref >= lo) & (ref <= hi)]
    miss = nearest_abs(r, cand) * 1000 > HIT_MS
    wrong = np.zeros(len(r), bool)
    for i, t in enumerate(r):
        m = (r >= t - WIN_S / 2) & (r < t + WIN_S / 2)
        cw = cand[(cand >= t - WIN_S / 2) & (cand < t + WIN_S / 2)]
        wrong[i] = miss[i] or octave_class(rate_ratio(cw, r[m])) != "ok"
    spans, i = [], 0
    while i < len(r):
        if not wrong[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(r) and wrong[j + 1]:
            j += 1
        if j - i + 1 >= BAD_RUN:
            end = r[j + 1] if j + 1 < len(r) else r[j]
            spans.append((float(r[i]), float(end)))
        i = j + 1
    return spans


def union_len(spans: list[tuple[float, float]]) -> float:
    tot, cur = 0.0, None
    for s, e in sorted(spans):
        if cur is None or s > cur[1]:
            if cur:
                tot += cur[1] - cur[0]
            cur = [s, e]
        else:
            cur[1] = max(cur[1], e)
    if cur:
        tot += cur[1] - cur[0]
    return tot


def overlap(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> float:
    pieces = [
        (max(s1, s2), min(e1, e2)) for s1, e1 in a for s2, e2 in b if min(e1, e2) > max(s1, s2)
    ]
    return union_len(pieces)


def flag_scores(review: list[dict], truth: list[tuple[float, float]], lo: float, hi: float) -> dict:
    out = {}
    for name, keep in (
        ("all", lambda f: True),
        ("octave", lambda f: "octave" in f),
        ("bpm_phase", lambda f: "bpm" in f or "phase" in f),
        ("meter", lambda f: "meter" in f),
    ):
        fl = [
            (max(r["start"], lo), min(r["end"], hi))
            for r in review
            if "tempo_disagreement" in r["flags"]
            and keep(r["flags"])
            and min(r["end"], hi) > max(r["start"], lo)
        ]
        f_len, t_len, ov = union_len(fl), union_len(truth), overlap(fl, truth)
        out[name] = {
            "flagged_s": round(f_len, 1),
            "bad_s": round(t_len, 1),
            "overlap_s": round(ov, 1),
            "precision": round(ov / f_len, 3) if f_len else None,
            "recall": round(ov / t_len, 3) if t_len else None,
        }
    return out


# -- drums ----------------------------------------------------------------------------------------


def grid32(lines: np.ndarray) -> np.ndarray:
    """32nd-note lines from beat lines (8 per beat, linear inside each beat)."""
    if len(lines) < 2:
        return lines
    sub = [lines[:-1] + (lines[1:] - lines[:-1]) * k / 8 for k in range(8)]
    return np.sort(np.concatenate([*sub, lines[-1:]]))


def strum_drum_grid(bpm: float, phase_ms: float, end: float) -> np.ndarray:
    step = 60.0 / bpm / 8
    ph = (phase_ms / 1000.0) % step
    return np.arange(ph, end + step, step)


def resnap(hits: list[dict], grid: np.ndarray) -> np.ndarray:
    """STRUM's rule on a new grid: nearest 32nd line, except same-lane rolls (neighbour within 1.1 steps)."""
    times = np.array([h["time"] for h in hits])
    lanes = [(h["lane"], h.get("cymbal")) for h in hits]
    out = times.copy()
    by_lane: dict = {}
    for i, k in enumerate(lanes):
        by_lane.setdefault(k, []).append(i)
    gi = np.clip(np.searchsorted(grid, times), 1, len(grid) - 1)
    step = grid[gi] - grid[gi - 1]
    for idx in by_lane.values():
        ts = times[idx]
        for n, i in enumerate(idx):
            win = 1.1 * step[i]
            prev_ = n > 0 and 0.0005 < ts[n] - ts[n - 1] <= win
            next_ = n + 1 < len(idx) and 0.0005 < ts[n + 1] - ts[n] <= win
            if prev_ or next_:
                continue
            a, b = grid[gi[i] - 1], grid[gi[i]]
            out[i] = a if abs(times[i] - a) <= abs(b - times[i]) else b
    return out


def onset_f1(ref: np.ndarray, pred: np.ndarray, tol: float = 0.050) -> tuple[float, float]:
    r, p = (
        sorted(set(np.round(ref, 4))),
        sorted(set(np.round(pred, 4))),
    )  # lane-agnostic, unique times
    tp, err = match_times(r, p, tol)
    prec, rec = tp / len(p), tp / len(r)
    f = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return round(f, 3), round(1000 * err / tp, 1) if tp else None


def fit(times: np.ndarray, grid: np.ndarray) -> float:
    return round(float(np.mean(nearest_abs(times, grid) * 1000 <= GRID_FIT_MS)), 3)


# -- D4 probe ------------------------------------------------------------------------------------


def snare_pattern(snare: np.ndarray, beats: np.ndarray) -> dict:
    """Where the snare lands relative to a beat sequence: on-beat vs half-beat share, and how the on-beat
    snares spread over beat index mod 4 (two residues = backbeat 2-and-4; one residue = every 4th beat)."""
    s = snare[(snare > beats[0]) & (snare < beats[-1])]
    k = np.searchsorted(beats, s) - 1
    frac = (s - beats[k]) / (beats[k + 1] - beats[k])
    on = (frac < 0.12) | (frac > 0.88)
    half = np.abs(frac - 0.5) < 0.12
    idx = np.where(frac > 0.88, k + 1, k)[on]
    res = np.bincount(idx % 4, minlength=4) / max(on.sum(), 1)
    top2 = np.sort(res)[::-1]
    return {
        "n": len(s),
        "on_beat": round(float(on.mean()), 3) if len(s) else None,
        "half_beat": round(float(half.mean()), 3) if len(s) else None,
        "mod4_top1": round(float(top2[0]), 3),
        "mod4_top2": round(float(top2[0] + top2[1]), 3),
        "parity_imbalance": round(float(abs((idx % 2 == 0).mean() * 2 - 1)), 3)
        if on.any()
        else None,
    }


# -- per song -------------------------------------------------------------------------------------


def run_song(slug: str, chart_name: str, run_dir: Path, offsets: dict) -> dict:
    af = json.loads((run_dir / "analysis.json").read_text(encoding="utf-8"))
    folder = CH / chart_name
    tm = chart_tempo(folder)
    ref_drums = read_chart_part(folder, "drums").times
    key = str(folder)
    if key not in offsets:
        src = next(p for p in run_dir.iterdir() if p.name.startswith("source."))
        res = align.estimate_offset(ref_drums, audio=src)
        offsets[key] = {
            "offset_s": res.offset_s,
            "aligned_within_20ms": align.aligned_within(res),
            "reason": res.reason,
        }
    off = offsets[key]["offset_s"]
    chart_hits = np.array(ref_drums) + off
    lo, hi = float(chart_hits[0]), float(chart_hits[-1])
    ref = chart_beats(tm, hi + 5, off)
    song_tempo = af["song"]["tempo"]
    st = song_tempo["by"]["settings"]
    tv = song_tempo["value"]
    grid = reconcile.StrumGrid(
        tempo_bpm=float(st["strum_bpm"]),
        phase_offset_ms=float(st["strum_phase_ms"]),
        tempo_events=tuple((t["time"], t["bpm"]) for t in tv["tempos"][1:]),
    )
    strum = np.array(reconcile.grid_lines(grid, hi + 5))
    bt = np.array(sorted(b["time"] for b in tv["beats"]))
    review = [r for r in af.get("review", []) if r["target"] == "song.tempo"]
    chart_bpms = [c.bpm for c in tm.tempos]
    out = {
        "slug": slug,
        "run": str(run_dir),
        "offset": offsets[key],
        "eval_span_s": [round(lo, 2), round(hi, 2)],
        "chart_bpm_median": round(chart_bpm_at(tm, statistics.median([lo - off, hi - off])), 2),
        "chart_bpm_range": [round(min(chart_bpms), 2), round(max(chart_bpms), 2)],
        "chart_tempo_events": len(tm.tempos),
        "strum_bpm": grid.tempo_bpm,
        "strum": beat_metrics(strum, ref, lo, hi),
        "beat_this": beat_metrics(bt, ref, lo, hi),
        "reconcile_level": st.get("level"),
    }
    truth = bad_spans(ref, strum, lo, hi)
    out["flags_vs_strum_truth"] = flag_scores(review, truth, lo, hi)
    out["strum_bad_s"] = round(union_len(truth), 1)
    # drums
    dv = af["parts"]["drums"]
    hits = dv["value"]["hits"] if dv.get("value") else []
    ds = dv["by"]["settings"]
    if hits:
        ht = np.array([h["time"] for h in hits])
        old = strum_drum_grid(float(ds["tempo_bpm"]), float(ds["phase_offset_ms"]), hi + 5)
        chart32 = grid32(chart_beats(tm, hi + 5, off))
        triplet = chart_beats(tm, hi + 5, off, per_beat=6)  # 16th-note triplets
        bt32 = grid32(bt)
        res_chart = resnap(hits, chart32)
        res_bt = resnap(hits, bt32)
        f_old = onset_f1(chart_hits, ht)
        out["drums"] = {
            "n_hits": len(hits),
            "snap_bpm": ds["tempo_bpm"],
            "fit_old_grid": fit(ht, old),
            "fit_old_grid_control_halfstep": fit(ht, old + (old[1] - old[0]) / 2),
            "chart_hits_fit_chart32": fit(chart_hits, chart32),
            "chart_hits_fit_chart_triplet16": fit(chart_hits, triplet),
            "fit_chart32_no_resnap": fit(ht, chart32),
            "fit_beatthis32_no_resnap": fit(ht, bt32),
            "f1_50_stored": f_old[0],
            "mae_ms_stored": f_old[1],
            "f1_50_resnap_chartmap": onset_f1(chart_hits, res_chart)[0],
            "mae_ms_resnap_chartmap": onset_f1(chart_hits, res_chart)[1],
            "fit_chart32_after_resnap": fit(res_chart, chart32),
            "f1_50_resnap_beatthis": onset_f1(chart_hits, res_bt)[0],
            "mae_ms_resnap_beatthis": onset_f1(chart_hits, res_bt)[1],
            "moved_ms_median_resnap_chartmap": round(
                float(np.median(np.abs(res_chart - ht)) * 1000), 1
            ),
        }
        snare = np.array(sorted(h["time"] for h in hits if h["lane"] == SNARE))
        out["d4_probe"] = {
            "strum_grid": snare_pattern(snare, strum),
            "beat_this": snare_pattern(snare, bt),
            "chart_quarters": snare_pattern(snare, ref),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cache = a.out / "offsets.json"
    offsets = json.loads(cache.read_text()) if cache.is_file() else {}
    jobs = [("stems", s, n, OUT / "r6" / "stems" / s) for s, n in R6_SONGS.items()]
    jobs += [("mix", s, n, OUT / "r6" / "mix" / s) for s, n in R6_SONGS.items()]
    jobs += [("t13d", s, n, OUT / "t13d" / s) for s, n in T13D_SONGS.items()]
    rows = []
    for arm, slug, name, d in jobs:
        if not (d / "analysis.json").is_file():
            rows.append({"arm": arm, "slug": slug, "blocked": "no analysis.json"})
            continue
        try:
            r = run_song(slug, name, d, offsets)
        except Exception as e:  # noqa: BLE001 - report and continue
            rows.append({"arm": arm, "slug": slug, "blocked": f"{type(e).__name__}: {e}"})
            continue
        r["arm"] = arm
        rows.append(r)
        cache.write_text(json.dumps(offsets, indent=1))
        print(f"{arm:5} {slug:28} done", file=sys.stderr, flush=True)
    (a.out / "r20-measure.json").write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
