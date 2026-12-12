"""`t2 bench tempo` (R21f): score each tempo method's beat lines against the chart's own tempo map.

Protocol: R20.md sections 1, 3.5 and 4. Reads finished runs (`analysis.json` plus the arm's source audio
for the aligner), runs no detector and no GPU. Per arm and method it writes the `r20-measure.json` keys
(hit35, prec35, folded hit35, worst10, octave class and seconds, flag precision/recall in seconds,
drum grid fit) to `tempo-bench.json`, and a summary table to `tempo-bench.md`.

Methods:
- `strum`: today's shipping map (`reconcile.grid_lines` of the stored STRUM grid). Row key `strum`.
- `beat_this_raw`: the raw beat-this beats (diagnostic). Row key `beat_this` (the R20 name).
- `baseline` (R21i): raw beat-this beats with only the D4a level choice and fold (`beatmap.baseline`),
  no D1 fit. Row key `baseline`.
- `baseline_clamp` (R21i): `baseline` plus the plausibility rule on its beat lines (`beatmap.clamp_beats`).
- `baseline_clamp_map` (R29): `baseline_clamp` as the shipped `detect.tempo` map, rendered back to beat lines.
- `beatmap`: D1 (`t2.tempo.beatmap.build_map`, R21b), default settings (the "old D1" of R21i). A D1 with a plausibility clamp
  inside the fit (`beatmap_fixed`) was measured in R21i and removed; its numbers are in R21i.md.
- `refit`: D3 (R21c). Blocked until it exists.

Reference: the chart's tempo events converted by `TempoMap.seconds_at`, shifted by the T15 aligner offset
of the chart's drum notes against the arm's audio (cached in `offsets.json`, keyed like R20's cache by the
chart folder unless `--offset-per-arm`).

Frozen sets (`--set <manifest>`, R13/R22): only the manifest's songs are scored; one without a run is listed.
A locked manifest additionally needs, before anything is read: a run for every song, Aaron's taps for every song
(`--taps`, R20t; R20.md section 4.3), `--locked-log`, `--run-id`, `--purpose` and `--decision-rule`, and an empty
`--out`. With taps, every method (and the chart) also gets its level against the tapped one (`tap` block).

Evaluation span (`--span`):
- `protocol` (default, R20.md section 4): first chart note of any part to the last chart note or the audio
  end, whichever comes first.
- `audio`: first chart note of any part to the audio end. Covers a tempo change after the last note.
- `drums` (R20's original): first to last chart drum hit. It cut Kings and Queens' 332-338 s burst;
  kept so the R20 numbers can be reproduced.
"""

from __future__ import annotations

import argparse
import bisect
import json
import statistics
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from t2.bench import eval_report as rep
from t2.bench import sets
from t2.bench import tempo_metrics as M
from t2.charts.midi_meta import read_midi_meta
from t2.overrides import align
from t2.overrides.chart_ref import SUPPORTED, read_chart_part
from t2.schema.events import SNARE, Beat, TempoChange, TempoMap
from t2.tempo import reconcile

METHODS = ("strum", "beat_this_raw", "baseline", "baseline_clamp", "baseline_clamp_map", "beatmap", "refit", "reference")
ROW_KEY = {"beat_this_raw": "beat_this"}  # the R20 row names the raw beat-this arm `beat_this`
SPAN_MODES = ("protocol", "drums", "audio")
ARM_DIRS = ("stems", "mix")

#: dev songs of R20.md section 1: run slug -> folder name under the charts root
DEV_SONGS = {
    "blink182-stay-together": "Blink-182 - Stay Together for the Kids",
    "bon-jovi-lay-your-hands": "Bon Jovi - Lay Your Hands on Me",
    "brmc-weapon-of-choice": "Black Rebel Motorcycle Club - Weapon of Choice",
    "direct-johnny": "Di-Rect - Johnny",
    "doors-when-im-gone": "3 Doors Down - When I'm Gone",
    "def-leppard-foolin": "Def Leppard - Foolin'",
    "kings-and-queens-neversoft": "30 Seconds to Mars - Kings and Queens (Neversoft)",
    "wolfmother-back-round": "Wolfmother - Back Round",
    "garbage-why-do-you-love-me": "Garbage - Why Do You Love Me",
    "no-doubt-bathwater": "No Doubt - Bathwater",
}

# -- beatmap guard ------------------------------------------------------------------------------
# TODO(R21b): `t2.tempo.beatmap` is being built in parallel (R20.md 3.1). Until it lands, `beatmap` is
# reported as blocked and `map_beat_lines` falls back to this stub with the same signature
# (`map_beat_lines(tm, end, sub=1) -> list[float]`). The stub reads `TempoChange.time`/`bpm` only,
# because a detector's map has no ticks. Delete the stub once R21b is merged.

try:  # pragma: no cover - exercised only once R21b lands
    from t2.tempo import beatmap as _beatmap
except ImportError:
    _beatmap = None  # type: ignore[assignment]


def _stub_map_beat_lines(tm: TempoMap, end: float, sub: int = 1) -> list[float]:
    """Beat lines (`sub` per beat) from tempo events: constant BPM from each event to the next."""
    ts = sorted(tm.tempos, key=lambda c: c.time)
    out: list[float] = []
    for i, c in enumerate(ts):
        stop = ts[i + 1].time if i + 1 < len(ts) else end
        step = 60.0 / c.bpm / sub
        n = 0
        while (t := c.time + n * step) < stop - 1e-9 or (i + 1 == len(ts) and t <= end):
            out.append(t)
            n += 1
    return out


def map_beat_lines(tm: TempoMap, end: float, sub: int = 1) -> list[float]:
    fn = getattr(_beatmap, "map_beat_lines", None)
    return fn(tm, end, sub) if fn else _stub_map_beat_lines(tm, end, sub)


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
        t = tm.seconds_at(round(k * res / per_beat)) + offset
        if t > end_s:
            break
        out.append(t)
        k += 1
    return np.asarray(out)


def chart_bpm_at(tm: TempoMap, t_chart: float) -> float:
    ts = sorted(tm.tempos, key=lambda c: c.time)
    i = max(bisect.bisect_right([c.time for c in ts], t_chart) - 1, 0)
    return ts[i].bpm


def chart_note_extent(folder: Path) -> tuple[float, float]:
    """(first, last) note time of any part, in chart seconds (parts the chart lacks are skipped)."""
    lo, hi = float("inf"), float("-inf")
    for part in SUPPORTED:
        try:
            ts = read_chart_part(folder, part).times  # type: ignore[arg-type]
        except Exception:  # noqa: BLE001, S112 - a missing track is normal
            continue
        if ts:
            lo, hi = min(lo, ts[0]), max(hi, ts[-1])
    return lo, hi


def audio_duration(run_dir: Path) -> float | None:
    import soundfile as sf

    for p in sorted(run_dir.glob("source.*")):
        try:
            return float(sf.info(str(p)).duration)
        except Exception:  # noqa: BLE001, S112 - an unreadable container: try the next
            continue
    return None


# -- one arm ------------------------------------------------------------------------------------


def get_offset(cache: dict, key: str, ref_drums: Sequence[float], run_dir: Path) -> dict[str, Any]:
    if key not in cache:
        src = next(p for p in run_dir.iterdir() if p.name.startswith("source."))
        res = align.estimate_offset(list(ref_drums), audio=src)
        cache[key] = {
            "offset_s": res.offset_s,
            "aligned_within_20ms": align.aligned_within(res),
            "window_spread_s": res.window_spread_s,
            "reason": res.reason,
        }
    return cache[key]


def _accepted(off: dict) -> bool:
    """R20.md section 4: aligned within 20 ms and window spread within 20 ms."""
    spread = off.get("window_spread_s")
    return bool(off["aligned_within_20ms"]) and (spread is None or spread <= 0.020)


def _beats_from_analysis(rows: Sequence[dict]) -> list[Beat]:
    return [
        Beat(
            time=b["time"],
            downbeat=bool(b.get("downbeat", False)),
            confidence=b.get("confidence"),
        )
        for b in sorted(rows, key=lambda b: b["time"])
    ]


def _beatmap_lines(
    beats: Sequence[Beat],
    duration: float,
    end: float,
    *,
    settings: Any = None,
    strum: reconcile.StrumGrid | None = None,
) -> tuple[np.ndarray | None, list[dict], str | None, Any]:
    """(lines, review dicts, blocked reason, BeatMap) for the D1 map from the run's beat-this beats."""
    build = getattr(_beatmap, "build_map", None)
    if build is None:
        return None, [], "t2.tempo.beatmap not available yet (R21b)", None
    kw: dict[str, Any] = {"duration": duration, "strum": strum}
    if settings is not None:
        kw["settings"] = settings
    bm = build(beats, **kw)
    review = [
        {"start": r.start, "end": r.end, "flags": list(r.flags)} for r in getattr(bm, "review", [])
    ]
    return np.asarray(map_beat_lines(bm.tempo_map, end)), review, None, bm


def _refit_lines(
    bm: Any, af: dict, run_dir: Path, end: float, cache: Path | None, settings: Any = None
) -> tuple[np.ndarray | None, list[dict], str | None]:
    """(lines, review dicts, blocked reason) for the D3 refit started from the D1 map."""
    from t2.schema.events import Section
    from t2.tempo import refit

    if bm is None:
        return None, [], "D3 starts from the D1 map and `beatmap` did not run"
    stem = run_dir / "stems" / "drums.flac"
    if not stem.is_file():
        return None, [], f"no drum stem at {stem}"
    npy = cache / f"{run_dir.parent.name}-{run_dir.name}.onsets.npy" if cache else None
    if npy is not None and npy.is_file():
        onsets = np.load(npy)
    else:
        onsets = refit.stem_onsets(stem)
        if npy is not None:
            npy.parent.mkdir(parents=True, exist_ok=True)
            np.save(npy, onsets)
    secs = [
        Section(start=s["start"], name=s["name"], end=s.get("end"))
        for s in (af["song"]["sections"].get("value") or [])
    ]
    kw = {"settings": settings} if settings is not None else {}
    tm, _fits, flags = refit.refit_sections(onsets, secs, bm.tempo_map, **kw)
    review = [{"start": r.start, "end": r.end, "flags": list(r.flags)} for r in flags]
    return np.asarray(map_beat_lines(tm, end)), review, None


def run_arm(
    arm: str,
    slug: str,
    chart_folder: Path,
    run_dir: Path,
    offsets: dict,
    *,
    methods: Sequence[str] = METHODS,
    span: str = "protocol",
    offset_per_arm: bool = False,
    beatmap_settings: Any = None,
    refit_settings: Any = None,
    cache_dir: Path | None = None,
    drums_v5: Path | None = None,
    taps: Sequence[float] | None = None,
) -> dict:
    af = json.loads((run_dir / "analysis.json").read_text(encoding="utf-8"))
    tm = chart_tempo(chart_folder)
    ref_drums = read_chart_part(chart_folder, "drums").times
    key = f"{chart_folder}|{arm}" if offset_per_arm else str(chart_folder)
    off_rec = get_offset(offsets, key, ref_drums, run_dir)
    off = off_rec["offset_s"]
    chart_hits = np.array(ref_drums) + off
    d_lo, d_hi = float(chart_hits[0]), float(chart_hits[-1])
    audio_end = audio_duration(run_dir)
    if span == "drums":
        lo, hi = d_lo, d_hi
    else:
        n_lo, n_hi = chart_note_extent(chart_folder)
        lo, hi = n_lo + off, n_hi + off
        if audio_end is not None:
            hi = audio_end if span == "audio" else min(hi, audio_end)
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
    out: dict[str, Any] = {
        "arm": arm,
        "slug": slug,
        "run": str(run_dir),
        "offset": off_rec,
        "offset_accepted": _accepted(off_rec),
        "span_mode": span,
        "eval_span_s": [round(lo, 2), round(hi, 2)],
        "audio_end_s": None if audio_end is None else round(audio_end, 2),
        "chart_bpm_median": round(chart_bpm_at(tm, statistics.median([lo - off, hi - off])), 2),
        "chart_bpm_range": [round(min(chart_bpms), 2), round(max(chart_bpms), 2)],
        "chart_tempo_events": len(tm.tempos),
        "strum_bpm": grid.tempo_bpm,
        "reconcile_level": st.get("level"),
        "methods": list(methods),
    }
    lines: dict[str, np.ndarray] = {}
    if "strum" in methods:
        lines["strum"] = strum
    if "beat_this_raw" in methods:
        lines["beat_this_raw"] = bt
    bm = None
    if "beatmap" in methods or "refit" in methods:
        bl, bm_review, why, bm = _beatmap_lines(
            _beats_from_analysis(tv["beats"]),
            audio_end or hi,
            hi + 5,
            settings=beatmap_settings,
            strum=grid,
        )
        if bl is None:
            out["beatmap"] = {"blocked": why}
        else:
            out["beatmap_info"] = {
                "level_bpm": round(bm.level.bpm, 2),
                "level_share": round(bm.level.share, 3),
                "switches": [
                    [round(s.start, 1), round(s.end, 1), s.factor] for s in bm.level.switches
                ],
                "dropped": bm.dropped,
                "inserted": bm.inserted,
                "tempo_events": len(bm.tempo_map.tempos),
                "max_err_ms": bm.max_err_ms,
                "outliers": bm.outliers,
                "review_kinds": [list(r["flags"]) for r in bm_review],
            }
            if "beatmap" in methods:
                lines["beatmap"] = bl
                out["flags_vs_beatmap_truth"] = M.flag_scores(
                    bm_review, M.bad_spans(ref, bl, lo, hi), lo, hi
                )
    tempo_bpms: dict[str, list[float]] = {}
    if "beatmap" in methods and bm is not None:
        tempo_bpms["beatmap"] = [c.bpm for c in bm.tempo_map.tempos]
    if "baseline" in methods and _beatmap is not None:
        folded, lvl, n_drop, n_ins = _beatmap.baseline(_beats_from_analysis(tv["beats"]))
        lines["baseline"] = np.array([b.time for b in folded])
        out["baseline_info"] = {
            "level_bpm": round(lvl.bpm, 2),
            "switches": [[round(s.start, 1), round(s.end, 1), s.factor] for s in lvl.switches],
            "dropped": n_drop,
            "inserted": n_ins,
        }
    if "baseline_clamp" in methods and _beatmap is not None:
        folded, _lvl, _d, _i = _beatmap.baseline(_beats_from_analysis(tv["beats"]))
        kept, n_drop, n_fill = _beatmap.clamp_beats(folded)
        lines["baseline_clamp"] = np.array([b.time for b in kept])
        out["baseline_clamp_info"] = {"dropped": n_drop, "filled": n_fill}
    if "baseline_clamp_map" in methods and _beatmap is not None:
        # R29: the shipped `detect.tempo` map (one event per clamped interval) rendered back to beat lines
        bmc = _beatmap.build_baseline_clamp(_beats_from_analysis(tv["beats"]))
        first, last = bmc.tempo_map.beats[0].time, bmc.tempo_map.beats[-1].time
        lines["baseline_clamp_map"] = np.array(
            [t for t in map_beat_lines(bmc.tempo_map, last) if t >= first - 1e-6]
        )
        out["baseline_clamp_map_info"] = {"tempo_events": len(bmc.tempo_map.tempos)}
    if "refit" in methods:
        rl, rf_review, why = _refit_lines(bm, af, run_dir, hi + 5, cache_dir, refit_settings)
        if rl is None:
            out["refit"] = {"blocked": why}
        else:
            lines["refit"] = rl
            out["flags_vs_refit_truth"] = M.flag_scores(
                rf_review, M.bad_spans(ref, rl, lo, hi), lo, hi
            )
    if "reference" in methods:
        # UPPER BOUND ONLY: the scoring chart's own tempo map as the candidate. Not a result.
        lines["reference"] = chart_beats(tm, hi + 5, off)
    for name, cand in lines.items():
        row = out[ROW_KEY.get(name, name)] = M.beat_metrics(cand, ref, lo, hi)
        row["implausible"] = M.implausible(cand, lo, hi, tempo_bpms.get(name, ()))
    if taps is not None:
        out["tap"] = {
            name: M.tap_level(cand, taps) for name, cand in {**lines, "chart": ref}.items()
        }
    if "strum" in lines:
        truth = M.bad_spans(ref, strum, lo, hi)
        out["flags_vs_strum_truth"] = M.flag_scores(review, truth, lo, hi)
        out["strum_bad_s"] = round(M.union_len(truth), 1)
    _drums(out, af, chart_folder, chart_hits, tm, off, hi, bt, ref, lines)
    if drums_v5 is not None:
        _drums_v5(out, drums_v5 / f"{slug}-{arm}" / "drums-v5.json", chart_hits, lines)
    return out


def _drums(
    out: dict,
    af: dict,
    chart_folder: Path,
    chart_hits: np.ndarray,
    tm: TempoMap,
    off: float,
    hi: float,
    bt: np.ndarray,
    ref: np.ndarray,
    lines: dict[str, np.ndarray],
) -> None:
    """R20's drum block (`drums`, `d4_probe`) plus the R20.md 3.5 per-method map grid fit."""
    dv = af["parts"]["drums"]
    hits = dv["value"]["hits"] if dv.get("value") else []
    if not hits:
        return
    ds = dv["by"]["settings"]
    ht = np.array([h["time"] for h in hits])
    chart32 = M.grid32(chart_beats(tm, hi + 5, off))
    triplet = chart_beats(tm, hi + 5, off, per_beat=6)  # 16th-note triplets
    bt32 = M.grid32(bt)
    old = M.strum_drum_grid(float(ds["tempo_bpm"]), float(ds["phase_offset_ms"]), hi + 5)
    res_chart, res_bt = M.resnap(hits, chart32), M.resnap(hits, bt32)
    f_old = M.onset_f1(chart_hits, ht)
    f_chart = M.onset_f1(chart_hits, res_chart)
    f_bt = M.onset_f1(chart_hits, res_bt)
    out["drums"] = {
        "n_hits": len(hits),
        "snap_bpm": ds["tempo_bpm"],
        "fit_old_grid": M.fit(ht, old),
        "fit_old_grid_control_halfstep": M.fit(ht, old + (old[1] - old[0]) / 2),
        "chart_hits_fit_chart32": M.fit(chart_hits, chart32),
        "chart_hits_fit_chart_triplet16": M.fit(chart_hits, triplet),
        "fit_chart32_no_resnap": M.fit(ht, chart32),
        "fit_beatthis32_no_resnap": M.fit(ht, bt32),
        "f1_50_stored": f_old[0],
        "mae_ms_stored": f_old[1],
        "f1_50_resnap_chartmap": f_chart[0],
        "mae_ms_resnap_chartmap": f_chart[1],
        "fit_chart32_after_resnap": M.fit(res_chart, chart32),
        "f1_50_resnap_beatthis": f_bt[0],
        "mae_ms_resnap_beatthis": f_bt[1],
        "moved_ms_median_resnap_chartmap": round(
            float(np.median(np.abs(res_chart - ht)) * 1000), 1
        ),
    }
    # R20.md 3.5: grid fit of onset-backed hits (confidence not None) on each method's map lines.
    backed = np.array([h["time"] for h in hits if h.get("confidence") is not None])
    out["drums_map"] = {
        "n_hits": len(hits),
        "n_onset_backed": len(backed),
        "rule_added_share": round(1 - len(backed) / len(hits), 3),
        "f1_50_time": f_old[0],
        "mae_ms_time": f_old[1],
        "grid_fit": {name: M.grid_fit_measure(backed, ln) for name, ln in lines.items()},
    }
    snare = np.array(sorted(h["time"] for h in hits if h["lane"] == SNARE))
    if len(snare) and len(bt) > 1 and "strum" in lines:
        out["d4_probe"] = {
            "strum_grid": M.snare_pattern(snare, lines["strum"]),
            "beat_this": M.snare_pattern(snare, bt),
            "chart_quarters": M.snare_pattern(snare, ref),
        }


def _drums_v5(out: dict, path: Path, chart_hits: np.ndarray, lines: dict[str, np.ndarray]) -> None:
    """R21g v5 drum hits (onset `time` beside STRUM-snapped `strum_time`): grid fit per method and F1/MAE."""
    if not path.is_file():
        out["drums_v5"] = {"blocked": f"no {path}"}
        return
    hits = json.loads(path.read_text(encoding="utf-8"))["hits"]
    backed = [h for h in hits if h.get("confidence") is not None]
    t_on = np.array([h["time"] for h in backed])
    t_st = np.array([h["strum_time"] for h in backed if h.get("strum_time") is not None])
    all_t = np.array([h["time"] for h in hits])
    all_s = np.array([h.get("strum_time", h["time"]) for h in hits])
    f_t, f_s = M.onset_f1(chart_hits, all_t), M.onset_f1(chart_hits, all_s)
    out["drums_v5"] = {
        "n_hits": len(hits),
        "n_onset_backed": len(backed),
        "rule_added_share": round(1 - len(backed) / len(hits), 4) if hits else None,
        "f1_50_time": f_t[0],
        "mae_ms_time": f_t[1],
        "f1_50_strum_time": f_s[0],
        "mae_ms_strum_time": f_s[1],
        "grid_fit_onset_time": {n: M.grid_fit_measure(t_on, ln) for n, ln in lines.items()},
        "grid_fit_strum_time": {n: M.grid_fit_measure(t_st, ln) for n, ln in lines.items()},
    }


# -- discovery and output ------------------------------------------------------------------------


def discover(
    runs: Sequence[Path], songs: dict[str, str]
) -> list[tuple[str, str, str | None, Path]]:
    """(arm, slug, chart folder name or None, run dir) for every `analysis.json` under `runs`.

    Layout `<runs>/<stems|mix>/<slug>/` gives arm = that folder; `<runs>/<slug>/` gives arm = the runs folder name.
    """
    found = []
    for root in runs:
        for a in sorted(root.glob("**/analysis.json")):
            d = a.parent
            arm = d.parent.name if d.parent.name in ARM_DIRS else root.name
            found.append((arm, d.name, songs.get(d.name), d))
    order = {s: i for i, s in enumerate(songs)}
    arm_order = {"stems": 0, "mix": 1}
    found.sort(key=lambda r: (arm_order.get(r[0], 2), r[0], order.get(r[1], 99), r[1]))
    return found


def _fmt(v: Any) -> str:
    return "" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))


def markdown(rows: Sequence[dict]) -> str:
    ok = [r for r in rows if "blocked" not in r]
    lines = ["# t2 bench tempo", ""]
    names = sorted({m for r in ok for m in (ROW_KEY.get(x, x) for x in r["methods"])})
    for name in names:
        arms = [r for r in ok if isinstance(r.get(name), dict) and "hit35" in r[name]]
        if not arms:
            continue
        lines += [
            f"## {name}",
            "",
            "| arm | song | hit35 | prec35 | folded | worst10 | at s | worst10 F | at s | octave | oct s |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in arms:
            m = r[name]
            cells = (
                m["hit35"], m["prec35"], m["folded_hit35"], m["worst10_hit35"], m["worst10_at_s"],
                m.get("worst10_f35"), m.get("worst10_f35_at_s"), m["octave"], m["windows_octave_wrong"],
            )  # fmt: skip
            lines.append(
                f"| {r['arm']} | {r['slug']} | " + " | ".join(_fmt(c) for c in cells) + " |"
            )
        s = M.octave_summary([r[name] for r in arms])
        lines += [
            "",
            (
                f"D4 criterion: {s['arms_octave_not_ok']}/{s['arms']} arms not ok, "
                f"{s['octave_seconds']} octave-wrong window seconds."
            ),
            "",
        ]
    tapped = [r for r in ok if "tap" in r]
    if tapped:
        lines += [
            "## Level against Aaron's taps (ratio 2.0 = double the tapped rate)",
            "",
            "| arm | song | method | ratio | octave | share at tapped level |",
            "|---|---|---|---|---|---|",
        ]
        lines += [
            f"| {r['arm']} | {r['slug']} | {n} | "
            + " | ".join(_fmt(v[k]) for k in ("ratio", "octave", "ok_share"))
            + " |"
            for r in tapped
            for n, v in r["tap"].items()
        ]
        lines.append("")
    for r in rows:
        if "blocked" in r:
            lines.append(f"- blocked: {r['arm']} {r['slug']}: {r['blocked']}")
    for name in ("beatmap", "refit"):
        why = {
            r[name]["blocked"] for r in ok if isinstance(r.get(name), dict) and "blocked" in r[name]
        }
        lines += [f"- {name}: blocked, {w}" for w in sorted(why)]
    return "\n".join(lines) + "\n"


def run_cli(args: argparse.Namespace) -> int:
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    bad = [m for m in methods if m not in METHODS]
    if bad:
        print(f"unknown methods {bad}; choose from {','.join(METHODS)}", file=sys.stderr)
        return 2
    songs = dict(DEV_SONGS)
    if args.songs:
        songs.update(json.loads(Path(args.songs).read_text(encoding="utf-8")))
    manifest = None
    wanted: dict[str, str] = {}  # slug -> song id, for --set
    if args.set:
        manifest = sets.load_manifest(args.set)
        names = {i.split("/", 1)[-1]: i for i in manifest["ids"]}
        songs.update({sets.slug(i): n for n, i in names.items()})
        wanted = {s: names[n] for s, n in songs.items() if n in names}
    found = discover(args.runs, songs)
    if manifest:
        found = [f for f in found if f[1] in wanted]
    taps = load_taps(args.taps, wanted.values()) if args.taps else {}
    if manifest and manifest["set"] == "locked":
        refusal = locked_refusal(args, manifest, found, wanted, taps)
        if refusal:
            print(f"NOT SCORED: {refusal}", file=sys.stderr)
            return 3
        start_locked_run(args, manifest, methods)
    args.out.mkdir(parents=True, exist_ok=True)
    cache_path = args.offsets or args.out / "offsets.json"
    offsets = json.loads(cache_path.read_text()) if cache_path.is_file() else {}
    rows = []
    if manifest:
        have = {songs[f[1]] for f in found}
        rows += [{"arm": "-", "slug": sets.slug(i), "blocked": "no run for this set song"}
                 for i in manifest["ids"] if i.split("/", 1)[-1] not in have]  # fmt: skip
    for arm, slug, chart_name, d in found:
        if chart_name is None:
            rows.append(
                {"arm": arm, "slug": slug, "blocked": "no chart folder for this slug (--songs)"}
            )
            continue
        try:
            r = run_arm(
                arm, slug, args.charts / chart_name, d, offsets,
                methods=methods, span=args.span, offset_per_arm=args.offset_per_arm,
                cache_dir=args.out / "onsets", drums_v5=args.drums_v5,
                taps=taps.get(wanted.get(slug, "")),
            )  # fmt: skip
        except Exception as e:  # noqa: BLE001 - report and continue
            rows.append({"arm": arm, "slug": slug, "blocked": f"{type(e).__name__}: {e}"})
            continue
        rows.append(r)
        cache_path.write_text(json.dumps(offsets, indent=1))
        print(f"{arm:5} {slug:28} done", file=sys.stderr, flush=True)
    (args.out / "tempo-bench.json").write_text(json.dumps(rows, indent=1))
    (args.out / "tempo-bench.md").write_text(markdown(rows), encoding="utf-8")
    print(f"wrote {args.out / 'tempo-bench.json'} ({len(rows)} rows)")
    return 0


# -- frozen sets ----------------------------------------------------------------------------------

MIN_TAPS = 16


def load_taps(folder: Path, ids) -> dict[str, list[float]]:
    """id -> tap times (audio seconds) from `<folder>/<slug>.json` (`scripts/r20t_tap.py`), if usable."""
    out = {}
    for i in ids:
        p = Path(folder) / f"{sets.slug(i)}.json"
        if p.is_file():
            rec = json.loads(p.read_text(encoding="utf-8"))
            if rec.get("id") == i and len(rec.get("taps", [])) >= MIN_TAPS:
                out[i] = rec["taps"]
    return out


def locked_refusal(args, manifest: dict, found, wanted: dict, taps: dict) -> str | None:
    """Why a locked set must not be scored yet (nothing has been read at this point), or None."""
    missing_taps = [i for i in manifest["ids"] if i not in taps]
    if missing_taps:
        return (f"{len(missing_taps)} of {manifest['n']} locked songs have no taps (--taps): "
                + "; ".join(i.split('/', 1)[-1] for i in missing_taps))  # fmt: skip
    no_run = set(manifest["ids"]) - {wanted[f[1]] for f in found}
    if no_run:
        return f"no run for {sorted(no_run)}"
    if not all((args.locked_log, args.run_id, args.purpose, args.decision_rule)):
        return "a locked set needs --locked-log, --run-id, --purpose and --decision-rule"
    if (args.out / "tempo-bench.json").exists():
        return f"{args.out} already holds a locked result; a locked set is scored once"
    return None


def start_locked_run(args, manifest: dict, methods: list[str]) -> None:
    """Log the run before any score exists (R4 section 6.2); a crashed run resumes on its own line."""
    log = rep.LockedRunLog(args.locked_log)
    if any(e.get("run_id") == args.run_id for e in log.entries()):
        return
    log.start({
        "run_id": args.run_id, "purpose": args.purpose, "decision_rule": args.decision_rule,
        "written_before_run": True, "milestone": "CP2", "benchmark": "tempo",
        "manifest_sha256": manifest["sha256"], "methods": methods,
        "t2_commit": rep._git(["rev-parse", "HEAD"], rep.repo_root()),
    })  # fmt: skip


def register(sub: argparse._SubParsersAction) -> None:
    """Add `t2 bench tempo`."""
    bench = sub.choices.get("bench") or sub.add_parser("bench", help="benchmarks")
    bs = getattr(bench, "_t2_sub", None)
    if bs is None:
        bs = bench.add_subparsers(dest="bench_command", required=True)
        bench._t2_sub = bs
    p = bs.add_parser(
        "tempo", help="tempo-map metrics of finished runs against the chart's tempo map"
    )
    p.add_argument(
        "--runs", type=Path, nargs="+", required=True, help="run roots (analysis.json below)"
    )
    p.add_argument("--charts", type=Path, required=True, help="folder of CH song folders")
    p.add_argument(
        "--methods", default="strum,beat_this_raw", help=f"comma list of {','.join(METHODS)}"
    )
    p.add_argument(
        "--span", choices=SPAN_MODES, default="protocol", help="evaluation span (see module doc)"
    )
    p.add_argument(
        "--songs",
        type=Path,
        default=None,
        help="JSON slug -> chart folder name, added to the dev songs",
    )
    p.add_argument(
        "--offsets",
        type=Path,
        default=None,
        help="aligner offset cache (default <out>/offsets.json)",
    )
    p.add_argument(
        "--offset-per-arm",
        action="store_true",
        help="align each arm to its own audio (cache key per arm)",
    )
    p.add_argument(
        "--drums-v5",
        type=Path,
        default=None,
        help="R21g backfill root (<slug>-<arm>/drums-v5.json): adds a `drums_v5` block per arm",
    )
    p.add_argument(
        "--set", type=Path, default=None, help="frozen set manifest (R13); score only its songs"
    )
    p.add_argument(
        "--taps", type=Path, default=None, help="folder of tap files (required for a locked set)"
    )
    p.add_argument("--locked-log", type=Path, default=None)
    p.add_argument("--run-id", default=None)
    p.add_argument("--purpose", default=None)
    p.add_argument("--decision-rule", default=None)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=run_cli)
