"""R21g: one-time `detect.drums` v5 backfill on the dev songs, plus the STRUM-drums BPM A/B.

Why: R21e made `detect.drums` v5 store each hit's pre-snap V14 onset as `time` (STRUM's snapped time kept as
`strum_time`). The dev-song runs predate it. R20.md 3.5 keeps a STRUM re-run twice: (a) this backfill, and
(b) an A/B of STRUM drums at the D4a level's BPM against STRUM's own BPM on the songs where STRUM's BPM is
at the wrong metrical level.

Only `detect.drums` is re-run. The stage list is the subset ingest, separate.htdemucs_ft, detect.strum_tempo,
detect.drums (nothing else the full `t2 run` would recompute is touched). The cache for each song-arm is seeded
from the original run's `.cache` (hard links; ingest, input, separate.*, detect.strum_tempo only), and
separation also reads the global songs cache (keyed by audio hash). With the default strict mode a song-arm
whose separation is in neither cache is skipped, not separated.

Arms (R20.md 1): `stems` and `mix` for the 7 R6 Set 1 songs (`F:\\transcriber-2\\out\\r6`), `t13d` for Wolfmother,
Garbage, No Doubt (`F:\\transcriber-2\\out\\t13d`). The mix arm input is always R6's summed `mix.flac`; the lone
`song.opus` of Foolin' and Kings and Queens is never used (the script refuses any other file name).

Layout: <out>/{backfill,ab}/<slug>-<arm>/{.cache, drums-v5.json, r21g-done.json},
        <out>/r21g-summary.{json,md}, <out>/offsets.json.

Usage (from engine/, PYTHONPATH=.), every command resumable and skipping finished song-arms:
    python scripts/r21g_run.py plan                         # CPU: what would run, inputs, seeds, A/B BPMs
    python scripts/r21g_run.py backfill [--only SLUG] [--arm ARM]    # GPU: v5 drums, STRUM's own BPM
    python scripts/r21g_run.py ab [--only SLUG] [--arm ARM]          # GPU: v5 drums at the corrected BPM
    python scripts/r21g_run.py score                                  # CPU: F1@50, shift stats, A/B deltas
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

R6_OUT = Path(r"F:\transcriber-2\out\r6")
T13D_OUT = Path(r"F:\transcriber-2\out\t13d")
DEFAULT_OUT = Path(r"F:\transcriber-2\out\r21g")
R25_AGG = Path(r"F:\transcriber-2\out\r25\r25-aggregate.json")
DONE = "r21g-done.json"
RESULT = "drums-v5.json"
SEED_STAGES = ("ingest", "input", "separate.htdemucs_ft", "detect.strum_tempo")
R6_SLUGS = (
    "blink182-stay-together",
    "bon-jovi-lay-your-hands",
    "brmc-weapon-of-choice",
    "direct-johnny",
    "doors-when-im-gone",
    "def-leppard-foolin",
    "kings-and-queens-neversoft",
)
T13D_SLUGS = ("wolfmother-back-round", "garbage-why-do-you-love-me", "no-doubt-bathwater")
#: A/B song-arms: the songs where STRUM's BPM is at the wrong level (R20.md 3.5 (b), 2.1 table).
AB_SLUGS = (
    "blink182-stay-together",
    "kings-and-queens-neversoft",
    "garbage-why-do-you-love-me",
    "doors-when-im-gone",
)
UNCHANGED_TOL = 0.04  # a corrected BPM within 4% of STRUM's own is no correction: the A/B skips it


@dataclasses.dataclass(frozen=True)
class Arm:
    slug: str
    arm: str  # stems | mix | t13d
    src: Path  # what `t2 run` was given (and what this run is given)
    origin: Path  # the original run folder (analysis.json, source.*, .cache)

    @property
    def name(self) -> str:
        return f"{self.slug}-{self.arm}"


def all_arms(r6: Path = R6_OUT, t13d: Path = T13D_OUT) -> list[Arm]:
    """The 17 dev song-arms in a fixed order: R6 stems, R6 mix, T13d."""
    arms = [Arm(s, "stems", r6 / "stems-input" / s, r6 / "stems" / s) for s in R6_SLUGS]
    arms += [Arm(s, "mix", r6 / "mix" / s / "mix.flac", r6 / "mix" / s) for s in R6_SLUGS]
    for s in T13D_SLUGS:
        d = t13d / s
        src = next(iter(sorted(d.glob("source.*"))), d / "source.flac")
        arms.append(Arm(s, "t13d", src, d))
    return arms


def select(arms: list[Arm], only: str | None, arm: str | None, ab: bool = False) -> list[Arm]:
    return [
        a
        for a in arms
        if (not only or a.slug == only)
        and (not arm or a.arm == arm)
        and (not ab or a.slug in AB_SLUGS)
    ]


def check_input(a: Arm) -> str | None:
    """None when the input is the right one, else why it is refused."""
    if a.arm == "mix" and a.src.name != "mix.flac":
        return f"mix arm must use the summed mix.flac, not {a.src.name} (song.opus is a lone backing track)"
    if not a.src.exists():
        return f"input missing: {a.src}"
    if not (a.origin / "analysis.json").is_file():
        return f"no analysis.json in {a.origin}"
    return None


# -- cache seeding ------------------------------------------------------------------------------


def _link(src: str, dst: str) -> None:
    if os.path.exists(dst):  # a resumed run: already seeded
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def seed_cache(origin: Path, cache: Path) -> list[str]:
    """Hard-link (else copy) the upstream stage entries of the original run into `cache`; returns the
    stage names seeded. Entries are content-addressed and write-once, so sharing files is safe. Never
    seeds a detect.* stage other than strum_tempo, and never detect.drums."""
    src_root = origin / ".cache"
    seeded: list[str] = []
    for stage in SEED_STAGES:
        s = src_root / stage
        if not s.is_dir():
            continue
        shutil.copytree(s, cache / stage, copy_function=_link, dirs_exist_ok=True)
        seeded.append(stage)
    return seeded


# -- A/B tempo ----------------------------------------------------------------------------------


def read_beats(analysis: Path) -> list[Any]:
    """The run's beat-this beats as `Beat` objects (analysis.json `song.tempo.value.beats`)."""
    from t2.schema.events import Beat

    af = json.loads(analysis.read_text(encoding="utf-8"))
    rows = af["song"]["tempo"]["value"]["beats"]
    return [
        Beat(time=b["time"], downbeat=bool(b.get("downbeat", False)), confidence=b.get("confidence"))
        for b in sorted(rows, key=lambda b: b["time"])
    ]


def circular_phase_ms(times: list[float], bpm: float) -> float:
    """Circular mean of `time mod beat period`, in ms, over the beat times (0..one beat)."""
    period = 60.0 / bpm
    xs = [math.cos(2 * math.pi * (t % period) / period) for t in times]
    ys = [math.sin(2 * math.pi * (t % period) / period) for t in times]
    ang = math.atan2(sum(ys), sum(xs)) % (2 * math.pi)
    return round(1000.0 * period * ang / (2 * math.pi), 2)


def corrected_tempo(analysis: Path) -> dict[str, Any]:
    """The D4a level BPM (duration-weighted median of the beat-this beats) and the phase of the beats folded
    to that level. The phase comes from the folded beats and not from STRUM's, because halving the BPM
    makes STRUM's phase ambiguous by one old beat."""
    from t2.tempo import beatmap

    beats = read_beats(analysis)
    level = beatmap.choose_level(beats)
    folded, dropped, inserted = beatmap.fold_beats(beats, level)
    af = json.loads(analysis.read_text(encoding="utf-8"))
    st = af["song"]["tempo"]["by"]["settings"]
    strum_bpm = float(st["strum_bpm"])
    return {
        "level_bpm": round(level.bpm, 3),
        "level_share": round(level.share, 3),
        "level_switches": len(level.switches),
        "phase_ms": circular_phase_ms([b.time for b in folded], level.bpm),
        "folded_dropped": dropped,
        "folded_inserted": inserted,
        "strum_bpm": strum_bpm,
        "strum_phase_ms": float(st["strum_phase_ms"]),
        "ratio": round(level.bpm / strum_bpm, 4),
        "unchanged": abs(level.bpm / strum_bpm - 1.0) <= UNCHANGED_TOL,
    }


# -- one run ------------------------------------------------------------------------------------


def stage_subset(override: dict[str, Any] | None) -> list[Any]:
    """ingest, separate.htdemucs_ft, detect.strum_tempo, detect.drums. With `override` (bpm, phase_ms) the
    drums stage takes that tempo and the override is part of its cache key."""
    from t2.detect import drums as drums_detect
    from t2.detect import strum_tempo
    from t2.pipeline import ingest_stage, separation_stage

    drums = drums_detect.drums_stage(
        tempo=(lambda _s, _m: (override["bpm"], override["phase_ms"], "r21g.level")) if override else None
    )
    if override:
        drums = dataclasses.replace(
            drums,
            settings={
                **drums.settings,
                "r21g_bpm": round(override["bpm"], 4),
                "r21g_phase_ms": round(override["phase_ms"], 2),
            },
        )
    return [ingest_stage(), separation_stage("htdemucs_ft"), strum_tempo.strum_tempo_stage(), drums]


def separation_cached(stages: list[Any], resolved: Any, cache: Path) -> tuple[bool, str]:
    """True when separation needs no GPU: the stage entry is in the seeded cache, or the global songs cache
    has the stems for this audio hash. Mirrors `jobs.run_stages` key chaining."""
    from t2.jobs import cache_key, entry_dir, lookup
    from t2.separate import cache as sep_cache
    from t2.separate.registry import get_spec

    ahash = resolved.audio_hash or sep_cache.audio_sha256(resolved.audio)
    by_name = {s.name: s for s in stages}
    k_ing = cache_key(ahash, by_name["ingest"], ())
    sep = by_name["separate.htdemucs_ft"]
    k_sep = cache_key(ahash, sep, [k_ing])
    if lookup(entry_dir(cache, sep.name, k_sep), k_sep) is not None:
        return True, "stage cache"
    spec = get_spec("htdemucs_ft")
    folder = sep_cache.stems_dir(ahash, spec, spec.resolve_settings())
    if sep_cache.lookup(folder, spec, spec.resolve_settings()) is not None:
        return True, "global songs cache"
    if resolved.supplied:  # stems folder: the stage may separate nothing when every needed stem is supplied
        return True, "supplied stems (stage may still separate unsupplied ones)"
    return False, "separation is in neither cache"


def run_one(a: Arm, mode: str, out: Path, *, allow_separate: bool, force: bool) -> dict[str, Any]:
    """Run (or skip) one song-arm. Returns the summary row. Never raises for a failing stage."""
    dst = out / mode / a.name
    row: dict[str, Any] = {"arm": a.name, "mode": mode}
    why = check_input(a)
    if why:
        return {**row, "status": "blocked", "reason": why}
    if (dst / DONE).exists() and not force:
        return {**row, "status": "skipped", "reason": "done"}
    override = None
    if mode == "ab":
        ct = corrected_tempo(a.origin / "analysis.json")
        row["tempo"] = ct
        if ct["unchanged"]:
            return {**row, "status": "skipped", "reason": f"corrected BPM {ct['level_bpm']} is STRUM's own"}
        override = {"bpm": ct["level_bpm"], "phase_ms": ct["phase_ms"]}
    from t2.ingest import adapt_stages, resolve_input
    from t2.jobs import run_stages
    from t2.pipeline import CACHE_DIR

    dst.mkdir(parents=True, exist_ok=True)
    cache = dst / CACHE_DIR
    row["seeded"] = seed_cache(a.origin, cache)
    resolved = resolve_input(a.src, dst)
    stages = adapt_stages(stage_subset(override), resolved)
    ok, how = separation_cached(stages, resolved, cache)
    row["separation"] = how
    if not ok and not allow_separate:
        return {**row, "status": "blocked", "reason": "separation not cached (use --allow-separate)"}
    t0 = time.perf_counter()
    record = run_stages(stages, resolved.audio, cache, audio_hash=resolved.audio_hash, emit_done=False)
    secs = round(time.perf_counter() - t0, 1)
    rec = record.get("detect.drums")
    row["stage_hits"] = {r.stage: r.hit for r in record.stages}
    row["seconds"] = secs
    if rec.status != "ok" or rec.outputs is None:
        return {**row, "status": "failed", "reason": rec.error or rec.status}
    o = rec.outputs
    result = {
        "arm": a.name,
        "mode": mode,
        "origin": str(a.origin),
        "input": str(a.src),
        "stage_version": "5",
        "tempo_bpm": o["tempo_bpm"],
        "phase_offset_ms": o["phase_offset_ms"],
        "tempo_source": o["tempo_source"],
        "drum_stats": o.get("drum_stats", {}),
        "runtime_s": o.get("runtime_s"),
        "peak_vram_mb": o.get("peak_vram_mb"),
        "warnings": o.get("warnings", []),
        "fallback": o.get("fallback"),
        "hits": o["hits"],
    }
    tmp = dst / (RESULT + ".tmp")
    tmp.write_text(json.dumps(result), encoding="utf-8")
    tmp.replace(dst / RESULT)
    (dst / DONE).write_text(json.dumps({k: v for k, v in row.items()}, default=str), encoding="utf-8")
    return {**row, "status": "ok", "hits": len(o["hits"]), "drum_stats": result["drum_stats"]}


def run_mode(mode: str, a: argparse.Namespace) -> int:
    out: Path = a.out
    out.mkdir(parents=True, exist_ok=True)
    arms = select(all_arms(a.r6, a.t13d), a.only, a.arm, ab=mode == "ab")
    rows, bad = [], 0
    for arm in arms:
        print(f"== {mode} {arm.name}", flush=True)
        try:
            row = run_one(arm, mode, out, allow_separate=a.allow_separate, force=a.force)
        except Exception as e:  # noqa: BLE001 - report the arm, go on to the next
            row = {"arm": arm.name, "mode": mode, "status": "failed", "reason": f"{type(e).__name__}: {e}"}
        print("   ", json.dumps(row, default=str), flush=True)
        rows.append(row)
        bad += row["status"] in ("failed", "blocked")
    (out / f"r21g-{mode}-runlog.json").write_text(json.dumps(rows, indent=1, default=str), encoding="utf-8")
    print(f"{mode}: {sum(r['status'] == 'ok' for r in rows)} ok, {bad} failed/blocked of {len(rows)}", flush=True)
    return 1 if bad else 0


# -- plan (CPU) ---------------------------------------------------------------------------------


def do_plan(a: argparse.Namespace) -> int:
    for mode in ("backfill", "ab"):
        print(f"[{mode}]")
        for arm in select(all_arms(a.r6, a.t13d), a.only, a.arm, ab=mode == "ab"):
            why = check_input(arm)
            done = (a.out / mode / arm.name / DONE).exists()
            seeds = [s for s in SEED_STAGES if (arm.origin / ".cache" / s).is_dir()]
            line = f"  {arm.name}: {'BLOCKED ' + why if why else 'ok'}; done={done}; seed={seeds}"
            if mode == "ab" and not why:
                ct = corrected_tempo(arm.origin / "analysis.json")
                line += (
                    f"; strum {ct['strum_bpm']:.2f} -> level {ct['level_bpm']:.2f} "
                    f"(x{ct['ratio']}, phase {ct['phase_ms']} ms){' UNCHANGED' if ct['unchanged'] else ''}"
                )
            print(line)
    return 0


# -- score (CPU) --------------------------------------------------------------------------------


def shift_stats(hits: list[dict]) -> dict[str, Any]:
    """|time - strum_time| over onset-backed hits (confidence not None), in ms."""
    import numpy as np

    d = np.array([abs(h["time"] - h["strum_time"]) * 1000 for h in hits if h.get("confidence") is not None and "strum_time" in h])
    if not len(d):
        return {"n": 0}
    return {
        "n": len(d),
        "median_ms": round(float(np.median(d)), 2),
        "p90_ms": round(float(np.percentile(d, 90)), 2),
        "max_ms": round(float(d.max()), 2),
    }


def f1_row(hits: list[dict], chart_hits: Any) -> dict[str, Any]:
    import numpy as np

    from t2.bench import tempo_metrics as M

    out = {}
    for key in ("time", "strum_time"):
        if hits and key in hits[0]:
            f, mae = M.onset_f1(chart_hits, np.array([h[key] for h in hits]))
            out[f"f1_50_{key}"], out[f"mae_ms_{key}"] = f, mae
    return out


def r25_mde(path: Path) -> float | None:
    """R25's MDE for drums onset_f1_50, or None while the aggregate does not exist."""
    try:
        return float(json.loads(path.read_text(encoding="utf-8"))["aggregate"]["drums"]["onset_f1_50"]["MDE"])
    except (OSError, KeyError, TypeError, ValueError):
        return None


def do_score(a: argparse.Namespace) -> int:
    import statistics

    import numpy as np

    from t2.bench import tempo_bench as tb
    from t2.overrides.chart_ref import read_chart_part

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from r6_run import chart_dir  # same folder

    out: Path = a.out
    offsets_path = out / "offsets.json"
    offsets = json.loads(offsets_path.read_text()) if offsets_path.is_file() else {}
    rows: list[dict] = []
    mde = a.mde if a.mde is not None else r25_mde(a.r25)
    by_arm: dict[str, dict] = {}
    for arm in select(all_arms(a.r6, a.t13d), a.only, a.arm):
        files = {m: out / m / arm.name / RESULT for m in ("backfill", "ab")}
        if not any(f.is_file() for f in files.values()):
            continue
        folder = chart_dir(tb.DEV_SONGS[arm.slug])
        tm = tb.chart_tempo(folder)
        ref = read_chart_part(folder, "drums").times
        off_rec = tb.get_offset(offsets, str(folder), ref, arm.origin)
        offsets_path.write_text(json.dumps(offsets, indent=1))
        chart_hits = np.array(ref) + off_rec["offset_s"]
        row: dict[str, Any] = {
            "arm": arm.name,
            "offset_accepted": tb._accepted(off_rec),
            "chart_bpm_median": round(statistics.median(c.bpm for c in tm.tempos), 2),
        }
        for mode, f in files.items():
            if not f.is_file():
                continue
            r = json.loads(f.read_text(encoding="utf-8"))
            st = r.get("drum_stats", {})
            row[mode] = {
                "tempo_bpm": r["tempo_bpm"],
                "hits": len(r["hits"]),
                "rule_added_share": st.get("rule_added_share"),
                "median_onset_shift_ms": st.get("median_onset_shift_ms"),
                "shift": shift_stats(r["hits"]),
                **f1_row(r["hits"], chart_hits),
            }
        if "backfill" in row and "ab" in row:
            b, x = row["backfill"], row["ab"]
            d = round(x["f1_50_time"] - b["f1_50_time"], 3)
            row["ab_delta"] = {
                "bpm": [b["tempo_bpm"], x["tempo_bpm"]],
                "f1_50_time": d,
                "rule_added_share": [b["rule_added_share"], x["rule_added_share"]],
                "median_onset_shift_ms": [b["median_onset_shift_ms"], x["median_onset_shift_ms"]],
                "gain_exceeds_mde": None if mde is None else d > mde,
            }
        rows.append(row)
        by_arm[arm.name] = row
    summary = {"r25_mde_f1_50": mde, "arms": rows, "ab_mean_f1_gain": _mean_gain(rows)}
    (out / "r21g-summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    (out / "r21g-summary.md").write_text(markdown(summary), encoding="utf-8")
    print("wrote", out / "r21g-summary.json", flush=True)
    return 0


def _mean_gain(rows: list[dict]) -> float | None:
    g = [r["ab_delta"]["f1_50_time"] for r in rows if "ab_delta" in r]
    return round(sum(g) / len(g), 3) if g else None


def markdown(s: dict) -> str:
    L = [
        "# R21g summary",
        "",
        f"R25 MDE (drums onset_f1_50): {s['r25_mde_f1_50']}. Mean A/B F1@50 gain: {s['ab_mean_f1_gain']}.",
        "",
        "## Backfill (v5, STRUM's own BPM)",
        "",
        "| Arm | chart BPM | STRUM BPM | hits | rule-added | median shift ms | p90 shift ms | F1@50 time | F1@50 strum_time |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in s["arms"]:
        b = r.get("backfill")
        if b:
            L.append(
                f"| {r['arm']} | {r['chart_bpm_median']} | {b['tempo_bpm']:.2f} | {b['hits']} | "
                f"{b['rule_added_share']} | {b['shift'].get('median_ms')} | {b['shift'].get('p90_ms')} | "
                f"{b.get('f1_50_time')} | {b.get('f1_50_strum_time')} |"
            )
    L += ["", "## A/B (corrected BPM vs STRUM's own)", "",
          "| Arm | BPM own -> corrected | F1@50 own | F1@50 corrected | gain | rule-added own -> corrected | > MDE |",
          "|---|---|---|---|---|---|---|"]
    for r in s["arms"]:
        d = r.get("ab_delta")
        if d:
            L.append(
                f"| {r['arm']} | {d['bpm'][0]:.2f} -> {d['bpm'][1]:.2f} | {r['backfill']['f1_50_time']} | "
                f"{r['ab']['f1_50_time']} | {d['f1_50_time']:+.3f} | {d['rule_added_share'][0]} -> "
                f"{d['rule_added_share'][1]} | {d['gain_exceeds_mde']} |"
            )
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["plan", "backfill", "ab", "score"])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--r6", type=Path, default=R6_OUT)
    ap.add_argument("--t13d", type=Path, default=T13D_OUT)
    ap.add_argument("--only", default=None, help="one slug")
    ap.add_argument("--arm", choices=["stems", "mix", "t13d"], default=None)
    ap.add_argument("--allow-separate", action="store_true", help="separate when no cache has the stems (off by default)")
    ap.add_argument("--force", action="store_true", help="redo finished song-arms")
    ap.add_argument("--r25", type=Path, default=R25_AGG, help="R25 aggregate json, for the MDE")
    ap.add_argument("--mde", type=float, default=None, help="override the F1@50 MDE")
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        return do_plan(a)
    if a.cmd == "score":
        return do_score(a)
    return run_mode(a.cmd, a)


if __name__ == "__main__":
    sys.exit(main())
