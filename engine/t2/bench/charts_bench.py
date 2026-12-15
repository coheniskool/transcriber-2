"""`t2 bench charts`: score the generated `notes.mid` (and `analysis.json`) against the charts (T20a).

Protocol: `tasks/findings/T20a.md`; metrics, offsets and tables are R4's `eval-v2`, reused from `t2.bench`.

    plan    songs, arms and parts from R13's frozen manifests (CPU)
    run     `t2 run` per song and arm (GPU); a song whose parts are finished is skipped
    score   build the chart, scan it, score both sources, sanity gates, report (CPU); per-song results cached
    all     run, then score

`--set dev` (default) is the smoke test: first 3 shared dev songs plus the first keys-dev song, or `--only`.
`--set locked` is T20c's one CP3 run: every song of the five locked manifests, both arms, one log line written
before the first song; a second run is refused. No report is written when a sanity check (T20a section 9)
fails: `<out>/refused.json` lists the checks. A song whose detectors, chart build or scoring fail is listed in
the report; an arm with more than 10% failed songs has its headline blocked. A dev run refuses any song of R13's
locked sets.

`--chopt PATH` (default `T2_CHOPT`, CHOpt is not shipped) checks the Expert chart of every scored part with star
power (AC13, second half); "found" means CHOpt exited 0. A path that is not a file refuses the run.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import io as stdio
import json
import math
import os
import shutil
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from t2 import config
from t2.bench import eval_report as rep
from t2.bench import eval_stats as st
from t2.bench import sets
from t2.bench.a2_metrics import score_vocals
from t2.bench.canon import CanonTrack, Gem, canonicalise, from_gems
from t2.bench.eval_run import load_pred_track, shift_clock, song_offset
from t2.bench.eval_v2 import score_part, strum_method
from t2.bench.offsets import OffsetCache, OffsetRecord, headline_blocked, sha256_file
from t2.bench.onset_f1 import match_times
from t2.charts.gameplay import run_chopt
from t2.overrides.chart_ref import _chart_file, read_beat_fn, read_chart_part, read_chart_vocals
from t2.schema.events import Track

ENGINE = Path(__file__).resolve().parents[2]
REPO = ENGINE.parent
SETS = Path(r"F:\transcriber-2\sets\r13")
ROWS = Path(r"F:\transcriber-2\out\r14b-redraw\rows")
PRIOR_OUT = Path(r"F:\transcriber-2\out\r15b")  # R15 rerun: its summed mixes and T7 baseline
CEILING = Path(r"F:\transcriber-2\out\s5\ceiling.json")
PRIORS = Path(r"F:\transcriber-2\style\s4c\priors.json")  # T17f's gameplay prior
MAIN_SCAN_TOOLS = Path(r"C:\Users\aaron\Claude and Projects\transcriber-2\tools\scan")

PARTS = rep.INSTRUMENTS  # drums, guitar, bass, keys, vocals
FRET_AND_DRUMS = PARTS[:-1]
SOURCES = ("chart", "analysis")  # chart is the headline
SCHEMA = "t2-bench-charts/3"
STRUM_PUBLISHED = {"drums": 0.838, "guitar": 0.651, "bass": 0.694, "vocals": 0.539}
CHOPT_STATUS = "not run: CHOpt not installed"  # no --chopt path
NO_SP = "no SP written"
SEED = 20261201

RUN_ID = "cp3-t20c-charts-locked-1"
MANIFESTS_R13 = {
    "drums": "01bbe70339ed89723c963057a91581862dbd41290b5d4231ea56526d5c5897f4",
    "guitar": "a4471c74155e034387f7b8b898293769da11b70937a5f716e9f3631a851b81b4",
    "bass": "866ef68f300dabd507e3a8def2a2a3fee89ff9a4ddff0b4c7b6a2460f48f90b3",
    "keys": "eab898d09da17bf9e68fa32664f328df37281ca8b0ee6fb7776e5d01ac6fb681",
    "vocals": "ae5c360589d621c32e982c6c6c386d5ad82e918c626d1d83bd677b703cbe8a50",
}
PURPOSE = (
    "Checkpoint 3 / M3 chart bench, T20c: generated charts (chart source) and analysis.json on R13's locked "
    "sets, release and summed arms; becomes the regression baseline only via --accept-baseline"
)
DECISION_RULE = (
    "AC9 per instrument: STRUM figure <= upper 95% bound of pooled STRUM-method F1 (in-envelope, "
    "leakage-screened, chart source); AC13 scan-chart 0 errors; R4 §5 regression verdicts vs "
    "cp2-r15-charts-locked-2 printed, not gating"
)

#: T20a section 9 check 3. The protocol permutes inter-onset intervals. `uniform` (dev only) redraws the unique
#: onset times at random instead; see the T20b report.
SHUFFLES = ("ioi", "uniform")


class Refused(RuntimeError):
    """The run or the report is not allowed."""


class BuildFailed(RuntimeError):
    """The chart build script exited non-zero: that song failed."""


def _script(name: str):
    """A module from `engine/scripts` (not a package)."""
    spec = importlib.util.spec_from_file_location(f"t2_script_{name}", ENGINE / "scripts" / name)
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def build_chart_folder(run_dir: Path, dest: Path, scan_tools: Path | None = None) -> dict:
    """The one chart build of the bench: `scripts/t17a_build.py --all-parts --priors` (the priors turn on T17f's
    gameplay stage). Returns its summary (`<dest>.build.json`); a non-zero exit raises `BuildFailed`."""
    if dest.exists():
        shutil.rmtree(dest)  # inside the bench's own output folder
    dest.parent.mkdir(parents=True, exist_ok=True)
    argv = [str(run_dir), str(dest), "--all-parts", "--priors", str(PRIORS)]
    if scan_tools:
        argv += ["--scan-tools", str(scan_tools)]
    log = stdio.StringIO()
    # t17a_build reads T2_CHOPT itself and exits non-zero on a CHOpt failure; the bench runs CHOpt on its own
    env = os.environ.pop("T2_CHOPT", None)
    try:
        with contextlib.redirect_stdout(log):
            rc = _script("t17a_build.py").main(argv)
    finally:
        if env is not None:
            os.environ["T2_CHOPT"] = env
    summary = json.loads(dest.with_name(dest.name + ".build.json").read_text(encoding="utf-8"))
    if rc:
        why = {
            "scan": (summary.get("scan") or {}).get("counts"),
            "published_mid": summary.get("published_mid"),
            "roundtrip_differs": [
                p for p, ok in (summary.get("midi_roundtrip_equal") or {}).items() if not ok
            ],
            "chopt": summary.get("chopt"),
        }
        raise BuildFailed(f"t17a_build.py exit {rc}: {json.dumps(why)}")
    return summary


# ── plan ────────────────────────────────────────────────────────────────────────


def build_plan(
    set_name: str,
    sets_dir: Path = SETS,
    rows_dir: Path | None = None,
    only: Sequence[str] = (),
    limit: int = 3,
    parts_override: Sequence[str] | None = None,
) -> dict:
    """Songs (one entry per song and arm) from the hash-checked manifests."""
    manifests = {p: sets.load_manifest(sets_dir / f"{p}-{set_name}.json") for p in PARTS}
    releases = {}
    for f in sorted(rows_dir.glob("*.json")) if rows_dir else ():
        row = json.loads(f.read_text(encoding="utf-8"))
        if row.get("passed"):
            releases[f"Songs/{Path(row['chart_dir']).name}"] = row
    union = sorted({i for m in manifests.values() for i in m["ids"]})
    if set_name == "locked":
        ids = union
    elif only:
        ids = [i for i in union if sets.slug(i) in only]
        if len(ids) != len(set(only)):
            raise Refused(f"--only: not all of {list(only)} are dev songs")
    else:  # T20a section 1: the first shared dev songs, plus the first keys-dev song
        shared = set.intersection(
            *(set(manifests[p]["ids"]) for p in ("drums", "guitar", "bass", "vocals"))
        )
        ids = sorted(set(sorted(shared)[:limit]) | set(sorted(manifests["keys"]["ids"])[:1]))
    entries = []
    for song in ids:
        parts = [p for p in PARTS if song in manifests[p]["ids"]]
        if parts_override and set_name == "dev":
            parts = [p for p in PARTS if p in parts_override]
        entries.append({"id": song, "slug": sets.slug(song), "arm": "summed", "parts": parts})
        if set_name == "locked":
            rel = [p for p in parts if song in manifests[p].get("release_ids", [])]
            if rel and song not in releases:
                raise Refused(f"{song}: a release id with no passing R14b row")
        else:
            rel = parts if song in releases else []
        if rel:
            row = releases[song]
            entries.append({"id": song, "slug": sets.slug(song), "arm": "release", "parts": rel,
                            "audio": row["audio"], "audio_sha256": row["audio_sha256"],
                            "offset_record": row["offset"]})  # fmt: skip
    if len({(e["slug"], e["arm"]) for e in entries}) != len(entries):
        raise Refused("two songs share a slug")
    shas = {p: m["sha256"] for p, m in manifests.items()}
    combined = hashlib.sha256(json.dumps(shas, sort_keys=True).encode()).hexdigest()
    return {"set": set_name, "manifests": shas, "manifest_sha256": combined, "entries": entries}


def song_index(ids) -> dict[str, dict]:
    """id -> chart folder, tags and T4b audio match, from the library index row only (not the chart)."""
    import pandas as pd

    d = pd.read_parquet(config.datasets_dir() / "ch-index.parquet").set_index("id")
    leak = pd.read_csv(config.datasets_dir() / "strum-leakage.csv").set_index("id")
    out = {}
    for i in ids:
        row, known = d.loc[i], i in leak.index
        passed = row["match_pass"] == True  # may be NaN
        out[i] = {
            "chart": str(row["path"]),
            "tier": int(row["tier"]),
            "audio_match": "pass" if passed else str(row["match_status"]),
            "leakage_tag": str(leak.loc[i, "tag"]) if known else "unknown",
            "artist_in_strum_train": bool(leak.loc[i, "artist_in_strum_train"]) if known else None,
        }
    return out


# ── guards ──────────────────────────────────────────────────────────────────────


def check_options(a: argparse.Namespace) -> None:
    """A locked run takes the defaults only; `--shuffle ioi` is the check known to fail (T20a section 9)."""
    dev_only = {"--only": a.only, "--reuse": a.reuse, "--parts": a.parts, "--sabotage": a.sabotage,
                "--shuffle ioi": a.shuffle != "uniform", "--release-rows": a.release_rows,
                "--skip-mutation-suite": a.skip_mutation_suite}  # fmt: skip
    if a.set == "locked" and any(dev_only.values()):
        raise Refused(f"dev-only options on a locked run: {[k for k, v in dev_only.items() if v]}")
    if a.chopt and not a.chopt.is_file():
        raise Refused(f"--chopt / T2_CHOPT is not a file: {a.chopt}")


def song_keys(ids) -> dict[str, str]:
    """id -> `song_key` (artist and title, so every version of a song) from the library index."""
    import pandas as pd

    d = pd.read_parquet(config.datasets_dir() / "ch-index.parquet", columns=["id", "song_key"])
    keys = d.set_index("id")["song_key"]
    unknown = [i for i in ids if i not in keys.index]
    if unknown:
        raise Refused(f"not in the library index, so not checkable against the locked sets: {unknown}")
    return {i: str(keys[i]) for i in ids}


def refuse_locked_songs(ids: Sequence[str]) -> None:
    """A dev run must hold no locked song, by id or `song_key`, whatever `--sets` points at."""
    locked: set[str] = set()
    for p in PARTS:
        path = SETS / f"{p}-locked.json"
        if not path.is_file():
            raise Refused(f"no locked manifest {path}: the dev songs cannot be checked")
        m = sets.load_manifest(path)
        if m["sha256"] != MANIFESTS_R13[p]:
            raise Refused(f"{path} is not R13's section 7 manifest")
        locked.update(m["ids"])
    keys = song_keys(sorted(locked | set(ids)))
    locked_keys = {keys[i] for i in locked}
    bad = sorted({i for i in ids if i in locked or keys[i] in locked_keys})
    if bad:
        raise Refused(f"locked songs in a dev run: {bad}")


# ── locked-run line (T20a section 11) ───────────────────────────────────────────


def locked_start(plan: dict, log: rep.LockedRunLog, out: Path) -> dict:
    """Append the one CP3 line before the first song. A resume of the same, unfinished run reuses it; any
    other second run is refused."""
    if plan["manifests"] != MANIFESTS_R13:
        raise Refused("the locked manifests are not R13's section 7 manifests")
    entries = log.entries()
    for e in entries:
        if e.get("benchmark") != "charts" or e.get("milestone") != "CP3":
            continue
        if e.get("run_id") != RUN_ID or e.get("out") != str(out):
            raise Refused(f"locked run refused: a CP3 charts run is already logged ({e['run_id']})")
        if (out / "report" / "report.json").exists():
            raise Refused(f"locked run refused: {RUN_ID} already has its report")
        if e.get("code_sha256") != code_fingerprint():  # not HEAD: a docs merge must not block
            raise Refused("locked run refused: the code changed since the run was logged")
        return e
    prior = {
        p: sum(
            1
            for e in entries
            if e.get("benchmark") == "charts" and (e.get("manifests") or {}).get(p) == sha
        )
        for p, sha in plan["manifests"].items()
    }
    last = lambda path: rep._git(["log", "-1", "--format=%H", "--", path], REPO)
    row = {
        "run_id": RUN_ID,
        "date_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "protocol": rep.PROTOCOL,
        "protocol_commit": last("tasks/findings/R4.md"),
        "t20a_commit": last("tasks/findings/T20a.md"),
        "commit": rep._git(["rev-parse", "HEAD"], REPO),
        "dirty": bool(rep._git(["status", "--porcelain", "--untracked-files=no"], REPO)),
        "branch": rep._git(["rev-parse", "--abbrev-ref", "HEAD"], REPO),
        "code_sha256": code_fingerprint(),
        "purpose": PURPOSE,
        "decision_rule": DECISION_RULE,
        "written_before_run": True,
        "milestone": "CP3",
        "benchmark": "charts",
        "set": "locked",
        "manifest_sha256": plan["manifest_sha256"],
        "manifests": plan["manifests"],
        "arms": sorted({e["arm"] for e in plan["entries"]}),
        "sources": list(SOURCES),
        "instruments": list(PARTS),
        "n_songs": {p: len({e["id"] for e in plan["entries"] if p in e["parts"]}) for p in PARTS},
        "prior_locked_runs_on_set": prior,
        "rerun_of": None,
        "rerun_reason": None,
        "out": str(out),
        "report": str(out / "report" / "report.json"),
        "report_sha256": None,  # written beside the report: report-sha256.txt
        "operator": "Haiku 5.5 via nightq",
    }
    if not row["commit"] or not row["t20a_commit"]:
        raise Refused("locked run refused: no git commit for the code or the protocol")
    log.path.parent.mkdir(parents=True, exist_ok=True)
    with open(log.path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    return row


# ── run (GPU) ───────────────────────────────────────────────────────────────────


def find_run_dir(entry: dict, out: Path, reuse: dict[str, Path]) -> Path:
    key = f"{entry['slug']}:{entry['arm']}"
    return reuse.get(key) or out / "runs" / entry["arm"] / entry["slug"]


def _finished(r15, run_dir: Path, parts) -> bool:
    try:
        return r15.finished(run_dir, parts)
    except Exception:  # noqa: BLE001 - an unreadable analysis.json is an unfinished song
        return False


def run_detectors(plan: dict, out: Path, reuse: dict[str, Path]) -> list[str]:
    r15 = _script("r15_run.py")
    index = song_index({e["id"] for e in plan["entries"]})
    failed = []
    for n, e in enumerate(plan["entries"], 1):
        dst = find_run_dir(e, out, reuse)
        tag = f"[{n}/{len(plan['entries'])}] {e['arm']} {e['slug']}"
        meta = index[e["id"]]
        if meta["audio_match"] != "pass" or _finished(r15, dst, e["parts"]):
            print(f"{tag}: nothing to run", flush=True)
            continue
        rc: object = None
        try:
            dst.mkdir(parents=True, exist_ok=True)
            if e["arm"] == "summed":
                if plan["set"] == "locked":
                    r15.reuse_mix(PRIOR_OUT / e["arm"] / e["slug"], dst)
                audio = r15.summed_mix(Path(meta["chart"]), dst)
            else:
                audio = Path(e["audio"])
                if sha256_file(audio) != e["audio_sha256"]:
                    raise ValueError(f"{audio} is not the file the offset was registered on")
            rc = r15.t2_run(audio, dst)
        except Exception as err:  # noqa: BLE001 - one song must not cost the rest of the night
            rc = f"{type(err).__name__}: {err}"
        if not _finished(r15, dst, e["parts"]):
            failed.append(f"{tag} rc={rc}")
        print(f"== {tag} rc={rc}", flush=True)
    return failed


# ── sanity checks (T20a section 9) ──────────────────────────────────────────────


def _check(name: str, expected: str, got: str, ok: bool) -> dict:
    return {"check": name, "expected": expected, "got": got, "pass": bool(ok)}


def _f1_is_one(score: dict) -> bool:
    cells = [c[k] for c in (score["onset"], score["lane_correct"]) if c for k in c]
    timing = score["timing"] or {}
    return all(c["f1"] == 1.0 for c in cells) and not timing.get("median_abs_ms")


def shuffled_times(times: Sequence[float], mode: str) -> tuple[list[float], list[float]]:
    """(reference times, shuffled copy): same count and span. `ioi` permutes the inter-onset intervals."""
    t = np.sort(np.asarray(times, dtype=float))
    rng = np.random.default_rng(SEED)
    if mode == "ioi":
        s = np.concatenate([[t[0]], t[0] + np.cumsum(rng.permutation(np.diff(t)))])
    else:
        t = np.unique(np.round(t, 4))
        s = np.sort(rng.uniform(t[0], t[-1], len(t)))
    return t.tolist(), s.tolist()


def shuffle_check(times: Sequence[float], mode: str, *, unshuffled: bool = False) -> dict | None:
    if len(times) < 2 or max(times) <= min(times):
        return None
    ref, shuf = shuffled_times(times, mode)
    if unshuffled:  # sabotage
        shuf = ref
    f1 = match_times(ref, shuf, 0.050)[0] / len(ref)  # equal counts: F1 = tp / n
    floor = 1 - math.exp(-0.1 * len(ref) / (ref[-1] - ref[0]))
    ok = abs(f1 - floor) <= 0.10 and 1.0 - f1 >= 0.4
    return {"f1": f1, "floor": floor, "pass": bool(ok)}


def sanity_part(ref: CanonTrack, shuffle: str, sabotage: str | None) -> dict:
    """Checks 1-3 on one reference part. `sabotage` breaks one on purpose (dev only, T20b done-when)."""
    same = canonicalise(
        Track(part=ref.part, hits=[], notes=list(ref.notes)), side="prediction"
    ) if ref.kind == "fret" else from_gems("drums", ref.gems, five_lane=ref.five_lane)  # fmt: skip
    if sabotage == "self":
        same = replace(same, gems=same.gems[1:])
    self_ok = _f1_is_one(score_part(ref, same, 0.0, search=False))

    shift = 0.0 if sabotage == "shift" else 0.070
    moved = replace(
        ref,
        gems=[Gem(g.time + shift, g.lane, g.cymbal, g.end) for g in ref.gems],
        notes=[replace(n, onset=n.onset + shift, offset=n.offset + shift) for n in ref.notes],
    )
    s = score_part(ref, moved, 0.0)["searched"]
    found = -s["offset_s"]
    shift_ok = abs(found - 0.070) <= 0.010 + 1e-9 and s["f1"] == 1.0

    shuf = shuffle_check(ref.times, shuffle, unshuffled=sabotage == "shuffle")
    return {
        "self": self_ok,
        "shift": bool(shift_ok),
        "shift_found_ms": found * 1000,
        "shuffle": shuf,
    }


def keys_dup_guitar(keys: Sequence[float], guitar: Sequence[float]) -> bool:
    """Check 7: at least 90% of the predicted keys onsets match a guitar onset within 10 ms."""
    if not keys or not guitar:
        return False
    return match_times(sorted(keys), sorted(guitar), 0.010)[0] / len(keys) >= 0.90


def sanity_controls(songs: Sequence[dict], common: Sequence[dict]) -> list[dict]:
    """T9: the run-wide controls plus one line per check over every scored song and part."""
    out = list(common)
    parts = [
        (f"{s['slug']}/{s['arm']}/{p}", v) for s in songs for p, v in s["sanity"].items()
    ]  # fmt: skip
    for key, name, expected in (
        ("self", "self: reference vs itself", "every F1 1.000, timing 0"),
        ("shift", "+70 ms shifted copy found by the searched offset", "70 +-10 ms, F1 1.000"),
        ("shuffle", "shuffled copy near the chance floor", "within 0.10 of floor, F1 <= 0.6"),
    ):
        done = [(k, v[key]) for k, v in parts if v.get(key) is not None]
        bad = [
            f"{k} (F1 {v['f1']:.3f}, floor {v['floor']:.3f})" if key == "shuffle" else k
            for k, v in done
            if not (v["pass"] if key == "shuffle" else v)
        ]
        got = f"{len(done) - len(bad)}/{len(done)} pass" + (
            f"; failed: {', '.join(bad[:5])}" if bad else ""
        )
        out.append(_check(name, expected, got, done and not bad))
    bad = [f"{s['slug']}/{s['arm']}: {m}" for s in songs for m in s["readback"]]
    out.append(_check("generated notes.mid readback", "gems wherever analysis has notes",
                      "; ".join(bad) or "ok", not bad))  # fmt: skip
    return out


# ── per-song scoring ────────────────────────────────────────────────────────────


def _vocal_canon(track: Track, pitched_range: bool = False) -> CanonTrack:
    """Vocals as a lane-less onset track (COn: every note, lane 0)."""
    notes = [
        n for n in track.notes
        if not pitched_range or n.pitch is None or 36 <= n.pitch <= 84
    ]  # fmt: skip
    return from_gems("vocals", [Gem(n.onset, 0, None, n.offset) for n in notes])


def shift_track(t: Track, d: float) -> Track:
    """`t` moved `d` seconds later (the generated chart's song.ini delay)."""
    if not d:
        return t
    return replace(
        t,
        notes=[replace(n, onset=n.onset + d, offset=n.offset + d) for n in t.notes],
        lyrics=[replace(x, time=x.time + d) for x in t.lyrics],
        spans=[replace(x, start=x.start + d, end=x.end + d) for x in t.spans],
    )


def read_reference(chart: Path, part: str) -> tuple[CanonTrack, Track] | None:
    try:
        if part == "vocals":
            track = read_chart_vocals(chart).track
            return (_vocal_canon(track), track) if track.notes else None
        track = read_chart_part(chart, part, raw_sustains=True).track  # type: ignore[arg-type]
    except (FileNotFoundError, ValueError):
        return None
    canon = canonicalise(track)
    return (canon, track) if canon.gems else None


def read_generated(folder: Path, part: str) -> tuple[Track, float]:
    """The part of a generated song folder, in audio seconds, and its delay in ms."""
    r = (
        read_chart_vocals(folder)
        if part == "vocals"
        else read_chart_part(folder, part, raw_sustains=True)  # type: ignore[arg-type]
    )
    delay = r.delay_ms or 0.0
    return shift_track(r.track, delay / 1000), delay


def _count(track: Track | None) -> int:
    return 0 if track is None else len(track.notes) + len(track.hits)


def score_instrument(
    part: str,
    ref: tuple[CanonTrack, Track],
    pred: Track,
    rec: OffsetRecord,
    clock: float,
    beat_of,
) -> dict:
    """`{score, strum, vocals, n_dropped}` for one prediction source."""
    canon_ref, ref_track = ref
    if part == "vocals":
        canon = _vocal_canon(pred)
    else:
        canon = canonicalise(pred, side="prediction")
    if clock:
        canon = shift_clock(canon, clock)
    a = None if rec.a is None else rec.a - clock
    score = score_part(canon_ref, canon, a, beat_of=None if part == "vocals" else beat_of)
    if clock:
        score["offset_s"] = rec.a
    vocals, strum = None, None
    if score.get("scored"):
        if part == "vocals":
            # lane-less: only the onset, timing and offset cells mean anything
            for k in ("lane_correct", "lane_accuracy", "per_lane", "direction", "lane_stats", "chord"):
                score.pop(k, None)  # fmt: skip
            if rec.a is not None:
                vocals = score_vocals(ref_track, pred, offset_s=rec.a).to_dict()
            pr = _vocal_canon(pred, pitched_range=True)
            strum = strum_method(
                _vocal_canon(ref_track, pitched_range=True),
                shift_clock(pr, clock) if clock else pr,
            )
        else:
            strum = strum_method(canon_ref, canon)
    return {"score": score, "strum": strum, "vocals": vocals,
            "n_dropped": {"ref": canon_ref.dropped, "pred": canon.dropped}}  # fmt: skip


def style_distances(chart: Path, generated: Path) -> dict[str, float]:
    """S6b distance of the generated Expert track to the reference chart's, per instrument (no vocals)."""
    from t2.charts.chart_reader import read_chart_file
    from t2.charts.midi_notes import read_midi_chart
    from t2.data.chartio import parse_song_ini
    from t2.style.distance import chart_styles, track_distance

    def styles(folder: Path) -> dict:
        f = _chart_file(folder)
        ini = parse_song_ini(folder / "song.ini") if (folder / "song.ini").is_file() else {}
        read = read_midi_chart if f.suffix.lower() == ".mid" else read_chart_file
        return chart_styles(read(f, ini))

    ref, gen = styles(chart), styles(generated)
    return {
        p: track_distance(ref[(p, "expert")], gen[(p, "expert")]) if (p, "expert") in gen else 1.0
        for p in FRET_AND_DRUMS
        if (p, "expert") in ref
    }


def ac13_counts(generated: Path, scan_tools: Path | None) -> dict[str, dict]:
    """scan-chart errors, warnings and codes per instrument (folder-wide issues count for each), and whether
    star power was written."""
    from t2.charts import scan as scan_mod
    from t2.charts.midi_notes import read_midi_chart

    if scan_tools:
        scan_mod.TOOLS_DIR = scan_tools
    issues = scan_mod.scan_chart_folder(generated).issues
    chart = read_midi_chart(generated / "notes.mid")
    out = {}
    for p in PARTS:
        mine = [i for i in issues if i.instrument in (None, p)]
        track = next((t for t in chart.tracks if t.part == p), None)
        codes: dict[str, int] = {}
        for i in mine:
            if i.severity in ("error", "warning"):
                codes[i.code] = codes.get(i.code, 0) + 1
        out[p] = {
            "errors": sum(i.severity == "error" for i in mine),
            "warnings": sum(i.severity == "warning" for i in mine),
            "codes": codes,
            "sp_written": bool(track and any(s.kind == "star_power" for s in track.spans)),
        }
    return out


def add_chopt(ac13: dict[str, dict], mid: Path, parts: Sequence[str], exe: Path) -> None:
    """`ac13[part]["chopt"]` for each of `parts`: `run_chopt`'s result, or "no SP written" (CHOpt not called)."""
    got = run_chopt(mid, [p for p in parts if ac13[p]["sp_written"]], exe)
    for p in parts:
        ac13[p]["chopt"] = got.get(p, NO_SP)


def score_song(
    entry: dict,
    meta: dict,
    run_dir: Path,
    work: Path,
    cache: OffsetCache,
    *,
    scan_tools: Path | None,
    shuffle: str,
    sabotage: str | None,
    chopt: Path | None = None,
) -> dict:
    """Build, scan and score one song and arm. Returns the cached record (rows, sanity, readback, excluded)."""
    r15 = _script("r15_run.py")
    chart = Path(meta["chart"])
    analysis = run_dir / "analysis.json"
    res: dict = {"slug": entry["slug"], "arm": entry["arm"], "rows": [], "sanity": {},
                 "readback": [], "excluded": [], "mix_check": None, "delay_ms": 0.0}  # fmt: skip
    tag = f"{entry['arm']}/{entry['slug']}"
    parts = list(entry["parts"])
    if entry["arm"] == "summed":
        parts, dropped = r15.input_check(chart, parts)
        res["excluded"] = [f"{tag}/{p}: {why}" for p, why in dropped.items()]
    refs = {p: r for p in PARTS if (r := read_reference(chart, p))}
    res["excluded"] += [f"{tag}/{p}: no reference notes" for p in parts if p not in refs]
    parts = [p for p in parts if p in refs]
    if not parts:
        return res

    env = r15.envelope(run_dir)
    if entry["arm"] == "release":
        inputs = [Path(entry["audio"])]
        rec = OffsetRecord(**entry["offset_record"])
        clock = rec.a or 0.0
    else:
        from t2.bench.summed_mix import check_mix_clock

        inputs = r15.music_files(chart)
        mix = run_dir / "mix.flac"
        if not mix.exists():
            mix = r15.summed_mix(chart, work / "mix")
        res["mix_check"] = check_mix_clock(mix, inputs)
        # drums, guitar, bass as in R15, so its cached offsets are reused
        offs = {p: refs[p][0] for p in ("drums", "guitar", "bass") if p in refs} or {
            p: refs[p][0] for p in parts if p != "vocals"
        }
        rec = song_offset(chart, offs, mix, cache, "summed")
        clock = 0.0

    generated = work / "chart"
    build_chart_folder(run_dir, generated, scan_tools)
    ac13 = ac13_counts(generated, scan_tools)
    if chopt:
        add_chopt(ac13, generated / "notes.mid", parts, chopt)
    style = style_distances(chart, generated)
    beat_of = read_beat_fn(chart)

    preds: dict[tuple[str, str], Track | None] = {}
    for p in PARTS:
        preds["analysis", p] = load_pred_track(analysis, p)
        try:
            preds["chart", p], delay = read_generated(generated, p)
            res["delay_ms"] = delay or res["delay_ms"]
        except (FileNotFoundError, ValueError):
            preds["chart", p] = None
        if _count(preds["analysis", p]) and not _count(preds["chart", p]):
            res["readback"].append(f"{p}: analysis has notes, notes.mid has none")

    onsets = lambda p: [n.onset for n in (preds["analysis", p] or Track(part=p)).notes]
    dup = keys_dup_guitar(onsets("keys"), onsets("guitar"))
    sha = sha256_file(analysis)
    for p in parts:
        res["sanity"][p] = sanity_part(refs[p][0], shuffle, sabotage)
        for source in SOURCES:
            pred = preds[source, p] or Track(part=p)  # type: ignore[arg-type]
            if p == "keys" and dup:
                body = {"score": {"scored": False, "reason": "keys_dup_guitar"},
                        "strum": None, "vocals": None}  # fmt: skip
            else:
                body = score_instrument(p, refs[p], pred, rec, clock, beat_of)
            res["rows"].append(
                {
                    "song": entry["id"],
                    "instrument": p,
                    "arm": entry["arm"],
                    "source": source,
                    "tier": meta["tier"],
                    "leakage_tag": meta["leakage_tag"],
                    "artist_in_strum_train": meta["artist_in_strum_train"],
                    "audio_match": meta["audio_match"],
                    "in_envelope": env["in_envelope"],
                    "drum_rms": env["drum_rms"],
                    "gate": "screened",
                    "offset": {**rec.to_dict(), "clock_s": clock},
                    "style_distance": style.get(p) if source == "chart" else None,
                    "ac13": ac13[p] if source == "chart" else None,
                    "analysis_sha256": sha,
                    "inputs": [str(f) for f in inputs],
                    **body,
                }
            )
    return res


# ── cache ───────────────────────────────────────────────────────────────────────


def code_files() -> list[Path]:
    """The code and data files that decide what is built and scored."""
    files = [*sorted((ENGINE / "t2" / "charts").rglob("*.py")), ENGINE / "scripts" / "t17a_build.py"]
    files += [ENGINE / "t2" / "bench" / f"{n}.py" for n in
              ("charts_bench", "eval_v2", "eval_run", "canon", "a2_metrics", "onset_f1", "offsets")]  # fmt: skip
    style = ("distance.py", "features.py", "priors.py", "bins.py", "bins.yaml", "gameplay.py")
    files += [ENGINE / "t2" / "style" / n for n in style]
    return [*files, PRIORS]


def code_fingerprint() -> str:
    """Hash of `code_files`, so a changed builder or prior invalidates cached songs and a locked resume."""
    h = hashlib.sha256()
    for f in code_files():
        h.update(f.read_bytes())
    return h.hexdigest()


def cached_song(path: Path, key: str, make) -> dict:
    """The per-song result at `path` if it was made with `key`, else `make()`, written whole."""
    if path.is_file():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old.get("key") == key:
            return old
    res = {**make(), "key": key}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, default=str), encoding="utf-8")
    tmp.replace(path)
    return json.loads(path.read_text(encoding="utf-8"))


# ── tables ──────────────────────────────────────────────────────────────────────


def ac9_verdict(mean: float | None, lo: float | None, hi: float | None, published: float) -> dict:
    """T20a section 6."""
    if lo is None or hi is None:
        return {"verdict": "blocked (n<8)" if mean is not None else "-", "gap": None, "upper": None}
    if lo > published:
        v = "above"
    elif hi < published:
        v = "SHORTFALL"
    else:
        v = "parity"
    short = v == "SHORTFALL"
    return {
        "verdict": v,
        "gap": published - mean if short and mean is not None else None,
        "upper": published - hi if short else None,
    }


def _n_songs(rows: Sequence[dict], instrument: str) -> int:
    """Songs counting towards AC9's 10: scored and with an offset (T20a section 1)."""
    return len(
        {r["song"] for r in rows if r["instrument"] == instrument
         and r["score"].get("scored") and r["score"].get("onset")}
    )  # fmt: skip


def t2_ac9(chart_rows: list[dict], analysis_rows: list[dict]) -> list[dict]:
    def lines(rows):
        out = {}
        for r in rep.t2_strum(rows, STRUM_PUBLISHED):
            o = r["ours_strum_method"]
            r["verdict"] = ac9_verdict(r["pooled_f1"], o["lo"], o["hi"], r["strum_published"])
            if _n_songs(rows, r["instrument"]) < 10:
                r["verdict"] = {"verdict": "blocked (n<10)", "gap": None, "upper": None}
            out[r["instrument"], r["arm"], r["set"]] = r
        return out

    other = lines(analysis_rows)
    order = ("above", "parity", "SHORTFALL")
    out = []
    for key, r in lines(chart_rows).items():
        v = r["verdict"]["verdict"]
        av = other[key]["verdict"]["verdict"] if key in other else "-"
        head = r["ours_headline"]["mean"]
        notes = ["leakage screened by name, not proven"]
        if r["instrument"] in ("guitar", "bass"):
            notes.append("8 ms adapter chosen on this locked set (R32); not an untouched holdout")
        if v in order and av in order and order.index(v) > order.index(av):
            notes.append("writer loses AC9")
        below = head is not None and head < r["strum_published"]
        out.append(
            {
                **r,
                "analysis_verdict": av,
                "headline_below_published": "below on headline method (not the AC9 rule)"
                if below
                else "no",
                "note": "; ".join(notes),
            }
        )
    return out


def writer_delta(chart_rows: Sequence[dict], analysis_rows: Sequence[dict]) -> dict:
    """Paired F1(chart) - F1(analysis) at +-50 ms."""
    f1 = lambda r: rep._get(r, "score", "onset", "50", "f1")
    base = {r["song"]: f1(r) for r in analysis_rows}
    return st.bootstrap_mean(
        [f1(r) - base[r["song"]] for r in chart_rows
         if f1(r) is not None and base.get(r["song"]) is not None]
    )  # fmt: skip


def read_ceiling(path: Path = CEILING) -> dict:
    """S5 ceiling F1 +-50 per instrument, as text (never a pass threshold)."""
    data = json.loads(path.read_text(encoding="utf-8"))["instruments"]
    out = {}
    for p in PARTS:
        d = data.get(p)
        a = (d or {}).get("all") or {}
        cell = a.get("f1_50")
        if not cell:
            out[p] = "not measured" if p == "vocals" else "n/a (0 songs)"
            continue
        text = f"{cell['mean']:.2f} [{cell['lo']:.2f}, {cell['hi']:.2f}]"
        if not a.get("meets_ac_s9"):
            text += f" (n={a.get('n_songs')}, AC-S9 blocked)"
        copies = ((d.get("excluding_copies") or {}).get("f1_50") or {}).get("mean")
        out[p] = text + ("" if copies is None else f"; copies excl. {copies:.2f}")
    return out


def _t10_chopt(sel: Sequence[dict], errors: int) -> tuple[str, str]:
    """(CHOpt cell, AC13 cell) of one instrument and arm. Charts without star power are not CHOpt's to check."""
    scan_fail = "FAIL (scan-chart errors)"
    unmeasured = "scan-chart part measured; CHOpt part not measured"
    if not any("chopt" in c for c in sel):  # no CHOpt path configured
        return CHOPT_STATUS, scan_fail if errors else unmeasured
    got = [c["chopt"] for c in sel if c["chopt"] != NO_SP]
    n = len(got)
    if not n:
        return NO_SP, scan_fail if errors else "scan-chart part measured; no SP, so no CHOpt check"
    found = sum(g == "ok" for g in got)
    failed = sum(g.startswith("failed") for g in got)
    cell = f"found {found}, failed {failed}, not checked {n - found - failed} (of {n} with SP)"
    bad = f"CHOpt failed on {failed}/{n} charts with SP"
    if errors:
        return cell, f"{scan_fail[:-1]}; {bad})" if failed else scan_fail
    if failed:
        return cell, f"FAIL ({bad})"
    if found == n:
        return cell, f"PASS (scan-chart 0 errors; CHOpt exit 0 on {found}/{n} charts with SP)"
    why = next(g for g in got if g.startswith("not checked")).partition(": ")[2]
    return cell, f"{unmeasured} ({why})"


def t10_ac13(chart_rows: Sequence[dict]) -> list[dict]:
    out = []
    for p in PARTS:
        for arm in rep.ARMS:
            sel = [r["ac13"] for r in chart_rows
                   if r["instrument"] == p and r["arm"] == arm and r.get("ac13")]  # fmt: skip
            if not sel:
                continue
            codes: dict[str, int] = {}
            for c in sel:
                for k, v in c["codes"].items():
                    codes[k] = codes.get(k, 0) + v
            errors = sum(c["errors"] for c in sel)
            chopt, verdict = _t10_chopt(sel, errors)
            out.append(
                {
                    "instrument": p,
                    "arm": arm,
                    "charts": len(sel),
                    "errors": errors,
                    "warnings": sum(c["warnings"] for c in sel),
                    "top_codes": sorted(codes, key=codes.get, reverse=True)[:3],
                    "sp_written": f"{sum(c['sp_written'] for c in sel)}/{len(sel)}"
                    if any(c["sp_written"] for c in sel)
                    else "no SP written",
                    "chopt": chopt,
                    "ac13": verdict,
                }
            )
    return out


def blocked_arms(attempted: dict[str, int], failed: Sequence[dict]) -> dict[str, str]:
    """arm -> reason, for arms where more than 10% of the songs failed (R4's missing-offset threshold)."""
    out = {}
    for arm, n in attempted.items():
        k = sum(f["arm"] == arm for f in failed)
        if headline_blocked(n, k):
            out[arm] = f"blocked ({k}/{n} songs failed)"
    return out


def apply_failures(report: dict, failed: Sequence[dict], blocked: dict[str, str]) -> None:
    """List the failed songs; a blocked arm loses its headline and AC9 verdicts (the `per song` view mixes
    arms, so any blocked arm blocks it). AC13 is not established over charts that are missing."""
    report["failed_songs"] = list(failed)
    report["blocked_arms"] = dict(blocked)
    for r in [*report["T1"], *report["T1_envelope"]]:
        if r["arm"] in blocked:
            r["blocked"] = blocked[r["arm"]]
    report["T0"]["headline_blocked"] = sorted(
        {f"{r['instrument']}/{r['arm']}" for r in report["T1"] if r["blocked"]}
    )
    for r in report["T2"]:
        reason = blocked.get(r["arm"]) or (r["arm"] == "per song" and next(iter(blocked.values()), None))
        if reason:
            r["blocked"] = reason
            r["verdict"] = {"verdict": "blocked (songs failed)", "gap": None, "upper": None}
            r["headline_below_published"] = "blocked"
            r["note"] = r.get("note", "").replace("; writer loses AC9", "")
    for r in report["T10"]:
        n = sum(f["arm"] == r["arm"] and r["instrument"] in f["parts"] for f in failed)
        if n and not r["errors"] and not r["ac13"].startswith("FAIL"):
            r["ac13"] = f"not established: {n} failed song(s)"


def assemble(
    rows: list[dict],
    prov: dict,
    controls: list[dict],
    *,
    ceiling: dict,
    baseline: dict | None = None,
    locked: dict | None = None,
    failed: Sequence[dict] = (),
    blocked: dict[str, str] | None = None,
) -> dict:
    """R4's report on the chart source, with T20a's T1a, T2, writer delta and T10."""
    chart = [r for r in rows if r["source"] == "chart"]
    analysis = [r for r in rows if r["source"] == "analysis"]
    report = rep.build_report(
        chart, prov, controls, baseline=baseline, strum_published=STRUM_PUBLISHED, locked_run=locked
    )
    report["T1a"] = rep.t1_headline(analysis)
    for table, c_rows, a_rows in [(report["T1"], chart, analysis)] + [
        (
            [r for r in report["T1_envelope"] if r["envelope"] == env],
            [r for r in chart if bool(r["in_envelope"]) is (env == "in")],
            [r for r in analysis if bool(r["in_envelope"]) is (env == "in")],
        )
        for env in ("in", "out")
    ]:
        for line in table:
            pick = lambda rs, ln=line: [
                r for r in rs if r["instrument"] == ln["instrument"] and r["arm"] == ln["arm"]
            ]
            mine = pick(c_rows)
            line["ceiling"] = ceiling[line["instrument"]]
            line["style_distance"] = st.bootstrap_mean([r["style_distance"] for r in mine])
            line["writer_delta"] = writer_delta(mine, pick(a_rows))
            if _n_songs(chart, line["instrument"]) < 10:
                line["ac9_cell"] = "blocked (n<10)"
    report["T2"] = t2_ac9(chart, analysis)
    report["T8"] = rows
    report["baseline"] = (
        "no accepted baseline; T7 compares with cp2-r15-charts-locked-2, for information only"
        if baseline
        else "no accepted baseline"
    )
    report["T10"] = t10_ac13(chart)
    apply_failures(report, failed, blocked or {})
    return report


def render(report: dict) -> str:
    """R4's markdown with T1, T1a, T2 and T10 as T20a section 10 lays them out."""
    fmt, table = rep.fmt, rep._table
    sections = rep.render_markdown({**report, "T1_envelope": [], "T2": []}).split("\n## ")
    keep = [s for s in sections if not s.startswith(("T1 ", "T2 "))]
    h = report["header"]
    head = ["Instrument", "Arm", "Songs in/out", "F1 +-50", "P +-50", "R +-50", "F1 +-25", "F1 +-100",
            "Lane F1 +-50", "Median abs e ms", "Bias ms"]  # fmt: skip

    def base(r):
        return [r["instrument"], r["arm"], f"{r['songs_in_env']}/{r['songs_out_env']}",
                "BLOCKED" if r["blocked"] else fmt(r["onset_f1_50"]), fmt(r["p_50"]), fmt(r["r_50"]),
                fmt(r["f1_25"]), fmt(r["f1_100"]), fmt(r["lane_f1_50"]), fmt(r["median_abs_ms"], 1),
                fmt(r["bias_ms"], 1)]  # fmt: skip

    def extra(r):
        gate = r["gate"] + (f"; AC9 {r['ac9_cell']}" if r.get("ac9_cell") else "")
        return [r["ceiling"], fmt(r["style_distance"]), fmt(r["writer_delta"]), r["no_offset"], gate]

    tail = ["Ceiling F1 +-50 (copies excl.)", "Style dist", "Writer delta F1 +-50", "No offset", "Gate"]
    t1 = ["T1 Headline (chart source)", table(head + tail, [base(r) + extra(r) for r in report["T1"]])]
    for env in ("in", "out"):
        sel = [base(r) + extra(r) for r in report["T1_envelope"] if r["envelope"] == env]
        t1 += [f"\n### {env}-envelope", table(head + tail, sel) if sel
               else f"{env}-of-envelope: 0 songs, not measured"]  # fmt: skip
    t1a = ["T1a Analysis source", table(head + ["No offset", "Gate"],
           [base(r) + [r["no_offset"], r["gate"]] for r in report["T1a"]])]  # fmt: skip

    def ours(r):
        o = r["ours_strum_method"]
        if r["pooled_f1"] is None:
            return "-"
        return f"{r['pooled_f1']:.3f} [{rep._f(o['lo'], 3)}, {rep._f(o['hi'], 3)}]"

    t2 = ["T2 STRUM comparison (AC9)", table(
        ["Instrument", "View / arm", "Set", "n (holdout/unknown)", "Ours, STRUM method (pooled, +-100, searched)",
         "STRUM published", "Verdict", "Gap to mean / upper", "Ours, headline (+-50, independent)",
         "Headline below published?", "Analysis-source verdict", "Note"],
        [[r["instrument"], r["arm"], r["set"], f"{r['n']} ({r['n_holdout']}/{r['n_unknown']})", ours(r),
          rep._f(r["strum_published"], 3), r["verdict"]["verdict"],
          f"{rep._f(r['verdict']['gap'], 3)} / {rep._f(r['verdict']['upper'], 3)}",
          "BLOCKED" if r.get("blocked") else fmt(r["ours_headline"]),
          r["headline_below_published"], r["analysis_verdict"], r["note"]] for r in report["T2"]]),
        "\nKeys: no published figure.\n", report["footnotes"]["strum"]]  # fmt: skip
    t10 = ["T10 AC13", table(
        ["Instrument", "Arm", "Charts", "scan-chart errors", "scan-chart warnings", "Top codes", "SP written",
         "CHOpt path found", "AC13"],
        [[r["instrument"], r["arm"], r["charts"], r["errors"], r["warnings"], ", ".join(r["top_codes"]) or "-",
          r["sp_written"], r["chopt"], r["ac13"]] for r in report["T10"]])]  # fmt: skip
    values = h.get("value_files", {}).items()
    info = [
        f"schema {h.get('report_schema')}, t20a_commit {(h.get('t20a_commit') or '')[:10]}",
        f"sources {', '.join(SOURCES)}, CHOpt {h.get('chopt', CHOPT_STATUS)}",
        *[f"{k}: {v['path']} sha256 {v['sha256']}" for k, v in values],
        f"song.ini delays other than 0 ms: {h.get('delays') or 'none'}",
        f"excluded: {h.get('excluded') or 'none'}",
        report["baseline"],
        f"arms with a blocked headline: {report.get('blocked_arms') or 'none'}",
        f"failed songs: {len(report.get('failed_songs', ()))}",
    ]
    join = lambda block: block[0] + "\n\n" + "\n".join(block[1:]) + "\n"
    body = [keep[1], "\n".join(info) + "\n", join(t1), join(t1a), join(t2), *keep[2:], join(t10)]
    if report.get("failed_songs"):
        cell = lambda text: " ".join(str(text).split()).replace("|", "/")
        body.append(join(["Failed songs", table(["Arm", "Song", "Parts", "Reason"],
            [[f["arm"], cell(f["slug"]), ",".join(f["parts"]), cell(f["reason"])]
             for f in report["failed_songs"]])]))  # fmt: skip
    return keep[0] + "\n## " + "\n## ".join(body)


def write_report(report: dict, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    js = json.dumps(report, indent=1, default=str)
    (out / "report.md").write_text(render(report), encoding="utf-8")
    (out / "report.json").write_text(js, encoding="utf-8")
    sha = hashlib.sha256(js.encode()).hexdigest()
    (out / "report-sha256.txt").write_text(sha + "\n", encoding="utf-8")
    return {"md": str(out / "report.md"), "sha256": sha}


# ── score ───────────────────────────────────────────────────────────────────────


def baseline_from_r15(path: Path) -> dict | None:
    """T7's baseline when none is accepted: the per-song results of cp2-r15-charts-locked-2, release row where
    a song has one."""
    if not path.is_file():
        return None
    rows = json.loads(path.read_text(encoding="utf-8"))["T8"]
    rows = sorted(rows, key=lambda r: r["arm"] != "summed")  # release written last, so it wins
    return {"scores": rep.baseline_scores(rows)}


def score(plan: dict, out: Path, offsets: Path, reuse: dict[str, Path], *, log_path: Path,
          scan_tools: Path | None = None, shuffle: str = "uniform", sabotage: str | None = None,
          mutation_suite: bool = True, chopt: Path | None = None) -> int:  # fmt: skip
    locked = None
    if plan["set"] == "locked":
        log = rep.LockedRunLog(log_path)
        if not any(e.get("run_id") == RUN_ID for e in log.entries()):
            raise Refused("no locked-run line: `run` or `all` writes it before the first song")
        locked = locked_start(plan, log, out)
    # no earlier result may stand beside this one (a locked run with a report never gets here)
    for name in ("refused.json", "report/report.md", "report/report.json", "report/report-sha256.txt"):
        (out / name).unlink(missing_ok=True)
    index = song_index({e["id"] for e in plan["entries"]})
    cache, code = OffsetCache(offsets), code_fingerprint()
    chopt_file = {"path": str(chopt), "sha256": sha256_file(chopt)} if chopt else None
    songs, excluded, failed, analyses = [], [], [], []
    attempted: dict[str, int] = {}
    r15 = _script("r15_run.py")

    def fail(e: dict, reason: str) -> None:
        failed.append({"song": e["id"], "slug": e["slug"], "arm": e["arm"], "parts": e["parts"],
                       "reason": reason})  # fmt: skip
        print(f"FAILED {e['arm']}/{e['slug']}: {reason}", flush=True)

    for e in plan["entries"]:
        meta, run_dir = index[e["id"]], find_run_dir(e, out, reuse)
        tag = f"{e['arm']}/{e['slug']}"
        if meta["audio_match"] != "pass":
            excluded.append(f"{tag}: audio match {meta['audio_match']}")
            continue
        attempted[e["arm"]] = attempted.get(e["arm"], 0) + 1
        work = out / "work" / e["arm"] / e["slug"]
        try:
            if not r15.finished(run_dir, e["parts"]):
                fail(e, f"detectors not finished in {run_dir}")
                continue
            key = hashlib.sha256(json.dumps(
                [e, meta, str(run_dir), sha256_file(run_dir / "analysis.json"),
                 sha256_file(_chart_file(Path(meta["chart"]))), code, shuffle, sabotage, str(offsets),
                 chopt_file],
                sort_keys=True).encode()).hexdigest()  # fmt: skip
            res = cached_song(
                out / "songs" / e["arm"] / f"{e['slug']}.json",
                key,
                lambda e=e, meta=meta, run_dir=run_dir, work=work: score_song(
                    e, meta, run_dir, work, cache,
                    scan_tools=scan_tools, shuffle=shuffle, sabotage=sabotage, chopt=chopt,
                ),
            )  # fmt: skip
            analysis = json.loads((run_dir / "analysis.json").read_text(encoding="utf-8"))
        except Exception as err:  # noqa: BLE001 - listed in the report; one song must not block it
            fail(e, f"{type(err).__name__}: {err}")
            continue
        songs.append(res)
        excluded += res["excluded"]
        analyses.append(analysis)
        print(f"scored {tag}", flush=True)

    rows = [r for s in songs for r in s["rows"]]
    mix_checks = [s["mix_check"] for s in songs if s["mix_check"]]
    controls = sanity_controls(
        songs, rep.run_controls(mix_checks, rep.run_mutation_suite() if mutation_suite else None)
    )
    ceiling = read_ceiling()
    style_py = ENGINE / "t2" / "style" / "distance.py"
    prov = rep.provenance(
        set_name=plan["set"],
        manifest_sha256=plan["manifest_sha256"],
        arms=sorted({r["arm"] for r in rows}),
        cache={"analysis": "read from cache", "offsets": str(offsets)},
        extra={
            "report_schema": SCHEMA,
            "t20a_commit": rep._git(["log", "-1", "--format=%H", "--", "tasks/findings/T20a.md"], REPO),
            "manifests": plan["manifests"],
            "excluded": excluded,
            "sources": list(SOURCES),
            "chopt": "run; ok means exit 0" if chopt else CHOPT_STATUS,
            "shuffle": shuffle,
            "value_files": {
                k: {"path": str(p), "sha256": sha256_file(p)}
                for k, p in (("ceiling", CEILING), ("style", style_py), ("priors", PRIORS))
            }
            | ({"chopt": chopt_file} if chopt_file else {}),
            "delays": {f"{s['arm']}/{s['slug']}": s["delay_ms"] for s in songs if s["delay_ms"]},
            **(r15.model_provenance(analyses) if analyses else {}),
        },
    )
    if prov["missing_provenance"]:
        controls.append(_check("provenance complete", "no missing field",
                               ", ".join(prov["missing_provenance"]), False))  # fmt: skip
    bad = [c for c in controls if not c["pass"]]
    if bad or not rows:
        (out / "refused.json").write_text(
            json.dumps({"failed": bad, "controls": controls, "failed_songs": failed}, indent=1),
            encoding="utf-8",
        )
        for c in bad:
            print(f"SANITY FAILED {c['check']}: expected {c['expected']}, got {c['got']}")
        print(f"NO REPORT WRITTEN ({'sanity check failed' if bad else 'no rows'})")
        return 2
    baseline = baseline_from_r15(PRIOR_OUT / "report" / "report.json") if locked else None
    report = assemble(
        rows, prov, controls, ceiling=ceiling, baseline=baseline, locked=locked,
        failed=failed, blocked=blocked_arms(attempted, failed),
    )  # fmt: skip
    paths = write_report(report, out / "report")
    print(f"report: {paths['md']} sha256={paths['sha256']} rows={len(rows)} excluded={excluded}")
    return 0


# ── CLI ─────────────────────────────────────────────────────────────────────────


def run_cli(a: argparse.Namespace) -> int:
    try:
        return _run(a)
    except Refused as err:
        print(f"REFUSED: {err}")
        return 2


def _run(a: argparse.Namespace, log_path: Path | None = None) -> int:
    """`log_path` is for tests only: the CLI cannot move the locked-run log."""
    locked = a.set == "locked"
    check_options(a)
    reuse = {}
    for item in a.reuse or []:
        key, _, path = item.partition("=")
        reuse[key if ":" in key else f"{key}:summed"] = Path(path)
    plan = build_plan(
        a.set,
        a.sets,
        ROWS if locked else a.release_rows,
        a.only or (),
        a.limit,
        a.parts.split(",") if a.parts else None,
    )
    if not locked:
        refuse_locked_songs([e["id"] for e in plan["entries"]])
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(json.dumps(plan, indent=1, ensure_ascii=False), encoding="utf-8")
    if a.phase == "plan":
        arms = [e["arm"] for e in plan["entries"]]
        print(f"{arms.count('summed')} summed, {arms.count('release')} release -> {out / 'plan.json'}")
        for e in plan["entries"] if not locked else []:
            print(f"  {e['arm']} {e['slug']} {','.join(e['parts'])}")
        return 0
    log_path = log_path or config.data_root() / "bench" / "locked-runs.jsonl"
    failed = []
    if a.phase in ("run", "all"):
        if locked:
            locked_start(plan, rep.LockedRunLog(log_path), out)
        failed = run_detectors(plan, out, reuse)
        for f in failed:
            print("FAILED", f, flush=True)
        if a.phase == "run":
            return 1 if failed else 0
    scan_tools = a.scan_tools
    if scan_tools is None and not (REPO / "tools" / "scan" / "node_modules").is_dir():
        scan_tools = MAIN_SCAN_TOOLS
    return score(
        plan,
        out,
        a.offsets or config.data_root() / "bench" / "offsets.jsonl",
        reuse,
        log_path=log_path,
        scan_tools=scan_tools,
        shuffle=a.shuffle,
        sabotage=a.sabotage,
        mutation_suite=not a.skip_mutation_suite,
        chopt=a.chopt.resolve() if a.chopt else None,  # a bare name would be looked up on PATH
    )


def register(sub: argparse._SubParsersAction) -> None:
    """Add `t2 bench charts`."""
    bench = sub.choices.get("bench") or sub.add_parser("bench", help="benchmarks")
    bs = getattr(bench, "_t2_sub", None)
    if bs is None:
        bs = bench.add_subparsers(dest="bench_command", required=True)
        bench._t2_sub = bs
    p = bs.add_parser("charts", help="T20a chart bench: generated charts against the reference charts")
    p.add_argument("phase", choices=["plan", "run", "score", "all"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--set", choices=["dev", "locked"], default="dev")
    p.add_argument("--sets", type=Path, default=SETS)
    p.add_argument("--only", action="append", help="dev: a song slug (repeatable)")
    p.add_argument("--limit", type=int, default=3, help="dev: shared dev songs without --only")
    p.add_argument("--parts", help="dev: score these parts whatever the manifests say")
    p.add_argument("--reuse", action="append", help="dev: slug[:arm]=<finished t2 run folder>")
    p.add_argument("--release-rows", type=Path, help="dev: R14b-style rows for a release arm")
    p.add_argument("--offsets", type=Path)
    p.add_argument("--scan-tools", type=Path, help="tools/scan with node_modules")
    p.add_argument("--chopt", type=Path, default=os.environ.get("T2_CHOPT") or None,
                   help="CHOpt command line, not shipped (default: T2_CHOPT)")  # fmt: skip
    p.add_argument("--shuffle", choices=SHUFFLES, default="uniform", help="dev: T20a check 3 variant")
    p.add_argument("--sabotage", choices=["self", "shift", "shuffle"], help="dev: break a check")
    p.add_argument("--skip-mutation-suite", action="store_true")
    p.set_defaults(func=run_cli)
