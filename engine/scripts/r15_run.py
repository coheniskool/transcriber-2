"""R15: headline drums/guitar/bass run on R13's locked sets, summed-stems and real-release arms (eval-v2, R4).

    plan    the songs, arms and parts from the manifests (CPU, writes <out>/plan.json)
    run     log the locked run, then `t2 run` per song and arm (GPU, through nightq). Resumable: a song whose
            analysis.json has finished drums, guitar and bass is skipped; `t2 run` keeps its own stage cache.
    score   one eval-v2 report over both arms from the cached outputs (CPU) -> <out>/report/report.{md,json}

The summed arm is the sum of every music file of the chart folder; the release arm is R14b's upload with its
registered offset (the manifests' `release_ids`). Charts are read from M: and never written. All locked charts are
`screened`, none `verified` (R13 section 9).

This is now the one rerun of that run after the R32 guitar/bass latency fix (`cp2-r15-charts-locked-2`, approved
by Aaron 2026-12-12), into `r15b`; the first run stays in `r15`. Every stage is run by `t2 run` again except
where its own content-addressed cache hits (separation: same audio, same model). The summed `mix.flac` is the
first run's file, hardlinked, so the audio is identical. `--set dev --only <slug>` is the smoke test: dev manifests, no
locked log, and a release row for any song that has one in `--release-rows`.

Usage (cwd = engine/):  PYTHONPATH=. .venv/Scripts/python.exe scripts/r15_run.py plan|run|score
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from t2 import config
from t2.bench import eval_report as rep
from t2.bench import sets
from t2.bench.offsets import sha256_file

ENGINE = Path(__file__).resolve().parents[1]
OUT = Path(r"F:\transcriber-2\out\r15b")
PRIOR_OUT = Path(r"F:\transcriber-2\out\r15")  # run 1: read only, for its summed mixes
SETS = Path(r"F:\transcriber-2\sets\r13")
ROWS = Path(r"F:\transcriber-2\out\r14b-redraw\rows")
PARTS = ("drums", "guitar", "bass")
AUDIO_EXT = {".ogg", ".opus", ".flac", ".wav", ".mp3", ".m4a"}
NON_MUSIC = {"crowd", "preview", "album", "album_alt", "video"}
STRUM_PUBLISHED = {"drums": 0.838, "guitar": 0.651, "bass": 0.694}  # SPEC AC9
RUN_ID = "cp2-r15-charts-locked-2"
RERUN_OF = "cp2-r15-charts-locked-1"
RERUN_REASON = (
    "Approved by Aaron 2026-12-12: one rerun after the R32 latency fix (STRUM's +25 ms guitar/bass onset latency "
    "replaced by 8 ms; drums unchanged). The first run was valid, so this is not R4 6.2's invalid-run repeat."
)
PURPOSE = (
    "Checkpoint 2 headline, R15 rerun after the R32 guitar/bass latency fix: drums, guitar and bass on R13's "
    "locked sets, summed and release arms"
)
DECISION_RULE = (
    "This is a rerun of cp2-r15-charts-locked-1 after the R32 latency fix; prior locked runs on this set = 1. The "
    "rule is the first run's, unchanged, and both runs are reported. The 8 ms was chosen from the first run's "
    "locked-set timing errors (R32), so these guitar and bass numbers are not an untouched holdout: they measure "
    "the fix and are not an unbiased estimate. No further tuning or rerun follows from them. "
    "Headline: onset F1 at +-50 ms, independent offset, mean over songs with a bootstrap 95% interval, per "
    "instrument and arm. AC9: per instrument STRUM's published F1 (drums 0.838, guitar 0.651, bass 0.694) is at "
    "or below the upper end of the 95% interval of our pooled STRUM-method F1 (+-100 ms, searched offset) over "
    "in-envelope, leakage-screened locked songs, each song once (its release row where it has one, else summed; "
    "the T2 'per song' lines); per-arm lines are reported beside it. A shortfall is reported, not hidden. An arm's "
    "headline is blocked if more than 10% of its songs have no offset; a failed control makes the run invalid. "
    "No baseline exists for these sets, so there is no regression gate."
)  # fmt: skip


def music_files(folder: Path) -> list[Path]:
    """Every music file of a chart folder (stems plus `song.*`; crowd and preview are not music)."""
    return [
        f
        for f in sorted(folder.iterdir())
        if f.suffix.lower() in AUDIO_EXT and f.stem.lower() not in NON_MUSIC
    ]


def build_plan(set_name: str, sets_dir: Path, rows_dir: Path, only: str | None = None) -> dict:
    """Songs (one entry per song and arm, with the parts to score) from the hash-checked manifests."""
    manifests = {p: sets.load_manifest(sets_dir / f"{p}-{set_name}.json") for p in PARTS}
    releases = {}
    for f in sorted(rows_dir.glob("*.json")):
        row = json.loads(f.read_text(encoding="utf-8"))
        if row.get("passed"):
            releases[f"Songs/{Path(row['chart_dir']).name}"] = row
    entries = []
    ids = sorted({i for m in manifests.values() for i in m["ids"]})
    for song in ids:
        if only and sets.slug(song) != only:
            continue
        parts = [p for p in PARTS if song in manifests[p]["ids"]]
        entries.append({"id": song, "slug": sets.slug(song), "arm": "summed", "parts": parts})
        if set_name == "locked":
            rel = [p for p in parts if song in manifests[p].get("release_ids", [])]
            if rel and song not in releases:
                raise ValueError(f"{song}: a release id with no passing R14b row in {rows_dir}")
        else:
            rel = parts if song in releases else []
        if rel:
            row = releases[song]
            entries.append({"id": song, "slug": sets.slug(song), "arm": "release", "parts": rel,
                            "audio": row["audio"], "audio_sha256": row["audio_sha256"],
                            "offset_record": row["offset"]})  # fmt: skip
    if len({(e["slug"], e["arm"]) for e in entries}) != len(entries):
        raise ValueError("two songs share a slug")
    shas = {p: m["sha256"] for p, m in manifests.items()}
    combined = hashlib.sha256(json.dumps(shas, sort_keys=True).encode()).hexdigest()
    return {"set": set_name, "manifests": shas, "manifest_sha256": combined, "entries": entries}


def chart_folders(ids) -> dict[str, dict]:
    """id -> {chart, tier, leakage_tag, artist_in_strum_train} from the library index and R8's tags."""
    import pandas as pd

    d = pd.read_parquet(config.datasets_dir() / "ch-index.parquet").set_index("id")
    leak = pd.read_csv(config.datasets_dir() / "strum-leakage.csv").set_index("id")
    out = {}
    for i in ids:
        known = i in leak.index
        out[i] = {
            "chart": str(d.loc[i, "path"]),
            "tier": int(d.loc[i, "tier"]),
            "leakage_tag": str(leak.loc[i, "tag"]) if known else "unknown",
            "artist_in_strum_train": bool(leak.loc[i, "artist_in_strum_train"]) if known else None,
        }
    return out


def finished(run_dir: Path, parts=PARTS) -> bool:
    """analysis.json exists and none of the scored detectors failed or is still pending."""
    p = run_dir / "analysis.json"
    if not p.is_file():
        return False
    found = json.loads(p.read_text(encoding="utf-8"))["parts"]
    return all(found.get(x, {}).get("status") not in (None, "failed", "pending") for x in parts)


def t2_run(audio: Path, dst: Path) -> int:
    cmd = [sys.executable, "-m", "t2.cli", "run", str(audio), "--out", str(dst)]
    print("RUN", " ".join(cmd), flush=True)
    env = {**os.environ, "PYTHONPATH": str(ENGINE)}
    return subprocess.run(cmd, cwd=ENGINE, env=env, check=False).returncode


def summed_mix(chart: Path, dst: Path) -> Path:
    """`<dst>/mix.flac`, written whole or not at all so an interrupted job cannot leave half a mix."""
    from t2.bench.summed_mix import build_summed_mix

    mix = dst / "mix.flac"
    if not mix.exists():
        tmp = dst / "tmp" / "mix.flac"
        build_summed_mix(music_files(chart), tmp)
        tmp.replace(mix)
        tmp.parent.rmdir()
    return mix


def reuse_mix(prior: Path, dst: Path) -> None:
    """Hardlink the first run's summed mix into `dst`, if it has one, so both runs hear the same bytes."""
    from t2.pipeline import link_or_copy

    old = prior / "mix.flac"  # written whole or not at all (`summed_mix`)
    if old.is_file() and not (dst / "mix.flac").exists():
        link_or_copy(old, dst / "mix.flac")


def locked_entry(plan: dict, log: rep.LockedRunLog) -> dict:
    """The run's line in the locked-run log, written before the first detector runs; a resume reuses it."""
    for e in log.entries():
        if e.get("run_id") == RUN_ID:
            if e["manifest_sha256"] != plan["manifest_sha256"]:
                raise ValueError("the logged locked run used other manifests")
            return e
    first = next((e for e in log.entries() if e.get("run_id") == RERUN_OF), None)
    if first is None or first["manifest_sha256"] != plan["manifest_sha256"]:
        raise ValueError(f"{RERUN_OF} is not in {log.path} with these manifests: nothing to rerun")
    root = rep.repo_root()
    return log.start({
        "run_id": RUN_ID, "purpose": PURPOSE, "decision_rule": DECISION_RULE, "written_before_run": True,
        "milestone": "CP2", "benchmark": "charts", "manifest_sha256": plan["manifest_sha256"],
        "manifests": plan["manifests"], "arms": sorted({e["arm"] for e in plan["entries"]}),
        "instruments": list(PARTS),
        "n_songs": {p: len({e["id"] for e in plan["entries"] if p in e["parts"]}) for p in PARTS},
        "rerun_of": RERUN_OF, "rerun_reason": RERUN_REASON,
        "protocol_commit": rep._git(["log", "-1", "--format=%H", "--", "tasks/findings/R4.md"], root),
        "commit": rep._git(["rev-parse", "HEAD"], root), "branch": rep._git(["rev-parse", "--abbrev-ref", "HEAD"], root),
        "dirty": bool(rep._git(["status", "--porcelain", "--untracked-files=no", "--", "engine", "vendor"], root)),
        "operator": "nightq",
    })  # fmt: skip


def run(plan: dict, out: Path, log_path: Path) -> int:
    if plan["set"] == "locked":
        locked_entry(plan, rep.LockedRunLog(log_path))
    charts = chart_folders({e["id"] for e in plan["entries"]})
    failed = []
    for n, e in enumerate(plan["entries"], 1):
        dst = out / e["arm"] / e["slug"]
        tag = f"[{n}/{len(plan['entries'])}] {e['arm']} {e['slug']}"
        if finished(dst):
            print(f"{tag}: done already", flush=True)
            continue
        try:
            dst.mkdir(parents=True, exist_ok=True)
            if e["arm"] == "summed":
                if plan["set"] == "locked":
                    reuse_mix(PRIOR_OUT / e["arm"] / e["slug"], dst)
                audio = summed_mix(Path(charts[e["id"]]["chart"]), dst)
            else:
                audio = Path(e["audio"])
                if sha256_file(audio) != e["audio_sha256"]:
                    raise ValueError(
                        f"{audio} is not the file the registered offset was measured on"
                    )
            rc = t2_run(audio, dst)
        except Exception as err:  # noqa: BLE001 - one song must not cost the rest of the night
            rc = f"{type(err).__name__}: {err}"
        if not finished(dst):
            failed.append(f"{tag} rc={rc}")
        print(f"== {tag} rc={rc}", flush=True)
    for f in failed:
        print("FAILED", f, flush=True)
    return 1 if failed else 0


def envelope(run_dir: Path) -> dict:
    """STRUM's screen on the `htdemucs_6s` drum stem of the audio the pipeline received (SPEC AC9)."""
    from t2.ingest.guard import drum_envelope
    from t2.separate import cache
    from t2.separate.registry import get_spec

    spec = get_spec("htdemucs_6s")
    source = next(run_dir.glob("source.*"))
    folder = cache.stems_dir(cache.audio_sha256(source), spec, spec.resolve_settings(None))
    return drum_envelope(cache.stem_file(folder, "drums"))


def input_check(chart: Path, parts) -> tuple[list[str], dict[str, str]]:
    """R1 rule: a part whose own chart stem files are all silent is not scored. A part with no stem of its own
    is inside `song.*`, which the summed mix holds."""
    from t2.ingest import stems_folder
    from t2.ingest.guard import is_silent

    supplied = stems_folder.scan(chart)[0]
    keep, dropped = [], {}
    for p in parts:
        if p in supplied and all(is_silent([f]) for f in supplied[p].files):
            dropped[p] = "every stem file of this part is silent"
        else:
            keep.append(p)
    return keep, dropped


def model_provenance(analyses: list[dict]) -> dict:
    """Separation models and STRUM checkpoints (with sha256) named by the analysis files."""
    paths: set[str] = set()
    models: set[str] = set()

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k == "checkpoints" and isinstance(v, dict):
                    paths.update(s for s in v.values() if isinstance(s, str))
                else:
                    walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    for a in analyses:
        walk(a.get("parts", {}))
        for s in a.get("stems", {}).values():
            if isinstance(s, dict) and (s.get("value") or {}).get("model"):
                models.add(s["value"]["model"])
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True, check=False).stdout.strip()  # fmt: skip
    return {
        "separation_models": sorted(models),
        # every STRUM weight file with its sha256 (the drum adapter names its models, not their paths)
        "strum_manifest": json.loads((config.models_dir() / "strum" / "manifest.json").read_text())[
            "files"
        ],
        "checkpoints": {p: sha256_file(Path(p)) for p in sorted(paths) if Path(p).is_file()},
        "gpu": gpu,
    }


def score(plan: dict, out: Path, log_path: Path, offsets: Path, *, allow_failed: bool = False,
          mutation_suite: bool = True) -> int:  # fmt: skip
    from t2.bench.eval_run import score_pair
    from t2.bench.offsets import OffsetCache
    from t2.bench.summed_mix import check_mix_clock

    todo = [e for e in plan["entries"] if not finished(out / e["arm"] / e["slug"])]
    if todo and not allow_failed:
        print("NOT SCORED, unfinished: " + ", ".join(f"{e['arm']}/{e['slug']}" for e in todo))
        return 1
    locked = None
    if plan["set"] == "locked":
        log = rep.LockedRunLog(log_path)
        locked = next((e for e in log.entries() if e.get("run_id") == RUN_ID), None)
        if locked is None:
            print("NOT SCORED: no locked-run line; `run` writes it before the first detector")
            return 1
    charts = chart_folders({e["id"] for e in plan["entries"]})
    cache = OffsetCache(offsets)
    rows, mix_checks, analyses, excluded = [], [], [], []
    for e in plan["entries"]:
        run_dir = out / e["arm"] / e["slug"]
        if not (run_dir / "analysis.json").is_file():
            excluded.append(f"{e['arm']}/{e['slug']}: no analysis.json")
            continue
        meta = charts[e["id"]]
        chart = Path(meta["chart"])
        parts, dropped = (
            input_check(chart, e["parts"]) if e["arm"] == "summed" else (e["parts"], {})
        )
        excluded += [f"{e['arm']}/{e['slug']}/{p}: {why}" for p, why in dropped.items()]
        if not parts:
            continue
        env = envelope(run_dir)
        inputs = [Path(e["audio"])] if e["arm"] == "release" else music_files(chart)
        pair = {"id": e["id"], "analysis": str(run_dir / "analysis.json"), "parts": parts,
                "in_envelope": env["in_envelope"], **meta}  # fmt: skip
        if e["arm"] == "release":
            pair["offset_record"] = e["offset_record"]
        else:
            pair["mix"] = str(run_dir / "mix.flac")
            mix_checks.append(check_mix_clock(Path(pair["mix"]), inputs))
        extra = {"gate": "screened", "drum_rms": env["drum_rms"],
                 "inputs": {str(f): sha256_file(f) for f in inputs}}  # fmt: skip
        rows += [{**r, **extra} for r in score_pair(pair, arm=e["arm"], cache=cache)]
        analyses.append(json.loads((run_dir / "analysis.json").read_text(encoding="utf-8")))
        print(f"scored {e['arm']} {e['slug']}", flush=True)
    controls = rep.run_controls(mix_checks, rep.run_mutation_suite() if mutation_suite else None)
    prov = rep.provenance(
        set_name=plan["set"],
        manifest_sha256=plan["manifest_sha256"],
        arms=sorted({r["arm"] for r in rows}),
        cache={"analysis": "read from cache", "offsets": str(offsets)},
        extra={"manifests": plan["manifests"], "excluded": excluded, **model_provenance(analyses)},
    )
    report = rep.build_report(
        rows, prov, controls, strum_published=STRUM_PUBLISHED, locked_run=locked
    )
    paths = rep.write_report(report, out / "report")
    (out / "report" / "report-sha256.txt").write_text(paths["sha256"] + "\n", encoding="utf-8")
    print(
        f"report: {paths['md']} valid={report['T0']['valid']} rows={len(rows)} excluded={excluded}"
    )
    return 0 if report["T0"]["valid"] else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("cmd", choices=["plan", "run", "score"])
    ap.add_argument("--set", choices=["dev", "locked"], default="locked")
    ap.add_argument("--only", default=None, help="one song slug (dev smoke test only)")
    ap.add_argument("--out", type=Path, default=None, help=f"default {OUT} (locked)")
    ap.add_argument("--sets", type=Path, default=SETS)
    ap.add_argument("--release-rows", type=Path, default=None, help=f"default {ROWS} (locked)")
    ap.add_argument(
        "--locked-log", type=Path, default=None, help="default <T2_DATA>/bench/locked-runs.jsonl"
    )
    ap.add_argument(
        "--offsets", type=Path, default=None, help="default <T2_DATA>/bench/offsets.jsonl"
    )
    ap.add_argument("--allow-failed", action="store_true",
                    help="score although a detector failed (its part counts as no notes)")  # fmt: skip
    ap.add_argument("--skip-mutation-suite", action="store_true")
    a = ap.parse_args(argv)
    if a.set == "locked" and (a.only or a.release_rows):
        ap.error(
            "--only and --release-rows are for the dev smoke test; the locked run takes every song"
        )
    if a.set == "dev" and a.out is None:
        ap.error("--set dev needs --out, so it cannot land in the locked run's folder")
    out = a.out or OUT
    if out.resolve() == PRIOR_OUT.resolve():
        ap.error(f"{PRIOR_OUT} holds the first locked run; this run writes elsewhere")
    rows_dir = a.release_rows or (ROWS if a.set == "locked" else out / "no-release-rows")
    log_path = a.locked_log or config.data_root() / "bench" / "locked-runs.jsonl"
    plan = build_plan(a.set, a.sets, rows_dir, a.only)
    out.mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(json.dumps(plan, indent=1, ensure_ascii=False), encoding="utf-8")
    if a.cmd == "plan":
        arms = [e["arm"] for e in plan["entries"]]
        print(
            f"{arms.count('summed')} summed, {arms.count('release')} release runs -> {out / 'plan.json'}"
        )
        return 0
    if a.cmd == "run":
        return run(plan, out, log_path)
    return score(plan, out, log_path, a.offsets or config.data_root() / "bench" / "offsets.jsonl",
                 allow_failed=a.allow_failed, mutation_suite=not a.skip_mutation_suite)  # fmt: skip


if __name__ == "__main__":
    sys.exit(main())
