"""R22 prep: pipeline runs of R13's 12 locked tempo songs, then `t2 bench tempo` on them.

    run     both R20 arms per song (GPU, through nightq), resumable:
              mix    sum of the chart's music files -> `t2 run` (a finished R15 summed run is linked, not rerun)
              stems  the chart folder itself (its stems supplied to the pipeline); skipped without stems
    bench   `t2 bench tempo --set tempo-locked`. It refuses, and this step says so and exits 0, until Aaron's
            taps for all 12 songs exist (`ratings/r20t`). Run it again by hand then. Scored once.

Charts are read from M: and never written. Thresholds are the code defaults (R21h/R21i dev values); never tune
them on this set.

Usage (cwd = engine/):  PYTHONPATH=. .venv/Scripts/python.exe scripts/r22_run.py run|bench
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import r15_run as r15

from t2 import config
from t2.bench import sets

OUT = Path(r"F:\transcriber-2\out\r22")
MANIFEST = r15.SETS / "tempo-locked.json"
TAPS = Path(r"F:\transcriber-2\ratings\r20t\taps")
CHARTS = Path(r"M:\_Organized\Songs")
METHODS = "strum,beat_this_raw,baseline,baseline_clamp,beatmap,refit"
RUN_ID = "cp2-r22-tempo-locked-1"
PURPOSE = "Checkpoint 2 tempo run, R22 / ADR-010"
DECISION_RULE = (
    "ADR-010 compares strum, beatmap (D1+D4a), refit (D3) and the R21i baselines on hit35, prec35, folded hit35, "
    "worst10 (hit share and F), octave class and seconds, level against Aaron's taps, with bootstrap intervals "
    "over songs, judged against R25's MDE where it covers the metric. Thresholds stay at the R21h/R21i dev values; "
    "a miss is a finding, not a re-tune. R28 is triggered if different methods win on different songs or sections."
)  # fmt: skip
NEEDED = ("drums",)  # the bench reads the tempo fields and the drum hits


def link_run(src: Path, dst: Path) -> None:
    """Reuse a finished run of the same audio: analysis.json, source.* and the stems the bench reads."""
    from t2.pipeline import link_or_copy

    for f in [*src.glob("source.*"), *src.glob("stems/*.flac"), src / "analysis.json"]:
        link_or_copy(f, dst / f.relative_to(src))


def run(out: Path, r15_out: Path) -> int:
    from t2.ingest import stems_folder

    manifest = sets.load_manifest(MANIFEST)
    charts = r15.chart_folders(manifest["ids"])
    failed = []
    for song in manifest["ids"]:
        slug, chart = sets.slug(song), Path(charts[song]["chart"])
        for arm in ("mix", "stems"):
            dst = out / "runs" / arm / slug
            if r15.finished(dst, NEEDED):
                print(f"{arm} {slug}: done already", flush=True)
                continue
            if arm == "stems" and not stems_folder.scan(chart)[0]:
                print(f"{arm} {slug}: no stems in the chart folder, no such arm", flush=True)
                continue
            try:
                dst.mkdir(parents=True, exist_ok=True)
                prior = r15_out / "summed" / slug
                if arm == "mix" and r15.finished(prior, NEEDED):
                    link_run(prior, dst)
                    rc = "linked from R15"
                else:
                    audio = r15.summed_mix(chart, dst) if arm == "mix" else chart
                    rc = r15.t2_run(audio, dst)
            except Exception as err:  # noqa: BLE001 - one song must not cost the rest of the night
                rc = f"{type(err).__name__}: {err}"
            if not r15.finished(dst, NEEDED):
                failed.append(f"{arm} {slug} rc={rc}")
            print(f"== {arm} {slug} rc={rc}", flush=True)
    for f in failed:
        print("FAILED", f, flush=True)
    return 1 if failed else 0


def bench_argv(out: Path) -> list[str]:
    return ["bench", "tempo", "--set", str(MANIFEST), "--runs", str(out / "runs"), "--charts", str(CHARTS),
            "--methods", METHODS, "--taps", str(TAPS), "--out", str(out / "tempo-locked"),
            "--locked-log", str(config.data_root() / "bench" / "locked-runs.jsonl"), "--run-id", RUN_ID,
            "--purpose", PURPOSE, "--decision-rule", DECISION_RULE]  # fmt: skip


def bench(out: Path) -> int:
    from t2.cli import main as t2_main

    rc = t2_main(bench_argv(out))
    if rc == 3:
        print("Tempo bench not run yet. When the reason above is fixed, from engine/ run:\n"
              "  .venv\\Scripts\\python.exe scripts\\r22_run.py bench")  # fmt: skip
        return 0
    return rc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("cmd", choices=["run", "bench"])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--r15-out", type=Path, default=r15.OUT)
    a = ap.parse_args(argv)
    return run(a.out, a.r15_out) if a.cmd == "run" else bench(a.out)


if __name__ == "__main__":
    sys.exit(main())
