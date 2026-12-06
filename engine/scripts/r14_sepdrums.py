"""R14b part (b): separated-drums attempt for the three R14 rows the aligner could not resolve.

Rows (R14 rows 1, 2, 6; official uploads already on F:): Avon `aimHMr-Ee4o`, How To Handle A Rope `lDKlE65PZp0`,
Back Round `utCKqswuu6c`. Their charts hit the upload at several beat multiples (93 to 98 % match), so the full-mix
aligner refused. This script:
  1. (GPU) separates the drum stem of each upload with `htdemucs_ft` (`t2.separate.runner.separate_file`, cached by
     audio hash, so a rerun costs nothing) and copies `drums.flac` to `<out>/<video id>/drums.flac`;
  2. (CPU) reruns the R14 checks on that drum stem: the T15 aligner on the chart's Expert drum hits and the onset-
     envelope cross-correlation, against the chart's own drum stems when it has them (else its audio), then
     `release_arm.decide`. Row 6 has no chart drum stem, so its envelope reference is the chart mix.
Results: `<out>/r14b-sepdrums.json` (every number, per-row reasons) and `<out>/r14b-sepdrums.md` (table).
Rows are written to `<out>/rows/<video id>.json` as they finish; a rerun skips finished rows and existing stems.

Estimated time: 3 separations at about 2 to 4 minutes each on the RTX 3060 (3.5 to 4 minute songs, model load
included; `htdemucs_ft` runs 4 sub-models) plus about 1 to 2 minutes of CPU per row for the checks:
about 10 to 20 minutes in all, GPU about 6 to 12 of them. Needs roughly 4 GB free GPU memory.

A separated stem is a different signal from the release mix and can resolve the beat-multiple ambiguity; it cannot
fix a different master or edit. A pass here makes the row a candidate, not proof: listen first.

Usage (cwd = repo root, absolute interpreter):
    C:\\Users\\aaron\\Projects\\transcriber-2\\engine\\.venv\\Scripts\\python.exe engine\\scripts\\r14_sepdrums.py
    ... r14_sepdrums.py --only utCKqswuu6c            # one row
    ... r14_sepdrums.py --cpu-only                     # skip separation; use stems already in <out>
    ... r14_sepdrums.py --stem-file VIDEOID=PATH       # use a given drum stem (tests, tiny inputs)
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1]
INPUTS = Path(r"F:\transcriber-2\inputs\r14-real-release")
ALIGNMENT = INPUTS / "r14-alignment.json"
OUT = Path(r"F:\transcriber-2\out\r14b-sepdrums")
MODEL = "htdemucs_ft"
#: video id -> (row in the R14 table, song, url, channel)
ROWS = {
    "aimHMr-Ee4o": (
        1,
        "Queens of the Stone Age - Avon",
        "https://www.youtube.com/watch?v=aimHMr-Ee4o",
        "Queens Of The Stone Age",
    ),
    "lDKlE65PZp0": (
        2,
        "Queens of the Stone Age - How To Handle A Rope",
        "https://www.youtube.com/watch?v=lDKlE65PZp0",
        "Queens Of The Stone Age",
    ),
    "utCKqswuu6c": (
        6,
        "Wolfmother - Back Round",
        "https://www.youtube.com/watch?v=utCKqswuu6c",
        "WolfmotherMusic",
    ),
}


def chart_dirs(alignment: Path = ALIGNMENT) -> dict[str, str]:
    """video id -> chart folder, from the first R14 run's alignment JSON."""
    data = json.loads(Path(alignment).read_text(encoding="utf-8"))
    return {r["video_id"]: r["chart_dir"] for r in data["rows"]}


def separate_drums(audio: Path, dest: Path) -> Path:
    """Drum stem of `audio` into `dest/drums.flac` (GPU; cached by audio hash; skipped if `dest` has it)."""
    out = dest / "drums.flac"
    if out.exists():
        return out
    from t2.separate.runner import separate_file

    dest.mkdir(parents=True, exist_ok=True)
    res = separate_file(audio, MODEL, announce=False)
    shutil.copyfile(Path(res["folder"]) / "drums.flac", out)
    return out


def check_row(
    vid: str, drum_stem: Path, chart_dir: Path, *, row: int, song: str, url: str, channel: str
):
    """The R14 checks (aligner + envelope + decide) on a drum stem. CPU only. Returns a ReleaseResult."""
    from t2.bench.offsets import stems_of
    from t2.bench.release_arm import align_release

    ref = [Path(p) for p in stems_of(chart_dir, "drums")] or None  # None: the chart mix
    return align_release(
        chart_dir,
        drum_stem,
        row=row,
        song=song,
        url=url,
        video_id=vid,
        channel=channel,
        waveform_audio=ref,
    )


def table_md(results: list[dict]) -> str:
    def ms(v):
        return "n/a" if v is None else f"{v * 1000:.1f}"

    lines = [
        "| R14 row | Song | Offset s | Align spread ms | Env spread ms | Env corr | Pred err ms | Verdict |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        off, wf = r["offset"], r["waveform"]
        a = "n/a" if off.get("a") is None else f"{off['a']:.3f}"
        c = "n/a" if wf.get("min_corr") is None else f"{wf['min_corr']:.2f}"
        v = "PASS" if r["passed"] else "FAIL: " + "; ".join(r["reasons"])[:200]
        lines.append(
            f"| {r['row']} | {r['song']} | {a} | {ms(off.get('window_spread_s'))} | {ms(wf.get('spread_s'))} "
            f"| {c} | {ms(wf.get('prediction_error_s'))} | {v} |"
        )
    return "\n".join(lines) + "\n"


def summarize(out: Path) -> list[dict]:
    results = [
        json.loads(p.read_text(encoding="utf-8")) for p in sorted((out / "rows").glob("*.json"))
    ]
    results.sort(key=lambda r: r["row"])
    (out / "r14b-sepdrums.json").write_text(
        json.dumps(
            {
                "task": "R14b-sepdrums",
                "model": MODEL,
                "n_rows": len(results),
                "n_pass": sum(r["passed"] for r in results),
                "rows": results,
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    (out / "r14b-sepdrums.md").write_text(table_md(results), encoding="utf-8")
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--inputs", type=Path, default=INPUTS)
    ap.add_argument("--alignment", type=Path, default=ALIGNMENT)
    ap.add_argument("--only", action="append", default=[], help="video id (repeatable)")
    ap.add_argument(
        "--cpu-only", action="store_true", help="never separate; use stems already in --out"
    )
    ap.add_argument("--stem-file", action="append", default=[], metavar="VIDEOID=PATH")
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args(argv)
    sys.path.insert(0, str(ENGINE))
    given = dict(s.split("=", 1) for s in args.stem_file)
    charts = chart_dirs(args.alignment)
    (args.out / "rows").mkdir(parents=True, exist_ok=True)
    for vid, (row, song, url, channel) in ROWS.items():
        if args.only and vid not in args.only:
            continue
        done = args.out / "rows" / f"{vid}.json"
        if done.exists() and not args.redo:
            print(f"row {row} {vid}: done, skipped")
            continue
        stem = Path(given[vid]) if vid in given else args.out / vid / "drums.flac"
        if not stem.exists():
            if args.cpu_only:
                print(f"row {row} {vid}: no drum stem at {stem}, skipped (--cpu-only)")
                continue
            t0 = time.time()
            stem = separate_drums(args.inputs / vid / "audio.flac", args.out / vid)
            print(f"row {row} {vid}: separated in {time.time() - t0:.0f} s")
        t0 = time.time()
        res = check_row(vid, stem, Path(charts[vid]), row=row, song=song, url=url, channel=channel)
        done.write_text(json.dumps(res.to_dict(), indent=1) + "\n", encoding="utf-8")
        print(
            f"row {row} {vid}: {'PASS' if res.passed else 'FAIL'} ({time.time() - t0:.0f} s) "
            f"{'; '.join(res.reasons)[:160]}"
        )
    results = summarize(args.out)
    print(f"{sum(r['passed'] for r in results)} of {len(results)} rows pass; {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
