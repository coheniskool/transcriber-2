"""R14b redraw of the real-release list: official YouTube uploads whose audio is the chart's own recording.

Candidates (`tasks/findings/R14b-candidates.json`) are test-split songs whose artist is outside STRUM-train
(`strum-leakage.csv`: tag not `in-strum-train`, `artist_in_strum_train` False), with a passing audio match, a drum
chart, and an official-channel upload (artist's channel or its "- Topic" auto-upload) within 15 s of the chart audio
length. The redraw is PROVISIONAL: R13 has not locked its sets, and choosing songs because their release matches
is a selection bias that R13's limitations must record.

For each candidate this runs, with no GPU and no scoring against any model, the R14 checks (`t2.bench.release_arm`):
  1. length within 10 s of the chart audio,
  2. the T15 aligner on the chart's Expert drum hits against the upload (20 ms rule, drift spread),
  3. onset-envelope cross-correlation of the upload against the chart's own audio (constant lag, prediction of the
     aligner's offset within 20 ms).
A row qualifies only if every check passes (`release_arm.decide`). Deterministic: same inputs, same numbers.

Resumable: one JSON per row under `<out>/rows/<video id>.json`; rows already there are skipped (`--redo` to force).
Audio is downloaded only to `F:\\transcriber-2\\inputs\\r14-real-release\\<video id>\\audio.flac` (never committed).
Cost: about 1 to 3 minutes of CPU per row (aligner plus 14 envelope searches), 55 rows is roughly 1 to 2 hours,
plus the downloads.

Usage (cwd = repo root, absolute interpreter):
    C:\\Users\\aaron\\Projects\\transcriber-2\\engine\\.venv\\Scripts\\python.exe engine\\scripts\\r14b_redraw.py --download
    ... r14b_redraw.py --only fLpZTfPDUlY --only UZ4_6VKyD7k      # a subset
    ... r14b_redraw.py --table-only                              # rebuild the table and JSON from rows/
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1]
REPO = ENGINE.parent
CANDIDATES = REPO / "tasks" / "findings" / "R14b-candidates.json"
INPUTS = Path(r"F:\transcriber-2\inputs\r14-real-release")
OUT = Path(r"F:\transcriber-2\out\r14b-redraw")


def load_candidates(path: Path = CANDIDATES) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def audio_path(video_id: str, inputs: Path = INPUTS) -> Path:
    return Path(inputs) / video_id / "audio.flac"


def fmt_len(s: float) -> str:
    return f"{int(s // 60)}:{s % 60:04.1f}"


def result_row(res: dict) -> dict:
    """The one-line summary of a ReleaseResult dict (the numbers the findings table needs)."""
    off, wf = res["offset"], res["waveform"]
    return {
        "video_id": res["video_id"],
        "song": res["song"],
        "release_s": res["release_s"],
        "chart_audio_s": res["chart_audio_s"],
        "length_diff_s": res["length_diff_s"],
        "offset_s": off.get("a"),
        "aligner_spread_s": off.get("window_spread_s"),
        "env_lag_s": wf.get("global_lag_s"),
        "env_spread_s": wf.get("spread_s"),
        "env_min_corr": wf.get("min_corr"),
        "prediction_error_s": wf.get("prediction_error_s"),
        "passed": res["passed"],
        "reasons": res["reasons"],
    }


def table_md(rows: list[dict]) -> str:
    def ms(v):
        return "n/a" if v is None else f"{v * 1000:.1f}"

    lines = [
        (
            "| Song | Video | Upload | Chart audio | Diff s | Offset s | Align spread ms "
            "| Env spread ms | Env corr | Pred err ms | Verdict |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        verdict = "PASS" if r["passed"] else "FAIL: " + "; ".join(r["reasons"])[:160]
        off = "n/a" if r["offset_s"] is None else f"{r['offset_s']:.3f}"
        corr = "n/a" if r["env_min_corr"] is None else f"{r['env_min_corr']:.2f}"
        lines.append(
            f"| {r['song']} | {r['video_id']} | {fmt_len(r['release_s'])} | {fmt_len(r['chart_audio_s'])} "
            f"| {r['length_diff_s']:+.1f} | {off} | {ms(r['aligner_spread_s'])} | {ms(r['env_spread_s'])} "
            f"| {corr} | {ms(r['prediction_error_s'])} | {verdict} |"
        )
    return "\n".join(lines) + "\n"


def summarize(out: Path) -> list[dict]:
    rows = []
    for p in sorted((out / "rows").glob("*.json")):
        rows.append(result_row(json.loads(p.read_text(encoding="utf-8"))))
    (out / "r14b-summary.json").write_text(
        json.dumps(
            {"n_rows": len(rows), "n_pass": sum(r["passed"] for r in rows), "rows": rows}, indent=1
        )
        + "\n",
        encoding="utf-8",
    )
    (out / "r14b-table.md").write_text(table_md(rows), encoding="utf-8")
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--candidates", type=Path, default=CANDIDATES)
    ap.add_argument("--inputs", type=Path, default=INPUTS)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument(
        "--download", action="store_true", help="fetch missing audio with t2.ingest.youtube"
    )
    ap.add_argument("--only", action="append", default=[], help="video id (repeatable)")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--table-only", action="store_true")
    args = ap.parse_args(argv)
    rows_dir = args.out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True)
    if args.table_only:
        rows = summarize(args.out)
        print(f"{sum(r['passed'] for r in rows)} of {len(rows)} rows pass")
        return 0

    sys.path.insert(0, str(ENGINE))
    from t2.bench.release_arm import align_release

    cands = [
        c for c in load_candidates(args.candidates) if not args.only or c["video_id"] in args.only
    ]
    for i, c in enumerate(cands, 1):
        vid = c["video_id"]
        done = rows_dir / f"{vid}.json"
        if done.exists() and not args.redo:
            print(f"[{i}/{len(cands)}] {vid}: done, skipped")
            continue
        audio = audio_path(vid, args.inputs)
        if not audio.exists():
            if not args.download:
                print(f"[{i}/{len(cands)}] {vid}: no audio (use --download)")
                continue
            from t2.ingest.youtube import download

            try:
                download(c["url"], audio.parent)
            except Exception as e:  # noqa: BLE001  # network or yt-dlp failure: record and move on
                print(f"[{i}/{len(cands)}] {vid}: download failed: {str(e)[:200]}")
                continue
        t0 = time.time()
        try:
            res = align_release(
                Path(c["chart_dir"]),
                audio,
                row=i,
                song=f"{c['artist']} - {c['title']}",
                url=c["url"],
                video_id=vid,
                channel=c["channel"],
            )
        except Exception as e:  # noqa: BLE001
            print(f"[{i}/{len(cands)}] {vid}: check failed: {type(e).__name__}: {str(e)[:200]}")
            continue
        done.write_text(json.dumps(res.to_dict(), indent=1) + "\n", encoding="utf-8")
        print(
            f"[{i}/{len(cands)}] {vid} {res.song}: {'PASS' if res.passed else 'FAIL'} "
            f"({time.time() - t0:.0f} s) {'; '.join(res.reasons)[:120]}"
        )
    rows = summarize(args.out)
    print(f"{sum(r['passed'] for r in rows)} of {len(rows)} rows pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
