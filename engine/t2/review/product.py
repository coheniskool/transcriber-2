"""One `t2 run` output to a finished song folder: all 4 difficulties, lint and `review.json`."""

from __future__ import annotations

import json
from pathlib import Path

from t2 import config
from t2.charts import scan as scan_mod
from t2.charts.builder import ChartSettings
from t2.charts.crosscheck import scan_counts
from t2.charts.difficulties import add_difficulties, lint, missing_difficulties
from t2.charts.gameplay import add_gameplay
from t2.charts.midi_write import write_midi_chart
from t2.charts.song_folder import write_song_folder
from t2.review.common import build_expert
from t2.review.features import load_priors
from t2.review.flags import add_review_events, build_review, write_review
from t2.review.model import MODEL_PATH
from t2.schema import io


def default_priors() -> Path:
    return config.data_root() / "style" / "s4c" / "priors.json"


def finish_song(
    run_out: Path,
    dest: Path,
    *,
    priors_path: Path | None = None,
    model_path: Path | None = None,
    review_events: bool = False,
    scan_tools: Path | None = None,
    extra: dict | None = None,
) -> dict:
    """Write the folder and `<dest>.build.json`; returns that report."""
    if scan_tools:
        scan_mod.TOOLS_DIR = Path(scan_tools)
        from t2.charts import crosscheck

        crosscheck.TOOLS_DIR = Path(scan_tools)
    if model_path is None and MODEL_PATH.is_file():
        model_path = MODEL_PATH
    analysis = io.load(Path(run_out) / "analysis.json")
    priors = load_priors(priors_path or default_priors())
    settings = ChartSettings()
    expert, results = build_expert(analysis)
    chart, _ = add_gameplay(add_difficulties(expert), analysis, priors["gameplay"])
    # features read the Expert gems and tempo map, which gameplay does not change
    review = build_review(expert, results, analysis, Path(run_out), model_path, priors)
    if review_events:
        add_review_events(chart, review)

    dest = Path(dest)
    write_song_folder(run_out, dest, extra=extra, chart=chart, **settings.ini_fields())
    mid = dest / "notes.mid"
    write_midi_chart(chart, mid)
    write_review(review, dest)

    scan = scan_mod.scan_chart_folder(dest)
    tracks = scan_counts(mid, "mid", settings.ini_strings())
    report = {
        "run_out": str(run_out),
        "dest": str(dest),
        "lint": lint(chart),
        "scan": {"parsed": scan.parsed, "counts": scan.counts(), "by_code": scan.by_code()},
        "scan_tracks": sorted(k for k in tracks if "/" in k),
        "missing_difficulties": missing_difficulties(chart, tracks),
        "review": {
            p: {"status": b["status"], "spans": len(b["spans"]), "info": len(b["info"])}
            for p, b in review["parts"].items()
        },
    }
    dest.with_name(dest.name + ".build.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def ok(report: dict) -> bool:
    scan = report["scan"]
    return scan["parsed"] and not scan["counts"].get("error") and not report["missing_difficulties"]
