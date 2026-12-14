"""`review.json` (T18a section 6): model spans per part plus the existing info ReviewSpans."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from t2.review import features as ft
from t2.review import model as md
from t2.review.common import PARTS, Window, make_windows, sha256_path
from t2.schema.analysis import AnalysisFile, ReviewSpan
from t2.schema.events import Chart, TextEvent

SCHEMA = "t2.review/1"
INFO_FLAGS = (
    "chart_edit",
    "lane_from_contour",
    "out_of_envelope",
    "detector_failed",
    "override_mismatch",
)
MESSAGES = {
    "low_model_confidence": "low model confidence",
    "rule_added_notes": "many notes added by rules, not the model",
    "stem_quiet": "unusual level in the separated stem",
    "stem_dropout": "the separated stem drops out",
    "backend_disagreement": "STRUM hits not confirmed by a second detector",
    "tempo_disagreement": "the tempo detectors disagree",
    "density_outlier": "unusual note density",
}


def runs_of(flagged: Sequence[bool]) -> list[tuple[int, int]]:
    """Half-open index ranges of consecutive True values."""
    out: list[tuple[int, int]] = []
    for i, f in enumerate(flagged):
        if f and out and out[-1][1] == i:
            out[-1] = (out[-1][0], i + 1)
        elif f:
            out.append((i, i + 1))
    return out


def model_block(model: dict, X: np.ndarray, windows: Sequence[Window]) -> dict:
    p = md.predict(model, X)
    spans = []
    for a, b in runs_of(p >= model["cutoff"]):
        codes, contrib = md.reasons(model, X[a:b])
        worst = float(p[a:b].max())
        spans.append(
            {
                "start_s": round(windows[a].start_s, 3),
                "end_s": round(windows[b - 1].end_s, 3),
                "start_tick": windows[a].start_tick,
                "end_tick": windows[b - 1].end_tick,
                "score": round(1 - worst, 3),
                "p_error": round(worst, 3),
                "reasons": codes,
                "contrib": contrib,
                "message": "; ".join(MESSAGES[c] for c in codes) or "flagged by the model",
            }
        )
    return {
        "status": model["status"],
        "cutoff": round(model["cutoff"], 4),
        "spans": spans,
        "windows": [
            {
                "start_s": round(w.start_s, 3),
                "end_s": round(w.end_s, 3),
                "p_error": round(float(v), 3),
            }
            for w, v in zip(windows, p, strict=True)
        ],
    }


def info_spans(spans: Sequence[ReviewSpan], part: str, has_model: bool) -> list[dict]:
    """This part's existing ReviewSpans (and song-level ones). With a model, only the non-model codes
    (the T17a `low_confidence` share flag is replaced); without one, all of them."""
    targets = (f"chart.{part}.expert", f"chart.{part}", f"parts.{part}")
    out = []
    for r in spans:
        if not (r.target in targets or r.target.startswith("song.")):
            continue
        if has_model and not set(r.flags) & set(INFO_FLAGS):
            continue
        out.append(
            {
                "start_s": round(r.start, 3),
                "end_s": round(r.end, 3),
                "flags": list(r.flags),
                "detector": r.detector,
                "message": r.message,
            }
        )
    return sorted(out, key=lambda x: (x["start_s"], x["flags"]))


def build_review(
    chart: Chart,
    results,
    analysis: AnalysisFile,
    run_dir: Path,
    model_path: Path | None,
    priors: dict | None,
) -> dict:
    """The review document. `model_path` None: every part has status `none` and only info flags."""
    model = md.load_model(model_path) if model_path else None
    windows = make_windows(chart, analysis.source.duration)
    flags = [*analysis.review, *(f for r in results for f in r.flags)]
    parts: dict[str, dict] = {}
    for track in chart.tracks:
        part = track.part
        if track.difficulty not in ("expert", None) or part in parts:
            continue
        m = model["parts"].get(part) if model and part in PARTS else None
        block: dict = {"status": "none", "cutoff": None, "spans": [], "windows": []}
        if m:
            if priors is None:
                raise FileNotFoundError("the review model needs the S4c priors.json")
            stem = ft.load_stem(ft.stem_path(analysis, run_dir, part))
            X = ft.window_features(
                part, chart, analysis, windows, stem, ft.density_prior(priors, part, chart)
            )
            block = model_block(m, X, windows)
        block["info"] = info_spans(flags, part, bool(m))
        parts[part] = block
    info = None
    if model:
        used = {p: model["parts"][p] for p in parts if p in model["parts"]}
        shipped = Path(model_path) == md.MODEL_PATH
        info = {
            "file": "t2/review/model_v1.json" if shipped else str(model_path),
            "sha256": sha256_path(model_path),
            "dev_manifests": {p: m.get("dev_manifest_sha256") for p, m in used.items()},
            "labels_sha256": {p: m.get("labels_sha256") for p, m in used.items()},
        }
    return {
        "schema": SCHEMA,
        "song_id": analysis.source.audio_sha256,
        "model": info,
        "parts": parts,
    }


def add_review_events(chart: Chart, review: dict) -> None:
    """`t2review <part> <reason>` text events at each span start (off by default, T18a section 6)."""
    for part, block in review["parts"].items():
        for s in block["spans"]:
            for code in s["reasons"]:
                text = f"t2review {part} {code}"
                chart.events.append(TextEvent(time=s["start_s"], text=text, tick=s["start_tick"]))


def write_review(review: dict, folder: Path) -> Path:
    p = Path(folder) / "review.json"
    p.write_text(json.dumps(review, indent=1) + "\n", encoding="utf-8")
    return p
