"""LOSO calibration, AC16 numbers, diagnostics, the shipped model and the report (T18a sections 4, 5)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from t2.bench import sets
from t2.bench.eval_stats import boot_indices
from t2.review import features as ft
from t2.review import model as md
from t2.review.common import build_expert, make_windows, out_dir, sha256_path
from t2.review.labels import load_labels
from t2.schema import io

MIN_LIFT = 1.5


def song_data(
    part: str, slug: str, label: dict, run_dir: Path, priors: dict, out: Path
) -> tuple[md.Song, np.ndarray]:
    """Features and errors of one labelled song, and the windows T17a's `low_confidence` flags."""
    analysis_file = run_dir / "analysis.json"
    if sha256_path(analysis_file) != label["analysis_sha256"]:
        raise ValueError(f"{analysis_file} changed after labelling: rerun `t2 review labels`")
    analysis = io.load(analysis_file)
    chart, results = build_expert(analysis)
    windows = make_windows(chart, analysis.source.duration)
    want = [(w["start_tick"], w["end_tick"]) for w in label["windows"]]
    if [(w.start_tick, w.end_tick) for w in windows] != want:
        raise ValueError(f"{slug}: windows differ from the labelled ones: rerun `t2 review labels`")
    stem = ft.load_stem(ft.stem_path(analysis, run_dir, part))
    X = ft.window_features(
        part, chart, analysis, windows, stem, ft.density_prior(priors, part, chart)
    )
    folder = out / "features" / part
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{slug}.json").write_text(json.dumps(X.tolist()), encoding="utf-8")
    low = [f for r in results if r.part == part for f in r.flags if "low_confidence" in f.flags]
    old = np.array([any(f.start < w.end_s and f.end > w.start_s for f in low) for w in windows])
    song = md.Song(
        slug,
        X,
        np.array([w["errors"] for w in label["windows"]], dtype=float),
        np.array([w["opps"] for w in label["windows"]], dtype=float),
    )
    return song, old


def lift_stats(songs: Sequence[md.Song], flagged: Sequence[np.ndarray]) -> dict:
    """Pooled lift with a song-level bootstrap interval, shares and capture."""
    c = np.array(
        [
            [s.errors[f].sum(), s.opps[f].sum(), s.errors.sum(), s.opps.sum()]
            for s, f in zip(songs, flagged, strict=True)
        ],
        dtype=float,
    )
    fe, fo, e, o = c.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        point = (fe / fo) / (e / o)
        b = c[boot_indices(len(songs))].sum(axis=1)
        boot = (b[:, 0] / b[:, 1]) / (b[:, 2] / b[:, 3])
        lo, hi = np.nanpercentile(boot, [2.5, 97.5]) if np.isfinite(boot).any() else (np.nan,) * 2
    n_win = sum(len(s.errors) for s in songs)
    per_song = [float(f.mean()) for f in flagged]

    def num(x) -> float | None:
        return round(float(x), 3) if np.isfinite(x) else None

    return {
        "lift": num(point),
        "lo": num(lo),
        "hi": num(hi),
        "n_songs": len(songs),
        "n_windows": n_win,
        "base_error_rate": num(e / o if o else np.nan),
        "flagged_share": num(sum(int(f.sum()) for f in flagged) / n_win),
        "flagged_share_range": [num(min(per_song)), num(max(per_song))],
        "capture": num(fe / e if e else np.nan),
    }


def status_of(stats: dict) -> str:
    ok = stats["lift"] is not None and stats["lift"] >= MIN_LIFT
    return "on" if ok and stats["lo"] is not None and stats["lo"] > 1 else "experimental"


def capture_curve(songs: Sequence[md.Song], p: Sequence[np.ndarray]) -> list[list[float]]:
    """(flagged window share, share of all errors inside), ranking held-out `p_error`."""
    order = np.argsort(-np.concatenate(p), kind="stable")
    errors = np.concatenate([s.errors for s in songs])[order]
    cum = np.cumsum(errors) / max(errors.sum(), 1)
    return [
        [s, round(float(cum[max(round(s * len(cum)), 1) - 1]), 3)]
        for s in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5)
    ]


def calibrate_part(songs: list[md.Song], old: list[np.ndarray]) -> tuple[dict, dict]:
    """(shipped model for the part, results). Every AC16 number comes from held-out windows."""
    held = md.loso(songs)
    stats = lift_stats(songs, [h["flagged"] for h in held])
    variants = {"confidence_alone": ["conf_min"]}
    for g in sorted(set(ft.GROUPS.values())):
        variants[f"without_{g}"] = [f for f in ft.FEATURES if ft.GROUPS[f] != g]
    diag = {
        name: lift_stats(songs, [h["flagged"] for h in md.loso(songs, feats)])
        for name, feats in variants.items()
    }
    diag["t17a_low_confidence"] = lift_stats(songs, old)
    shipped = {**md.fit(songs), "status": status_of(stats), "lift": stats}
    result = {
        "status": shipped["status"],
        "heldout": stats,
        "capture_curve": capture_curve(songs, [h["p"] for h in held]),
        "diagnostics": diag,
    }
    return shipped, result


def report_markdown(results: dict, model: dict) -> str:
    def cells(s: dict) -> str:
        return (
            f"{s['lift']} [{s['lo']}, {s['hi']}] | {s['flagged_share']} "
            f"{s['flagged_share_range']} | {s['capture']}"
        )

    lines = [
        "# T18b: review-flag calibration (AC16)",
        "",
        "Design: T18a.md. Dev sets only, leave one song out; lift = error rate in held-out flagged",
        "windows / error rate in all held-out windows; 95 % song-level bootstrap. Status `on` needs",
        f"lift >= {MIN_LIFT} and the lower end above 1.",
        "",
        (
            "| part | status | songs | windows | base error | lift [95 %] | flagged share [per song] "
            "| capture |"
        ),
        "|---|---|---|---|---|---|---|---|",
    ]
    for part, r in results.items():
        s = r["heldout"]
        lines.append(
            f"| {part} | {r['status']} | {s['n_songs']} | {s['n_windows']} | "
            f"{s['base_error_rate']} | {cells(s)} |"
        )
    for part, r in results.items():
        m = model["parts"][part]
        coef = ", ".join(f"{f} {c:+.2f}" for f, c in zip(m["features"], m["coef"], strict=True))
        lines += [
            "",
            f"## {part}",
            "",
            f"- labels sha256 `{m['labels_sha256']}`; dev manifest `{m['dev_manifest_sha256']}`",
            f"- dropped songs: {r['dropped'] or 'none'}",
            f"- capture curve (flagged share, capture): {r['capture_curve']}",
            f"- shipped cutoff {m['cutoff']:.3f} (share {m['share']}); coefficients: {coef}",
            "",
            "Diagnostics (decide nothing):",
            "",
            "| variant | lift [95 %] | flagged share [per song] | capture |",
            "|---|---|---|---|",
        ]
        lines += [f"| {k} | {cells(v)} |" for k, v in r["diagnostics"].items()]
    lines += ["", f"Second backend: {model['backend']}. Priors sha256 `{model['priors_sha256']}`."]
    return "\n".join(lines) + "\n"


def run_calibrate(
    parts: Sequence[str],
    runs: Path,
    priors_path: Path,
    model_path: Path,
    report_path: Path,
    out: Path | None = None,
) -> dict:
    out = out or out_dir()
    priors = ft.load_priors(priors_path)
    model = {"backend": ft.BACKEND, "priors_sha256": sha256_path(priors_path), "parts": {}}
    if model_path.is_file():
        model["parts"] = md.load_model(model_path)["parts"]
    results = {}
    for part in parts:
        record, labels = load_labels(part, out)  # hashed before any feature is computed
        songs, old = [], []
        for slug, label in sorted(labels.items()):
            s, o = song_data(part, slug, label, runs / sets.slug(label["song"]), priors, out)
            songs.append(s)
            old.append(o)
            print(f"features {part} {slug}", flush=True)
        shipped, result = calibrate_part(songs, old)
        shipped["labels_sha256"] = record["sha256"]
        shipped["dev_manifest_sha256"] = record["dev_manifest_sha256"]
        model["parts"][part] = shipped
        results[part] = {**result, "dropped": record["dropped"]}
    md.save_model(model, model_path)
    (out / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_markdown(results, model), encoding="utf-8")
    return results
