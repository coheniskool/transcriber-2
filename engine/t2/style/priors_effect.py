"""S6c: does post-processing STRUM charts with the priors move them toward the official charts (AC-S6)?

`select` picks the songs (ids and metadata only, no chart is opened). `evaluate_song` reads one official chart
and one `analysis.json` and returns the raw and with-priors numbers. `aggregate` runs the tests fixed in
`tasks/findings/S6b.md` (`t2.style.distance`) plus the onset-F1 condition. Onset F1 is R5's: independent
offset from chart and audio, +-50 ms primary (+-100 ms reported).
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Collection, Mapping, Sequence
from itertools import zip_longest
from pathlib import Path
from typing import Any

import numpy as np

from t2.style import apply_priors, distance
from t2.style.features import _read, make_ctx

PARTS = apply_priors.PARTS
ARMS = ("raw", "priors")
SEED = 20261214
N_SONGS = 16
MIN_SONGS = 10
F1_MAX_DROP = 0.01
PASSING = ("verified", "screened")


def select(
    gold: Sequence[Mapping[str, Any]],
    gate_rows: Sequence[Mapping[str, str]],
    excluded: Collection[str],
    n: int = N_SONGS,
    seed: int = SEED,
) -> list[str]:
    """`n` Tier 1 test-split song ids whose drums, guitar and bass all pass the gate and which are in no R13
    manifest (`excluded`), taken one artist at a time in turn so no artist is preferred. There is no
    one-per-artist cap: R13 already took one per artist, so what is left is a few album packs."""
    passed: dict[str, set[str]] = {}
    for r in gate_rows:
        if r["status"] in PASSING:
            passed.setdefault(r["id"], set()).add(r["instrument"])
    pool = sorted(
        (
            s
            for s in gold
            if s["split"] == "test"
            and s["tier"] == 1
            and s["id"] not in excluded
            and set(PARTS) <= passed.get(s["id"], set())
        ),
        key=lambda s: s["id"],
    )
    random.Random(seed).shuffle(pool)
    by_artist: dict[str, list[str]] = {}
    for s in pool:
        by_artist.setdefault(re.sub(r"\W+", "", s["artist"].lower()), []).append(s["id"])
    turns = [i for turn in zip_longest(*by_artist.values()) for i in turn if i is not None]
    return sorted(turns[:n])


def _onset(
    ref_chart_dir: Path, entry: Mapping[str, Any], charts: Mapping[str, Any], cache
) -> tuple:
    """(offset record, {arm: {part: {"50": f1, "100": f1}}})."""
    from t2.bench.canon import canonicalise
    from t2.bench.eval_run import song_offset
    from t2.bench.eval_v2 import score_part
    from t2.overrides.chart_ref import read_chart_part

    refs = {
        p: canonicalise(read_chart_part(ref_chart_dir, p, raw_sustains=True).track) for p in PARTS
    }
    rec = song_offset(ref_chart_dir, refs, Path(entry["mix"]), cache, "summed")
    if rec.a is None:
        return rec, None
    out: dict[str, dict] = {}
    for arm, chart in charts.items():
        out[arm] = {}
        for p, ref in refs.items():
            track = chart.track(p, "expert")
            if track is None:
                out[arm][p] = {"50": 0.0, "100": 0.0}
                continue
            pred = canonicalise(track, side="prediction")
            onset = score_part(ref, pred, rec.a, search=False)["onset"]
            out[arm][p] = {t: onset[t]["f1"] or 0.0 for t in ("50", "100")}
    return rec, out


def evaluate_song(
    entry: Mapping[str, Any], priors_data: Mapping[str, Any], *, cache: Any = None
) -> dict[str, Any]:
    """Raw and with-priors results of one plan entry `{id, chart, chart_format, genre, analysis, mix}`."""
    chart_dir = Path(entry["chart"])
    official, _ = _read(chart_dir, str(entry.get("chart_format", "")))
    off = distance.chart_styles(official)
    tracks = [(p, "expert") for p in PARTS if (p, "expert") in off]
    if not tracks:
        raise ValueError("the official chart has no Expert drums, guitar or bass")
    analysis = json.loads(Path(entry["analysis"]).read_text(encoding="utf-8"))
    failed = [p for p, _ in tracks if (analysis["parts"].get(p) or {}).get("status") != "ok"]
    if failed:
        raise ValueError(f"STRUM did not finish: {', '.join(failed)}")
    raw = apply_priors.raw_chart(analysis)
    post, changes = apply_priors.apply_priors(raw, priors_data, genre=entry.get("genre"))
    charts = {"raw": raw, "priors": post}
    rec, f1 = _onset(chart_dir, entry, charts, cache)
    if rec.a is None:
        raise ValueError(f"no offset: {'; '.join(rec.reasons)[:300]}")
    for c in charts.values():  # the style distance reads both charts on the chart's clock
        apply_priors.retime(c, rec.a)
    styles = {arm: distance.chart_styles(c) for arm, c in charts.items()}
    return {
        "id": entry["id"],
        "genre": entry.get("genre"),
        "bpm": make_ctx(official).bpm_median,
        "offset_s": rec.a,
        "tracks": tracks,
        "changes": changes,
        "f1": f1,
        "styles": {**styles, "official": off},
        "distance": {arm: distance.chart_distance(styles[arm], off, tracks) for arm in ARMS},
        "components": {
            arm: {
                p: distance.components(styles[arm][p, d], off[p, d])
                for p, d in tracks
                if (p, d) in styles[arm]
            }
            for arm in ARMS
        },
    }


def _ci(values: Sequence[float]) -> dict[str, Any]:
    mean, lo, hi = distance.bootstrap_ci(values)
    return {"mean": mean, "ci95": [lo, hi]}


def aggregate(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The AC-S6 tests over songs; `passes` needs every one of them and at least `MIN_SONGS` songs."""
    res = sorted(results, key=lambda r: r["id"])
    by_id = {r["id"]: r for r in res}
    main = distance.improvement(
        [r["distance"]["raw"] for r in res], [r["distance"]["priors"] for r in res]
    )
    near = distance.neighbours([distance.Song(r["id"], r["bpm"], r["genre"]) for r in res])
    specificity = {}
    for arm in ARMS:

        def dist(g: str, o: str, arm: str = arm) -> float:
            return distance.chart_distance(
                by_id[g]["styles"][arm], by_id[o]["styles"]["official"], by_id[g]["tracks"]
            )

        specificity[arm] = distance.specificity(dist, near)

    diversity: dict[str, dict] = {arm: {} for arm in ARMS}
    f1: dict[str, dict] = {}
    for p in PARTS:
        have = [r for r in res if (p, "expert") in r["tracks"]]
        if not have:
            continue
        for arm in ARMS:
            diversity[arm][p] = distance.diversity(
                {r["id"]: distance.tokens_of(r["styles"][arm], (p, "expert")) for r in have},
                {r["id"]: distance.tokens_of(r["styles"]["official"], (p, "expert")) for r in have},
            )
        f1[p] = {}
        for tol in ("50", "100"):
            raw = np.array([r["f1"]["raw"][p][tol] for r in have])
            post = np.array([r["f1"]["priors"][p][tol] for r in have])
            f1[p][tol] = {
                "raw": float(raw.mean()),
                "priors": float(post.mean()),
                "priors_minus_raw": _ci(post - raw),
                "n_songs": len(have),
            }
    checks = {
        "enough_songs": len(res) >= MIN_SONGS,
        "distance_improves": main["holds"],
        "f1_holds": bool(f1) and all(-v["50"]["priors_minus_raw"]["mean"] <= F1_MAX_DROP for v in f1.values()),
        "specificity_raw": specificity["raw"]["holds"],
        "specificity_priors": specificity["priors"]["holds"],
        "diversity_priors": bool(diversity["priors"])
        and all(v["holds"] for v in diversity["priors"].values()),
    }  # fmt: skip
    changes: dict[str, dict[str, int]] = {}
    for r in res:
        for p, counts in r["changes"].items():
            total = changes.setdefault(p, {})
            for k, v in counts.items():
                total[k] = total.get(k, 0) + v
    return {
        "n_songs": len(res),
        "passes": all(checks.values()),
        "checks": checks,
        "distance": {
            **{arm: _ci([r["distance"][arm] for r in res]) for arm in ARMS},
            "raw_minus_priors": main,
        },
        "onset_f1": f1,
        "specificity": specificity,
        "diversity": diversity,
        "changes": changes,
        "songs": [
            {k: r[k] for k in ("id", "bpm", "genre", "offset_s", "distance", "components", "f1", "changes")}
            for r in res
        ],
    }  # fmt: skip


def markdown(rep: Mapping[str, Any], note: str = "") -> str:
    def ci(x: Mapping[str, Any]) -> str:
        return f"{x['mean']:.4f} [{x['ci95'][0]:.4f}, {x['ci95'][1]:.4f}]"

    d = rep["distance"]
    lines = [
        "# S6c: priors effect (AC-S6)", "", note,
        f"Songs: {rep['n_songs']}. Overall: **{'PASS' if rep['passes'] else 'FAIL'}**.", "",
        "| Check | Holds |", "|---|---|",
        *(f"| {k} | {'yes' if v else 'no'} |" for k, v in rep["checks"].items()), "",
        "## Style distance to the song's official chart (lower is closer; 95% bootstrap over songs)", "",
        f"- raw: {ci(d['raw'])}", f"- with priors: {ci(d['priors'])}",
        f"- raw minus priors: {ci(d['raw_minus_priors'])}", "",
        "## Onset F1 (independent offset)", "",
        "| Part | Tolerance | raw | priors | priors minus raw |", "|---|---|---|---|---|",
    ]  # fmt: skip
    for p, by_tol in rep["onset_f1"].items():
        for tol, v in by_tol.items():
            lines.append(
                f"| {p} | {tol} ms | {v['raw']:.3f} | {v['priors']:.3f} | {ci(v['priors_minus_raw'])} |"
            )
    lines += ["", "## Specificity (median log own/others; below 0 is song-specific)", ""]
    for arm, v in rep["specificity"].items():
        lines.append(
            f"- {arm}: {v['median_log_ratio']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}], "
            f"own closer in {v['share_closer']:.0%}"
        )
    lines += ["", "## Diversity (self-BLEU excess over the official set)", ""]
    for arm, parts in rep["diversity"].items():
        for p, v in parts.items():
            lines.append(f"- {arm} {p}: {v['excess']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]")
    lines += ["", "## Changes made by the priors (all songs)", ""]
    lines += [f"- {p}: {c or 'none'}" for p, c in rep["changes"].items()]
    return "\n".join(lines) + "\n"
