"""S7d agreement metric, AC-S10 ranges, statistics, scoring and verdict (S7a sections 5, 6 and 8).

The primary metric is lane-correct gem F1 at 25 ms with a fixed offset of 0 (`eval_v2.score_part` on
`canon.canonicalise` tracks). Density, chord rate and hand movement are computed by one function on the
same row format for human and reduced charts; the density denominator is the end of the part's Expert
track for both.
"""

from __future__ import annotations

import itertools
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from t2.bench import eval_stats
from t2.bench.canon import canonicalise
from t2.bench.eval_v2 import TOLS_S, score_part
from t2.schema import Chart, Track
from t2.style import baselines
from t2.style import reducer as R
from t2.style.features import Anchors
from t2.style.reducer_features import OPEN_BIT
from t2.style.reduction_dataset import _rows

FEATURES = ("density", "chord_rate", "hand_movement")
#: AC-S10 non-inferiority margin on (reduced in-band rate - human in-band rate); approved 2026-12-12
BAND_MARGIN = -0.10
MIN_BIN = 30
METHODS = ("learned", "strum", "identity")
CAP_SHARE = 0.90


# ── Metric ──────────────────────────────────────────────────────────────────────


def agreement(
    reference: Track, predicted: Track, *, beat_of: Callable[[float], float] | None = None
) -> dict[str, Any]:
    """`f1` = lane-correct gem F1 at 25 ms, offset 0; the rest is reported, never deciding."""
    ref = canonicalise(reference, side="reference")
    pred = canonicalise(predicted, side="prediction")
    r = score_part(ref, pred, a=0.0, tols=TOLS_S, search=False, beat_of=beat_of)
    if not r["scored"]:
        raise ValueError("reference has no gems")
    c = r["lane_correct"]["25"]
    out = {
        "f1": float(c["f1"] or 0.0),
        "precision": float(c["p"] or 0.0),
        "recall": float(c["r"] or 0.0),
        "tp": c["tp"],
        "fp": c["n_pred"] - c["tp"],
        "fn": c["n_ref"] - c["tp"],
        "n_ref": c["n_ref"],
        "n_pred": c["n_pred"],
        "onset_f1": float(r["onset"]["25"]["f1"] or 0.0),
        "onset_f1_50": float(r["onset"]["50"]["f1"] or 0.0),
        "lane_f1_50": float(r["lane_correct"]["50"]["f1"] or 0.0),
        "per_lane": {k: v["f1"] for k, v in r.get("per_lane", {}).items()},
    }
    for key, field, name in (
        ("chord", "agreement", "chord_agreement"),
        ("direction", "agreement", "direction_agreement"),
        ("direction", "chance", "direction_chance"),
        ("tom_cymbal", "accuracy", "tom_cymbal_accuracy"),
    ):
        if key in r:
            out[name] = r[key][field]
    if "sustain" in r:
        out["sustain"] = r["sustain"]
    return out


# ── AC-S10 ranges ───────────────────────────────────────────────────────────────


def onset_masks(part: str, rows: list[list[Any]]) -> list[tuple[int, int]]:
    """(tick, lane bitmask) per onset of S7b rows; drum double kicks are left out (as the metric does)."""
    by: dict[int, int] = defaultdict(int)
    for r in rows:
        if part == "drums":
            if "double_kick" in r[3]:
                continue
            by[r[0]] |= 1 << r[1]
        else:
            by[r[0]] |= 1 << (OPEN_BIT if r[2] == 7 else r[2])
    return sorted(by.items())


def values_from_rows(part: str, rows: list[list[Any]], duration_s: float) -> dict[str, float]:
    """Density (onsets/s), chord rate (share of onsets with 2+ lanes) and hand movement (changes/s)."""
    masks = [m for _, m in onset_masks(part, rows)]
    n = len(masks)
    hands = [m & ~1 for m in masks if m & ~1] if part == "drums" else masks
    changes = sum(a != b for a, b in itertools.pairwise(hands))
    return {
        "density": n / duration_s,
        "chord_rate": sum(int(m).bit_count() >= 2 for m in masks) / n if n else 0.0,
        "hand_movement": changes / duration_s,
    }


def chart_values(track: Track, duration_s: float) -> dict[str, float]:
    return values_from_rows(track.part, _rows(track), duration_s)


def build_bands(samples: dict[str, dict[str, list[tuple[float, dict]]]]) -> dict[str, Any]:
    """`samples[part][difficulty]` = `[(bpm_median, values)]` of human charts. p10/p90 per tempo bin; a
    bin with fewer than 30 charts merges with its neighbour."""
    bands: dict[str, dict] = {}
    merged: list[dict] = []
    counts: dict[str, int] = {}
    for part, diffs in samples.items():
        for diff, rows in diffs.items():
            groups = [[b] for b in R.TEMPO_BINS]
            byb = {b: [v for bpm, v in rows if R.tempo_bin(bpm) == b] for b in R.TEMPO_BINS}

            def size(g: list[str], byb: dict = byb) -> int:
                return sum(len(byb[b]) for b in g)

            while len(groups) > 1 and min(map(size, groups)) < MIN_BIN:
                i = min(range(len(groups)), key=lambda k: size(groups[k]))
                near = [k for k in (i - 1, i + 1) if 0 <= k < len(groups)]
                j = min(near, key=lambda k: size(groups[k]))
                a, b = sorted((i, j))
                merged.append({"part": part, "difficulty": diff, "bins": groups[a] + groups[b]})
                groups[a : b + 1] = [groups[a] + groups[b]]
            for g in groups:
                vals = [v for b in g for v in byb[b]]
                if not vals:
                    continue
                band = {
                    f: [float(x) for x in np.percentile([v[f] for v in vals], [10, 90])]
                    for f in FEATURES
                }
                for b in g:
                    bands.setdefault(part, {}).setdefault(diff, {})[b] = band
                    counts[f"{part}-{diff}-{b}"] = len(byb[b])
    return {"bands": bands, "merged": merged, "counts": counts}


def in_band(values: dict[str, float], band: dict[str, list[float]]) -> dict[str, bool]:
    return {f: bool(band[f][0] - 1e-9 <= values[f] <= band[f][1] + 1e-9) for f in FEATURES}


# ── Diagnostics ─────────────────────────────────────────────────────────────────


def trigrams(masks: Sequence[int]) -> list[tuple[int, int, int]]:
    return list(zip(masks, masks[1:], masks[2:], strict=False))


def unseen_share(masks: Sequence[int], seen: set[tuple[int, int, int]]) -> float | None:
    t = trigrams(masks)
    return sum(x not in seen for x in t) / len(t) if t else None


def hopo_share(track: Track) -> float | None:
    by = {n.tick: n.kind for n in track.notes}
    return sum(k == "hopo" for k in by.values()) / len(by) if by else None


# ── Scoring ─────────────────────────────────────────────────────────────────────


def _has(t: Track | None) -> bool:
    return t is not None and bool(t.notes or t.hits)


def _one(chart: Chart, track: Track) -> Chart:
    return Chart(tempo=chart.tempo, tracks=[track])


def _oracles(
    source: Track, human: Track, chart: Chart, meta: dict, part: str, to: str, bundle: R.Bundle
) -> dict[str, Track]:
    """Section 6.4: human keep/drop with model shapes, and model keep/drop with human shapes."""
    keep_model = bundle.model(f"keep-{part}-{to}")
    prep = R.prepare(source, meta, keep_model, R.duration_of(chart, source, meta))
    u = prep.units
    if part == "drums":
        truth = {(h.tick, h.lane) for h in human.hits}
        keep = np.array([(t, ln) in truth for t, ln in zip(u.tick, u.lane, strict=True)], bool)
        return {"oracle-selection": R.build_track(prep, keep, None, to)}
    target = dict(onset_masks(part, _rows(human)))
    setting = bundle.setting(part, to)
    model = bundle.model(f"shape-{part}-{to}-{'bar' if setting.ar else 'b0'}")
    human_keep = np.array([t in target for t in u.o_tick.tolist()], bool)
    shapes = R.choose_shapes([prep], [human_keep], model, setting.ar)[0]
    band = bundle.band(part, to, u.bpm_median) if setting.guard else None
    model_keep = R.keep_mask(prep, setting, band)
    mixed = R.choose_shapes([prep], [model_keep], model, setting.ar)[0]
    for i, t in enumerate(u.o_tick.tolist()):
        if model_keep[i] and t in target:
            mixed[i] = target[t]
    return {
        "oracle-selection": R.build_track(prep, human_keep, shapes, to),
        "oracle-shapes": R.build_track(prep, model_keep, mixed, to),
    }


def score_song(
    alias: str,
    chart: Chart,
    part: str,
    bundle: R.Bundle,
    *,
    seen: dict[str, set] | None = None,
    decompose: bool = False,
) -> list[dict[str, Any]]:
    """Direct and hop rows of one song and part: learned, strum, identity (and the oracles)."""
    expert = chart.track(part, "expert")  # type: ignore[arg-type]
    if not _has(expert):
        return []
    meta = R.chart_meta(chart)
    res = meta["res"]
    anchors = Anchors(chart)

    def beat_of(s: float) -> float:
        return float(anchors.tick(s)) / res

    dur = R.duration_of(chart, expert, meta)
    bpm = float(np.median([c.bpm for c in chart.tempo.tempos])) if chart.tempo.tempos else 120.0
    rows: list[dict[str, Any]] = []
    chain = expert
    for prev_d, to in zip(R.ORDER, R.ORDER[1:], strict=False):
        chain = R.reduce_step(chain, chart, bundle)
        human = chart.track(part, to)  # type: ignore[arg-type]
        if not _has(human):
            continue
        band = bundle.band(part, to, bpm)
        h_values = chart_values(human, dur)
        h_masks = [m for _, m in onset_masks(part, _rows(human))]
        seen_here = (seen or {}).get(f"{part}-{to}")

        def add(kind: str, method: str, pred: Track, human: Track = human, to: str = to,
                band: dict | None = band, h_values: dict = h_values, h_masks: list = h_masks,
                seen_here: set | None = seen_here) -> None:  # fmt: skip
            values = chart_values(pred, dur)
            row = {
                "song": alias,
                "part": part,
                "difficulty": to,
                "kind": kind,
                "method": method,
                **agreement(human, pred, beat_of=beat_of),
                "values": values,
                "human_values": h_values,
                "bpm_bin": R.tempo_bin(bpm),
            }
            if band:
                row["in_band"] = in_band(values, band)
                row["human_in_band"] = in_band(h_values, band)
            if part != "drums":
                row["hopo_share"], row["human_hopo_share"] = hopo_share(pred), hopo_share(human)
            if seen_here is not None:
                masks = [m for _, m in onset_masks(part, _rows(pred))]
                row["unseen_trigrams"] = unseen_share(masks, seen_here)
                row["human_unseen_trigrams"] = unseen_share(h_masks, seen_here)
            rows.append(row)

        ticks = {g.tick for g in [*expert.notes, *expert.hits]}
        lower = {g.tick for g in [*human.notes, *human.hits]}
        cap = len(lower & ticks) / len(lower)

        add("direct", "learned", chain)
        add("direct", "strum", baselines.reduce(_one(chart, expert), to).tracks[0])
        add("direct", "identity", replace(expert, difficulty=to))
        rows[-1]["lower_in_expert"] = cap
        source = chart.track(part, prev_d)  # type: ignore[arg-type]
        if not _has(source):
            continue
        add("hop", "learned", R.reduce_step(source, chart, bundle))
        add("hop", "strum", baselines.reduce_track(source, to, res))
        add("hop", "identity", replace(source, difficulty=to))
        if decompose:
            for name, t in _oracles(source, human, chart, meta, part, to, bundle).items():
                add("hop", name, t)
    return rows


# ── Statistics and verdict ──────────────────────────────────────────────────────


def paired(a: dict[str, float], b: dict[str, float]) -> dict[str, Any]:
    """Mean of `a - b` over common songs with the 95% interval of `eval_stats` (none under 8 songs)."""
    return eval_stats.bootstrap_mean([a[s] - b[s] for s in sorted(set(a) & set(b))])


def band_result(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Per feature: in-band rates and the paired (reduced - human) difference; passes at lo >= margin."""
    out: dict[str, Any] = {}
    banded = sorted((r for r in rows if "in_band" in r), key=lambda r: r["song"])
    for f in FEATURES:
        d = [float(r["in_band"][f]) - float(r["human_in_band"][f]) for r in banded]
        boot = eval_stats.bootstrap_mean(d)
        out[f] = {
            "rate": float(np.mean([r["in_band"][f] for r in banded])) if banded else None,
            "human_rate": float(np.mean([r["human_in_band"][f] for r in banded]))
            if banded
            else None,
            "diff": boot,
            "pass": boot["lo"] is not None and boot["lo"] >= BAND_MARGIN - 1e-12,
        }
    out["pass"] = all(out[f]["pass"] for f in FEATURES)
    return out


def cell_verdict(diff_vs_strum: dict[str, Any], band: dict[str, Any]) -> str:
    """S7a section 8.4: learned only if it beats STRUM (interval above 0) and every range passes."""
    lo = diff_vs_strum.get("lo")
    return "learned" if lo is not None and lo > 0 and band["pass"] else "strum"


def _mean_of(rows: list[dict], key: str) -> float | None:
    v = [r[key] for r in rows if r.get(key) is not None]
    return float(np.mean(v)) if v else None


def summarise(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One entry per (part, difficulty, kind): per-method scores, paired differences, verdict."""
    cells: dict[tuple[str, str, str], dict[str, list[dict]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for r in rows:
        cells[r["part"], r["difficulty"], r["kind"]][r["method"]].append(r)
    out = []
    for (part, diff, kind), by in sorted(cells.items()):
        scores = {m: {r["song"]: r["f1"] for r in g} for m, g in by.items()}
        entry: dict[str, Any] = {"part": part, "difficulty": diff, "kind": kind, "methods": {}}
        for m, g in by.items():
            g = sorted(g, key=lambda r: r["song"])
            entry["methods"][m] = {
                "f1": eval_stats.bootstrap_mean([r["f1"] for r in g]),
                "pooled": eval_stats.bootstrap_pooled(g),
                **{
                    k: _mean_of(g, k)
                    for k in (
                        "onset_f1", "onset_f1_50", "lane_f1_50", "chord_agreement",
                        "direction_agreement", "direction_chance", "tom_cymbal_accuracy",
                        "hopo_share", "human_hopo_share", "unseen_trigrams",
                        "human_unseen_trigrams",
                    )
                },
                "per_lane": {
                    ln: float(np.mean(v))
                    for ln, v in _by_lane(g).items()
                },
                "bands": band_result(g),
            }  # fmt: skip
        if "learned" in scores:
            entry["vs_strum"] = paired(scores["learned"], scores.get("strum", {}))
            entry["vs_identity"] = paired(scores["learned"], scores.get("identity", {}))
            if kind == "direct":
                entry["verdict"] = cell_verdict(
                    entry["vs_strum"], entry["methods"]["learned"]["bands"]
                )
        caps = [r["lower_in_expert"] for r in by.get("identity", []) if "lower_in_expert" in r]
        if caps:
            entry["songs_below_cap"] = sum(c < CAP_SHARE for c in caps)
        out.append(entry)
    return out


def _by_lane(rows: Iterable[dict]) -> dict[str, list[float]]:
    out: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        for k, v in r.get("per_lane", {}).items():
            if v is not None:
                out[k].append(v)
    return out


def chain_loss(cells: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Hop F1 minus direct F1 per cell (learned)."""
    f = {
        (c["part"], c["difficulty"], c["kind"]): c["methods"]["learned"]["f1"]["mean"]
        for c in cells
    }
    return [
        {"part": p, "difficulty": d, "chain_loss": v - f[p, d, "direct"]}
        for (p, d, k), v in sorted(f.items())
        if k == "hop" and (p, d, "direct") in f
    ]


def outside_band(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every learned direct chart outside a band (S7a section 8.3)."""
    return [
        {
            "song": r["song"],
            "part": r["part"],
            "difficulty": r["difficulty"],
            "outside": {f: r["values"][f] for f, ok in r["in_band"].items() if not ok},
        }
        for r in rows
        if r["method"] == "learned"
        and r["kind"] == "direct"
        and "in_band" in r
        and not all(r["in_band"].values())
    ]


def table(cells: list[dict[str, Any]]) -> str:
    """Markdown table of the cells."""

    def ci(b: dict | None) -> str:
        if not b or b.get("mean") is None:
            return "-"
        if b.get("lo") is None:
            return f"{b['mean']:.3f} (n<8)"
        return f"{b['mean']:.3f} [{b['lo']:.3f}, {b['hi']:.3f}]"

    lines = [
        "| part | step | kind | n | learned | strum | identity | learned-strum | bands l-h | verdict |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for c in cells:
        m = c["methods"]
        bands = m.get("learned", {}).get("bands", {})
        shown = "/".join(
            f"{bands[f]['diff']['mean']:+.2f}" if bands.get(f, {}).get("diff", {}).get("mean")
            is not None else "-"
            for f in FEATURES
        )  # fmt: skip
        n = m.get("learned", m.get("strum", {})).get("f1", {}).get("n", 0)
        lines.append(
            f"| {c['part']} | {c['difficulty']} | {c['kind']} | {n} | "
            + " | ".join(ci(m.get(k, {}).get("f1")) for k in METHODS)
            + f" | {ci(c.get('vs_strum'))} | {shown} | {c.get('verdict', '-')} |"
        )
    return "\n".join(lines) + "\n"


def decisions(cells: list[dict[str, Any]]) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {p: {d: "strum" for d in R.TARGETS} for p in R.MODEL_PARTS}
    for c in cells:
        if c["kind"] == "direct":
            out[c["part"]][c["difficulty"]] = c["verdict"]
    return out


def counts_by_status(rows: Iterable[dict[str, str]]) -> dict[str, dict[str, int]]:
    out: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        out[r["instrument"]][r["status"]] += 1
    return {k: dict(v) for k, v in out.items()}
