"""S4c gameplay facts per chart (tasks/plan.md S4c, v5 A2): what T17f's prior is built from.

One record per song, read from the Expert tracks and the lead vocal. Star power: phrases per minute, length and gap in beats,
share starting on a downbeat, share whose first note is on a downbeat, share ending on a sustain. Drum
fills (`SpanKind.FILL`; a Big Rock Ending is a different span): length, start-to-start spacing, gap to the
previous fill, gap after the preceding star power phrase. Song: section count, shortest section, Big Rock
Ending. Per-chart values are medians or shares over that chart's phrases, so one song is one sample.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from t2.schema import Chart, SpanKind, Track
from t2.style import features

PARTS = ("guitar", "bass", "rhythm", "keys", "drums", "vocals")
#: A phrase starts "on a downbeat" within this many beats of a bar line (a 32nd note).
DOWNBEAT_TOL_BEATS = 0.125


def on_downbeat(tick: int, ctx: features.Ctx) -> bool:
    start, length = ctx.ts[0]
    for t, m in ctx.ts:
        if t > tick:
            break
        start, length = t, m
    pos = (tick - start) % length
    return min(pos, length - pos) <= ctx.res * DOWNBEAT_TOL_BEATS


def _median(values: list[float]) -> float | None:
    return float(np.median(values)) if values else None


def _share(flags: list[bool]) -> float | None:
    return float(np.mean(flags)) if flags else None


def _spans(track: Track, kind: SpanKind) -> list:
    out = [
        s for s in track.spans if s.kind == kind and s.tick is not None and s.tick_end is not None
    ]
    return sorted(out, key=lambda s: s.tick)


def part_facts(track: Track, ctx: features.Ctx) -> dict[str, float | None]:
    on = features.track_onsets(track)
    res = ctx.res
    mins = ctx.duration_s / 60.0
    sp = _spans(track, SpanKind.STAR_POWER)
    first_down, ends_sus = [], []
    for s in sp:
        inside = [o for o in on if s.tick <= o.tick < s.tick_end]
        if inside:
            first_down.append(on_downbeat(inside[0].tick, ctx))
            if track.part != "vocals":  # every sung note has a length: not a sustain
                ends_sus.append(inside[-1].sus > 0)
    f: dict[str, float | None] = {
        "sp_per_min": len(sp) / mins,
        "sp_len_beats": _median([(s.tick_end - s.tick) / res for s in sp]),
        "sp_gap_beats": _median([(b.tick - a.tick_end) / res for a, b in itertools.pairwise(sp)]),
        "sp_on_downbeat_share": _share([on_downbeat(s.tick, ctx) for s in sp]),
        "sp_first_note_on_downbeat_share": _share(first_down),
        "sp_ends_on_sustain_share": _share(ends_sus),
    }
    if track.part != "drums":
        return f
    fills = _spans(track, SpanKind.FILL)
    after = []
    for x in fills:
        ends = [s.tick_end for s in sp if s.tick_end <= x.tick]
        if ends:
            after.append((x.tick - max(ends)) / res)
    f.update(
        fill_per_min=len(fills) / mins,
        fill_len_beats=_median([(s.tick_end - s.tick) / res for s in fills]),
        fill_spacing_beats=_median([(b.tick - a.tick) / res for a, b in itertools.pairwise(fills)]),
        fill_gap_beats=_median([(b.tick - a.tick_end) / res for a, b in itertools.pairwise(fills)]),
        fill_after_sp_beats=_median(after),
        fill_overlaps_sp_share=_share(
            [any(s.tick < x.tick_end and x.tick < s.tick_end for s in sp) for x in fills]
        ),
    )
    return f


def chart_facts(chart: Chart) -> dict[str, Any]:
    ctx = features.make_ctx(chart)
    parts = {}
    for t in chart.tracks:
        if t.part in PARTS and t.difficulty in ("expert", None):  # vocals have no difficulty
            parts[t.part] = part_facts(t, ctx)
            parts[t.part]["has_bre"] = float(
                any(s.kind == SpanKind.BIG_ROCK_ENDING for s in t.spans)
            )
    lens_b, lens_s = [], []
    for tick, start, end, _name in ctx.sections:
        if end > start:
            lens_s.append(end - start)
            lens_b.append(float(ctx.anchors.tick(end) - tick) / ctx.res)
    song = {
        "section_count": float(len(ctx.sections)),
        "sections_per_min": len(ctx.sections) / (ctx.duration_s / 60.0),
        "section_min_beats": min(lens_b) if lens_b else None,
        "section_min_s": min(lens_s) if lens_s else None,
        "has_bre": float(
            any(s.kind == SpanKind.BIG_ROCK_ENDING for t in chart.tracks for s in t.spans)
        ),
    }
    return {"parts": parts, "song": song}


def process_song(job: Mapping[str, Any]) -> dict[str, Any]:
    """`job`: id, path, chart_format. Never raises: a failure is an `error` in the record."""
    try:
        chart, _ = features._read(Path(job["path"]), str(job.get("chart_format", "")))
        return {"id": job["id"], **chart_facts(chart)}
    except Exception as e:  # noqa: BLE001 - one bad song must not stop the run
        return {"id": job["id"], "parts": {}, "song": {}, "error": f"{type(e).__name__}: {e}"[:300]}
