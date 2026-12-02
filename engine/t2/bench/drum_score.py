"""Drum onset F1 against a Clone Hero chart (T10c): `t2 bench drums --pred analysis.json --chart <folder>`.

Reads the Expert drums of a T4b audio-matched chart folder (`notes.mid` preferred, else `notes.chart`,
same rule as `chartio.parse_chart_file`), converts ticks to seconds with the chart's tempo map, maps
chart notes onto the `DrumHit` lane vocabulary, and scores predicted `DrumHit`s with the generic
`t2.bench.onset_f1` (+-100 ms, one-to-one, global offset search; method cited there, after STRUM's
`eval_benchmark.py`). S2's parser does not exist yet, so the lane-aware reading lives here and reuses
`chartio`'s tempo map and text helpers; S2 can replace `read_chart_drums` without touching the scoring.

Lane mapping (the `DrumHit.lane` / `.chart` drum numbers of `t2.schema.events`; a score label is the lane):

| lane | name   | .mid Expert note | .chart N | pro-drums marker                          |
|------|--------|------------------|----------|-------------------------------------------|
| 0    | kick   | 96  (95 = 2x)    | 0  (32 = 2x) | none                                  |
| 1    | snare  | 97               | 1        | none                                      |
| 2    | yellow | 98               | 2        | hi-hat is a yellow cymbal; tom if marked  |
| 3    | blue   | 99               | 3        | ride is a blue cymbal; tom if marked      |
| 4    | green  | 100              | 4        | crash is a green cymbal; tom if marked    |
| 5    | green (5-lane) | n/a      | 5        | 5-lane drums only; lane 4 is then orange  |

Pro-drums cymbal/tom (`DrumHit.cymbal`): .mid yellow/blue/green are cymbals unless a tom marker note
(110 yellow, 111 blue, 112 green) is held at that tick. .chart yellow/blue/green are toms unless a cymbal
marker (N 66 yellow, 67 blue, 68 green) is at that tick; a chart with no cymbal marker at all gives
`cymbal=None` (no pro information). Cymbal vs tom is not part of the default label; pass
`split_cymbal=True` to score yellow/blue/green as `2c`/`2t` etc. (a prediction with `cymbal=None` is then `2?`
and matches nothing, so only use it when the predictor reports cymbals).

Choices that change what the number means:
- Only Expert is read, and only gems: 2x kick (note 95 / N 32) is dropped unless `include_double_kick`
  (STRUM's eval also keeps only the five Expert lanes, and its predictions have no 2x kick).
- Two charted hits at the same tick and lane collapse to one.
- 5-lane charts (any N 5 in the file) are scored lane-for-lane and flagged `five_lane` in the result;
  lane 4 is orange there, so their lane-4 numbers are not comparable to STRUM's 4-lane output.
- Chart time is seconds from chart tick 0. song.ini `delay` is not applied: the global offset search
  absorbs it (T4b's median match offset is 0.035 s) and the best offset is reported.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mido

from t2.bench.onset_f1 import (
    DEFAULT_MAX_OFFSET_S,
    DEFAULT_STEP_S,
    DEFAULT_TOLERANCE_S,
    OnsetResult,
    score_onsets,
)
from t2.data.chartio import _EVENT_RE, _SECTION_RE, _TempoMap, read_text
from t2.schema.events import DrumHit, NoteFlag

LANE_NAMES = {0: "kick", 1: "snare", 2: "yellow", 3: "blue", 4: "green", 5: "green5"}

_MID_LANES = {96: 0, 97: 1, 98: 2, 99: 3, 100: 4}
_MID_DOUBLE_KICK = 95
_MID_TOM_MARKER = {110: 2, 111: 3, 112: 4}  # marker note -> the lane it turns into a tom
_CHART_CYMBAL_MARKER = {66: 2, 67: 3, 68: 4}
_CHART_LANES = {0, 1, 2, 3, 4, 5}
_CHART_DOUBLE_KICK = 32


@dataclass(slots=True)
class DrumReference:
    hits: list[DrumHit]
    fmt: str
    five_lane: bool = False
    dropped_double_kick: int = 0
    end_s: float = 0.0


def _dedupe(hits: list[DrumHit]) -> list[DrumHit]:
    seen: set[tuple[int | None, int]] = set()
    out = []
    for h in sorted(hits, key=lambda h: (h.tick or 0, h.lane)):
        key = (h.tick, h.lane)
        if key not in seen:
            seen.add(key)
            out.append(h)
    return out


def _read_mid(path: Path, include_double_kick: bool) -> DrumReference:
    mf = mido.MidiFile(str(path), clip=True)
    ppq = mf.ticks_per_beat or 480
    tempos: list[tuple[int, float]] = []
    gems: list[tuple[int, int]] = []  # (tick, note)
    tom_spans: dict[int, list[list[int]]] = {110: [], 111: [], 112: []}
    end_tick = 0
    for tr in mf.tracks:
        tick, name = 0, ""
        local_gems: list[tuple[int, int]] = []
        local_tom: dict[int, list[list[int]]] = {110: [], 111: [], 112: []}
        for msg in tr:
            tick += msg.time
            if msg.type == "set_tempo":
                tempos.append((tick, msg.tempo / 1e6))
            elif msg.type == "track_name" and not name:
                name = msg.name.strip().upper()
            elif msg.type in ("note_on", "note_off"):
                on = msg.type == "note_on" and msg.velocity > 0
                if msg.note in local_tom:
                    if on:
                        local_tom[msg.note].append([tick, 1 << 60])
                    elif local_tom[msg.note] and local_tom[msg.note][-1][1] == 1 << 60:
                        local_tom[msg.note][-1][1] = tick
                elif on and (msg.note in _MID_LANES or msg.note == _MID_DOUBLE_KICK):
                    local_gems.append((tick, msg.note))
        if name == "PART DRUMS":
            gems, tom_spans = local_gems, local_tom
            end_tick = tick
    tm = _TempoMap(ppq, tempos)
    has_markers = any(tom_spans.values())
    hits: list[DrumHit] = []
    dropped = 0
    for t, note in gems:
        if note == _MID_DOUBLE_KICK:
            if not include_double_kick:
                dropped += 1
                continue
            hits.append(DrumHit(tm.at(t), 0, tick=t, flags=(NoteFlag.DOUBLE_KICK,)))
            continue
        lane = _MID_LANES[note]
        cymbal = None
        if lane >= 2:
            # pro drums: cymbal unless a tom marker is held. With no marker anywhere the file carries no pro
            # information (R10 `pro_markers_missing`): cymbal stays None instead of reading every hit as a cymbal.
            marker = 110 + lane - 2
            is_tom = any(a <= t < b for a, b in tom_spans[marker])
            cymbal = not is_tom
        hits.append(
            DrumHit(tm.at(t), lane, cymbal=cymbal if has_markers else None, tick=t)
        )
    return DrumReference(_dedupe(hits), "mid", False, dropped, tm.at(end_tick))


def _read_chart(path: Path, include_double_kick: bool) -> DrumReference:
    text = read_text(path)
    resolution = 192
    bpms: list[tuple[int, float]] = []
    section = ""
    gems: list[tuple[int, int]] = []
    cymbal_ticks: dict[int, set[int]] = {2: set(), 3: set(), 4: set()}
    last_tick = 0
    for line in text.splitlines():
        m = _SECTION_RE.match(line.strip())
        if m:
            section = m.group(1)
            continue
        if section == "Song":
            k, _, v = line.partition("=")
            if k.strip().lower() == "resolution" and v.strip().isdigit():
                resolution = int(v.strip())
            continue
        em = _EVENT_RE.match(line)
        if not em:
            continue
        tick, kind, rest = int(em.group(1)), em.group(2), em.group(3).split()
        if section == "SyncTrack":
            if kind == "B" and rest and rest[0].isdigit() and int(rest[0]) > 0:
                bpms.append((tick, int(rest[0]) / 1000.0))
            continue
        if section != "ExpertDrums":
            continue
        last_tick = max(last_tick, tick)
        if kind != "N" or not rest or not rest[0].isdigit():
            continue
        n = int(rest[0])
        if n in _CHART_CYMBAL_MARKER:
            cymbal_ticks[_CHART_CYMBAL_MARKER[n]].add(tick)
        elif n in _CHART_LANES or n == _CHART_DOUBLE_KICK:
            gems.append((tick, n))
    tm = _TempoMap(resolution, [(t, 60.0 / b) for t, b in bpms] or [(0, 0.5)])
    has_markers = any(cymbal_ticks.values())
    hits: list[DrumHit] = []
    dropped = 0
    for t, n in gems:
        if n == _CHART_DOUBLE_KICK:
            if not include_double_kick:
                dropped += 1
                continue
            hits.append(DrumHit(tm.at(t), 0, tick=t, flags=(NoteFlag.DOUBLE_KICK,)))
            continue
        cymbal = (t in cymbal_ticks[n]) if (has_markers and 2 <= n <= 4) else None
        hits.append(DrumHit(tm.at(t), n, cymbal=cymbal, tick=t))
    five = any(n == 5 for _, n in gems)
    return DrumReference(_dedupe(hits), "chart", five, dropped, tm.at(last_tick))


def read_chart_drums(chart: Path, *, include_double_kick: bool = False) -> DrumReference:
    """Expert drums of a chart folder (or a notes.mid / notes.chart file) as `DrumHit`s in chart seconds."""
    chart = Path(chart)
    if chart.is_dir():
        mid, txt = chart / "notes.mid", chart / "notes.chart"
        chart = mid if mid.is_file() else txt
    if not chart.is_file():
        raise FileNotFoundError(f"no notes.mid or notes.chart in {chart}")
    if chart.suffix.lower() == ".mid":
        return _read_mid(chart, include_double_kick)
    return _read_chart(chart, include_double_kick)


def hits_from_analysis(path: Path) -> list[DrumHit]:
    """The drums hits of an `analysis.json` (`parts["drums"]`); raises if the drums stage did not finish."""
    from t2.schema.io import load

    af = load(path)
    det = af.parts.get("drums")
    if det is None or det.value is None:
        why = det.error if det is not None and det.error else "no drums part"
        raise ValueError(f"{path}: no drum hits ({why})")
    return list(det.value.hits)


def hit_label(h: DrumHit, split_cymbal: bool = False) -> Any:
    """Score label of a hit: its lane, or `2c`/`2t`/`2?` with `split_cymbal` (lanes 2-4 only)."""
    if not split_cymbal or h.lane < 2:
        return h.lane
    return f"{h.lane}{'?' if h.cymbal is None else ('c' if h.cymbal else 't')}"


def score_drums(
    predicted: list[DrumHit],
    reference: list[DrumHit],
    *,
    tolerance_s: float = DEFAULT_TOLERANCE_S,
    max_offset_s: float = DEFAULT_MAX_OFFSET_S,
    step_s: float = DEFAULT_STEP_S,
    search: bool = True,
    split_cymbal: bool = False,
) -> OnsetResult:
    """Onset F1 per drum lane (+ micro) of `predicted` against `reference` hits."""
    ref = [(h.time, hit_label(h, split_cymbal)) for h in reference]
    pred = [(h.time, hit_label(h, split_cymbal)) for h in predicted]
    return score_onsets(
        ref, pred, tolerance_s=tolerance_s, max_offset_s=max_offset_s, step_s=step_s, search=search
    )


def score_drums_vs_chart(
    predicted: list[DrumHit],
    chart: Path,
    *,
    include_double_kick: bool = False,
    **kw: Any,
) -> tuple[OnsetResult, DrumReference]:
    """`score_drums` against the Expert drums of a T4b chart folder."""
    ref = read_chart_drums(chart, include_double_kick=include_double_kick)
    return score_drums(predicted, ref.hits, **kw), ref


# ── Controls: self score, known shift, shuffled floor ───────────────────────────


def shifted(hits: list[DrumHit], seconds: float) -> list[DrumHit]:
    return [DrumHit(h.time + seconds, h.lane, h.velocity, h.confidence, h.cymbal) for h in hits]


def shuffled(hits: list[DrumHit], seed: int = 20261111) -> list[DrumHit]:
    """Same lanes and count, onset times redrawn uniformly over the chart's span (fixed seed)."""
    rng = random.Random(seed)
    if not hits:
        return []
    lo, hi = min(h.time for h in hits), max(h.time for h in hits)
    return [DrumHit(rng.uniform(lo, hi), h.lane, h.velocity, h.confidence, h.cymbal) for h in hits]


def controls(
    reference: list[DrumHit], *, shift_s: float = 0.040, seed: int = 20261111, **kw: Any
) -> dict[str, OnsetResult]:
    """Self-score, the chart shifted by `shift_s`, and the shuffled chart; all with the offset search."""
    return {
        "self": score_drums(reference, reference, **kw),
        "shifted": score_drums(shifted(reference, shift_s), reference, **kw),
        "shuffled": score_drums(shuffled(reference, seed), reference, **kw),
    }


# ── T4b selection ───────────────────────────────────────────────────────────────


def select_t4b_songs(
    index: Path, *, tier: int = 1, n: int = 5, min_drum_notes: int = 200
) -> list[dict]:
    """Audio-matched songs from the T4b index with Expert drums: rows as dicts (id, path, tier, ...).

    Audio-matched = `match_pass` true (T4b's chart-vs-audio check). Ordered by id for reproducibility.
    The CH library is read-only; only `path` is returned, nothing is opened here.
    """
    import pandas as pd

    df = pd.read_parquet(index)
    ok = (
        (df["tier"] == tier)
        & (df["match_pass"] == True)
        & df["diffs_drums"].fillna("").str.contains("X")
        & (df["notes_drums"].fillna(0) >= min_drum_notes)
    )
    return df[ok].sort_values("id").head(n).to_dict("records")


# ── CLI ─────────────────────────────────────────────────────────────────────────


def _summary(res: OnsetResult) -> str:
    lines = [
        f"  offset {res.best_offset_s * 1000:+.0f} ms, tolerance {res.tolerance_s * 1000:.0f} ms"
    ]
    for label, s in res.per_label.items():
        name = LANE_NAMES.get(label, str(label)) if isinstance(label, int) else label
        lines.append(
            f"  {name:<8} P {s.precision:.3f}  R {s.recall:.3f}  F1 {s.f1:.3f}  "
            f"(tp {s.tp}, fp {s.fp}, fn {s.fn})"
        )
    m = res.micro
    lines.append(f"  {'micro':<8} P {m.precision:.3f}  R {m.recall:.3f}  F1 {m.f1:.3f}")
    return "\n".join(lines)


def check_input(pred: Path) -> None:
    """R1: refuse a prediction made from a lone backing file that has instrument stems beside it."""
    from t2.ingest.guard import check_lone_backing
    from t2.schema.io import load

    src = load(pred).source
    if src.kind == "file" and Path(src.uri).is_file():
        check_lone_backing(Path(src.uri))


def run_cli(args: argparse.Namespace) -> int:
    from t2.ingest import InputError

    try:
        check_input(args.pred)
    except InputError as e:
        print(f"refused: {e.message} ({e.remedy})", file=sys.stderr)
        return 1
    hits = hits_from_analysis(args.pred)
    res, ref = score_drums_vs_chart(
        hits,
        args.chart,
        include_double_kick=args.include_double_kick,
        tolerance_s=args.tolerance_ms / 1000.0,
        max_offset_s=args.max_offset_ms / 1000.0,
        step_s=args.step_ms / 1000.0,
        search=not args.no_offset_search,
        split_cymbal=args.split_cymbal,
    )
    print(f"{args.chart}: {len(ref.hits)} reference hits ({ref.fmt}), {len(hits)} predicted")
    if ref.five_lane:
        print("  note: 5-lane chart, lane 4 is orange")
    print(_summary(res))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(
                {
                    "chart": str(args.chart),
                    "pred": str(args.pred),
                    "five_lane": ref.five_lane,
                    **res.to_dict(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return 0


def register(sub: argparse._SubParsersAction) -> None:
    """Add `t2 bench drums`."""
    bench = sub.choices.get("bench") or sub.add_parser("bench", help="benchmarks")
    bs = getattr(bench, "_t2_sub", None)
    if bs is None:
        bs = bench.add_subparsers(dest="bench_command", required=True)
        bench._t2_sub = bs
    p = bs.add_parser("drums", help="drum onset F1 of an analysis.json against a CH chart folder")
    p.add_argument("--pred", type=Path, required=True, help="analysis.json with parts.drums")
    p.add_argument(
        "--chart", type=Path, required=True, help="CH song folder (or notes.mid/notes.chart)"
    )
    p.add_argument("--tolerance-ms", type=float, default=DEFAULT_TOLERANCE_S * 1000)
    p.add_argument("--max-offset-ms", type=float, default=DEFAULT_MAX_OFFSET_S * 1000)
    p.add_argument("--step-ms", type=float, default=DEFAULT_STEP_S * 1000)
    p.add_argument("--no-offset-search", action="store_true")
    p.add_argument("--split-cymbal", action="store_true")
    p.add_argument("--include-double-kick", action="store_true")
    p.add_argument("--out", type=Path, default=None, help="write the result as JSON")
    p.set_defaults(func=run_cli)


if __name__ == "__main__":  # pragma: no cover
    ap = argparse.ArgumentParser()
    register(ap.add_subparsers(dest="command"))
    ns = ap.parse_args()
    sys.exit(ns.func(ns))
