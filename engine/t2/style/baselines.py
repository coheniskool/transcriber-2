"""S7c: baseline difficulty reducers (STRUM's rules) and the note-level agreement metric.

STRUM (MIT, `vendor/strum`, checked in S7c) reduces difficulty in two places, ported here onto our
`Chart` / `Track` model with the same thresholds:

- drums: `src/export/midi.py` `_reduce_to_hard` / `_reduce_to_medium` / `_reduce_to_easy`, chained
  Expert -> Hard -> Medium -> Easy (gap, velocity and lane rules, in milliseconds);
- fretted parts: `scripts/chart_enhancer.py` `apply_difficulty_reduction` (guitar, bass, rhythm; seeded
  random thinning that prefers downbeats, backbeats, on-beats; chord and lane limits) and
  `apply_keys_difficulty_reduction` (keys; keeps runs and on-beats).

The vendored code has no class named `EasyChartGenerator`; `_reduce_to_easy` and the easy branches of the
two enhancer functions are the Easy rules, and they are what is ported.

Interface (fixed by the S7 plan, S7a may amend): `reduce(expert: Chart, to: Difficulty) -> Chart`.
The agreement metric is `metric(reference: Track, predicted: Track) -> dict`; `note_f1` is the interim
one (T10c's onset matcher, one label per lane) until S7a's metric lands, and `evaluate_chart` takes any
callable with the same shape so the swap is one argument.

`identity` (the source chart unchanged) is scored beside STRUM as the floor a reducer must beat.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from t2.bench.onset_f1 import onset_f1
from t2.schema import Chart, Difficulty, DrumHit, Note, NoteFlag, Track

SEED = 42  # STRUM seeds every reducer with 42
HOPS: tuple[tuple[Difficulty, Difficulty], ...] = (
    ("expert", "hard"),
    ("hard", "medium"),
    ("medium", "easy"),
)
DIRECT: tuple[Difficulty, ...] = ("medium", "easy")  # Expert -> X through the interface
PARTS = ("drums", "guitar", "bass", "keys", "rhythm")
_ORDER: tuple[Difficulty, ...] = ("expert", "hard", "medium", "easy")
Metric = Callable[[Track, Track], dict[str, float]]


# ── Reducers ────────────────────────────────────────────────────────────────────


def reduce(expert: Chart, to: Difficulty) -> Chart:
    """Reduce every charted part's Expert track to difficulty `to` (drums chain through Hard, Medium)."""
    if to == "expert":
        raise ValueError("target must be below expert")
    res = expert.tempo.resolution or 192
    out = Chart(
        tempo=expert.tempo,
        format=expert.format,
        sections=expert.sections,
        events=expert.events,
        audio_offset=expert.audio_offset,
        meta=dict(expert.meta),
    )
    for t in expert.tracks:
        if t.difficulty == "expert" and t.part in PARTS:
            out.tracks.append(reduce_track(t, to, res, chain=True))
    return out


def reduce_track(track: Track, to: Difficulty, resolution: int, *, chain: bool = False) -> Track:
    """One reduction hop: apply the rule for `to` to `track` (any source difficulty).

    With `chain`, drums go through every rule between the source and `to` as STRUM does
    (Expert -> Hard -> Medium -> Easy); fretted parts are a single hop either way, as in STRUM.
    """
    if track.part == "drums":
        hits = list(track.hits)
        steps = _ORDER[_ORDER.index(track.difficulty or "expert") + 1 : _ORDER.index(to) + 1]
        for d in steps if chain else (to,):
            hits = _DRUM_RULE[d](hits)
        return Track(part="drums", difficulty=to, hits=hits, settings=dict(track.settings))
    mode = "keys" if track.part == "keys" else "fret"
    return Track(
        part=track.part,
        difficulty=to,
        notes=_reduce_notes(track.notes, to, resolution, mode),
        settings=dict(track.settings),
    )


def _vel(h: DrumHit) -> int:
    if h.velocity is not None:
        return h.velocity
    if NoteFlag.GHOST in h.flags:
        return 1
    return 127 if NoteFlag.ACCENT in h.flags else 100


def _ms(h: DrumHit) -> float:
    return h.time * 1000.0


def _drum_hard(hits: list[DrumHit]) -> list[DrumHit]:
    """STRUM `_reduce_to_hard`: drop ghosts, fast repeats on a lane, every 3rd fast hi-hat."""
    out: list[DrumHit] = []
    last: dict[int, float] = defaultdict(lambda: -1000.0)
    count, prev_hat = 0, -1000.0
    for h in sorted(hits, key=lambda h: h.time):
        if _vel(h) < 60:
            continue
        if _ms(h) - last[h.lane] < (100 if h.lane == 2 else 80):
            continue
        if h.lane == 2:
            if _ms(h) - prev_hat < 150:
                count += 1
                if count % 3 == 0:
                    continue
            else:
                count = 0
            prev_hat = _ms(h)
        out.append(h)
        last[h.lane] = _ms(h)
    return out


def _drum_medium(hits: list[DrumHit]) -> list[DrumHit]:
    """STRUM `_reduce_to_medium`: no double kicks, half the hi-hat, toms only when loud."""
    out: list[DrumHit] = []
    prev_kick = prev_snare = prev_hat = -1000.0
    count = 0
    for h in sorted(hits, key=lambda h: h.time):
        t = _ms(h)
        if h.lane == 0:
            if t - prev_kick < 200:
                continue
            prev_kick = t
        elif h.lane == 1:
            if t - prev_snare < 150:
                continue
            prev_snare = t
        elif h.lane == 2:
            count += 1
            if count % 2 == 0:
                continue
            if t - prev_hat < 180:
                continue
            prev_hat = t
        elif _vel(h) < 80:
            continue
        out.append(h)
    return out


def _drum_easy(hits: list[DrumHit]) -> list[DrumHit]:
    """STRUM `_reduce_to_easy`: kick and snare only, 250 ms per lane and 150 ms between any hits."""
    out: list[DrumHit] = []
    last_lane: dict[int, float] = defaultdict(lambda: -1000.0)
    last_any = -1000.0
    for h in sorted(hits, key=lambda h: h.time):
        if h.lane > 1 or _ms(h) - last_lane[h.lane] < 250 or _ms(h) - last_any < 150:
            continue
        out.append(replace(h, cymbal=False))
        last_lane[h.lane] = last_any = _ms(h)
    return out


_DRUM_RULE: dict[str, Callable[[list[DrumHit]], list[DrumHit]]] = {
    "hard": _drum_hard,
    "medium": _drum_medium,
    "easy": _drum_easy,
}


def _beat_pos(tick: int, res: int) -> float:
    return (tick % (res * 4)) / res  # STRUM assumes 4/4 from tick 0


def _fret_removals(ticks: list[int], res: int) -> dict[str, set[int]]:
    """STRUM `apply_difficulty_reduction`: which Expert onsets each lower difficulty drops."""
    rng = random.Random(SEED)
    drop: dict[str, set[int]] = {"hard": set(), "medium": set(), "easy": set()}
    for tick in ticks:
        pos = _beat_pos(tick, res)
        down = pos < 0.1
        back = abs(pos - 2) < 0.1 or abs(pos - 4) < 0.1
        on_beat = pos % 1.0 < 0.1
        if not down and rng.random() > 0.8:
            drop["hard"].add(tick)
        if not down and not back:
            if rng.random() > 0.5:
                drop["medium"].add(tick)
        elif not down and rng.random() > 0.7:
            drop["medium"].add(tick)
        if not on_beat or rng.random() > 0.4:
            drop["easy"].add(tick)
    return drop


def _keys_keeps(ticks: list[int], res: int) -> dict[str, set[int]]:
    """STRUM `apply_keys_difficulty_reduction` (generate branch): which onsets each difficulty keeps."""
    rng = random.Random(SEED)
    keep: dict[str, set[int]] = {"hard": set(), "medium": set(), "easy": set()}
    prev = -9999
    for tick in ticks:
        pos = _beat_pos(tick, res)
        on_beat, down = pos % 1.0 < 0.15, pos < 0.15
        in_run = tick - prev < res / 2
        prev = tick
        if in_run or on_beat or rng.random() < 0.6:
            keep["hard"].add(tick)
        if (on_beat and rng.random() < 0.5) or down:
            keep["medium"].add(tick)
        if down or (on_beat and rng.random() < 0.35):
            keep["easy"].add(tick)
    return keep


def _reduce_notes(notes: list[Note], to: Difficulty, res: int, mode: str) -> list[Note]:
    by_tick: dict[int, list[Note]] = defaultdict(list)
    for n in notes:
        by_tick[n.tick if n.tick is not None else round(n.onset * 1e6)].append(n)
    ticks = sorted(by_tick)
    out: list[Note] = []
    if mode == "keys":
        keep = _keys_keeps(ticks, res)[to]
        for tick in ticks:
            if tick not in keep:
                continue
            group = by_tick[tick]
            if to == "hard":
                out += group
                continue
            low = min(group, key=lambda n: n.lane if n.lane is not None else 99)
            out.append(replace(low, lane=min(low.lane, 2)) if to == "easy" else low)
        return sorted(out, key=lambda n: n.onset)
    drop = _fret_removals(ticks, res)[to]
    for tick in ticks:
        if tick in drop:
            continue
        group = by_tick[tick]
        lanes = [n.lane for n in group if n.lane is not None]
        low = min(lanes) if lanes else None
        for n in group:
            if to == "hard" and len(group) > 2 and n.lane not in lanes[:2]:
                continue
            if to == "medium" and len(group) > 1 and n.lane != low:
                continue
            if to == "easy":
                if n.lane is None or n.lane > 2:
                    continue
                if len(group) > 1 and n.lane != min(low, 2):
                    continue
            out.append(n)
    return sorted(out, key=lambda n: n.onset)


# ── Agreement metric ────────────────────────────────────────────────────────────


def _onsets(track: Track) -> list[tuple[float, int | None]]:
    return [(h.time, h.lane) for h in track.hits] + [(n.onset, n.lane) for n in track.notes]


def note_f1(reference: Track, predicted: Track, *, tolerance_s: float = 0.03) -> dict[str, float]:
    """Interim note-level agreement: onset plus lane within `tolerance_s`, one-to-one (T10c matcher).

    Expert and the lower difficulty come from the same file and tempo map, so times agree exactly;
    the tolerance only absorbs float rounding and tempo-map edge cases. `onset_f1` ignores the lane.
    """
    ref, pred = _onsets(reference), _onsets(predicted)
    full = onset_f1(ref, pred, tolerance_s=tolerance_s).micro
    bare = onset_f1(
        [(t, None) for t, _ in ref], [(t, None) for t, _ in pred], tolerance_s=tolerance_s
    )
    return {
        "f1": full.f1,
        "precision": full.precision,
        "recall": full.recall,
        "onset_f1": bare.micro.f1,
        "tp": full.tp,
        "fp": full.fp,
        "fn": full.fn,
        "n_ref": full.n_ref,
        "n_pred": full.n_pred,
    }


# ── Evaluation ──────────────────────────────────────────────────────────────────


def _size(t: Track | None) -> int:
    return 0 if t is None else len(t.hits) + len(t.notes)


def evaluate_chart(chart: Chart, metric: Metric = note_f1) -> list[dict[str, Any]]:
    """Score STRUM and the identity floor against the human lower difficulties of one chart.

    Hops (`expert>hard`, `hard>medium`, `medium>easy`) start from the human source track, so each hop
    is scored on its own. Direct rows (`expert>medium`, `expert>easy`, method `strum-direct`) go through
    the `reduce` interface from Expert. A row exists only when source and human target both have notes.
    """
    res = chart.tempo.resolution or 192
    rows: list[dict[str, Any]] = []

    def add(part: str, step: str, method: str, ref: Track, pred: Track) -> None:
        m = metric(ref, pred)
        rows.append(
            {
                "part": part,
                "step": step,
                "method": method,
                **m,
                "density_ratio": m["n_pred"] / m["n_ref"] if m.get("n_ref") else None,
            }
        )

    for part in PARTS:
        for src_d, dst_d in HOPS:
            src, dst = chart.track(part, src_d), chart.track(part, dst_d)  # type: ignore[arg-type]
            if not _size(src) or not _size(dst):
                continue
            step = f"{src_d}>{dst_d}"
            add(part, step, "strum", dst, reduce_track(src, dst_d, res))
            add(part, step, "identity", dst, replace(src, difficulty=dst_d))
        exp = chart.track(part, "expert")
        for dst_d in DIRECT:
            dst = chart.track(part, dst_d)  # type: ignore[arg-type]
            if not _size(exp) or not _size(dst):
                continue
            step = f"expert>{dst_d}"
            pred = reduce(Chart(tempo=chart.tempo, tracks=[exp]), dst_d).tracks[0]
            add(part, step, "strum-direct", dst, pred)
            add(part, step, "identity", dst, replace(exp, difficulty=dst_d))
    return rows


def aggregate(
    rows: list[dict[str, Any]], *, n_boot: int = 1000, seed: int = 20261201
) -> list[dict[str, Any]]:
    """Per (part, step, method): pooled micro F1, mean per-song F1 with a bootstrap interval over songs."""
    import numpy as np

    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[r["part"], r["step"], r["method"]].append(r)
    rng = np.random.default_rng(seed)
    out = []
    for (part, step, method), g in sorted(groups.items()):
        f1 = np.array([r["f1"] for r in g], dtype=float)
        tp, fp, fn = (sum(r[k] for r in g) for k in ("tp", "fp", "fn"))
        micro = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        boots = rng.choice(f1, size=(n_boot, len(f1))).mean(axis=1)
        n_ref = sum(r["n_ref"] for r in g)
        out.append(
            {
                "part": part,
                "step": step,
                "method": method,
                "songs": len(g),
                "mean_f1": float(f1.mean()),
                "ci_low": float(np.percentile(boots, 2.5)),
                "ci_high": float(np.percentile(boots, 97.5)),
                "micro_f1": micro,
                "mean_onset_f1": float(np.mean([r.get("onset_f1", r["f1"]) for r in g])),
                "density_ratio": sum(r["n_pred"] for r in g) / n_ref if n_ref else None,
            }
        )
    return out


# ── Driver ──────────────────────────────────────────────────────────────────────


def run(
    *,
    index_path: Path,
    gold_path: Path,
    out_dir: Path,
    tier: int = 1,
    split: str = "test",
    limit: int | None = None,
) -> dict[str, Any]:
    """Score the baselines on the held-out songs of the gold set (S1 split) and write the report."""
    import pandas as pd

    from t2.charts.chart_reader import read_chart_file
    from t2.charts.crosscheck import song_alias
    from t2.charts.midi_notes import read_midi_chart
    from t2.data.chartio import parse_song_ini

    index = pd.read_parquet(index_path).set_index("id")
    gold = json.loads(gold_path.read_text(encoding="utf-8"))
    songs = sorted(
        (s for s in gold if s["tier"] == tier and s["split"] == split), key=lambda s: s["id"]
    )
    rows: list[dict[str, Any]] = []
    errors: dict[str, str] = {}
    used = 0
    for s in songs:
        if limit and used >= limit:
            break
        alias = song_alias(s["id"])
        try:
            folder = Path(index.loc[s["id"], "path"])
            ini = parse_song_ini(folder / "song.ini")
            if str(index.loc[s["id"], "chart_format"]) == "mid":
                chart = read_midi_chart(folder / "notes.mid", ini)
            else:
                chart = read_chart_file(folder / "notes.chart", ini)
            song_rows = evaluate_chart(chart)
        except Exception as e:  # noqa: BLE001 - one bad song must not stop the run; the report lists it
            errors[alias] = f"{type(e).__name__}: {e}"[:200]
            continue
        used += 1
        rows += [{"song": alias, **r} for r in song_rows]
    report = {
        "tier": tier,
        "split": split,
        "songs_in_split": len(songs),
        "songs_scored": used,
        "errors": errors,
        "metric": "note_f1 (T10c onset matcher, lane label, tolerance 30 ms)",
        "aggregate": aggregate(rows),
        "rows": rows,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "s7c-baselines.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="S7c baseline reducers on the held-out split")
    p.add_argument(
        "--index", type=Path, default=Path(r"F:\transcriber-2\datasets\ch-index.parquet")
    )
    p.add_argument("--gold", type=Path, default=Path(r"F:\transcriber-2\style\gold-set.json"))
    p.add_argument("--out", type=Path, default=Path(r"F:\transcriber-2\style\s7c"))
    p.add_argument("--tier", type=int, default=1)
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args()
    rep = run(
        index_path=a.index,
        gold_path=a.gold,
        out_dir=a.out,
        tier=a.tier,
        split=a.split,
        limit=a.limit,
    )
    print(
        f"scored {rep['songs_scored']}/{rep['songs_in_split']} songs, {len(rep['errors'])} errors"
    )
    for r in rep["aggregate"]:
        print(
            f"{r['part']:7} {r['step']:15} {r['method']:12} n={r['songs']:3} "
            f"F1 {r['mean_f1']:.3f} [{r['ci_low']:.3f},{r['ci_high']:.3f}] micro {r['micro_f1']:.3f} "
            f"dens {r['density_ratio']:.2f}"
        )


if __name__ == "__main__":
    main()
