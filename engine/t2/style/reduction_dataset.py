"""S7b: difficulty-reduction pairs (Expert>Hard>Medium>Easy) from the gold set, split as S1 split it.

For each gold song of the chosen tier, S2's readers parse the chart and every part that has two
adjacent difficulties yields one pair per step: `expert>hard`, `hard>medium`, `medium>easy`. A pair holds
the source and target notes as tick rows, so the reducer (S7a's `reduce(expert, to)`) can be trained and
scored without re-parsing. Rows are written per split to `<out>/<split>.jsonl.gz`, one pair per line, with
hash aliases instead of titles (`aliases.json` maps back, outside git).

Row formats (ticks are the chart's own; `res` is ticks per quarter note):
- fret / keys part: `[tick, tick_end, lane, kind]`, kind `s`/`h`/`t` (strum, HOPO, tap) or `""`;
- drums: `[tick, lane, cymbal, flags]`.

Run: `python -m t2.style.reduction_dataset` from `engine/` (CPU only; `--tier`, `--limit`, `--out`).
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from t2.schema import Chart, Track
from t2.style.index import check_gold

#: Chain of steps, highest difficulty first.
STEPS = (("expert", "hard"), ("hard", "medium"), ("medium", "easy"))
#: Parts that have difficulties and notes to reduce. Vocals and pro/GHL parts are not reduced.
PARTS = ("guitar", "bass", "rhythm", "guitar_coop", "drums", "keys")
SPLITS = ("train", "val", "test")
_SPAN_KINDS = ("star_power", "solo", "fill")
_KIND = {"strum": "s", "hopo": "h", "tap": "t"}


def alias(song_id: str) -> str:
    """Short stable id for files committed or shared (same function as S2d's report)."""
    from t2.charts.crosscheck import song_alias

    return song_alias(song_id)


def _rows(track: Track) -> list[list[Any]]:
    if track.part == "drums":
        return [
            [h.tick, h.lane, h.cymbal, sorted(str(f.value) for f in h.flags)]
            for h in sorted(track.hits, key=lambda h: (h.tick or 0, h.lane))
        ]
    return [
        [
            n.tick,
            n.tick_end if n.tick_end is not None else n.tick,
            n.lane,
            _KIND.get(n.kind or "", ""),
        ]
        for n in sorted(track.notes, key=lambda n: (n.tick or 0, n.lane or 0))
    ]


def _spans(track: Track) -> list[list[Any]]:
    return [
        [s.kind.value, s.tick, s.tick_end]
        for s in track.spans
        if s.kind.value in _SPAN_KINDS and s.tick is not None
    ]


def _has_events(t: Track | None) -> bool:
    return t is not None and bool(t.hits if t.part == "drums" else t.notes)


def pairs_from_chart(chart: Chart) -> list[dict[str, Any]]:
    """All adjacent-difficulty pairs of a parsed chart. A step is skipped when either side has no events."""
    out: list[dict[str, Any]] = []
    for part in PARTS:
        for src, dst in STEPS:
            a, b = chart.track(part, src), chart.track(part, dst)  # type: ignore[arg-type]
            if not (_has_events(a) and _has_events(b)):
                continue
            out.append(
                {
                    "part": part,
                    "src": src,
                    "dst": dst,
                    "from": _rows(a),
                    "to": _rows(b),
                    "src_spans": _spans(a),
                }
            )
    return out


def _song_meta(chart: Chart) -> dict[str, Any]:
    tm = chart.tempo
    return {
        "res": tm.resolution,
        "tempos": [[c.tick, round(c.bpm, 3)] for c in tm.tempos],
        "ts": [[t.tick, t.numerator, t.denominator] for t in tm.time_signatures],
        "format": chart.format,
    }


def check_dataset(
    songs: list[dict[str, Any]], cap: int, gold: dict[str, dict[str, Any]] | None = None
) -> list[str]:
    """AC-S11 on the dataset's songs (one record each): artist cap, no song in two splits, and, given
    the gold set by id, every song keeps the split S1 gave it. Empty list = sound."""
    problems = check_gold(songs, cap)
    if gold is not None:
        for s in songs:
            g = gold.get(s["id"])
            if g is None:
                problems.append(f"song {s['id']!r} not in the gold set")
            elif g["split"] != s["split"]:
                problems.append(
                    f"song {s['id']!r} split {s['split']} differs from gold {g['split']}"
                )
    return problems


def build_dataset(
    gold: list[dict[str, Any]],
    load: Callable[[dict[str, Any]], Chart | None],
    out_dir: Path,
    *,
    tier: int = 1,
    cap: int = 10,
    limit: int | None = None,
) -> dict[str, Any]:
    """Write the pairs of every gold song of `tier`. `load(song)` returns the parsed chart or None.

    Returns {counts, ac_s11_problems}; also writes counts.json and aliases.json to `out_dir`.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    songs = sorted((s for s in gold if s["tier"] == tier), key=lambda s: s["id"])
    if limit:
        songs = songs[:limit]
    pair_counts: dict[str, Counter[str]] = defaultdict(Counter)
    note_counts: dict[str, Counter[str]] = defaultdict(Counter)
    songs_per_part: Counter[str] = Counter()
    per_split: Counter[str] = Counter()
    pairs_per_split: Counter[str] = Counter()
    failed: Counter[str] = Counter()
    kept: list[dict[str, Any]] = []
    aliases: dict[str, str] = {}
    with ExitStack() as stack:
        files = {
            sp: stack.enter_context(gzip.open(out_dir / f"{sp}.jsonl.gz", "wt", encoding="utf-8"))
            for sp in SPLITS
        }
        for s in songs:
            try:
                chart = load(s)
                pairs = pairs_from_chart(chart) if chart is not None else []
            except Exception as e:  # noqa: BLE001 - one bad song must not stop the run; counted by type
                failed[type(e).__name__] += 1
                continue
            if not pairs:
                failed["no-pairs" if chart is not None else "unreadable"] += 1
                continue
            a = alias(s["id"])
            aliases[a] = s["id"]
            meta = _song_meta(chart)  # type: ignore[arg-type]
            for p in pairs:
                row = {"alias": a, "split": s["split"], "tier": s["tier"], **meta, **p}
                files[s["split"]].write(json.dumps(row, separators=(",", ":")) + "\n")
                step = f"{p['src']}>{p['dst']}"
                pair_counts[p["part"]][step] += 1
                note_counts[p["part"]][step] += len(p["from"])
                pairs_per_split[s["split"]] += 1
            for part in {p["part"] for p in pairs}:
                songs_per_part[part] += 1
            per_split[s["split"]] += 1
            kept.append(s)
    problems = check_dataset(kept, cap, {g["id"]: g for g in gold})
    counts = {
        "tier": tier,
        "songs": len(kept),
        "songs_failed": sum(failed.values()),
        "failed_by_reason": dict(failed),
        "songs_per_split": dict(per_split),
        "pairs_per_split": dict(pairs_per_split),
        "songs_per_part": dict(songs_per_part),
        "pairs": {p: dict(c) for p, c in pair_counts.items()},
        "source_notes": {p: dict(c) for p, c in note_counts.items()},
    }
    (out_dir / "counts.json").write_text(
        json.dumps({**counts, "ac_s11_problems": problems}, indent=1), encoding="utf-8"
    )
    (out_dir / "aliases.json").write_text(json.dumps(aliases, indent=1), encoding="utf-8")
    return {"counts": counts, "ac_s11_problems": problems}


def make_loader(index_path: Path) -> Callable[[dict[str, Any]], Chart | None]:
    """Loader over T4b's index: folder from the parquet's `path`, reader by `chart_format`."""
    import pandas as pd

    from t2.charts.chart_reader import read_chart_file
    from t2.charts.midi_notes import read_midi_chart
    from t2.data.chartio import parse_song_ini

    index = pd.read_parquet(index_path).set_index("id")

    def load(s: dict[str, Any]) -> Chart | None:
        if s["id"] not in index.index:
            return None
        folder = Path(index.loc[s["id"], "path"])
        fmt = str(index.loc[s["id"], "chart_format"])
        ini = parse_song_ini(folder / "song.ini") if (folder / "song.ini").exists() else {}
        if fmt == "mid":
            return read_midi_chart(folder / "notes.mid", ini)
        return read_chart_file(folder / "notes.chart", ini)

    return load


def main(argv: list[str] | None = None) -> int:
    from t2 import config

    ap = argparse.ArgumentParser(description="S7b: build the reduction dataset")
    ap.add_argument("--tier", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="first N songs only (smoke runs)")
    ap.add_argument("--out", type=Path, default=config.data_root() / "style" / "reduction")
    ap.add_argument("--gold", type=Path, default=config.data_root() / "style" / "gold-set.json")
    ap.add_argument("--index", type=Path, default=config.datasets_dir() / "ch-index.parquet")
    args = ap.parse_args(argv)
    gold = json.loads(args.gold.read_text(encoding="utf-8"))
    res = build_dataset(gold, make_loader(args.index), args.out, tier=args.tier, limit=args.limit)
    json.dump({"out": str(args.out), **res}, sys.stdout, indent=1)
    sys.stdout.write("\n")
    return 1 if res["ac_s11_problems"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
