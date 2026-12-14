"""Checkpoint 2.5 re-counts Aaron asked for (2026-12-14), on the S4b mining songs (train split, gate-passed).

C06: drum star power phrases against fills. `touches_fill` (the published check) counts a shared boundary as
touching; "overlap" needs a shared span (abutting does not count).
C13: capital letters at HARM2 phrase starts. S4b takes HARM2's first note in each phrase; the re-read counts
a phrase only when HARM2 starts it together with HARM1 (same tick), so a HARM2 line joining part-way is not
taken for a phrase start.
Reads only; writes `<data>/style/mining/cp25-recounts.json`. CPU only, a few minutes.

    python scripts/cp25_recounts.py [--data DIR] [--workers N]
"""

from __future__ import annotations

import argparse
import bisect
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd

from t2 import config
from t2.schema import SpanKind
from t2.style import bins, mine
from t2.style.features import _read
from t2.style.index import load_tiers
from t2.style.rules import FUNCTIONS

RULE = "pub.drums.all.sp_not_touching_fill"


def phrase_counts(track: Any) -> tuple[int, int, int]:
    """(star power phrases, phrases not touching a fill, phrases not overlapping a fill) of one track."""
    spans = [s for s in track.spans if s.tick is not None and s.tick_end is not None]
    fills = [s for s in spans if s.kind == SpanKind.FILL]
    sps = [s for s in spans if s.kind == SpanKind.STAR_POWER]
    touch = sum(not any(f.tick <= s.tick_end and s.tick <= f.tick_end for f in fills) for s in sps)
    over = sum(not any(f.tick < s.tick_end and s.tick < f.tick_end for f in fills) for s in sps)
    return len(sps), touch, over


def capital_counts(chart: Any) -> dict[str, tuple[int, int]]:
    """`{reading: (phrase starts, capitalised)}` for HARM2: as S4b reads it, and only starts shared with HARM1."""
    tracks: dict[str, Any] = {}
    for tr in chart.tracks:
        if tr.part in ("harm1", "harm2"):
            tracks.setdefault(tr.part, tr)
    if len(tracks) < 2:
        return {}

    def firsts(tr: Any) -> list[int | None]:
        ticks = sorted(n.tick for n in tr.notes if n.tick is not None)
        out = []
        for s in phrases:
            i = bisect.bisect_left(ticks, s.tick)
            out.append(ticks[i] if i < len(ticks) and ticks[i] < s.tick_end else None)
        return out

    lyrics = {x.tick: x.text for x in tracks["harm2"].lyrics if x.tick is not None}
    out = {}
    for name, own, shared_only in (("as_mined", "harm2", False), ("with_harm1", "harm1", True)):
        phrases = [
            s
            for s in tracks[own].spans
            if s.kind == SpanKind.PHRASE and s.tick is not None and s.tick_end is not None
        ]
        h2 = firsts(tracks["harm2"])
        if shared_only:
            h2 = [t for t, t1 in zip(h2, firsts(tracks["harm1"]), strict=True) if t == t1]
        starts = [lyrics[t] for t in h2 if t is not None and t in lyrics]
        out[name] = (len(starts), sum(FUNCTIONS["upper_first"](x) for x in starts))
    return out


def count(job: dict[str, Any]) -> dict[str, Any]:
    try:
        chart, _ = _read(Path(job["path"]), job["chart_format"])
    except Exception as e:  # noqa: BLE001 - one bad file must not stop the run
        return {"error": f"{type(e).__name__}: {e}"[:200], "counts": {}, "capitals": {}}
    out: dict[str, tuple] = {}
    for tr in chart.tracks:
        if (
            tr.part == "drums" and "drums" in job["gate_ok"]
        ):  # first track per difficulty, as contexts
            out.setdefault(tr.difficulty or "none", phrase_counts(tr))
    return {
        "counts": {d: c for d, c in out.items() if c[0]},
        "capitals": capital_counts(chart) if "vocals" in job["gate_ok"] else {},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Checkpoint 2.5 re-counts")
    ap.add_argument("--data", type=Path, default=config.data_root())
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args(argv)
    mining = a.data / "style" / "mining"
    gold = json.loads((a.data / "style" / "gold-set.json").read_text(encoding="utf-8"))
    index = pd.read_parquet(a.data / "datasets" / "ch-index.parquet").set_index("id")
    gate = mine.read_gate(mining / "chart-gate-train.csv")
    songs, _ = mine.mining_input(gold, gate, int(load_tiers()["gold"]["cap_per_artist"]))
    songs = [s for s in songs if {"drums", "vocals"} & set(s["gate_ok"])]
    jobs = [
        {
            "id": s["id"],
            "path": str(index.loc[s["id"], "path"]),
            "chart_format": str(index.loc[s["id"], "chart_format"]),
            "gate_ok": s["gate_ok"],
        }
        for s in songs
    ]
    with ProcessPoolExecutor(a.workers) as pool:
        done = list(pool.map(count, jobs, chunksize=4))
    strata = bins.load_bins()["strata"]
    cells: dict[str, dict] = {}
    for song, res in zip(songs, done, strict=True):
        for diff, (n, touch, over) in res["counts"].items():
            c = cells.setdefault(f"drums|{diff}", {})
            groups = [f"tier{song['tier']}"]
            if song["tier"] == 1:
                groups += [mine.lineage_of(song), f"era_{mine.era_of(song, strata)}"]
            for g in groups:
                for name, ok in (("touch", touch), ("overlap", over)):
                    c.setdefault(g, {}).setdefault(name, mine.Stat()).add(n, ok)
    capitals: dict[str, dict] = {}
    for song, res in zip(songs, done, strict=True):
        for reading, (n, ok) in res["capitals"].items():
            if n:
                g = capitals.setdefault(reading, {})
                g.setdefault(f"tier{song['tier']}", mine.Stat()).add(n, ok)
    out = {
        "rule": RULE,
        "songs": len(songs),
        "drum_songs": sum("drums" in s["gate_ok"] for s in songs),
        "errors": sum("error" in r for r in done),
        "cells": {
            k: {g: {m: st.report() for m, st in v.items()} for g, v in sorted(c.items())}
            for k, c in sorted(cells.items())
        },
        "harm2_capitals": {
            k: {g: st.report() for g, st in sorted(v.items())} for k, v in sorted(capitals.items())
        },
    }
    mine._dump(mining / "cp25-recounts.json", json.dumps(out, sort_keys=True, indent=1))
    for k, c in out["cells"].items():
        for g, v in c.items():
            print(
                f"{k:14} {g:14} charts {v['touch']['charts']:5} "
                f"touch-ok {v['touch']['chart_compliance']:.1%} overlap-ok {v['overlap']['chart_compliance']:.1%} "
                f"(phrases {v['touch']['compliance']:.1%} / {v['overlap']['compliance']:.1%})"
            )
    for k, v in out["harm2_capitals"].items():
        for g, st in v.items():
            print(
                f"harm2 {k:11} {g} charts {st['charts']} all-capital {st['chart_compliance']:.1%} "
                f"phrases {st['passes']}/{st['opportunities']} = {st['compliance']:.1%}"
            )
    print(f"songs {out['songs']}, errors {out['errors']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
