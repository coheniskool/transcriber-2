"""T17b check: parse library charts with S2, write them with `write_midi_chart`, parse again, compare.

Songs are Tier 1, train split, `.mid`, seeded, never in an R13 locked set. The library is read only: each
chart is copied to a temp dir (retrying I/O errors) and everything else happens there.

Run from `engine/`: `python scripts/t17b_roundtrip.py [-n 20] [--seed 20261213]`. Exit 1 on a mismatch.
Songs are printed as hash aliases, no titles (`--titles` to see them).
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

from t2.charts.crosscheck import pick_sample, song_alias
from t2.charts.midi_notes import read_midi_chart
from t2.charts.midi_write import write_midi_chart
from t2.data.chartio import parse_song_ini
from t2.schema import Chart

#: Counters of what the *source* file had that no event holds (dropped by the game too).
SOURCE_ONLY_SETTINGS = ("unterminated_notes", "sysex_open_dropped")


def canonical(chart: Chart) -> dict[str, list]:
    """Every event of a chart as `{name: list}`; spans are sorted (S2 orders equal tick+kind by file)."""
    out: dict[str, list] = {
        "resolution": [chart.tempo.resolution],
        "tempos": [asdict(x) for x in chart.tempo.tempos],
        "time_signatures": [asdict(x) for x in chart.tempo.time_signatures],
        "sections": [asdict(x) for x in chart.sections],
        "events": [asdict(x) for x in chart.events],
        "tracks": sorted(f"{t.part}/{t.difficulty}" for t in chart.tracks),
    }
    for t in chart.tracks:
        key = f"{t.part}/{t.difficulty}"
        for field in ("notes", "hits", "lyrics", "text_events"):
            out[f"{key} {field}"] = [asdict(x) for x in getattr(t, field)]
        out[f"{key} spans"] = sorted(
            (asdict(x) for x in t.spans),
            key=lambda s: (s["tick"], s["kind"], s["tick_end"], str(s["value"])),
        )
        out[f"{key} settings"] = sorted(
            (k, v) for k, v in t.settings.items() if k not in SOURCE_ONLY_SETTINGS
        )
    return out


def differences(a: Chart, b: Chart) -> list[str]:
    """One line per list that differs, with its first differing item."""
    x, y = canonical(a), canonical(b)
    out = []
    for name in sorted({*x, *y}):
        p, q = x.get(name, []), y.get(name, [])
        if p != q:
            i = next((i for i, (m, n) in enumerate(zip(p, q)) if m != n), min(len(p), len(q)))
            out.append(
                f"{name}: {len(p)} vs {len(q)}, first at {i}: "
                f"{p[i] if i < len(p) else None} | {q[i] if i < len(q) else None}"
            )
    return out


def event_count(chart: Chart) -> int:
    return (
        len(chart.tempo.tempos)
        + len(chart.tempo.time_signatures)
        + len(chart.sections)
        + len(chart.events)
        + sum(
            len(t.notes) + len(t.hits) + len(t.lyrics) + len(t.spans) + len(t.text_events)
            for t in chart.tracks
        )
    )


def _retry(fn, attempts: int = 5):
    for i in range(attempts):
        try:
            return fn()
        except OSError:
            if i == attempts - 1:
                raise
            time.sleep(2 * (i + 1))


def round_trip(folder: Path, tmp: Path) -> tuple[int, list[str]]:
    """(events compared, differences) for one song folder."""
    source = tmp / "source.mid"
    data = _retry((folder / "notes.mid").read_bytes)
    source.write_bytes(data)
    ini = _retry(lambda: parse_song_ini(folder / "song.ini"))
    first = read_midi_chart(source, ini)
    written = tmp / "notes.mid"
    write_midi_chart(first, written)
    return event_count(first), differences(first, read_midi_chart(written, ini))


def locked_ids(sets_dir: Path) -> set[str]:
    files = sorted(sets_dir.glob("*-locked.json"))
    if not files:
        raise SystemExit(f"no locked sets in {sets_dir}; refusing to sample")
    return {i for f in files for i in json.loads(f.read_text(encoding="utf-8"))["ids"]}


def main() -> int:
    import pandas as pd

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gold", type=Path, default=Path(r"F:\transcriber-2\style\gold-set.json"))
    ap.add_argument(
        "--index", type=Path, default=Path(r"F:\transcriber-2\datasets\ch-index.parquet")
    )
    ap.add_argument("--sets", type=Path, default=Path(r"F:\transcriber-2\sets\r13"))
    ap.add_argument("-n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--titles", action="store_true")
    a = ap.parse_args()

    index = pd.read_parquet(a.index).set_index("id")
    locked = locked_ids(a.sets)
    pool = [
        s
        for s in json.loads(a.gold.read_text(encoding="utf-8"))
        if s["tier"] == 1
        and s["split"] == "train"
        and not locked & {s["id"], *s["version_ids"]}
        and s["id"] in index.index
        and str(index.loc[s["id"], "chart_format"]) == "mid"
    ]
    songs = pick_sample(
        pool, n=a.n, seed=a.seed, require={"keys": 6, "rhythm": 1, "vocals": 10, "drums": 10}
    )
    failed = total = 0
    for s in songs:
        name = s["id"] if a.titles else song_alias(s["id"])
        with tempfile.TemporaryDirectory() as tmp:
            try:
                events, diffs = round_trip(Path(index.loc[s["id"], "path"]), Path(tmp))
            except Exception as e:  # noqa: BLE001 - report it and go on to the next song
                events, diffs = 0, [f"ERROR {type(e).__name__}: {e}"]
        total += events
        failed += bool(diffs)
        print(name, f"{events} events", "equal" if not diffs else f"{len(diffs)} DIFFER")
        for d in diffs:
            print("   ", d[:400])
    print(f"{len(songs) - failed}/{len(songs)} equal, {total} events, pool {len(pool)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
