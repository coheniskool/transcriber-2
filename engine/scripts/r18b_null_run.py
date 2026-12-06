"""R18b-null: run the accept rule on real controls and record real-vs-null numbers.

Must-accept: each library drum chart run as a tab against its own drums stem; the two real MIDIs (all
three parts, joint) against their own stems. Must-refuse: the same charts with lanes permuted, the same
charts against white noise, a chart against another song's drums stem, and each MIDI against the other
song's stems. Audio only (no detector). CPU only. Slow (minutes); not a unit test.

    PYTHONPATH=. python scripts/r18b_null_run.py OUT.json [--k 20] [--only accept|refuse] [--songs N]

Library: M:\\_Organized\\Songs (charts + separated stems); MIDIs: F:\\transcriber-2\\inputs\\r18-tabs.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np

SONGS = Path(r"M:\_Organized\Songs")
MIDI_DIR = Path(r"F:\transcriber-2\inputs\r18-tabs")
DRUM_SONGS = [
    "Led Zeppelin - Black Dog",
    "Led Zeppelin - Stairway To Heaven",
    "Led Zeppelin - Whole Lotta Love (4EverfreeBrony)",
    "Coldplay - Viva la Vida",
    "Avenged Sevenfold - Bat Country (Remastered)",
    "Muse - Unnatural Selection",
    "Foo Fighters - Congregation",
    "Pearl Jam - Given to Fly",
]
#: (song, [(part, MIDI track index, stem)])
MIDIS = {
    "Black Dog": [("drums", 2, "drums"), ("bass", 3, "bass"), ("guitar", 4, "guitar")],
    "Gallows Pole": [("drums", 12, "drums"), ("bass", 10, "bass"), ("guitar", 7, "guitar")],
}


def _part_row(name: str, pf, res) -> dict:
    m = pf.metrics
    n = m.null if m is not None else None
    return {
        "case": name,
        "part": pf.part,
        "events": m.events if m else 0,
        "kappa": round(m.kappa, 3) if m else None,
        "null_mean": round(n.mean, 3) if n else None,
        "null_sd": round(n.std, 3) if n else None,
        "null_p95": round(n.p95, 3) if n else None,
        "z": round(n.z, 2) if n else None,
        "excess": round(n.excess, 3) if n else None,
        "part_accepted": pf.accepted,
        "song_accepted": res.accepted,
        "song_z": round(res.song_null.z, 2) if res.song_null else None,
        "song_excess": round(res.song_null.excess, 3) if res.song_null else None,
        "reason": pf.reason,
    }


def _run(name, refs, stems, s, rows):
    from t2.overrides.follow.api import follow_tab

    t0 = time.time()
    res = follow_tab(refs, stems, {p: None for p in refs}, s)
    dt = time.time() - t0
    for pf in res.parts.values():
        row = _part_row(name, pf, res)
        row["seconds"] = round(dt, 1)
        rows.append(row)
        print(json.dumps(row), flush=True)


def _chart_ref(song: str):
    from t2.overrides.chart_ref import read_chart_part
    from t2.overrides.tab import TabRef

    folder = SONGS / song
    tr = read_chart_part(folder, "drums").track
    return TabRef(tr, folder / "notes.chart", "midi-chart", song)


def _permuted(ref):
    """Every lane moved to the next lane used (a cyclic derangement): the right timing, wrong content."""
    from t2.overrides.tab import TabRef

    used = sorted({h.lane for h in ref.track.hits})
    nxt = {a: b for a, b in zip(used, used[1:] + used[:1], strict=True)}
    hits = [dataclasses.replace(h, lane=nxt[h.lane]) for h in ref.track.hits]
    return TabRef(dataclasses.replace(ref.track, hits=hits), ref.path, ref.kind, ref.title)


def _noise_stem(src: Path, out: Path) -> Path:
    import soundfile as sf

    from t2.overrides.align import load_mono

    y = load_mono(src, 22050)
    rng = np.random.default_rng(11)
    sf.write(str(out), (rng.standard_normal(len(y)) * 0.1).astype(np.float32), 22050)
    return out


def main() -> None:
    from t2.overrides.follow.settings import FollowSettings
    from t2.overrides.tab import read_tab

    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--only", choices=["accept", "refuse"])
    ap.add_argument("--songs", type=int, default=len(DRUM_SONGS))
    ap.add_argument("--full-null", action="store_true", help="fine pass in the permuted nulls too")
    a = ap.parse_args()
    s = FollowSettings(null_k=a.k, null_coarse_only=not a.full_null)
    tmp = a.out.parent / "r18b_null_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    songs = DRUM_SONGS[: a.songs]
    refs = {sg: _chart_ref(sg) for sg in songs}
    drums = {sg: SONGS / sg / "drums.opus" for sg in songs}

    for i, sg in enumerate(songs):
        if a.only != "refuse":
            _run(
                f"ACCEPT chart-own-stem | {sg}", {"drums": refs[sg]}, {"drums": drums[sg]}, s, rows
            )
        if a.only != "accept":
            _run(
                f"REFUSE lane-permuted | {sg}",
                {"drums": _permuted(refs[sg])},
                {"drums": drums[sg]},
                s,
                rows,
            )
            noise = _noise_stem(drums[sg], tmp / f"noise_{i}.wav")
            _run(f"REFUSE noise stem | {sg}", {"drums": refs[sg]}, {"drums": noise}, s, rows)
            other = songs[(i + 1) % len(songs)]
            _run(
                f"REFUSE other song | {sg} tab vs {other}",
                {"drums": refs[sg]},
                {"drums": drums[other]},
                s,
                rows,
            )

    def midi(song, parts):
        return {p: read_tab(MIDI_DIR / f"Led Zeppelin - {song}.mid", p, t) for p, t, _ in parts}

    def stems(song, parts):
        return {p: SONGS / f"Led Zeppelin - {song}" / f"{st}.opus" for p, _, st in parts}

    for song, parts in MIDIS.items():
        other = next(x for x in MIDIS if x != song)
        if a.only != "refuse":
            _run(f"ACCEPT midi-own-stems | {song}", midi(song, parts), stems(song, parts), s, rows)
        if a.only != "accept":
            _run(
                f"REFUSE midi {song} vs {other} stems",
                midi(song, parts),
                stems(other, MIDIS[other]),
                s,
                rows,
            )
    a.out.write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
