"""R13 selection-bias check (SPEC-chart-gate.md section 6.9): STRUM on a seeded sample of gate-rejected rows.

The gate keeps charts whose audio has clear onsets, so it may keep easy songs. To size that, the pipeline
(separation -> STRUM, the summed-stems arm) is run on 10 rejected (song, instrument) rows and scored with
eval-v2 against their own charts. These scores go in their own table, never in a headline, and the songs are
in no benchmark set.

    sample   draw the 10 rows from the gate-v2 CSV (CPU)          -> <out>/rejects-sample.json
    run      summed mix + `t2 run` per song (GPU, through nightq) -> <out>/<slug>/analysis.json
    score    `t2 bench eval-v2` on the finished songs (CPU)      -> <out>/eval/

Usage (cwd = engine/):  PYTHONPATH=. .venv/Scripts/python.exe scripts/r13_rejects_run.py sample|run|score
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

SEED = 20261210
OUT = Path(r"F:\transcriber-2\out\r13\rejects")
GATE = Path(r"F:\transcriber-2\out\r13\chart-gate-v2.csv")
SETS = Path(r"F:\transcriber-2\sets\r13")
AUDIO_EXT = {".ogg", ".opus", ".flac", ".wav", ".mp3", ".m4a"}
NON_MUSIC = {"crowd", "preview", "album", "album_alt", "video"}
N = 10


def slug(song_id: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", song_id.split("/", 1)[-1].lower()).strip("-")[:60]


def sample(out: Path) -> None:
    import pandas as pd

    from t2 import config
    from t2.bench import sets

    d = pd.read_parquet(config.datasets_dir() / "ch-index.parquet").set_index("id")
    # a song in any R13 set is left out: running STRUM on it would show results for a locked song early
    in_sets = {i for f in SETS.glob("*.json") for i in sets.load_manifest(f)["ids"]}
    rows = [r for r in csv.DictReader(GATE.open(newline="", encoding="utf-8"))
            if r["status"] == "rejected" and r["instrument"] in ("drums", "guitar", "bass")
            and r["id"] in d.index and bool(d.loc[r["id"], "test_frozen"])
            and r["id"] not in in_sets]  # fmt: skip
    keys = sets.seeded_order([f"{r['id']}|{r['instrument']}" for r in rows], SEED)
    picked, songs = [], set()
    for k in keys:  # one row per song, so each GPU run serves one row
        sid, inst = k.split("|")
        if sid in songs:
            continue
        songs.add(sid)
        r = next(x for x in rows if x["id"] == sid and x["instrument"] == inst)
        picked.append({"id": sid, "instrument": inst, "fails": r["fails"], "tier": r["tier"],
                       "chart": str(d.loc[sid, "path"]), "slug": slug(sid)})  # fmt: skip
        if len(picked) == N:
            break
    out.mkdir(parents=True, exist_ok=True)
    (out / "rejects-sample.json").write_text(
        json.dumps(picked, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    print(f"{len(picked)} rows from {len(rows)} rejected rows", file=sys.stderr)


def music_files(folder: Path) -> list[Path]:
    """Every music stem plus `song.*` (follow-ups A: sum them all; crowd and preview are not music)."""
    return [
        f
        for f in sorted(folder.iterdir())
        if f.suffix.lower() in AUDIO_EXT and f.stem.lower() not in NON_MUSIC
    ]


def run(out: Path) -> None:
    from t2.bench.summed_mix import build_summed_mix

    engine = Path(__file__).resolve().parents[1]
    for p in json.loads((out / "rejects-sample.json").read_text(encoding="utf-8")):
        dst = out / p["slug"]
        if (dst / "analysis.json").exists():
            continue
        mix = dst / "mix.flac"
        if not mix.exists():
            build_summed_mix(music_files(Path(p["chart"])), mix)
        cmd = [sys.executable, "-m", "t2.cli", "run", str(mix), "--out", str(dst)]
        print("RUN", " ".join(cmd), flush=True)
        rc = subprocess.run(cmd, cwd=engine, check=False).returncode
        print(f"== {p['slug']} rc={rc}", flush=True)


def score(out: Path) -> None:
    engine = Path(__file__).resolve().parents[1]
    pairs = [{"id": p["id"], "chart": p["chart"], "analysis": str(out / p["slug"] / "analysis.json"),
              "mix": str(out / p["slug"] / "mix.flac"), "slug": p["slug"], "tier": p["tier"]}
             for p in json.loads((out / "rejects-sample.json").read_text(encoding="utf-8"))
             if (out / p["slug"] / "analysis.json").exists()]  # fmt: skip
    (out / "pairs.json").write_text(
        json.dumps(pairs, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    cmd = [sys.executable, "-m", "t2.cli", "bench", "eval-v2", "--pairs", str(out / "pairs.json"),
           "--out", str(out / "eval"), "--set", "dev", "--arm", "summed", "--skip-mutation-suite"]  # fmt: skip
    subprocess.run(cmd, cwd=engine, check=False)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "run", "score"])
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    {"sample": sample, "run": run, "score": score}[a.cmd](a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
