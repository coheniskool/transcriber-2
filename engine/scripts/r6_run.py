"""R6 drum repair run: Set 1 (T10d's five songs plus Foolin') and Kings and Queens, two arms each.

Arms (diagnostic, not a headline):
  mix     summed chart stems (t2.bench.summed_mix.build_summed_mix) -> `t2 run` -> separation -> STRUM
          (Foolin' uses its song.opus as the mix, per the coordinator; its stems would double count it)
  stems   chart stems folder (stems only, no song.opus) -> `t2 run` -> STRUM, no separation

Each arm writes `<out>/<arm>/<slug>/analysis.json`. `t2 run` caches its own stages under `.cache`, so a
re-run skips finished work. Scoring (`t2 bench drums`) is a separate step, `--score-only`, which reads
the cached analysis.json files and never touches the GPU.

Usage (from engine/, PYTHONPATH=.):
    python scripts/r6_run.py --out F:\\transcriber-2\\out\\r6 [--score-only] [--only SLUG]
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from t2.bench.summed_mix import build_summed_mix

CH_ROOT = Path(r"M:\_Organized\Songs")

# slug, chart folder name under CH_ROOT, note
SONGS: list[tuple[str, str, str]] = [
    ("blink182-stay-together", "Blink-182 - Stay Together for the Kids", ""),
    ("bon-jovi-lay-your-hands", "Bon Jovi - Lay Your Hands on Me", ""),
    ("brmc-weapon-of-choice", "Black Rebel Motorcycle Club - Weapon of Choice", ""),
    ("direct-johnny", "Di-Rect - Johnny", "T10d 'direct-johnny' (index title 'Di-Rect - Johnny')"),
    ("doors-when-im-gone", "3 Doors Down - When I'm Gone", "T10d replacement for Foolin'"),
    ("def-leppard-foolin", "Def Leppard - Foolin'", "song.opus is the mix"),
    ("kings-and-queens-neversoft", "30 Seconds to Mars - Kings and Queens (Neversoft)", "T13d tempo song"),
]

AUDIO_EXT = {".ogg", ".opus", ".flac", ".wav", ".mp3", ".m4a"}
MIX_IS_SONG = {"def-leppard-foolin", "kings-and-queens-neversoft"}  # song.opus is the full mix (opus-stem folders)
NON_STEM = {"album", "album_alt", "video", "preview", "crowd"}


def chart_dir(name: str) -> Path:
    p = CH_ROOT / name
    if not (p / "notes.mid").exists() and not (p / "notes.chart").exists():
        raise FileNotFoundError(f"no notes.mid/notes.chart in {p}")
    return p


def stem_files(folder: Path, slug: str, include_song: bool = False) -> list[Path]:
    """Audio files that are chart stems: drums_*, guitar, keys, rhythm, vocals, bass, and the CH backing
    track `song.*` (except where it is the full mix)."""
    out = []
    for f in sorted(folder.iterdir()):
        if f.suffix.lower() not in AUDIO_EXT:
            continue
        stem = f.stem.lower()
        if stem in NON_STEM:
            continue
        if stem == "song" and slug in MIX_IS_SONG and not include_song:
            continue
        out.append(f)
    return out


def t2(args: list[str], *, cwd: Path) -> int:
    cmd = [sys.executable, "-m", "t2.cli", *args]
    print("RUN", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=cwd, check=False).returncode


def make_mix(slug: str, folder: Path, out: Path) -> Path:
    if slug in MIX_IS_SONG:
        return folder / "song.opus"
    files = stem_files(folder, slug)
    mix = out / "mix" / slug / "mix.flac"
    if not mix.exists():
        build_summed_mix(files, mix)
    return mix


def make_stems_dir(slug: str, folder: Path, out: Path) -> Path:
    """A stems-only folder (copies, so the Windows path needs no symlink privilege) for `t2 run`."""
    d = out / "stems-input" / slug
    d.mkdir(parents=True, exist_ok=True)
    keep = stem_files(folder, slug) + [folder / "song.ini"]
    for f in keep:
        dst = d / f.name
        if not dst.exists() and f.exists():
            shutil.copy2(f, dst)
    return d


def run_mix_fix(out: Path, only: str | None) -> None:
    """R6 follow-up: for the MIX_IS_SONG songs, `song.opus` is a lone backing track, not the mix
    (R6 finding), so the mix arm is the sum of every stem including `song.opus`. Mix arm only."""
    engine = Path(__file__).resolve().parents[1]
    for slug, name, _ in SONGS:
        if slug not in MIX_IS_SONG or (only and slug != only):
            continue
        folder = chart_dir(name)
        mix = out / "mix" / slug / "mix.flac"
        if not mix.exists():
            build_summed_mix(stem_files(folder, slug, include_song=True), mix)
        rc = t2(["run", str(mix), "--out", str(out / "mix" / slug)], cwd=engine)
        print(f"== {slug}: mix-fix rc={rc}", flush=True)


def run_arms(out: Path, only: str | None) -> None:
    engine = Path(__file__).resolve().parents[1]
    for slug, name, note in SONGS:
        if only and slug != only:
            continue
        folder = chart_dir(name)
        print(f"== {slug}: {folder} {note}", flush=True)
        mix = make_mix(slug, folder, out)
        stems = make_stems_dir(slug, folder, out)
        rc_mix = t2(["run", str(mix), "--out", str(out / "mix" / slug)], cwd=engine)
        rc_stem = t2(["run", str(stems), "--out", str(out / "stems" / slug)], cwd=engine)
        print(f"   rc mix={rc_mix} stems={rc_stem}", flush=True)


def score(out: Path, only: str | None) -> None:
    engine = Path(__file__).resolve().parents[1]
    summary: dict[str, dict] = {}
    for slug, name, _ in SONGS:
        if only and slug != only:
            continue
        folder = chart_dir(name)
        summary[slug] = {}
        for arm in ("mix", "stems"):
            analysis = out / arm / slug / "analysis.json"
            if not analysis.exists():
                summary[slug][arm] = "missing analysis.json"
                continue
            dst = out / arm / slug / "drums-score.json"
            rc = t2(["bench", "drums", "--pred", str(analysis), "--chart", str(folder), "--out", str(dst)],
                    cwd=engine)
            summary[slug][arm] = json.loads(dst.read_text()) if rc == 0 and dst.exists() else f"rc={rc}"
    (out / "r6-summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print("wrote", out / "r6-summary.json", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--only", default=None, help="one slug")
    ap.add_argument("--mix-fix", action="store_true",
                    help="run only the corrected mix arm for MIX_IS_SONG songs (summed incl. song.opus)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.mix_fix:
        run_mix_fix(a.out, a.only)
    elif not a.score_only:
        run_arms(a.out, a.only)
    score(a.out, a.only)
    return 0


if __name__ == "__main__":
    sys.exit(main())
