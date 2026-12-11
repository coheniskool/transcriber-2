"""R20t: tap the beat of the 21 tempo songs (R13 tempo dev and locked sets), one song after another.

    r20t_tap.py --prepare   build one WAV per song (sum of the chart's music files, so tap times share the
                            chart audio's clock) and songs.json. CPU only; charts on M: are only read.
    r20t_tap.py             the tapping session: songs without a tap file, one by one.

Only the intervals between taps are used (`t2.bench.tempo_metrics.tap_level`), so the constant delay of the
sound card and keyboard does not matter. The session shows the song name only, never the chart's tempo, so the
taps stay independent of the chart. Windows only (winsound, msvcrt).
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
import sys
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ENGINE), str(Path(__file__).resolve().parent)]

from t2.bench import sets
from t2.bench.tempo_bench import MIN_TAPS

OUT = Path(r"F:\transcriber-2\ratings\r20t")
DEBOUNCE_S = 0.15  # a held space bar repeats; 400 BPM is faster than any beat he would tap
HELP = "SPACE = beat   C = the tempo just changed   ENTER = stop and save   R = restart   S = skip   Q = quit"


def prepare(out: Path) -> int:
    import r15_run as r15

    from t2.bench.summed_mix import build_summed_mix

    ids = [i for name in ("dev", "locked")
           for i in sets.load_manifest(r15.SETS / f"tempo-{name}.json")["ids"]]  # fmt: skip
    charts = r15.chart_folders(ids)
    songs = []
    for i in sorted(ids, key=lambda i: i.lower()):
        wav = out / "audio" / f"{sets.slug(i)}.wav"
        if not wav.exists():
            tmp = out / "audio" / "tmp" / wav.name
            build_summed_mix(r15.music_files(Path(charts[i]["chart"])), tmp)
            tmp.replace(wav)
        songs.append({"id": i, "slug": sets.slug(i), "audio": str(wav)})
        print(f"{len(songs)}/{len(ids)} {i}", flush=True)
    if (out / "audio" / "tmp").is_dir():
        (out / "audio" / "tmp").rmdir()
    (out / "songs.json").write_text(
        json.dumps(songs, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    return 0


class WavPlayer:
    """`winsound`: starts a WAV without blocking; no extra install."""

    def play(self, path: Path) -> None:
        import winsound

        winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC)

    def stop(self) -> None:
        import winsound

        winsound.PlaySound(None, 0)


def console_key() -> str | None:
    """The key pressed since the last call, or None. Arrow and function keys are ignored."""
    import msvcrt

    if not msvcrt.kbhit():
        time.sleep(0.002)
        return None
    k = msvcrt.getwch()
    if k in ("\x00", "\xe0"):
        msvcrt.getwch()
        return None
    return "q" if k == "\x03" else k.lower()


def duration_s(path: Path) -> float:
    import soundfile as sf

    return float(sf.info(str(path)).duration)


def bpm(taps: list[float]) -> int:
    """Tempo of the last 8 tap intervals (median, so one fumbled tap does not move it)."""
    recent = taps[-9:]
    iv = [b - a for a, b in itertools.pairwise(recent)]
    return round(60 / statistics.median(iv))


def tap_song(path: Path, length_s: float, player, key: Callable[[], str | None],
             clock: Callable[[], float] = time.perf_counter, say: Callable[[str], None] = print,
             ) -> tuple[str, dict]:  # fmt: skip
    """Play one song and collect taps. Returns ("save" | "skip" | "quit", {"taps": [...], "changes": [...]})."""
    while True:
        say(f"  ENTER to start (S = skip, Q = quit).   {HELP}")
        while (k := key()) not in ("\r", "s", "q"):
            pass
        if k != "\r":
            return ("skip" if k == "s" else "quit"), {}
        taps: list[float] = []
        changes: list[float] = []
        player.play(path)
        start = clock()
        again = False
        while (t := clock() - start) < length_s:
            k = key()
            if k == " " and (not taps or t - taps[-1] >= DEBOUNCE_S):
                taps.append(round(t, 3))
                if len(taps) % 4 == 0:
                    ready = "  ENTER to save" if len(taps) >= MIN_TAPS else ""
                    say(
                        f"  {bpm(taps)} BPM  ({len(taps)} taps, {int(t)} of {int(length_s)} s){ready}"
                    )
            elif k == "c":
                changes.append(round(t, 3))
                say(f"  change marked at {int(t)} s")
            elif k == "\r" and len(taps) >= MIN_TAPS:
                break
            elif k == "r":
                again = True
                break
            elif k in ("s", "q"):
                player.stop()
                return ("skip" if k == "s" else "quit"), {}
        player.stop()
        if again:
            say("  restarting")
        elif len(taps) < MIN_TAPS:
            say(f"  only {len(taps)} taps, at least {MIN_TAPS} are needed: try again")
        else:
            return "save", {"taps": taps, "changes": changes}


def save(path: Path, song: dict, rec: dict) -> None:
    """Written whole or not at all: a half file would count as a finished song."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    body = {"id": song["id"], "audio": song["audio"], **rec,
            "saved": datetime.now().isoformat(timespec="seconds")}  # fmt: skip
    tmp.write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def session(
    out: Path, player, key, *, clock=time.perf_counter, say=print, length=duration_s
) -> int:
    songs = json.loads((out / "songs.json").read_text(encoding="utf-8"))
    todo = [s for s in songs if not (out / "taps" / f"{s['slug']}.json").exists()]
    say(f"{len(songs) - len(todo)} of {len(songs)} songs done, {len(todo)} to go.")
    for n, song in enumerate(todo, 1):
        say(f"\n[{n}/{len(todo)}] {song['id'].split('/', 1)[-1]}")
        audio = Path(song["audio"])
        what, rec = tap_song(audio, length(audio), player, key, clock, say)
        if what == "quit":
            break
        if what == "save":
            save(out / "taps" / f"{song['slug']}.json", song, rec)
            say(f"  saved ({len(rec['taps'])} taps)")
    left = sum(not (out / "taps" / f"{s['slug']}.json").exists() for s in songs)
    say(
        f"\n{len(songs) - left} of {len(songs)} songs done."
        + (" Run it again to continue." if left else "")
    )
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    if a.prepare:
        return prepare(a.out)
    player = WavPlayer()
    try:
        return session(a.out, player, console_key)
    finally:
        player.stop()


if __name__ == "__main__":
    sys.exit(main())
