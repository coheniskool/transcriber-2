"""YouTube input via yt-dlp, following StemKit's approach (`src/main/pipeline.ts`).

StemKit reads the metadata with `-J --no-playlist --skip-download`, downloads `-f bestaudio/best
--no-playlist`, then converts to 44.1 kHz stereo with ffmpeg. Same here, except the lossless target
is FLAC (smaller than StemKit's WAV, same samples) and the result is cached by video id under
`<T2_DATA>/inputs/youtube/<id>/`, so a second run of the same URL does not download again.

No cookies and no bot-check workarounds: if YouTube refuses, the run stops with the exact error.
yt-dlp needs a JS runtime for some videos (StemKit passes `--js-runtimes`); `node` or `deno` on
PATH is passed the same way.
"""

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

from t2 import config
from t2.ingest import InputError, Resolved
from t2.jobs import StageRecord
from t2.separate.cache import audio_sha256

YOUTUBE_HOSTS = ("youtube.com", "youtu.be", "youtube-nocookie.com")
AUDIO_FILE = "audio.flac"
META_FILE = "meta.json"
STAGE = "input.youtube"


def is_youtube(url: str) -> bool:
    """True for youtube.com, music.youtube.com, youtu.be and similar hosts."""
    host = (urlparse(url).hostname or "").lower()
    return any(host == h or host.endswith("." + h) for h in YOUTUBE_HOSTS)


def cache_dir() -> Path:
    """Where downloaded audio lives (under the data root, away from the song folders)."""
    return config.data_root() / "inputs" / "youtube"


def _ytdlp_cmd() -> list[str]:
    cmd = [sys.executable, "-m", "yt_dlp"]
    for kind in ("node", "deno"):
        path = shutil.which(kind)
        if path:
            return [*cmd, "--js-runtimes", f"{kind}:{path}"]
    return cmd


def _run(cmd: list[str], what: str) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        cmd, check=False, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    if proc.returncode != 0:
        tail = " | ".join((proc.stderr or proc.stdout).strip().splitlines()[-3:])[:500]
        raise InputError(
            f"{what} failed: {tail or 'exit ' + str(proc.returncode)}",
            remedy="check the URL and network; YouTube may require sign-in (no cookies are used), "
            "so download the audio another way and pass the file; update yt-dlp if outdated",
        )
    return proc


def metadata(url: str) -> dict:
    """`yt-dlp -J` for one video: id, title, uploader, duration."""
    proc = _run([*_ytdlp_cmd(), "-J", "--no-playlist", "--skip-download", url], "yt-dlp metadata")
    try:
        info = json.loads(proc.stdout)
        return {
            "id": str(info["id"]),
            "title": info.get("title"),
            "uploader": info.get("uploader") or info.get("channel"),
            "duration": info.get("duration"),
            "webpage_url": info.get("webpage_url") or url,
        }
    except (ValueError, KeyError) as e:
        raise InputError(f"yt-dlp returned unreadable metadata: {e}") from e


def download(url: str, folder: Path) -> Path:
    """Download best audio and convert to `folder/audio.flac` (44.1 kHz stereo)."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise InputError("ffmpeg not found on PATH", remedy="install ffmpeg")
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("raw.*"):
        old.unlink()
    _run(
        [*_ytdlp_cmd(), "-f", "bestaudio/best", "--no-playlist", "--no-progress"]
        + ["-o", str(folder / "raw.%(ext)s"), url],
        "yt-dlp download",
    )
    raws = sorted(folder.glob("raw.*"))
    if not raws:
        raise InputError("yt-dlp produced no file", remedy="re-run; update yt-dlp if it persists")
    tmp = folder / ("tmp_" + AUDIO_FILE)
    _run(
        [ffmpeg, "-y", "-v", "error", "-i", str(raws[0]), "-ar", "44100", "-ac", "2"]
        + ["-c:a", "flac", str(tmp)],
        "ffmpeg conversion",
    )
    tmp.replace(folder / AUDIO_FILE)
    for raw in raws:
        raw.unlink()
    return folder / AUDIO_FILE


def resolve(url: str) -> Resolved:
    """Fetch (or reuse) the audio for `url`; `Source` gets the URL, title and uploader."""
    if not is_youtube(url):
        raise InputError(
            f"not a YouTube URL: {url}", remedy="only youtube.com and youtu.be links are supported"
        )
    t0 = time.perf_counter()
    info = metadata(url)
    folder = cache_dir() / info["id"]
    audio = folder / AUDIO_FILE
    hit = audio.is_file() and (folder / META_FILE).is_file()
    if not hit:
        download(url, folder)
        (folder / META_FILE).write_text(json.dumps(info, indent=2), encoding="utf-8")
    prep = StageRecord(STAGE, info["id"], "ok", hit, time.perf_counter() - t0)
    return Resolved(
        kind="youtube",
        uri=url,
        audio=audio,
        audio_hash=audio_sha256(audio),
        # Source has no uploader field: it goes in `artist` (T14 findings).
        meta={"title": info["title"], "artist": info["uploader"]},
        prep=prep,
    )
