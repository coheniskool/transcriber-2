# Adapted from piano-transcriber v1 (C:/Users/aaron/Projects/piano-transcriber @ bc9f954,
# src/piano_transcriber/online/lrclib.py). Changes: the HTTP call is an injectable `Fetcher` (tests run
# offline), no disk cache (the `detect.vocals` stage cache already stores hits and misses), the result
# carries why it was empty.
"""LRCLIB synced-lyrics lookup (SPEC F2.2, T12).

Sends only artist, title and duration, never audio. `GET /api/get?track_name=...&artist_name=...&duration=...`
returns `{"syncedLyrics": "[mm:ss.xx] text\n...", "plainLyrics": "...", "instrumental": bool}` on a match
and HTTP 404 on none. The lookup never raises: a failure is a result with `status="error"`, so the
pipeline carries on with Whisper's words.

`lookup_lyrics(artist, title, duration, fetch=...)`: `fetch(url, headers, timeout) -> dict | None` is the
only function that touches the network; it returns the parsed JSON, None for "not found", and raises on
any other failure. With missing metadata no call is made at all.
"""

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

ENDPOINT = "https://lrclib.net/api/get"
USER_AGENT = "transcriber-2/0.1 (local song transcription)"
TIMEOUT_S = 10.0

#: One LRC line: "[mm:ss.xx] text"; fractional seconds and text are optional in the wild.
_LRC_LINE = re.compile(r"^\[(\d+):(\d+(?:\.\d+)?)\]\s?(.*)$")

Fetcher = Callable[[str, dict[str, str], float], dict[str, Any] | None]


@dataclass(frozen=True)
class LyricLine:
    time: float  # seconds from the start of the track
    text: str


@dataclass
class LyricsLookup:
    """`status`: found, not_found, instrumental, skipped (no metadata) or error."""

    status: str
    lines: list[LyricLine] = field(default_factory=list)
    plain: str = ""
    synced: bool = False
    detail: str = ""

    @property
    def found(self) -> bool:
        return self.status == "found" and bool(self.plain.strip())


def parse_synced(lrc_text: str) -> list[LyricLine]:
    out = []
    for raw in lrc_text.splitlines():
        m = _LRC_LINE.match(raw.strip())
        if m:
            out.append(LyricLine(time=int(m[1]) * 60 + float(m[2]), text=m[3]))
    return out


def http_fetch(url: str, headers: dict[str, str], timeout: float) -> dict[str, Any] | None:
    """The real network call: parsed JSON, None on HTTP 404, an exception on anything else."""
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


def lookup_lyrics(
    artist: str | None,
    title: str | None,
    duration: float | None = None,
    *,
    fetch: Fetcher | None = None,
) -> LyricsLookup:
    """Look up lyrics for a track. Skips the call when artist or title is missing."""
    artist, title = (artist or "").strip(), (title or "").strip()
    if not artist or not title:
        return LyricsLookup("skipped", detail="artist or title missing; no lookup made")
    params = {"track_name": title, "artist_name": artist}
    if duration:
        params["duration"] = str(round(duration))
    url = f"{ENDPOINT}?{urllib.parse.urlencode(params)}"
    try:
        payload = (fetch or http_fetch)(url, {"User-Agent": USER_AGENT}, TIMEOUT_S)
    except Exception as e:  # noqa: BLE001 - never block the pipeline on a lookup
        return LyricsLookup("error", detail=f"{type(e).__name__}: {str(e)[:200]}")
    if payload is None:
        return LyricsLookup("not_found")
    if payload.get("instrumental"):
        return LyricsLookup("instrumental")
    synced_raw = payload.get("syncedLyrics") or ""
    plain = payload.get("plainLyrics") or ""
    lines = parse_synced(synced_raw)
    if not plain.strip() and lines:
        plain = "\n".join(line.text for line in lines)
    if not plain.strip():
        return LyricsLookup("not_found", detail="empty lyrics")
    return LyricsLookup("found", lines=lines, plain=plain, synced=bool(lines))
