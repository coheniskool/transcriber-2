"""Chorus Encore client: find a Clone Hero chart for a song (T15).

Read-only search of Chorus Encore's public API (`POST https://api.enchor.us/search`, JSON body
`{"search": ..., "per_page": N, "page": 1, "instrument": ...}`; response `{"found", "out_of", "page",
"data": [chart, ...]}` with `name`, `artist`, `album`, `charter`, `md5`, `song_length` (ms), `icon`,
`diff_<instrument>` (-1 when absent) and `notesData.instruments`). Response shape checked against one live
call on 2026-11-13; nothing else here was run against the live service.

Only artist, title and the instrument leave the PC, never audio. The network is one injectable function,
`fetch(url, payload, headers, timeout) -> dict | None`, looked up at call time (`http_post_json`), so tests
run offline. `search` never raises: a failure is a `ChorusResult(status="error")`.

Downloading is deliberately not done here: a result gives `download_url(md5)` (`files.enchor.us/<md5>.sng`)
and the caller decides. A `.sng` container still needs unpacking before `chart_ref` can read it.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from t2.data.chartio import clean_credit, norm_artist, norm_title

ENDPOINT = "https://api.enchor.us/search"
FILES = "https://files.enchor.us"
USER_AGENT = "transcriber-2/0.1 (local song transcription)"
TIMEOUT_S = 10.0
#: charters whose charts follow the game's own timing (T4b Tier 1)
OFFICIAL = ("harmonix", "neversoft")

Fetcher = Callable[[str, dict[str, Any], dict[str, str], float], dict[str, Any] | None]


@dataclass(slots=True)
class ChorusCandidate:
    md5: str
    name: str
    artist: str
    charter: str
    length_s: float | None
    instruments: tuple[str, ...]
    score: float  # 0..1, higher is a better match
    reasons: tuple[str, ...] = ()
    download_url: str = ""

    def __post_init__(self) -> None:
        if not self.download_url:
            self.download_url = download_url(self.md5)


@dataclass(slots=True)
class ChorusResult:
    status: str  # found, not_found, skipped (no metadata) or error
    candidates: list[ChorusCandidate] = field(default_factory=list)
    detail: str = ""

    @property
    def best(self) -> ChorusCandidate | None:
        return self.candidates[0] if self.candidates else None


def download_url(md5: str) -> str:
    return f"{FILES}/{md5}.sng"


def http_post_json(
    url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float
) -> dict[str, Any] | None:
    """The real network call: parsed JSON, None on HTTP 404, an exception on anything else."""
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers=headers, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


def rank(
    rows: list[dict[str, Any]],
    artist: str,
    title: str,
    *,
    duration_s: float | None = None,
    instrument: str | None = None,
) -> list[ChorusCandidate]:
    """Score search rows against what we know; best first. Score = 0.4 title + 0.3 artist + 0.2 length
    (within 3 s, half within 8 s) + 0.1 official charter; a row without `instrument` is dropped."""
    want_t, want_a = norm_title(title), norm_artist(artist)
    out: list[ChorusCandidate] = []
    for r in rows:
        insts = tuple((r.get("notesData") or {}).get("instruments") or ())
        if instrument and instrument not in insts:
            continue
        reasons: list[str] = []
        score = 0.0
        if norm_title(str(r.get("name", ""))) == want_t:
            score += 0.4
            reasons.append("title")
        if norm_artist(str(r.get("artist", ""))) == want_a:
            score += 0.3
            reasons.append("artist")
        ms = r.get("song_length")
        length = ms / 1000.0 if isinstance(ms, int | float) and ms > 0 else None
        if duration_s and length:
            gap = abs(length - duration_s)
            if gap <= 3:
                score += 0.2
                reasons.append(f"length {gap:.1f}s")
            elif gap <= 8:
                score += 0.1
                reasons.append(f"length {gap:.1f}s")
        if clean_credit(str(r.get("charter", ""))) in OFFICIAL:
            score += 0.1
            reasons.append("official charter")
        out.append(
            ChorusCandidate(
                md5=str(r.get("md5", "")),
                name=str(r.get("name", "")),
                artist=str(r.get("artist", "")),
                charter=str(r.get("charter", "")),
                length_s=length,
                instruments=insts,
                score=round(score, 3),
                reasons=tuple(reasons),
            )
        )
    return sorted(out, key=lambda c: (-c.score, c.charter, c.md5))


def search(
    artist: str | None,
    title: str | None,
    *,
    duration_s: float | None = None,
    instrument: str | None = None,
    per_page: int = 25,
    fetch: Fetcher | None = None,
) -> ChorusResult:
    """Candidate charts for artist and title, best match first. No call without both."""
    if not artist or not title:
        return ChorusResult("skipped", detail="artist and title are both needed")
    fn = fetch or http_post_json
    payload: dict[str, Any] = {"search": f"{artist} {title}", "per_page": per_page, "page": 1}
    if instrument:
        payload["instrument"] = instrument
    try:
        data = fn(
            ENDPOINT,
            payload,
            {"User-Agent": USER_AGENT, "Content-Type": "application/json"},
            TIMEOUT_S,
        )
    except Exception as e:  # noqa: BLE001 - never raise into the pipeline
        return ChorusResult("error", detail=f"{type(e).__name__}: {str(e)[:200]}")
    rows = (data or {}).get("data") or []
    cands = rank(rows, artist, title, duration_s=duration_s, instrument=instrument)
    cands = [
        c for c in cands if "title" in c.reasons
    ]  # the search is fuzzy; a wrong song is no help
    if not cands:
        return ChorusResult("not_found", detail=f"{len(rows)} rows, none with this title")
    return ChorusResult("found", cands)
