"""Run scan-chart (MIT, https://github.com/Geomitron/scan-chart) on a chart folder.

scan-chart is an npm dev dependency pinned in ``tools/scan/package.json``
(install with ``npm ci`` there). It is the same checker Clone Hero community
tools use, so its issues stand in for "would a player's game complain".
We call Node on ``tools/scan/scan.mjs`` and map every issue code to a
severity: ``error`` (the chart is broken or unplayable as charted),
``warning`` (plays, but a human charter would fix it) or ``info``
(a missing nicety). Unknown codes, e.g. from a newer scan-chart, default to
``warning`` so they are never silently dropped.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

SCAN_VERSION = "8.0.3"
TOOLS_DIR = Path(__file__).resolve().parents[3] / "tools" / "scan"

SEVERITY: dict[str, str] = {
    # chart is missing, unreadable or has notes the game cannot play
    "noChart": "error",
    "invalidChart": "error",
    "badChart": "error",
    "noNotes": "error",
    "brokenNote": "error",
    "invalidChord": "error",
    "difficultyForbiddenNote": "error",
    # plays, but a charter would fix it
    "multipleChart": "warning",
    "noExpert": "warning",
    "difficultyNotReduced": "warning",
    "misalignedTimeSignature": "warning",
    "isDefaultBPM": "warning",
    "badEndEvent": "warning",
    "badStarPower": "warning",
    "emptyStarPower": "warning",
    "emptySoloSection": "warning",
    "emptyFlexLane": "warning",
    "badSustainGap": "warning",
    "noDrumActivationLanes": "warning",
    "invalidIni": "warning",
    "badIniLine": "warning",
    "multipleIniFiles": "warning",
    "invalidMetadata": "warning",
    "invalidValue": "warning",
    "invalidAudio": "warning",
    "badAudio": "warning",
    "multipleAudio": "warning",
    "multipleAlbumArt": "warning",
    "badAlbumArt": "warning",
    "multipleVideo": "warning",
    # nice to have
    "noSections": "info",
    "smallLeadingSilence": "info",
    "noStarPower": "info",
    "babySustain": "info",
    "noMetadata": "info",
    "missingValue": "info",
    "extraValue": "info",
    "noAlbumArt": "info",
    "albumArtSize": "info",
    "noAudio": "info",
    "badVideo": "info",
}
SEVERITIES = ("error", "warning", "info")


class ScanError(RuntimeError):
    """scan-chart could not run (Node or the npm install is missing, or it crashed)."""


@dataclass(frozen=True)
class Issue:
    code: str
    severity: str
    scope: str  # folder | metadata | chart
    instrument: str | None
    difficulty: str | None
    description: str


@dataclass
class ScanResult:
    folder: str
    parsed: bool
    instruments: list[str]
    issues: list[Issue]
    raw: dict

    def counts(self) -> dict[str, int]:
        c = Counter(i.severity for i in self.issues)
        return {s: c.get(s, 0) for s in SEVERITIES}

    def by_code(self) -> dict[str, int]:
        return dict(Counter(i.code for i in self.issues))


# Aaron, 2026-12-12: five-note chords, and 2x kicks on Hard and below, are playable, so warnings.
# scan-chart reports both under broader codes: on a 5-fret part `invalidChord` is only the five-note chord;
# on lower-difficulty drums `difficultyForbiddenNote` is the 2x kick (or, on Easy, a kick with two hands,
# also a warning in the published rules). Drum `invalidChord` (three hands) stays an error.
_FIVE_FRET = ("guitar", "guitarcoop", "rhythm", "bass", "keys")


def severity_of(code: str, instrument: str | None = None, difficulty: str | None = None) -> str:
    inst, diff = (instrument or "").lower(), (difficulty or "").lower()
    if code == "invalidChord" and inst in _FIVE_FRET:
        return "warning"
    if code == "difficultyForbiddenNote" and inst == "drums" and diff in ("hard", "medium", "easy"):
        return "warning"
    return SEVERITY.get(code, "warning")


def _node() -> str:
    node = shutil.which("node")
    if node is None:
        raise ScanError("Node.js not found on PATH; install Node >= 20 to use scan-chart")
    return node


def scan_chart_folder(
    folder: Path, *, with_audio: bool = False, timeout: float = 120.0
) -> ScanResult:
    """Scan one song folder (read-only) and return issues with severities."""
    folder = Path(folder)
    if not folder.is_dir():
        raise ScanError(f"not a folder: {folder}")
    if not (TOOLS_DIR / "node_modules" / "scan-chart").is_dir():
        raise ScanError(f"scan-chart is not installed: run `npm ci` in {TOOLS_DIR}")
    cmd = [_node(), str(TOOLS_DIR / "scan.mjs"), str(folder)]
    if with_audio:
        cmd.append("--audio")
    try:
        p = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout,
            cwd=TOOLS_DIR,
        )
    except subprocess.TimeoutExpired as e:
        raise ScanError(f"scan-chart timed out after {timeout}s on {folder}") from e
    if p.returncode != 0:
        raise ScanError(f"scan-chart failed ({p.returncode}): {p.stderr.strip()[:400]}")
    try:
        raw = json.loads(p.stdout)
    except json.JSONDecodeError as e:
        raise ScanError(f"scan-chart gave unreadable output: {p.stdout[:200]!r}") from e
    issues = [
        Issue(
            code=i["code"],
            severity=severity_of(i["code"], i["instrument"], i["difficulty"]),
            scope=i["scope"],
            instrument=i["instrument"],
            difficulty=i["difficulty"],
            description=i["description"],
        )
        for i in raw["issues"]
    ]
    return ScanResult(
        folder=str(folder),
        parsed=bool(raw["parsed"]),
        instruments=list(raw["instruments"]),
        issues=issues,
        raw=raw,
    )
