# Copied from piano-transcriber v1 (C:/Users/aaron/Projects/piano-transcriber @ 53bfcc8, src/piano_transcriber/notation/render.py).
# Changes: import paths (piano_transcriber -> t2). find_musescore moved in from util/deps.py.
"""MuseScore CLI wrapper (T18).

MuseScore's `-o dest` flag chooses the export format from `dest`'s
extension, so this wrapper is a thin, format-agnostic "convert `source` to
`dest`" — the same function renders MusicXML to PDF, MIDI to MusicXML, or
anything else MuseScore's CLI supports.

A timeout is not optional here, it's load-bearing: MuseScore is a GUI
application, and feeding it something it can't parse pops a modal error
dialog with no one to click it. Verified directly — a garbage MIDI file
hangs the process indefinitely rather than exiting with an error. Every
call in this module goes through `subprocess.run(..., timeout=...)`, whose
stdlib implementation kills the process on expiry, so a bad file degrades
this stage instead of hanging the pipeline.
"""

import logging
import subprocess
from pathlib import Path

from t2.util.errors import StageError

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 120.0

#: Only install location MuseScore 4's Windows installer offers.
MUSESCORE_EXE = Path("C:/Program Files/MuseScore 4/bin/MuseScore4.exe")


def find_musescore() -> Path | None:
    """The MuseScore 4 executable, or None if it isn't installed."""
    return MUSESCORE_EXE if MUSESCORE_EXE.exists() else None


def render(source: Path, dest: Path, *, timeout: float = DEFAULT_TIMEOUT) -> Path:
    """Convert `source` to `dest` via the MuseScore CLI.

    Args:
        source: A score file MuseScore can read (MusicXML, MIDI, .mscz, ...).
        dest: Destination path; its extension selects the export format
            (e.g. `.pdf`, `.musicxml`, `.png`). Parent directories are
            created.
        timeout: Seconds to wait before treating MuseScore as hung.

    Returns:
        `dest`.

    Raises:
        StageError: If MuseScore isn't installed, `source` doesn't exist,
            the conversion times out, or MuseScore exits non-zero (or
            reports success without actually writing `dest`).
    """
    exe = find_musescore()
    if exe is None:
        raise StageError(
            "render",
            "MuseScore 4 not found",
            remedy="Install MuseScore 4 from https://musescore.org/",
        )

    source = Path(source)
    if not source.exists():
        raise StageError("render", f"Source file not found: {source}")

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)

    try:
        result = subprocess.run(
            [str(exe), "--force", "-o", str(dest), str(source)],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as e:
        raise StageError(
            "render",
            f"MuseScore did not finish within {timeout:.0f}s (likely stuck on an error dialog)",
            remedy=f"Inspect {source} — it may be malformed",
        ) from e

    if result.returncode != 0 or not dest.exists():
        detail = next(
            (
                line
                for line in reversed((result.stderr or result.stdout or "").splitlines())
                if line.strip()
            ),
            f"exit code {result.returncode}",
        )
        raise StageError("render", f"MuseScore export failed: {detail}")

    return dest
