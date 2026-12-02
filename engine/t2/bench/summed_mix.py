"""Summed-stems mixes for the bench, with no delay (R5, R4 section 1).

Bench mixes used to come from ad-hoc scripts (`amix=...,alimiter=limit=0.95`); ffmpeg's `alimiter` has a 5 ms
look-ahead and, by default, reports no latency, so the output was ~5 ms late relative to every stem. This builder
keeps the limiter but sets `latency=1` so the delay is compensated; The test pins the click train to within one sample.
"""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path

SR = 44100


def build_summed_mix(files: Sequence[Path], out: Path, *, sr: int = SR, limiter: bool = True) -> Path:
    """Sum `files` (no normalisation, longest duration) to a stereo file at `sr`. One file is only resampled."""
    if not files:
        raise ValueError("no stems to sum")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y"]
    for f in files:
        cmd += ["-i", str(f)]
    n = len(files)
    if n > 1:
        graph = f"amix=inputs={n}:normalize=0:duration=longest"
        if limiter:
            graph += ",alimiter=limit=0.95:latency=1"
        cmd += ["-filter_complex", graph]
    cmd += ["-ac", "2", "-ar", str(sr), str(out)]
    subprocess.run(cmd, check=True)
    return out
