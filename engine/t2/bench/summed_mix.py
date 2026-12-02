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


def build_summed_mix(
    files: Sequence[Path], out: Path, *, sr: int = SR, limiter: bool = True
) -> Path:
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


def waveform_lag_samples(
    mix: Path, stems: Sequence[Path], *, sr: int = SR, seconds: float = 90.0
) -> int:
    """Lag (samples at `sr`) of `mix` against the sum of `stems`, by waveform cross-correlation over the first
    `seconds`. 0 means the mix starts at sample 0 of its stems (the clock check of R4 section 1, boss ruling
    2026-12-01: the clock is the waveform lag; the aligner's stems-vs-mix difference is recorded as noise)."""
    import numpy as np
    from scipy.signal import fftconvolve

    from t2.bench.offsets import load_sum
    from t2.overrides.align import load_mono

    m = load_mono(Path(mix), sr)
    s = load_sum(stems, sr)
    n = min(len(m), len(s), int(sr * seconds))
    c = fftconvolve(m[:n], s[:n][::-1], mode="full")
    return int(np.argmax(c)) - (n - 1)


def check_mix_clock(mix: Path, stems: Sequence[Path], *, sr: int = SR) -> dict:
    """Run-validity control: `{"lag_samples": int, "valid": lag == 0}`. A mix that is not 0 makes the run invalid."""
    lag = waveform_lag_samples(mix, stems, sr=sr)
    return {"mix": str(mix), "lag_samples": lag, "valid": lag == 0}
