"""The audio the gate reads: the instrument's own stem(s) from the chart folder, never separation output.

R10 section 1: stems are decoded mono at 22,050 Hz and summed (drums: every `drums*` file). Without an
instrument stem the folder's summed mix is used (`song*` plus every stem except `crowd` and `preview`) and
the signal is marked `mix_only`. Everything the checks need from the audio is computed once here and
shared by the checks and by the mutation runs: envelope, flattened envelope, aligner onsets, 100 ms RMS.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from t2.audio_io import load_mono
from t2.data.chartio import find_stems
from t2.overrides import align

SR = align.SR
FRAME_RMS_S = 0.1

#: instrument -> stem keys tried in order (T14: bass falls back to rhythm)
STEM_KEYS = {
    "drums": ("drums",),
    "guitar": ("guitar",),
    "bass": ("bass", "rhythm"),
    "rhythm": ("rhythm",),
    "keys": ("keys",),
    "vocals": ("vocals",),
}


class AudioError(Exception):
    """No usable audio for this instrument."""


@dataclass
class Signal:
    y: np.ndarray
    mix_only: bool
    files: list[str]
    env: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))
    env_f: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))
    onsets: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))
    rms: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))
    pieces: list[np.ndarray] = field(repr=False, default_factory=list)  # per-file audio (drums)
    mix_loader: object = None  # callable returning the folder mix Signal, for the sync fallback

    @property
    def duration(self) -> float:
        return len(self.y) / SR

    @property
    def loud(self) -> float:
        return float(np.percentile(self.rms, 95)) if len(self.rms) else 0.0

    def active(self, floor_db: float = -30.0) -> np.ndarray:
        """Frames (100 ms) at or above the loud level minus `floor_db` (negative number)."""
        return self.rms >= self.loud * 10 ** (floor_db / 20)

    def mean_dbfs(self) -> float:
        p = float(np.mean(np.square(self.y, dtype=np.float64))) if self.y.size else 0.0
        return -200.0 if p <= 0 else 10 * float(np.log10(p))


def frame_rms(y: np.ndarray, sr: int = SR, frame_s: float = FRAME_RMS_S) -> np.ndarray:
    n = int(sr * frame_s)
    k = len(y) // n
    if k == 0:
        return np.zeros(0)
    return np.sqrt((y[: k * n].reshape(k, n) ** 2).mean(axis=1) + 1e-12)


def _sum(arrs: list[np.ndarray]) -> np.ndarray:
    n = max(len(a) for a in arrs)
    out = np.zeros(n, np.float32)
    for a in arrs:
        out[: len(a)] += a
    return out


def make_signal(y: np.ndarray, *, mix_only: bool = False, files=(), pieces=None) -> Signal:
    """Build a `Signal` from samples already in memory (tests, mutation runs)."""
    env = align.onset_envelope(y)
    return Signal(
        y=y,
        mix_only=mix_only,
        files=list(files),
        env=env,
        env_f=align._flatten(env),
        onsets=align.audio_onsets(env),
        rms=frame_rms(y),
        pieces=list(pieces or []),
    )


def load_signal(folder: Path, instrument: str, *, force_mix: bool = False) -> Signal:
    folder = Path(folder)
    stems = find_stems(folder)
    own: list[str] = []
    if not force_mix:
        for key in STEM_KEYS.get(instrument, ()):
            if stems.get(key):
                own = stems[key]
                break
    if own:
        pieces = [load_mono(folder / f, SR) for f in own]
        sig = make_signal(_sum(pieces), files=own, pieces=pieces if len(pieces) > 1 else [])
        sig.mix_loader = lambda: load_signal(folder, instrument, force_mix=True)
        return sig
    mix_files = [f for k, fs in stems.items() if k not in ("crowd", "preview") for f in fs]
    if not mix_files:
        raise AudioError("no audio files in the folder")
    sig = make_signal(
        _sum([load_mono(folder / f, SR) for f in mix_files]), mix_only=True, files=mix_files
    )
    return sig
