"""Neutral audio decoding (R11): the decoder the aligner and the chart gate share.

Why a separate module: `t2.overrides.align` needs to read audio files, and it used to import the decoder
from `t2.separate.audio`. The chart gate must be independent of separation (SPEC-chart-gate.md section 2.1),
and an import test enforces that, so the decoder lives here and `t2.separate.audio` re-exports it.
"""

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf


def load_audio(path: Path, target_sr: int) -> np.ndarray:
    """Return float32 stereo audio shaped (2, n) at target_sr.

    soundfile handles wav/ogg/flac/mp3; anything else goes through ffmpeg.
    """
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception:  # noqa: BLE001 - unknown container: let ffmpeg try
        data, sr = _ffmpeg_decode(path, target_sr), target_sr
    audio = np.ascontiguousarray(data.T)
    if audio.shape[0] == 1:
        audio = np.repeat(audio, 2, axis=0)
    elif audio.shape[0] > 2:
        audio = audio[:2]
    if sr != target_sr:
        import julius
        import torch

        audio = julius.resample_frac(torch.from_numpy(audio), sr, target_sr).numpy()
    return audio


def load_mono(path: Path, sr: int) -> np.ndarray:
    """Audio file -> mono float32 at `sr`."""
    y = np.asarray(load_audio(Path(path), sr), dtype=np.float32)
    return y.mean(axis=0) if y.ndim == 2 else y


def _ffmpeg_decode(path: Path, sr: int) -> np.ndarray:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(f"cannot decode {path}: not readable by soundfile and no ffmpeg on PATH")
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "in.wav"
        subprocess.run(
            [ffmpeg, "-v", "error", "-i", str(path), "-ac", "2", "-ar", str(sr), str(wav)],
            check=True,
        )
        data, _ = sf.read(str(wav), dtype="float32", always_2d=True)
    return data
