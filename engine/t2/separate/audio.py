"""Audio decode and WAV write for the separation stage."""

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


def write_stem(path: Path, data: np.ndarray, sr: int) -> None:
    """Write a (channels, n) array as a 32-bit float WAV (values above 1.0 survive)."""
    sf.write(str(path), np.ascontiguousarray(data.T), sr, subtype="FLOAT", format="WAV")
