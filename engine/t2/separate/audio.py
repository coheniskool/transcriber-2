"""Audio write for the separation stage; the decoder moved to `t2.audio_io` (R11, so the chart gate
does not import separation code). `load_audio` is re-exported here for the callers that use this path."""

from pathlib import Path

import numpy as np
import soundfile as sf

from t2.audio_io import _ffmpeg_decode, load_audio

__all__ = ["_ffmpeg_decode", "load_audio", "write_stem"]


def write_stem(path: Path, data: np.ndarray, sr: int) -> None:
    """Write a (channels, n) array: 24-bit FLAC for `.flac` (values beyond +-1.0 clip), else float32 WAV."""
    arr = np.ascontiguousarray(data.T)
    if path.suffix == ".flac":
        sf.write(str(path), np.clip(arr, -1.0, 1.0), sr, subtype="PCM_24", format="FLAC")
    else:
        sf.write(str(path), arr, sr, subtype="FLOAT", format="WAV")
