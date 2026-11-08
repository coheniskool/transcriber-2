"""Integration: real 20 s clip through each model on the real GPU (slow; -m integration).

The clip comes from Aaron's Clone Hero library, read-only, cut with ffmpeg into pytest's
tmp folder. Override the source with T2_TEST_SONG. Audio is never written into the repo.
"""

import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest
import soundfile as sf

from t2.separate.registry import REGISTRY
from t2.separate.runner import separate_file

pytestmark = pytest.mark.integration

DEFAULT_SONG = r"M:\_Organized\Songs\All Time Low - Fool's Holiday\song.opus"


@pytest.fixture(scope="module")
def clip(tmp_path_factory) -> Path:
    song = os.environ.get("T2_TEST_SONG", DEFAULT_SONG)
    if not Path(song).is_file() or not shutil.which("ffmpeg"):
        pytest.skip(f"real song or ffmpeg unavailable: {song}")
    out = tmp_path_factory.mktemp("clip") / "clip20.ogg"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-ss",
            "60",
            "-t",
            "20",
            "-i",
            song,
            "-c:a",
            "libvorbis",
            str(out),
        ],
        check=True,
    )
    return out


@pytest.mark.parametrize("model", sorted(REGISTRY))
def test_model_separates_real_clip(model, clip):
    result = separate_file(clip, model, device="auto")
    folder = Path(result["folder"])
    assert result["stems"] == list(REGISTRY[model].stems)
    for stem in result["stems"]:
        info = sf.info(str(folder / f"{stem}.wav"))
        assert info.samplerate == 44100 and info.channels == 2
        assert abs(info.duration - 20.0) < 0.1
    again_start = time.time()
    again = separate_file(clip, model)
    assert again["cache_hit"] is True
    assert time.time() - again_start < 5
