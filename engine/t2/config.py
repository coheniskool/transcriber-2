"""Data-root configuration.

Why: models, datasets and caches are large and live on F:, away from the code
on C:. T2_DATA overrides the location. Nothing here creates folders; callers
create them when they actually write.
"""

import os
from pathlib import Path

DEFAULT_DATA = r"F:\transcriber-2"


def data_root() -> Path:
    """Return the data root from env T2_DATA, else the default."""
    return Path(os.environ.get("T2_DATA") or DEFAULT_DATA)


def models_dir() -> Path:
    """Model weights folder."""
    return data_root() / "models"


def datasets_dir() -> Path:
    """Reference datasets folder."""
    return data_root() / "datasets"


def songs_dir() -> Path:
    """Per-song cache folder."""
    return data_root() / "songs"


def out_dir() -> Path:
    """Reports and exported charts folder."""
    return data_root() / "out"
