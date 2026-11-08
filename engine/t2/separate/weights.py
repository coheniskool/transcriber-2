"""Where separation weights live: under T2_DATA, never in the code tree."""

import os
from pathlib import Path

from t2 import config


def torch_home() -> Path:
    """TORCH_HOME for demucs checkpoints (<T2_DATA>/models/torch)."""
    return config.models_dir() / "torch"


def hf_cache() -> Path:
    """Hugging Face hub cache; demucs 4.1 fetches its bags from the hub first."""
    return config.models_dir() / "hf"


def roformer_dir() -> Path:
    """Folder holding the Mel-Band Roformer checkpoint."""
    return config.models_dir() / "roformer"


def point_torch_at_data_root() -> None:
    """Make torch.hub download demucs weights into T2_DATA. Call before get_model."""
    home = torch_home()
    home.mkdir(parents=True, exist_ok=True)
    os.environ["TORCH_HOME"] = str(home)
    os.environ["HF_HUB_CACHE"] = str(hf_cache())
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    import huggingface_hub.constants as hf_constants
    import torch

    # huggingface_hub reads its env vars at import time; patch it if already imported
    hf_constants.HF_HUB_CACHE = str(hf_cache())
    torch.hub.set_dir(str(home / "hub"))
