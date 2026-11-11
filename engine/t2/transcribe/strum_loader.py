"""Load STRUM from `vendor/strum` without pip-installing it.

Why (plan f3): STRUM's only package is literally named `src`, and its scripts
import each other as top-level modules (`batch_infer_hybrid`, `scripts.*`), so
it cannot sit in site-packages. Importing this module changes nothing; only
`load_batch_pipeline()` puts `vendor/strum` and `vendor/strum/scripts` on
`sys.path`.

STRUM finds most weights and configs relative to the current directory
(`checkpoints/drums_v14/best.pt`, `configs/onset_classifier.yaml`).
`strum_workdir()` makes that directory T2_DATA/models/strum, which holds the
fetched `checkpoints/` plus a `configs` junction to `vendor/strum/configs`, so
the vendored tree is never modified. STRUM reads those paths when its `load_*`
functions run, so call them inside the context manager. A few guitar defaults
are anchored to the source tree instead (`src/inference/guitar_*`); pass those
paths explicitly from `t2.models.checkpoints_dir()`.
"""

import contextlib
import importlib
import logging
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

from t2 import models

STRUM_ROOT = Path(__file__).resolve().parents[3] / "vendor" / "strum"


def strum_sys_paths() -> list[str]:
    """The two entries STRUM needs on sys.path, in priority order."""
    return [str(STRUM_ROOT), str(STRUM_ROOT / "scripts")]


def _pre_empt_basic_config() -> None:
    """Make STRUM's import-time `logging.basicConfig(level=INFO)` a no-op.

    Ten STRUM scripts call it when imported (some lazily, inside its functions), which would turn on
    INFO output for the whole process. `basicConfig` does nothing once the root logger has a handler,
    so give it one that prints WARNING and above to stderr, as Python's last-resort handler already
    did. Adapters capture STRUM's warnings themselves.
    """
    root = logging.getLogger()
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setLevel(logging.WARNING)
        root.addHandler(handler)


def load_batch_pipeline() -> ModuleType:
    """Put STRUM on sys.path (once) and return its `batch_pipeline` module."""
    if not (STRUM_ROOT / "scripts" / "batch_pipeline.py").is_file():
        raise FileNotFoundError(f"STRUM source missing at {STRUM_ROOT}")
    for entry in reversed(strum_sys_paths()):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    _pre_empt_basic_config()
    return importlib.import_module("batch_pipeline")


def _link_dir(link: Path, target: Path) -> None:
    """Create a directory junction (Windows) or symlink pointing at `target`."""
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


def ensure_workdir(root: Path | None = None) -> Path:
    """Make `root` (default T2_DATA/models/strum) usable as STRUM's working directory."""
    root = root or models.strum_dir()
    (root / "checkpoints").mkdir(parents=True, exist_ok=True)
    link, target = root / "configs", STRUM_ROOT / "configs"
    if os.path.lexists(link):
        if link.exists() and os.path.samefile(link, target):
            return root
        if not (link.is_symlink() or link.is_junction()):
            raise FileExistsError(f"{link} is a real folder; expected a link to {target}")
        # A link from another checkout of the repo: re-point it at this one.
        if link.is_junction():
            os.rmdir(link)  # removes the junction only, never the target
        else:
            link.unlink()
    _link_dir(link, target)
    return root


@contextlib.contextmanager
def strum_workdir(root: Path | None = None) -> Iterator[Path]:
    """Run STRUM code with the working directory set to its checkpoint folder.

    The working directory is process-wide: run STRUM from one thread at a time.
    """
    root = ensure_workdir(root)
    previous = os.getcwd()
    os.chdir(root)
    try:
        yield root
    finally:
        os.chdir(previous)
