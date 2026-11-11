"""Song cache keyed by (audio sha256, model, settings).

Layout: <T2_DATA>/songs/<audio-sha256>/stems/<model>[--<settings>]/*.flac (older entries: *.wav) plus
a manifest.json written last, so a half-written folder is never a cache hit.
The folder name is the plain model name when settings are the defaults.
"""

import hashlib
import json
import re
from pathlib import Path

from t2 import config
from t2.separate.registry import ModelSpec

MANIFEST = "manifest.json"


def audio_sha256(path: Path) -> str:
    """Hex sha256 of the audio file's bytes."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def settings_slug(spec: ModelSpec, settings: dict) -> str:
    """Empty for default settings, else a stable `k=v` slug of the non-default ones."""
    parts = [f"{k}{settings[k]}" for k in sorted(settings) if settings[k] != spec.defaults.get(k)]
    return re.sub(r"[^A-Za-z0-9_.-]", "", "_".join(parts))


def stems_dir(audio_hash: str, spec: ModelSpec, settings: dict, root: Path | None = None) -> Path:
    """Cache folder for this (audio, model, settings) key."""
    slug = settings_slug(spec, settings)
    name = f"{spec.name}--{slug}" if slug else spec.name
    return (root or config.songs_dir()) / audio_hash / "stems" / name


def lookup(folder: Path, spec: ModelSpec, settings: dict) -> dict | None:
    """Return the manifest if the folder holds a complete, matching result, else None."""
    try:
        manifest = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if manifest.get("model") != spec.name or manifest.get("settings") != settings:
        return None
    if not all(stem_file(folder, s).is_file() for s in manifest.get("stems", [])):
        return None
    return manifest


def stem_file(folder: Path, name: str) -> Path:
    """The cached stem's path: `<name>.flac` if present, else the older `<name>.wav`."""
    flac = folder / f"{name}.flac"
    return flac if flac.is_file() else folder / f"{name}.wav"


def write_manifest(folder: Path, manifest: dict) -> None:
    """Write the manifest atomically; its presence marks the entry complete."""
    tmp = folder / (MANIFEST + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp.replace(folder / MANIFEST)
