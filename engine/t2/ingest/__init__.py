"""Inputs to `t2 run` (SPEC F2.1): a local audio file, a YouTube URL, or a pre-split stems folder.

`resolve_input` turns the command-line argument into a `Resolved`: the mix file the pipeline
analyses, the hash that keys the caches, extra `Source` metadata and, for a stems folder, the
supplied stems. `t2.pipeline` stays the owner of the stages; `adapt_stages` here swaps a separation
stage's work for the supplied stems without changing its name or output shape, so detector stages
that depend on `separate.<model>` need no changes.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from t2.jobs import Stage, StageRecord
from t2.util.errors import StageError


class InputError(StageError):
    """The input cannot be used at all (no file, bad URL, download failed). `t2 run` exits 1."""

    def __init__(self, message: str, *, remedy: str = "") -> None:
        super().__init__("input", message, remedy=remedy)


@dataclass
class SuppliedStem:
    """One stem supplied by the user: the files that make it (summed) and how they matched."""

    name: str
    files: list[Path]
    via: str = ""  # non-empty when matched by a heuristic, e.g. "rhythm->bass"


@dataclass
class Resolved:
    """The input after resolution. `kind` is a `Source.kind` value."""

    kind: str
    uri: str
    audio: Path  # the mix the pipeline reads
    audio_hash: str | None = None  # None: hash `audio` (a plain file)
    meta: dict[str, Any] = field(default_factory=dict)  # title / artist / album overrides
    supplied: dict[str, SuppliedStem] = field(default_factory=dict)
    prep: StageRecord | None = None  # timing of the input step (download, stems mix)


def resolve_input(arg: "str | Path", out: Path, on_lone: str = "refuse") -> Resolved:
    """Classify `arg` (file, folder, URL) and prepare it. Raises `InputError`.

    A lone backing file (e.g. a Clone Hero `song.ogg`) with instrument stems beside it is refused
    (`on_lone="refuse"`) or replaced by its summed folder (`on_lone="sum"`), see `t2.ingest.guard`.
    """
    text = str(arg)
    if text.lower().startswith(("http://", "https://")):
        from t2.ingest import youtube

        return youtube.resolve(text)
    path = Path(text)
    if path.is_dir():
        from t2.ingest import stems_folder

        return stems_folder.resolve(path, out)
    if path.is_file():
        from t2.ingest import guard

        if on_lone == "sum" and guard.lone_backing(path):
            from t2.ingest import stems_folder

            return stems_folder.resolve(path.parent, out)
        guard.check_lone_backing(path)
        return Resolved(kind="file", uri=text, audio=path)
    raise InputError(
        f"audio file not found: {text}",
        remedy="pass an audio file, a folder of stems, or a YouTube URL",
    )


def adapt_stages(stages: list[Stage], resolved: Resolved) -> list[Stage]:
    """Make the separation stages use the supplied stems (no-op for files and YouTube)."""
    if not resolved.supplied:
        return stages
    from t2.ingest import stems_folder

    return [stems_folder.adapt_stage(s, resolved.supplied) for s in stages]
