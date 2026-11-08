"""Tiered fixture types, trimmed from v1 (Tier C only).

Ported from v1: C:/Users/aaron/Projects/piano-transcriber, file
src/piano_transcriber/eval/fixtures.py, branch
claude/hand-label-tier-c-excerpts-43c403 @ 1f092f548f8beb2f20e6029c908b88ef90800714.
What changed: Tier A (ASAP), B (MAESTRO) and D (GuitarSet) loaders were left out
(their annotation files are not vendored in 2.0); the Harte `.lab` reader no
longer needs mir_eval; the audio folder falls back to v1's documented cache.

Licensing boundary, unchanged from v1: no audio is ever vendored.
`tests/fixtures/annotations/` holds text only and a test scans it on every run.
Audio is resolved from a local copy; a missing copy yields `None`, never an error.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

logger = logging.getLogger(__name__)

#: engine/tests/fixtures/annotations, located from this file, not the cwd.
ANNOTATIONS_ROOT = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "annotations"

#: Extensions that must never appear under ANNOTATIONS_ROOT (checked by a test).
FORBIDDEN_AUDIO_EXTENSIONS = frozenset(
    {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aiff", ".aif", ".wma"}
)

#: GiantMIDI-Piano MIDI is itself transcription output, so it is never a reference.
FORBIDDEN_REFERENCE_DATASETS = frozenset({"giantmidi-piano", "giantmidi", "giantmidi_piano"})


class SourceType(StrEnum):
    """What the material is, independent of which corpus supplied it."""

    SOLO_PIANO = "solo"
    PIANO_VOCAL = "piano_vocal"
    FULL_BAND = "full_band"


class DatasetTier(StrEnum):
    """Which corpus a fixture comes from (v1 names; only C is loaded in 2.0)."""

    A_ASAP = "A"
    B_MAESTRO = "B"
    C_HAND_LABELLED = "C"
    D_GUITARSET = "D"


@dataclass(frozen=True)
class Fixture:
    """One reference item: annotations plus a lazy way to find its audio."""

    id: str
    dataset_tier: DatasetTier
    source_type: SourceType
    _audio_resolver: object = field(repr=False)
    #: `(intervals, labels)`: intervals is a list of (start, end) seconds, Harte labels.
    chords: tuple[list[tuple[float, float]], list[str]] | None = None
    duration_hint: float | None = None
    citation: str = ""

    def resolve_audio(self) -> Path | None:
        """The local audio file, or `None` if absent. Never raises."""
        resolver = self._audio_resolver
        if resolver is None:
            return None
        try:
            path = resolver()
        except Exception as exc:  # noqa: BLE001 - missing audio is the normal state
            logger.debug("Resolver failed for %s: %s", self.id, exc)
            return None
        if path is None:
            return None
        path = Path(path)
        return path if path.is_file() else None


def assert_reference_is_permitted(dataset_name: str) -> None:
    """Raise ValueError if `dataset_name` must never be used as a reference."""
    key = dataset_name.strip().lower().replace(" ", "_").replace("-", "_")
    if key in FORBIDDEN_REFERENCE_DATASETS:
        raise ValueError(
            f"{dataset_name!r} may not be used as a reference: its ground truth is "
            "itself transcription output, so scoring against it measures agreement "
            "with another model, not accuracy."
        )


def env_root(var: str) -> Path | None:
    """A directory from an environment variable, or None if unset/absent."""
    value = os.environ.get(var)
    if not value:
        return None
    path = Path(value)
    return path if path.is_dir() else None
