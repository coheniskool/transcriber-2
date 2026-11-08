"""Tier C: v1's hand-labelled solo-piano covers (Harte `.lab` chord labels).

Ported from v1: C:/Users/aaron/Projects/piano-transcriber, function `load_tier_c`
in src/piano_transcriber/eval/fixtures.py, branch
claude/hand-label-tier-c-excerpts-43c403 @ 1f092f548f8beb2f20e6029c908b88ef90800714.
Labels live in engine/tests/fixtures/annotations/hand_labelled/ (copied from v1).

Note for M1: these are CHORD labels on solo-piano covers, not note MIDI and not
band mixes. They cannot score note F1; see tasks/findings/T4.md.

Audio is found via env HAND_LABELLED_AUDIO_HOME, else v1's documented cache
~/.cache/piano-transcriber/hand-labelled-audio.
"""

from __future__ import annotations

from pathlib import Path

from t2.data.fixtures import (
    ANNOTATIONS_ROOT,
    DatasetTier,
    Fixture,
    SourceType,
    env_root,
)

HAND_LABELLED_AUDIO_ENV = "HAND_LABELLED_AUDIO_HOME"
V1_DEFAULT_AUDIO = Path.home() / ".cache" / "piano-transcriber" / "hand-labelled-audio"
AUDIO_EXTS = (".wav", ".mp3", ".flac", ".m4a")


def audio_root() -> Path | None:
    """The folder holding Tier C audio: the env var if set, else v1's cache."""
    root = env_root(HAND_LABELLED_AUDIO_ENV)
    if root is not None:
        return root
    return V1_DEFAULT_AUDIO if V1_DEFAULT_AUDIO.is_dir() else None


def read_lab(path: Path) -> tuple[list[tuple[float, float]], list[str]]:
    """Parse a `.lab` file: lines of `start end label`."""
    intervals: list[tuple[float, float]] = []
    labels: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        start, end, label = line.split(None, 2)
        intervals.append((float(start), float(end)))
        labels.append(label.strip())
    return intervals, labels


def load_tier_c(lab_dir: Path | None = None) -> list[Fixture]:
    """One Fixture per `.lab` file. Empty list if the label folder is absent."""
    lab_dir = lab_dir or ANNOTATIONS_ROOT / "hand_labelled"
    if not lab_dir.is_dir():
        return []
    fixtures = []
    for lab_path in sorted(lab_dir.glob("*.lab")):
        intervals, labels = read_lab(lab_path)

        def resolver(stem: str = lab_path.stem) -> Path | None:
            root = audio_root()
            if root is None:
                return None
            for ext in AUDIO_EXTS:
                candidate = root / f"{stem}{ext}"
                if candidate.is_file():
                    return candidate
            return None

        fixtures.append(
            Fixture(
                id=f"hand_labelled:{lab_path.stem}",
                dataset_tier=DatasetTier.C_HAND_LABELLED,
                source_type=SourceType.SOLO_PIANO,
                _audio_resolver=resolver,
                chords=(intervals, labels),
                duration_hint=intervals[-1][1] if intervals else None,
                citation=f"hand-labelled ({lab_path.name})",
            )
        )
    return fixtures


def count_with_audio(fixtures: list[Fixture]) -> tuple[int, int, int]:
    """(whole songs with audio, excerpts with audio, total fixtures)."""
    with_audio = [f for f in fixtures if f.resolve_audio() is not None]
    full = sum(1 for f in with_audio if f.id.endswith("_full"))
    return full, len(with_audio) - full, len(fixtures)
