"""Slakh loader: mix, per-instrument stems and per-instrument MIDI.

Layout it reads (BabySlakh and Slakh2100 share it)::

    <root>/[split/]TrackNNNNN/
        mix.wav|mix.flac
        stems/SNN.wav|flac
        MIDI/SNN.mid
        metadata.yaml     # stems: {SNN: {inst_class, midi_program_name, is_drum, ...}}

`root` is searched for `TrackNNNNN` folders at depth 1 or 2, and an `omitted/`
folder is always skipped (Slakh2100-redux drops those tracks for duplicate MIDI).
"""

from __future__ import annotations

import wave
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import yaml

from t2 import config

PIANO_CLASS = "Piano"
AUDIO_EXTS = (".wav", ".flac")


@dataclass(frozen=True)
class SlakhStem:
    """One instrument in a track."""

    stem_id: str  # "S03"
    inst_class: str  # Slakh class, e.g. "Piano", "Bass", "Drums"
    program_name: str
    is_drum: bool
    audio: Path | None  # stems/SNN.*; None when not rendered
    midi: Path | None  # MIDI/SNN.mid; None when absent


@dataclass(frozen=True)
class SlakhTrack:
    """One song: the mix plus every stem."""

    track_id: str  # "Track00001"
    root: Path
    mix: Path
    sample_rate: int
    stems: tuple[SlakhStem, ...]

    @property
    def instrument_classes(self) -> list[str]:
        return [s.inst_class for s in self.stems]

    @property
    def stem_paths(self) -> dict[str, Path]:
        return {s.stem_id: s.audio for s in self.stems if s.audio is not None}

    @property
    def midi_paths(self) -> dict[str, Path]:
        return {s.stem_id: s.midi for s in self.stems if s.midi is not None}

    def stems_of(self, inst_class: str) -> list[SlakhStem]:
        return [s for s in self.stems if s.inst_class == inst_class]

    def is_piano_in_band(self, min_others: int = 2) -> bool:
        """A piano stem with audio and MIDI, plus at least `min_others` other stems."""
        pianos = [s for s in self.stems_of(PIANO_CLASS) if s.audio and s.midi]
        others = [s for s in self.stems if s.inst_class != PIANO_CLASS and s.audio]
        return bool(pianos) and len(others) >= min_others

    def as_tuple(self):
        """(track id, mix path, stem paths, MIDI paths, instrument classes, sample rate)."""
        return (
            self.track_id,
            self.mix,
            self.stem_paths,
            self.midi_paths,
            self.instrument_classes,
            self.sample_rate,
        )


def default_root() -> Path:
    """Where BabySlakh unpacks by default: <T2_DATA>/datasets/slakh."""
    return config.datasets_dir() / "slakh"


def audio_sample_rate(path: Path) -> int:
    """Sample rate from a WAV or FLAC header (no decoder needed)."""
    with open(path, "rb") as f:
        head = f.read(64)
    if head[:4] == b"fLaC":
        # marker(4) + block header(4) + STREAMINFO: 2+2 blocksizes, 3+3 framesizes, then 20-bit rate
        return (head[18] << 12) | (head[19] << 4) | (head[20] >> 4)
    if head[:4] == b"RIFF":
        with wave.open(str(path), "rb") as w:
            return w.getframerate()
    raise ValueError(f"unrecognised audio header: {path}")


def _first_existing(base: Path, stem: str) -> Path | None:
    for ext in AUDIO_EXTS:
        p = base / f"{stem}{ext}"
        if p.is_file():
            return p
    return None


def load_track(track_dir: Path) -> SlakhTrack | None:
    """Read one track folder; None if it has no mix or metadata."""
    meta_path = track_dir / "metadata.yaml"
    mix = _first_existing(track_dir, "mix")
    if mix is None or not meta_path.is_file():
        return None
    meta = yaml.safe_load(meta_path.read_text(encoding="utf-8")) or {}
    stems = []
    for stem_id, info in sorted((meta.get("stems") or {}).items()):
        audio = _first_existing(track_dir / "stems", stem_id)
        midi = track_dir / "MIDI" / f"{stem_id}.mid"
        stems.append(
            SlakhStem(
                stem_id=stem_id,
                inst_class=str(info.get("inst_class", "")),
                program_name=str(info.get("midi_program_name", "")),
                is_drum=bool(info.get("is_drum", False)),
                audio=audio,
                midi=midi if midi.is_file() else None,
            )
        )
    return SlakhTrack(
        track_id=track_dir.name,
        root=track_dir,
        mix=mix,
        sample_rate=audio_sample_rate(mix),
        stems=tuple(stems),
    )


def _track_dirs(root: Path, depth: int = 3) -> list[Path]:
    """TrackNNNNN folders under `root`, up to `depth` levels down, skipping omitted/ and dot dirs."""
    found: list[Path] = []
    for d in sorted(root.iterdir()):
        if not d.is_dir() or d.name == "omitted" or d.name.startswith("."):
            continue
        if d.name.startswith("Track"):
            found.append(d)
        elif depth > 1:
            found.extend(_track_dirs(d, depth - 1))
    return sorted(found, key=lambda d: d.name)


def iter_tracks(
    root: Path | None = None,
    *,
    piano_in_band: bool = False,
    min_others: int = 2,
    sample_rate: int | None = None,
) -> Iterator[SlakhTrack]:
    """Yield tracks under `root` (default: <T2_DATA>/datasets/slakh), skipping `omitted/`.

    With `piano_in_band=True`, only tracks passing `SlakhTrack.is_piano_in_band`.
    With `sample_rate=44100`, only tracks at that rate (BabySlakh is 16 kHz).
    """
    root = Path(root) if root is not None else default_root()
    if not root.is_dir():
        return
    for d in _track_dirs(root):
        track = load_track(d)
        if track is None:
            continue
        if piano_in_band and not track.is_piano_in_band(min_others):
            continue
        if sample_rate is not None and track.sample_rate != sample_rate:
            continue
        yield track
