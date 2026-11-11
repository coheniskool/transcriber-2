"""MAESTRO v3 index, excerpt slicing and a timed ffmpeg excerpt decoder (T7b).

Why: the real-piano stems test needs real piano audio with true MIDI. MAESTRO is Disklavier
audio with note-accurate MIDI. Only the `test` split is allowed: ByteDance's transcriber was trained
on train/validation pieces, which would flatter every input.
"""

from __future__ import annotations

import csv
import random
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from t2.bench.piano_stem import Note

SR = 44100
SPLIT = "test"
EXCERPT_S = 60.0
START_MIN_S = 10.0
TAIL_S = 70.0  # excerpt start is drawn from [START_MIN_S, duration - TAIL_S]
MIN_NOTES = 100
DEFAULT_ROOT = Path(r"F:\maestro\maestro-v3.0.0")


@dataclass(frozen=True)
class Piece:
    piece_id: str  # audio path inside the dataset, without extension
    composer: str
    title: str
    split: str
    midi: Path
    audio: Path
    duration_s: float


def load_index(root: Path = DEFAULT_ROOT, split: str = SPLIT) -> list[Piece]:
    """Pieces of one split whose audio and MIDI are on disk, sorted by id.

    Only the test split is accepted: a train or validation request is refused, not filtered.
    """
    if split != SPLIT:
        raise ValueError(f"MAESTRO split {split!r} refused: the bench uses the {SPLIT} split only")
    pieces = []
    with open(root / "maestro-v3.0.0.csv", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["split"] != split:
                continue
            audio, midi = root / row["audio_filename"], root / row["midi_filename"]
            if not (audio.is_file() and midi.is_file()):
                continue
            pieces.append(
                Piece(
                    piece_id=Path(row["audio_filename"]).with_suffix("").as_posix(),
                    composer=row["canonical_composer"],
                    title=row["canonical_title"],
                    split=row["split"],
                    midi=midi,
                    audio=audio,
                    duration_s=float(row["duration"]),
                )
            )
    return sorted(pieces, key=lambda p: p.piece_id)


def clip_notes(notes: list[Note], start: float, length: float) -> list[Note]:
    """Notes sounding in [start, start+length), clipped to the window and shifted to start at 0."""
    end = start + length
    out = []
    for n in notes:
        if n.end <= start or n.start >= end:
            continue
        out.append(Note(n.pitch, max(n.start, start) - start, min(n.end, end) - start))
    return out


def count_onsets(notes: list[Note], start: float, length: float) -> int:
    """Notes whose onset lies inside the window (what the onset F1 can reward)."""
    return sum(start <= n.start < start + length for n in notes)


def draw_start(rng: random.Random, duration_s: float, tail: float = TAIL_S) -> float | None:
    """Random excerpt start in [START_MIN_S, duration - tail], rounded to 10 ms; None if too short."""
    hi = duration_s - tail
    if hi < START_MIN_S:
        return None
    return round(rng.uniform(START_MIN_S, hi), 2)


def choose_excerpt(
    piece: Piece, notes: list[Note], rng: random.Random, tries: int = 20
) -> tuple[float, list[Note]] | None:
    """A (start, clipped notes) excerpt with at least MIN_NOTES onsets, or None (skip the piece)."""
    for _ in range(tries):
        start = draw_start(rng, piece.duration_s)
        if start is None:
            return None
        if count_onsets(notes, start, EXCERPT_S) >= MIN_NOTES:
            return start, clip_notes(notes, start, EXCERPT_S)
    return None


def decode_excerpt(path: Path, start: float, length: float = EXCERPT_S) -> np.ndarray:
    """(2, n) float32 at SR: `length` seconds from `start`, decoded by ffmpeg (padded if short)."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg not found on PATH")
    cmd = [ffmpeg, "-v", "error", "-nostdin", "-ss", f"{start:.3f}", "-t", f"{length:.3f}",
           "-i", str(path), "-vn", "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"]  # fmt: skip
    r = subprocess.run(cmd, capture_output=True, check=False, timeout=600)
    if r.returncode != 0 or not r.stdout:
        raise RuntimeError(f"ffmpeg failed on {path.name} ({r.returncode}): {r.stderr[:200]!r}")
    audio = np.frombuffer(r.stdout, np.float32).reshape(-1, 2).T.copy()
    want = round(length * SR)
    if audio.shape[1] < want:
        audio = np.pad(audio, ((0, 0), (0, want - audio.shape[1])))
    return audio[:, :want]
