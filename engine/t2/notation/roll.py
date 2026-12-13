# Copied from piano-transcriber v1 (C:/Users/aaron/Projects/piano-transcriber @ 53bfcc8, src/piano_transcriber/notation/roll.py).
# Changes: import paths (piano_transcriber -> t2).
"""Piano roll PNG: pitch vs. time, hand-coloured, with bar gridlines.

AC12: Renders a readable reference for a 4-minute piece showing note timing,
pitch, hand assignment, and bar boundaries.
"""

from pathlib import Path

import matplotlib

# Pick the file-output backend before pyplot is imported. Otherwise
# matplotlib selects an interactive GUI backend (Tk here) that this module
# never needs -- it only ever writes a PNG -- and which raises TclError once
# something else in the process has touched GUI state, or on any headless
# machine. This surfaced as an order-dependent failure: the roll tests
# passed alone and failed inside the full suite.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pretty_midi
from matplotlib import patches

from t2.util.errors import StageError

_PIXELS_PER_SECOND = 100
_PIXELS_PER_SEMITONE = 8


def render_piano_roll(
    midi_path: Path,
    downbeats: np.ndarray,
    png_path: Path,
) -> Path:
    """Render a piano roll PNG from a MIDI file.

    Args:
        midi_path: Path to the MIDI file.
        downbeats: Downbeat times in seconds (from rhythm detection).
        png_path: Destination PNG path. Parent directories are created.

    Returns:
        `png_path`.

    Raises:
        StageError: If the MIDI can't be loaded or rendering fails.
    """
    try:
        midi = pretty_midi.PrettyMIDI(str(midi_path))
    except Exception as e:
        raise StageError("roll", "Failed to load MIDI file", remedy="Check piano.mid exists") from e

    png_path = Path(png_path)
    png_path.parent.mkdir(parents=True, exist_ok=True)

    # Extract notes from all instruments.
    all_notes = []
    for instrument in midi.instruments:
        if instrument.is_drum:
            continue
        for note in instrument.notes:
            all_notes.append(
                {
                    "pitch": note.pitch,
                    "start": note.start,
                    "end": note.end,
                    "velocity": note.velocity,
                }
            )

    if not all_notes:
        raise StageError("roll", "No notes found in MIDI")

    duration = max(n["end"] for n in all_notes)
    min_pitch = min(n["pitch"] for n in all_notes)
    max_pitch = max(n["pitch"] for n in all_notes)

    width_px = int(duration * _PIXELS_PER_SECOND) + 100
    height_px = int((max_pitch - min_pitch + 1) * _PIXELS_PER_SEMITONE) + 100

    fig, ax = plt.subplots(figsize=(width_px / 100, height_px / 100), dpi=100)
    ax.set_xlim(0, duration)
    ax.set_ylim(min_pitch - 2, max_pitch + 2)
    ax.set_xlabel("Time (s)", fontsize=10)
    ax.set_ylabel("MIDI Pitch", fontsize=10)
    ax.set_title("Piano Roll", fontsize=12)

    # Draw bar gridlines.
    downbeats_sorted = np.sort(downbeats)
    for db in downbeats_sorted:
        if db <= duration:
            ax.axvline(x=db, color="lightgray", linewidth=0.5, alpha=0.7)

    # Draw notes: left hand (pitch < 60) in blue, right hand (pitch >= 60) in red.
    for note in all_notes:
        color = "blue" if note["pitch"] < 60 else "red"
        alpha = 0.6 + (note["velocity"] / 127.0) * 0.4
        rect = patches.Rectangle(
            (note["start"], note["pitch"] - 0.4),
            note["end"] - note["start"],
            0.8,
            linewidth=0,
            edgecolor="none",
            facecolor=color,
            alpha=alpha,
        )
        ax.add_patch(rect)

    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()

    try:
        fig.savefig(str(png_path), dpi=100, bbox_inches="tight")
        plt.close(fig)
    except Exception as e:
        raise StageError(
            "roll", "Failed to write PNG", remedy="Check disk space and write permissions"
        ) from e

    return png_path
