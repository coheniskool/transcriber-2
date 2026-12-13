# Copied from piano-transcriber v1 (C:/Users/aaron/Projects/piano-transcriber @ 53bfcc8, src/piano_transcriber/report/chart.py).
# Changes: import paths (piano_transcriber -> t2).
"""Chord chart output: bar-aligned `chords.md`, plus lossless `chords.json`.

`chords.md` is meant to be played from directly — Aaron reads it while
sitting at the piano — so it groups chords by bar rather than dumping raw
timestamps. `chords.json` is the same data, structured for round-tripping
(`--rerender` in a later task rebuilds notation from it without re-running
analysis).
"""

import itertools
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from t2.detect.chords import DEFAULT_FLAG_PERCENTILE, flag_low_confidence
from t2.detect.chords_chordino import ChordSegment
from t2.detect.key import KeyResult
from t2.detect.rhythm import RhythmAnalysis

NO_CHORD_CELL = "N.C."
_LOW_CONFIDENCE_MARK = "?"
_CHANGE_SEPARATOR = " → "


def bar_spans(downbeats: np.ndarray, duration: float) -> list[tuple[float, float]]:
    """Bar boundaries covering `[0, duration)`.

    Content before the first downbeat (a pickup) is folded into bar 1 rather
    than given its own row — simpler to read, and rare enough in practice not
    to earn a special case.

    Args:
        downbeats: Downbeat times in seconds, from `rhythm.detect_rhythm`.
        duration: Track length in seconds.

    Returns:
        `(start, end)` spans in chronological order. A single span covering
        the whole track when there are no usable interior downbeats.
    """
    if duration <= 0:
        return []
    interior = sorted({float(d) for d in downbeats if 0.0 < d < duration})
    edges = [0.0, *interior, duration]
    return list(itertools.pairwise(edges))


def _bar_cell(
    chords: list[ChordSegment],
    start: float,
    end: float,
    flagged: frozenset[ChordSegment],
) -> str:
    """The chord chart cell for one bar: its chord(s), collapsed and marked.

    A run of repeated symbols collapses to one cell, marked when *any* segment
    in the run is flagged -- the run is only as trustworthy as its weakest
    member, which is what the old per-bar minimum expressed before flagging
    became percentile-based (T42).
    """
    overlapping = sorted(
        (c for c in chords if c.start < end and c.end > start), key=lambda c: c.start
    )
    cells = []
    for symbol, group in itertools.groupby(overlapping, key=lambda c: c.symbol):
        mark = _LOW_CONFIDENCE_MARK if any(c in flagged for c in group) else ""
        cells.append(f"{symbol}{mark}")
    return _CHANGE_SEPARATOR.join(cells) if cells else NO_CHORD_CELL


def render_chord_chart(
    chords: list[ChordSegment],
    downbeats: np.ndarray,
    duration: float,
    *,
    title: str = "Chords",
    key: KeyResult | None = None,
    rhythm: RhythmAnalysis | None = None,
    flag_percentile: float = DEFAULT_FLAG_PERCENTILE,
) -> str:
    """Render a bar-aligned Markdown chord chart.

    Args:
        chords: Chord segments, chronological.
        downbeats: Downbeat times in seconds, used for bar boundaries.
        duration: Track length in seconds.
        title: Chart heading.
        key: Detected key, shown in the header if given.
        rhythm: Detected rhythm, whose time signature and tempo are shown in
            the header if given.

    Returns:
        Markdown text, newline-terminated.
    """
    lines = [f"# {title}", ""]

    meta = []
    if key is not None:
        meta.append(f"**Key:** {key.tonic} {key.mode}")
    if rhythm is not None:
        meta.append(f"**Time:** {rhythm.time_signature[0]}/{rhythm.time_signature[1]}")
        meta.append(f"**Tempo:** {round(rhythm.tempo)} BPM")
    if meta:
        lines.append("  ".join(meta))
        lines.append("")

    spans = bar_spans(downbeats, duration)
    if not spans:
        lines.append("_No chords detected._")
        return "\n".join(lines) + "\n"

    flagged = frozenset(flag_low_confidence(chords, percentile=flag_percentile))

    lines.append("| Bar | Chords |")
    lines.append("|-----|--------|")
    for i, (start, end) in enumerate(spans, start=1):
        lines.append(f"| {i} | {_bar_cell(chords, start, end, flagged)} |")

    if flagged:
        lines.append("")
        lines.append(
            f"`{_LOW_CONFIDENCE_MARK}` marks the least-confident {flag_percentile:.0f}% "
            "of this track's chords — the ones the recognizers agreed on least, "
            "worth a second listen. It is a share of *this* track, not an absolute "
            "score, so a mark here is not comparable to a mark on another track."
        )

    return "\n".join(lines) + "\n"


def chords_to_json(chords: list[ChordSegment]) -> str:
    """Serialize `chords` losslessly, for `--rerender` and external tooling."""
    return json.dumps([asdict(c) for c in chords], indent=2)


def chords_from_json(data: str) -> list[ChordSegment]:
    """Inverse of `chords_to_json`.

    Raises:
        ValueError / TypeError: If `data` isn't a JSON array of ChordSegment
            fields.
    """
    return [ChordSegment(**item) for item in json.loads(data)]


def write_chord_outputs(
    chords: list[ChordSegment],
    downbeats: np.ndarray,
    duration: float,
    out_dir: Path,
    *,
    title: str = "Chords",
    key: KeyResult | None = None,
    rhythm: RhythmAnalysis | None = None,
    flag_percentile: float = DEFAULT_FLAG_PERCENTILE,
) -> None:
    """Write `chords.md` and `chords.json` into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    markdown = render_chord_chart(
        chords,
        downbeats,
        duration,
        title=title,
        key=key,
        rhythm=rhythm,
        flag_percentile=flag_percentile,
    )
    (out_dir / "chords.md").write_text(markdown, encoding="utf-8")
    (out_dir / "chords.json").write_text(chords_to_json(chords), encoding="utf-8")
