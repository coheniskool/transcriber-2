"""What labels, features and the product path share (no feature code here: T18a section 3)."""

from __future__ import annotations

import bisect
import hashlib
import itertools
from dataclasses import dataclass
from pathlib import Path

from t2 import config
from t2.charts.builder import BuildResult, build_chart
from t2.charts.drums import DrumsBuilder
from t2.charts.gameplay import bar_ticks
from t2.charts.guitar import GuitarBuilder, bass_builder, keys_builder
from t2.charts.vocals import VocalsBuilder
from t2.schema.analysis import AnalysisFile
from t2.schema.events import Chart, Track

#: The parts with a model (T18a scope).
PARTS = ("drums", "guitar", "bass")


def out_dir() -> Path:
    return config.data_root() / "out" / "t18"


def sha256_path(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_expert(analysis: AnalysisFile) -> tuple[Chart, list[BuildResult]]:
    """The generated Expert chart: the same builders and settings for labels, features and export."""
    builders = [GuitarBuilder(), bass_builder(), DrumsBuilder(), keys_builder(), VocalsBuilder()]
    return build_chart(analysis, builders)


def gems(track: Track) -> list:
    return list(track.hits if track.part == "drums" else track.notes)


def gem_time(g) -> float:
    return g.time if hasattr(g, "time") else g.onset


@dataclass(frozen=True, slots=True)
class Window:
    start_tick: int
    end_tick: int
    start_s: float
    end_s: float


def make_windows(chart: Chart, duration_s: float) -> list[Window]:
    """2-bar windows of the chart's own time signatures, to the audio end or the last gem. A last
    partial window shorter than one bar joins the one before it."""
    res = chart.tempo.resolution
    ticks = [g.tick for t in chart.tracks if t.part != "vocals" for g in gems(t)]
    end = max([chart.tempo.tick_at(duration_s), *(x + 1 for x in ticks)])
    bars = bar_ticks(chart, end + 16 * res)
    edges = [b for b in bars[::2] if b < end] + [end]
    if len(edges) > 2:
        i = bisect.bisect_right(bars, edges[-2]) - 1
        if end - edges[-2] < bars[i + 1] - bars[i]:
            del edges[-2]
    sec = chart.tempo.seconds_at
    return [Window(a, b, sec(a), sec(b)) for a, b in itertools.pairwise(edges)]


def window_of(windows: list[Window], time_s: float) -> int:
    """Index of the window holding `time_s`; times outside the chart go to the first or last."""
    i = bisect.bisect_right([w.start_s for w in windows], time_s + 1e-9) - 1
    return min(max(i, 0), len(windows) - 1)
