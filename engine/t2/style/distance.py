"""S6b: the AC-S6 style distance, the song-specificity test and the n-gram diversity check.

Fixed before any S6c result was seen; the definition and its reasons are in `tasks/findings/S6b.md`. Do not
change a weight, a bin or a threshold here after looking at S6c numbers: that would make AC-S6 a fit.

Distance between two charts of one song (`chart_distance`), per track (part x difficulty), each component a
number in [0, 1]:
- density rate: |ln(rate_a / rate_b)| / ln 2, capped at 1 (rate = onsets per second; a factor 2 is the max);
- density profile: total variation (TV) between the shares of onsets in 10 s windows of the song;
- chord: TV between the distributions of gems per onset (1, 2, 3, 4+); drums count kick and hands alike;
- grid: TV between the distributions of S3 grid classes (4th 8th 16th 32nd triplet other), each chart on its
  own tempo map;
- sustain (fret parts only): TV between the distributions of sustain length classes in beats
  (none, <=1/2, <=1, <=2, <=4, >4), after the sustain cutoff.
Weights: density, chord, grid and sustain 1/4 each, density split equally between rate and profile; drums have
no sustain, so their three groups weigh 1/3 each. A track one chart lacks scores 1; a track neither chart has is
left out. The chart distance is the mean over the tracks compared. Identical charts score exactly 0.

`specificity` and `diversity` take precomputed numbers so S6c can run them on any set of songs.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from t2.schema.events import Chart
from t2.style import bins
from t2.style.features import FRET_PARTS, Ctx, Onset, grid_codes, make_ctx, track_onsets

PARTS = (*FRET_PARTS, "drums")  # vocals are not in AC-S6 (no chord, grid or sustain meaning)
WINDOW_S = 10.0
RATE_CAP = math.log(2.0)
SUSTAIN_EDGES_BEATS = (0.5, 1.0, 2.0, 4.0)  # classes: none, <=0.5, <=1, <=2, <=4, >4
CHORD_CLASSES = 4  # 1, 2, 3, 4+
GRID_CLASSES = 6
GROUP_WEIGHT = {"density": 1.0, "chord": 1.0, "grid": 1.0, "sustain": 1.0}  # renormalised per part
DENSITY_SPLIT = {"rate": 0.5, "profile": 0.5}
NGRAM_N = 4
IOI_EDGES_BEATS = (0.1875, 0.375, 0.75, 1.5)  # IOI tokens: ~16th, ~8th, ~quarter, ~half, longer
BOOT_N, BOOT_SEED, ALPHA = 2000, 20261212, 0.05
MIN_NEIGHBOURS = 3


# ── Per-track summaries ─────────────────────────────────────────────────────────


@dataclass
class TrackStyle:
    """What the distance needs from one track: onset times and four class histograms."""

    part: str
    times: np.ndarray  # onset times, seconds
    chord: np.ndarray  # counts per chord class
    grid: np.ndarray  # counts per grid class
    sustain: np.ndarray | None  # counts per sustain class; None for drums
    tokens: list[str]  # n-gram tokens (diversity)


def _chord_class(o: Onset) -> int:
    return min(len(o.lanes), CHORD_CLASSES) - 1


def _sustain_class(beats: float) -> int:
    if beats <= 0:
        return 0
    return 1 + sum(beats > e for e in SUSTAIN_EDGES_BEATS)


def _ioi_class(beats: float) -> int:
    return sum(beats > e for e in IOI_EDGES_BEATS)


def track_style(part: str, on: Sequence[Onset], ctx: Ctx) -> TrackStyle:
    res = ctx.res
    ticks = np.array([o.tick for o in on], dtype=float)
    codes = grid_codes(ticks, res) if len(on) else np.array([], dtype=int)
    chord = np.bincount([_chord_class(o) for o in on if o.lanes], minlength=CHORD_CLASSES)
    sustain = None
    if part != "drums":
        sustain = np.bincount([_sustain_class(o.sus / res) for o in on], minlength=6)
    tokens = []
    for i, o in enumerate(on):
        ioi = (o.tick - on[i - 1].tick) / res if i else math.inf
        shape = ".".join(str(x) for x in o.lanes) + (
            "c" + ".".join(map(str, o.cymbals)) if o.cymbals else ""
        )
        tokens.append(f"{shape}/{_ioi_class(ioi)}")
    return TrackStyle(
        part=part,
        times=np.array([o.time for o in on], dtype=float),
        chord=chord.astype(float),
        grid=np.bincount(codes, minlength=GRID_CLASSES).astype(float),
        sustain=None if sustain is None else sustain.astype(float),
        tokens=tokens,
    )


def chart_styles(chart: Chart) -> dict[tuple[str, str], TrackStyle]:
    """`{(part, difficulty): TrackStyle}` for every fret and drum track with at least one onset."""
    ctx = make_ctx(chart)
    out: dict[tuple[str, str], TrackStyle] = {}
    for t in chart.tracks:
        key = (t.part, t.difficulty or "none")
        if t.part not in PARTS or key in out:
            continue
        on = track_onsets(t)
        if on:
            out[key] = track_style(t.part, on, ctx)
    return out


# ── Distance ────────────────────────────────────────────────────────────────────


def tv(a: np.ndarray, b: np.ndarray) -> float:
    """Total variation between two count vectors as distributions (0 when both are empty)."""
    sa, sb = float(a.sum()), float(b.sum())
    if sa == 0 and sb == 0:
        return 0.0
    if sa == 0 or sb == 0:
        return 1.0
    return 0.5 * float(np.abs(a / sa - b / sb).sum())


def _rate(times: np.ndarray, duration_s: float) -> float:
    return len(times) / duration_s if duration_s > 0 else 0.0


def components(a: TrackStyle, b: TrackStyle) -> dict[str, float]:
    """Each component in [0, 1] (module docstring). Both tracks share one time axis: the same song."""
    end = max(float(a.times.max(initial=0.0)), float(b.times.max(initial=0.0))) + 1e-9
    ra, rb = _rate(a.times, end), _rate(b.times, end)
    if ra == 0 and rb == 0:
        rate = 0.0
    elif ra == 0 or rb == 0:
        rate = 1.0
    else:
        rate = min(1.0, abs(math.log(ra / rb)) / RATE_CAP)
    edges = np.arange(0.0, end + WINDOW_S, WINDOW_S)
    pa, pb = np.histogram(a.times, edges)[0], np.histogram(b.times, edges)[0]
    out = {
        "density_rate": rate,
        "density_profile": tv(pa.astype(float), pb.astype(float)),
        "chord": tv(a.chord, b.chord),
        "grid": tv(a.grid, b.grid),
    }
    if a.sustain is not None and b.sustain is not None:
        out["sustain"] = tv(a.sustain, b.sustain)
    return out


def combine(comp: Mapping[str, float]) -> float:
    """Weighted mean of the groups present (weights renormalised over them)."""
    groups = {
        "density": DENSITY_SPLIT["rate"] * comp["density_rate"]
        + DENSITY_SPLIT["profile"] * comp["density_profile"],
        "chord": comp["chord"],
        "grid": comp["grid"],
    }
    if "sustain" in comp:
        groups["sustain"] = comp["sustain"]
    w = sum(GROUP_WEIGHT[g] for g in groups)
    return sum(GROUP_WEIGHT[g] * v for g, v in groups.items()) / w


def track_distance(a: TrackStyle, b: TrackStyle) -> float:
    return combine(components(a, b))


def chart_distance(
    a: Mapping[tuple[str, str], TrackStyle],
    b: Mapping[tuple[str, str], TrackStyle],
    tracks: Iterable[tuple[str, str]] | None = None,
) -> float:
    """Mean track distance over `tracks` (default: every track either chart has).

    A track in only one chart scores 1; a track in neither chart is left out. If `tracks` is given and none of
    them is in either chart, raise ValueError.
    """
    if tracks is None:
        keys = sorted(set(a) | set(b))
        if not keys:
            return 0.0
    else:
        keys = sorted(k for k in set(tracks) if k in a or k in b)
        if not keys:
            raise ValueError("none of the requested tracks is in either chart")
    return float(np.mean([track_distance(a[k], b[k]) if k in a and k in b else 1.0 for k in keys]))


# ── Bootstrap ───────────────────────────────────────────────────────────────────


def bootstrap_ci(
    values: Sequence[float],
    stat: Callable[[np.ndarray], float] = np.mean,
    n: int = BOOT_N,
    seed: int = BOOT_SEED,
) -> tuple[float, float, float]:
    """(statistic, low, high): percentile 95 % interval over songs (one value per song)."""
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return math.nan, math.nan, math.nan
    rng = np.random.default_rng(seed)
    boots = np.array([stat(v[rng.integers(0, v.size, v.size)]) for _ in range(n)])
    lo, hi = np.quantile(boots, [ALPHA / 2, 1 - ALPHA / 2])
    return float(stat(v)), float(lo), float(hi)


def improvement(raw: Sequence[float], with_priors: Sequence[float]) -> dict[str, Any]:
    """AC-S6 main test: per-song raw minus priors distance; holds when the interval's low end is > 0."""
    diff = np.asarray(raw, dtype=float) - np.asarray(with_priors, dtype=float)
    mean, lo, hi = bootstrap_ci(diff)
    return {"mean": mean, "ci95": [lo, hi], "n_songs": int(diff.size), "holds": bool(lo > 0)}


# ── Song specificity ────────────────────────────────────────────────────────────


@dataclass
class Song:
    id: str
    bpm: float  # song tempo of the official chart (S3 bpm_median)
    genre: str | None


def neighbours(songs: Sequence[Song], cfg: Mapping[str, Any] | None = None) -> dict[str, dict]:
    """`{song: {"others": [...], "level": ...}}`: other songs of similar tempo and genre.

    Same bins.yaml tempo bin and genre family; with fewer than MIN_NEIGHBOURS, the same tempo bin; then all.
    """
    cfg = cfg or bins.load_bins()
    keyed = {s.id: (bins.tempo_bin(s.bpm, cfg), bins.genre_family(s.genre, cfg)) for s in songs}
    out = {}
    for s in songs:
        t, g = keyed[s.id]
        rest = [x.id for x in songs if x.id != s.id]
        both = [x for x in rest if keyed[x] == (t, g)]
        tempo = [x for x in rest if keyed[x][0] == t]
        if len(both) >= MIN_NEIGHBOURS:
            out[s.id] = {"others": both, "level": "tempo+genre"}
        elif len(tempo) >= MIN_NEIGHBOURS:
            out[s.id] = {"others": tempo, "level": "tempo"}
        else:
            out[s.id] = {"others": rest, "level": "all"}
    return out


def specificity(
    dist: Callable[[str, str], float], near: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    """AC-S6 song specificity for one condition (raw or with priors).

    `dist(g, o)`: distance of song g's generated chart to song o's official chart. Per song,
    `log_ratio = ln(own / median over neighbours)`; the test holds when the 95 % bootstrap interval of the
    median log ratio lies below 0 (own song clearly closer). `share_closer` is reported alongside.
    """
    eps = 1e-9
    per_song = {}
    for s, nb in sorted(near.items()):
        if not nb["others"]:
            continue
        own = dist(s, s)
        other = float(np.median([dist(s, o) for o in nb["others"]]))
        per_song[s] = {
            "own": own,
            "others_median": other,
            "log_ratio": math.log((own + eps) / (other + eps)),
            "level": nb["level"],
        }
    ratios = [v["log_ratio"] for v in per_song.values()]
    med, lo, hi = bootstrap_ci(ratios, np.median)
    closer = [v["own"] < v["others_median"] for v in per_song.values()]
    return {
        "median_log_ratio": med,
        "ci95": [lo, hi],
        "share_closer": float(np.mean(closer)) if closer else math.nan,
        "n_songs": len(per_song),
        "holds": bool(per_song) and hi < 0,
        "songs": per_song,
    }


# ── Diversity (self-BLEU-style) ─────────────────────────────────────────────────


def _ngrams(tokens: Sequence[str], n: int) -> Counter:
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def self_bleu(sequences: Mapping[str, Sequence[str]], n_max: int = NGRAM_N) -> dict[str, float]:
    """Per sequence: BLEU-style similarity to all the others (leave one out).

    Clipped n-gram precision for n = 1..n_max against the most frequent count among the other sequences,
    add-one smoothed, geometric mean; no brevity penalty. 1 = every n-gram also occurs elsewhere.
    """
    grams = {k: [_ngrams(v, n) for n in range(1, n_max + 1)] for k, v in sequences.items()}
    out = {}
    for k, mine in grams.items():
        logs = []
        for n in range(n_max):
            ref: Counter = Counter()
            for other, g in grams.items():
                if other != k:
                    ref |= g[n]  # elementwise max
            total = sum(mine[n].values())
            hit = sum(min(c, ref[g]) for g, c in mine[n].items())
            logs.append(math.log((hit + 1) / (total + 1)))
        out[k] = math.exp(sum(logs) / n_max)
    return out


def diversity(
    generated: Mapping[str, Sequence[str]], official: Mapping[str, Sequence[str]]
) -> dict:
    """AC-S6 diversity: generated self-BLEU must not exceed the official one by more than bootstrap noise.

    Paired by song: per song, generated minus official self-BLEU (each within its own set); fails when the
    95 % bootstrap interval of the mean difference lies above 0.
    """
    songs = sorted(set(generated) & set(official))
    g = self_bleu({s: generated[s] for s in songs})
    o = self_bleu({s: official[s] for s in songs})
    diff = [g[s] - o[s] for s in songs]
    mean, lo, hi = bootstrap_ci(diff)
    return {
        "generated": float(np.mean([g[s] for s in songs])) if songs else math.nan,
        "official": float(np.mean([o[s] for s in songs])) if songs else math.nan,
        "excess": mean,
        "ci95": [lo, hi],
        "n_songs": len(songs),
        "holds": bool(songs) and lo <= 0,
    }


def tokens_of(styles: Mapping[tuple[str, str], TrackStyle], key: tuple[str, str]) -> list[str]:
    return styles[key].tokens if key in styles else []
