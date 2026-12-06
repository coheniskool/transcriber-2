"""Banded subsequence DTW and the song-level (joint) warp of R18b (design section 1.4, 1.5).

The tab's clock is one clock, so one warp is fitted per file from every part at once (the mean of the
per-part frame costs). There is no global tempo or offset fit anywhere: the steps (1,1), (1,2), (2,1)
bound the *local* audio/tab tempo ratio to [0.5, 2] and nothing else. The audio axis is open at both
ends (subsequence), the tab axis is fully consumed.

Two passes: a coarse DTW over the whole song (features pooled `coarse` frames), then a fine DTW in a
+-`band_s` band around the interpolated coarse path.

This module needs only `Layer` (features.py) and a few `FollowSettings` fields (sr, hop, coarse,
band_s, optionally transpositions), both used by duck typing, and imports `frame_cost` lazily, so it
stands alone until those modules land.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from t2.overrides.follow.features import Layer
    from t2.overrides.follow.settings import FollowSettings

#: (tab frames, audio frames, audio silent flags, part) -> (n_tab, n_audio) cost matrix
CostFn = Callable[[np.ndarray, np.ndarray, np.ndarray, str], np.ndarray]

_CHUNK = 512  # fine rows costed at a time


@dataclass(slots=True)
class Warp:
    """Monotone map from score seconds (the tab's own clock) to audio seconds. Diagnostic and
    prediction only: events are placed on audio onsets, never at a warped tab time."""

    tab_s: np.ndarray
    audio_s: np.ndarray
    transposition: int = 0

    def __call__(self, score_s: np.ndarray) -> np.ndarray:
        """Predicted audio seconds for score seconds (clamped to the path's ends)."""
        return np.interp(np.asarray(score_s, dtype=float), self.tab_s, self.audio_s)

    def local_ratio(self, window_s: float = 8.0) -> np.ndarray:
        """Audio seconds per score second over windows of `window_s` (step half a window). Diagnostic
        only: never a quality measure. Empty when the path is shorter than one window."""
        if len(self.tab_s) < 2 or window_s <= 0:
            return np.empty(0)
        t0, t1 = float(self.tab_s[0]), float(self.tab_s[-1])
        starts = np.arange(t0, t1 - window_s + 1e-9, window_s / 2.0)
        if len(starts) == 0:
            return np.empty(0)
        return (self(starts + window_s) - self(starts)) / window_s


def _shift(a: np.ndarray, sh: int) -> np.ndarray:
    """out[k] = a[k + sh] where that index is in range, else inf."""
    out = np.full(a.shape, np.inf)
    w = a.shape[0]
    if sh >= 0:
        if sh < w:
            out[: w - sh] = a[sh:]
    elif -sh < w:
        out[-sh:] = a[: w + sh]
    return out


def subsequence_dtw(cost: np.ndarray, lo: np.ndarray | None = None) -> np.ndarray:
    """Subsequence DTW over `cost` (rows = tab frames, columns = audio frames).

    `lo` makes the cost banded: `cost[i, k]` is audio column `lo[i] + k`. The begin and end are free on
    the audio axis, the tab axis is consumed from row 0 to the last row. Steps (1,1), (1,2), (2,1);
    each step pays for every cell it crosses, so the local ratio audio/tab stays within [0.5, 2].

    Returns a (rows, 2) int array of (row, audio column), exactly one entry per row.
    Raises ValueError when no path exists (tab more than twice as long as the audio)."""
    n, w = cost.shape
    if n == 0 or w == 0:
        raise ValueError("empty cost matrix")
    lo = np.zeros(n, dtype=int) if lo is None else np.asarray(lo, dtype=int)
    d = np.full((n, w), np.inf)
    step = np.zeros((n, w), dtype=np.int8)
    d[0] = cost[0]
    for i in range(1, n):
        sh = int(lo[i] - lo[i - 1])
        cands = np.full((3, w), np.inf)
        cands[0] = _shift(d[i - 1], sh - 1)
        # (1,2): from (i-1, j-2), also pays the skipped cell (i, j-1)
        skipped = np.full(w, np.inf)
        skipped[1:] = cost[i, :-1]
        cands[1] = _shift(d[i - 1], sh - 2) + skipped
        if i >= 2:
            # (2,1): from (i-2, j-1), also pays the skipped cell (i-1, j)
            cands[2] = _shift(d[i - 2], int(lo[i] - lo[i - 2]) - 1) + _shift(cost[i - 1], sh)
        best = cands.argmin(axis=0)
        d[i] = cands[best, np.arange(w)] + cost[i]
        step[i] = best
    k = int(np.argmin(d[-1]))
    if not np.isfinite(d[-1, k]):
        raise ValueError(
            "no feasible DTW path (tab too long for the audio at a local ratio of 0.5)"
        )
    i = n - 1
    j = int(lo[i]) + k
    path = [(i, j)]
    while i > 0:
        s = step[i, j - int(lo[i])]
        if s == 0:
            i, j = i - 1, j - 1
        elif s == 1:
            i, j = i - 1, j - 2
        else:
            path.append((i - 1, j))
            i, j = i - 2, j - 1
        path.append((i, j))
    return np.array(path[::-1], dtype=int)


def _pool(feat: np.ndarray, silent: np.ndarray, part: str, coarse: int):
    """Pool fine frames to coarse ones: max for onset and flux rows, sum for the 12 chroma rows."""
    m = feat.shape[1] // coarse
    blk = feat[:, : m * coarse].reshape(feat.shape[0], m, coarse)
    sil = silent[: m * coarse].reshape(m, coarse).all(axis=1)
    if part == "drums":
        return blk.max(axis=2), sil
    return np.vstack([blk[:12].sum(axis=2), blk[12:].max(axis=2)]), sil


def _transposed(tab: np.ndarray, part: str, shift: int) -> np.ndarray:
    if shift == 0 or part == "drums":
        return tab
    out = tab.copy()
    out[:12] = np.roll(tab[:12], shift, axis=0)
    return out


def _coarse_path(layers, nt, na, s, cost_fn, shift) -> tuple[np.ndarray, float]:
    cost = 0.0
    for lay in layers:
        tab = _transposed(lay.tab[:, :nt], lay.part, shift)
        tf, _ = _pool(tab, np.zeros(nt, dtype=bool), lay.part, s.coarse)
        af, a_sil = _pool(lay.audio[:, :na], lay.audio_silent[:na], lay.part, s.coarse)
        cost = cost + cost_fn(tf, af, a_sil, lay.part) / len(layers)
    path = subsequence_dtw(cost)
    return path, float(cost[path[:, 0], path[:, 1]].mean())


def joint_warp(
    layers: list[Layer],
    s: FollowSettings,
    *,
    cost_fn: CostFn | None = None,
    coarse_only: bool = False,
) -> Warp:
    """One warp for every part of a file. `layers` hold the tab and audio features of each part on
    their own frame grids (hop `s.hop` at `s.sr`); the tab grid starts at score time 0. The cost is the
    mean of the per-part costs, so a part whose own features say little (a silent stem) adds a flat
    cost and the other layers decide. `cost_fn` defaults to `features.frame_cost`."""
    if not layers:
        raise ValueError("joint_warp needs at least one layer")
    if cost_fn is None:
        from t2.overrides.follow.features import frame_cost as cost_fn
    nt = min(lay.tab.shape[1] for lay in layers)
    na = min(lay.audio.shape[1] for lay in layers)
    if nt < 2 * s.coarse or na < 2 * s.coarse:
        raise ValueError("tab or audio too short to follow")
    # coarse pass, optionally over chroma rotations of the tab (pitched parts); keep the cheapest
    # (strict < so a tie keeps the earliest, i.e. no transposition)
    best_path, best_cost, best_shift = None, np.inf, 0
    for shift in getattr(s, "transpositions", (0,)):
        path, c = _coarse_path(layers, nt, na, s, cost_fn, shift)
        if c < best_cost:
            best_path, best_cost, best_shift = path, c, shift
    if coarse_only:
        assert best_path is not None
        k = s.coarse * s.hop / s.sr
        return Warp(
            tab_s=best_path[:, 0] * k, audio_s=best_path[:, 1] * k, transposition=best_shift
        )
    # fine pass: band around the interpolated coarse path (coarse frame c = fine frame c * coarse)
    centre = np.interp(np.arange(nt) / s.coarse, best_path[:, 0], best_path[:, 1]) * s.coarse
    w = min(2 * int(s.band_s * s.sr / s.hop) + 1, na)
    lo = np.clip(np.round(centre).astype(int) - w // 2, 0, na - w)
    cost = np.zeros((nt, w))
    for i0 in range(0, nt, _CHUNK):
        rows = np.arange(i0, min(nt, i0 + _CHUNK))
        cols = lo[rows][:, None] + np.arange(w)[None, :]
        uniq, inv = np.unique(cols, return_inverse=True)
        inv = inv.reshape(cols.shape)
        for lay in layers:
            tab = _transposed(lay.tab[:, rows], lay.part, best_shift)
            full = cost_fn(tab, lay.audio[:, uniq], lay.audio_silent[uniq], lay.part)
            cost[rows] += np.take_along_axis(full, inv, axis=1) / len(layers)
    path = subsequence_dtw(cost, lo)
    return Warp(
        tab_s=path[:, 0] * s.hop / s.sr,
        audio_s=path[:, 1] * s.hop / s.sr,
        transposition=best_shift,
    )
