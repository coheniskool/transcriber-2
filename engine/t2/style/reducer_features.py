"""S7d features (S7a section 3): one function for training rows and inference tracks.

Input is S7b's row format (`reduction_dataset._rows`): fret / keys `[tick, tick_end, lane, kind]`, drums
`[tick, lane, cymbal, flags]`, plus the song's `res`, `tempos`, `ts` and source spans. Inference turns a
`Track` into the same rows, so the two paths cannot drift. Nothing here reads audio or the target chart.

A fret unit is a source onset (all gems on a tick); a drum unit is a source hit. `shape` is a bitmask of
lanes: bits 0-4 are green..orange, bit 5 is open.

One difference from S7a: S7b rows carry no forced flags for fret notes, so the context features use the
resolved kind only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from t2.schema.events import OPEN
from t2.style.features import grid_codes

OPEN_BIT = 5
#: grid code (4th, 8th, 16th, 32nd, triplet, other) -> fineness rank
_FINENESS = np.array([0, 1, 3, 4, 2, 5])
_KIND_CODE = {"": 0, "s": 1, "h": 2, "t": 3}
_NEAR = 8

_SHARED = [
    "strength", "beat_in_bar", "backbeat", "subbeat48", "grid", "in_run", "run_len", "run_pos",
    "run_parity", "finer_share_bar", "finer_share_near",
    "gap_prev_beats", "gap_next_beats", "gap_prev_s", "gap_next_s", "dens_bar", "dens_near",
    "med_gap_bar", "med_gap_near", "bpm", "bpm_median", "song_density",
    "in_star_power", "in_solo", "in_fill",
]  # fmt: skip
_FRET = [
    "sus_beats", "sus_s", "lane_lo", "lane_hi",
    "is_min_bar", "is_max_bar", "pos_bar", "range_bar",
    "is_min_near", "is_max_near", "pos_near", "range_near",
    "jump_prev", "jump_next", "turn",
    "shape", "size", "span", "has_open", "is_go", "same_as_prev", "repeat_len", "repeat_pos",
    "shape_m2", "shape_m1", "shape_p1", "shape_p2", "kind",
]  # fmt: skip
_DRUM = [
    "lane", "cymbal", "tick_mask", "hands", "kick_present",
    "lane_gap_prev_beats", "lane_gap_next_beats", "lane_gap_prev_s", "lane_gap_next_s",
    "hat_run_len", "hat_parity", "accent", "ghost", "flam", "disco", "double_kick",
]  # fmt: skip
FRET_NAMES: tuple[str, ...] = tuple(_SHARED + _FRET)
DRUM_NAMES: tuple[str, ...] = tuple(_SHARED + _DRUM)
AR_NAMES: tuple[str, ...] = ("prev_shape", "lane_delta_prev_kept")


@dataclass
class Units:
    """Features and the arrays the reducer needs, one row of `X` per unit."""

    part: str
    res: int
    X: np.ndarray  # (n_units, n_features) float32
    tick: np.ndarray  # per unit
    lane: np.ndarray | None  # per unit, drums only
    onset: np.ndarray  # per unit: index into the onset arrays
    o_tick: np.ndarray
    o_sec: np.ndarray
    o_shape: np.ndarray
    o_size: np.ndarray
    o_low: np.ndarray  # lowest pitch position (open = -1)
    duration_s: float
    bpm_median: float

    @property
    def n_onsets(self) -> int:
        return len(self.o_tick)


class Clock:
    """Tick -> seconds and BPM from the `[[tick, bpm], ...]` rows of S7b."""

    def __init__(self, tempos: list[list[float]], res: int):
        ch = sorted((int(t), float(b)) for t, b in tempos if b > 0)
        if not ch or ch[0][0] != 0:
            ch.insert(0, (0, 120.0))
        self.res = res
        self.ticks = np.array([t for t, _ in ch], dtype=float)
        self.bpms = np.array([b for _, b in ch], dtype=float)
        self.spt = 60.0 / (self.bpms * res)
        self.secs = np.concatenate([[0.0], np.cumsum(np.diff(self.ticks) * self.spt[:-1])])
        #: the same median as `features.make_ctx` (over tempo changes, not weighted by time)
        self.bpm_median = float(np.median([b for _, b in tempos])) if tempos else 120.0

    def _seg(self, tick: np.ndarray) -> np.ndarray:
        return np.clip(np.searchsorted(self.ticks, tick, side="right") - 1, 0, len(self.ticks) - 1)

    def sec(self, tick: Any) -> np.ndarray:
        t = np.asarray(tick, dtype=float)
        i = self._seg(t)
        return self.secs[i] + (t - self.ticks[i]) * self.spt[i]

    def bpm(self, tick: Any) -> np.ndarray:
        return self.bpms[self._seg(np.asarray(tick, dtype=float))]


def end_seconds(rows: list[list[Any]], part: str, res: int, tempos: list[list[float]]) -> float:
    """Chart time of the last event of a part's source rows (the density denominator)."""
    if not rows:
        return 1e-6
    last = max(r[0] for r in rows) if part == "drums" else max(r[1] for r in rows)
    return max(float(Clock(tempos, res).sec(last)), 1e-6)


def _bars(ts: list[list[int]], res: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(segment start tick, measure length in ticks, is 4/4)."""
    seg = sorted((int(t), int(n), int(d)) for t, n, d in ts)
    if not seg or seg[0][0] != 0:
        seg.insert(0, (0, 4, 4))
    starts = np.array([t for t, _, _ in seg])
    lens = np.array([max(1, res * 4 * n // max(d, 1)) for _, n, d in seg])
    four = np.array([n == 4 and d == 4 for _, n, d in seg])
    return starts, lens, four


def _runs(ticks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per onset: (length of the longest constant-gap run of 3+ onsets holding it, else 1; position)."""
    n = len(ticks)
    length = np.ones(n, dtype=int)
    pos = np.zeros(n, dtype=int)
    if n < 3:
        return length, pos
    gaps = np.diff(ticks)
    cut = np.flatnonzero(np.diff(gaps)) + 1
    for a, b in zip(np.r_[0, cut], np.r_[cut, len(gaps)], strict=True):
        k = b - a + 1  # onsets a..b
        if k < 3:
            continue
        better = k > length[a : b + 1]
        idx = np.arange(a, b + 1)[better]
        length[idx] = k
        pos[idx] = idx - a
    return length, pos


class _Window:
    """A variable-width window per onset, as a padded index matrix."""

    def __init__(self, lo: np.ndarray, hi: np.ndarray):
        width = int((hi - lo).max())
        idx = lo[:, None] + np.arange(width)[None, :]
        self.mask = idx < hi[:, None]
        self.idx = np.where(self.mask, idx, 0)
        self.lo, self.hi = lo, hi
        self.count = (hi - lo).astype(float)

    def min(self, a: np.ndarray) -> np.ndarray:
        return np.where(self.mask, a[self.idx], np.inf).min(axis=1)

    def max(self, a: np.ndarray) -> np.ndarray:
        return np.where(self.mask, a[self.idx], -np.inf).max(axis=1)

    def median_gap(self, gaps: np.ndarray) -> np.ndarray:
        """Median of the gaps between consecutive onsets inside the window; `gaps[j] = t[j+1]-t[j]`."""
        n = len(self.lo)
        if n < 2:
            return np.full(n, np.nan)
        m = self.mask & (self.idx < (self.hi - 1)[:, None])
        v = np.where(m, gaps[np.minimum(self.idx, len(gaps) - 1)], np.inf)
        v = np.sort(v, axis=1)
        k = m.sum(axis=1)
        rows = np.arange(n)
        a = v[rows, np.maximum((k - 1) // 2, 0)]
        b = v[rows, np.clip(k // 2, 0, v.shape[1] - 1)]
        return np.where(k > 0, (a + b) / 2, np.nan)


def _shift(a: np.ndarray, k: int, fill: float = -1.0) -> np.ndarray:
    """`a[i + k]`, `fill` outside."""
    n = len(a)
    out = np.full(n, fill, dtype=float)
    lo, hi = max(0, -k), min(n, n - k)
    if hi > lo:
        out[lo:hi] = a[lo + k : hi + k]
    return out


def _inside(sec: np.ndarray, tick: np.ndarray, spans: list[list[Any]], kind: str) -> np.ndarray:
    out = np.zeros(len(tick), dtype=float)
    for k, a, b in spans:
        if k == kind and a is not None and b is not None:
            out[(tick >= a) & (tick < b)] = 1.0
    return out


def unit_features(
    part: str,
    rows: list[list[Any]],
    *,
    res: int,
    tempos: list[list[float]],
    ts: list[list[int]],
    spans: list[list[Any]] | None = None,
    duration_s: float | None = None,
) -> Units:
    """Features of one source track. `duration_s` defaults to the track's own last event."""
    drums = part == "drums"
    res = int(res)
    clock = Clock(tempos, res)
    duration_s = duration_s or end_seconds(rows, part, res, tempos)
    names = DRUM_NAMES if drums else FRET_NAMES
    if drums:
        rows = sorted(rows, key=lambda r: (r[0], r[1]))
    else:
        rows = sorted(rows, key=lambda r: (r[0], r[2]))
    tick = np.array([r[0] for r in rows], dtype=np.int64)
    o_tick, onset = np.unique(tick, return_inverse=True)
    n = len(o_tick)
    if n == 0:
        e = np.zeros(0)
        return Units(part, res, np.zeros((0, len(names)), np.float32), tick, tick.copy() if drums
                     else None, onset, o_tick, e, e.astype(int), e.astype(int), e, duration_s,
                     clock.bpm_median)  # fmt: skip

    # onset-level lane sets
    o_shape = np.zeros(n, dtype=np.int64)
    lo = np.full(n, 99.0)
    hi = np.full(n, -99.0)
    kind = np.zeros(n)
    tick_end = o_tick.copy()
    for r, i in zip(rows, onset, strict=True):
        lane = r[1] if drums else r[2]
        o_shape[i] |= 1 << (OPEN_BIT if (not drums and lane == OPEN) else int(lane))
        p = -1.0 if (not drums and lane == OPEN) else float(lane)
        lo[i], hi[i] = min(lo[i], p), max(hi[i], p)
        if not drums:
            kind[i] = max(kind[i], _KIND_CODE.get(r[3], 0))
            tick_end[i] = max(tick_end[i], r[1])
    o_size = np.array([int(s).bit_count() for s in o_shape])

    sec = clock.sec(o_tick)
    beats = o_tick / res
    starts, lens, four = _bars(ts, res)
    seg = np.clip(np.searchsorted(starts, o_tick, side="right") - 1, 0, len(starts) - 1)
    mlen = lens[seg]
    in_bar = (o_tick - starts[seg]) % mlen
    on_beat = o_tick % res == 0
    strength = np.where(on_beat & (in_bar == 0), 2, np.where(on_beat, 1, 0))
    beat_in_bar = in_bar // res
    backbeat = on_beat & four[seg] & np.isin(beat_in_bar, (1, 3))
    code = grid_codes(o_tick, res)
    rank = _FINENESS[code]
    run_len, run_pos = _runs(o_tick)

    bar = _Window(
        np.searchsorted(o_tick, o_tick - mlen, side="left"),
        np.searchsorted(o_tick, o_tick + mlen, side="right"),
    )
    idx = np.arange(n)
    near = _Window(np.maximum(idx - _NEAR, 0), np.minimum(idx + _NEAR + 1, n))
    bar_span = clock.sec(o_tick + mlen) - clock.sec(np.maximum(o_tick - mlen, 0))
    near_span = sec[near.hi - 1] - sec[near.lo]
    gaps = np.diff(beats)

    def finer(w: _Window) -> np.ndarray:
        return (w.mask & (rank[w.idx] > rank[:, None])).sum(axis=1) / w.count

    f: dict[str, np.ndarray] = {
        "strength": strength,
        "beat_in_bar": beat_in_bar,
        "backbeat": backbeat,
        "subbeat48": np.round((o_tick % res) / res * 48),
        "grid": code,
        "in_run": run_len >= 3,
        "run_len": run_len,
        "run_pos": run_pos,
        "run_parity": run_pos % 2,
        "finer_share_bar": finer(bar),
        "finer_share_near": finer(near),
        "gap_prev_beats": beats - _shift(beats, -1, np.nan),
        "gap_next_beats": _shift(beats, 1, np.nan) - beats,
        "gap_prev_s": sec - _shift(sec, -1, np.nan),
        "gap_next_s": _shift(sec, 1, np.nan) - sec,
        "dens_bar": bar.count / np.maximum(bar_span, 1e-6),
        "dens_near": np.where(
            near_span > 0, (near.count - 1) / np.maximum(near_span, 1e-6), np.nan
        ),
        "med_gap_bar": bar.median_gap(gaps),
        "med_gap_near": near.median_gap(gaps),
        "bpm": clock.bpm(o_tick),
        "bpm_median": np.full(n, clock.bpm_median),
        "song_density": np.full(n, n / duration_s),
    }
    spans = spans or []
    for name, k in (("in_star_power", "star_power"), ("in_solo", "solo"), ("in_fill", "fill")):
        f[name] = _inside(sec, o_tick, spans, k)

    if not drums:
        f["sus_beats"] = (tick_end - o_tick) / res
        f["sus_s"] = clock.sec(tick_end) - sec
        f["lane_lo"], f["lane_hi"] = lo, hi
        for tag, w in (("bar", bar), ("near", near)):
            wmin, wmax = w.min(lo), w.max(hi)
            rng = wmax - wmin
            f[f"is_min_{tag}"] = lo == wmin
            f[f"is_max_{tag}"] = hi == wmax
            f[f"pos_{tag}"] = np.where(rng > 0, (lo - wmin) / np.where(rng > 0, rng, 1), 0.5)
            f[f"range_{tag}"] = rng
        jp = lo - _shift(lo, -1, np.nan)
        jn = _shift(lo, 1, np.nan) - lo
        f["jump_prev"], f["jump_next"] = jp, jn
        f["turn"] = np.nan_to_num(np.sign(jp) * np.sign(jn)) < 0
        frets = o_shape & 31
        hif = np.array([int(s).bit_length() - 1 for s in frets])
        lof = np.array([(int(s) & -int(s)).bit_length() - 1 for s in frets])
        same = np.r_[False, o_shape[1:] == o_shape[:-1]]
        group = np.cumsum(~same) - 1
        glen = np.bincount(group)
        first = np.flatnonzero(~same)
        f["shape"] = o_shape
        f["size"] = o_size
        f["span"] = np.where(frets > 0, hif - lof, 0)
        f["has_open"] = (o_shape >> OPEN_BIT) & 1
        f["is_go"] = (o_shape & 17) == 17
        f["same_as_prev"] = same
        f["repeat_len"] = glen[group]
        f["repeat_pos"] = idx - first[group]
        for k, name in ((-2, "shape_m2"), (-1, "shape_m1"), (1, "shape_p1"), (2, "shape_p2")):
            f[name] = _shift(o_shape, k)
        f["kind"] = kind
        X = np.column_stack([np.asarray(f[k], dtype=np.float32) for k in names])
        return Units(part, res, X, o_tick.copy(), None, idx, o_tick, sec, o_shape, o_size, lo,
                     duration_s, clock.bpm_median)  # fmt: skip

    lane = np.array([r[1] for r in rows], dtype=np.int64)
    m = len(rows)
    usec, ubeats = sec[onset], beats[onset]
    d: dict[str, np.ndarray] = {
        "lane": lane,
        "cymbal": np.array([-1 if r[2] is None else int(bool(r[2])) for r in rows]),
        "tick_mask": o_shape[onset],
        "hands": o_size[onset] - (o_shape[onset] & 1),
        "kick_present": o_shape[onset] & 1,
    }
    for name in ("lane_gap_prev_beats", "lane_gap_next_beats", "lane_gap_prev_s",
                 "lane_gap_next_s"):  # fmt: skip
        d[name] = np.full(m, np.nan)
    for ln in np.unique(lane):
        at = np.flatnonzero(lane == ln)
        for name, a in (("beats", ubeats), ("s", usec)):
            diff = np.diff(a[at])
            d[f"lane_gap_prev_{name}"][at[1:]] = diff
            d[f"lane_gap_next_{name}"][at[:-1]] = diff
    d["hat_run_len"] = np.zeros(m)
    d["hat_parity"] = np.zeros(m)
    hats = np.flatnonzero((lane == 2) & (d["cymbal"] != 0))
    hlen, hpos = _runs(tick[hats])
    d["hat_run_len"][hats] = hlen
    d["hat_parity"][hats] = hpos % 2
    flags = [set(r[3]) for r in rows]
    for name, wanted in (
        ("accent", {"accent"}),
        ("ghost", {"ghost"}),
        ("flam", {"flam"}),
        ("disco", {"disco", "disco_noflip"}),
        ("double_kick", {"double_kick"}),
    ):
        d[name] = np.array([bool(s & wanted) for s in flags])
    cols = [np.asarray(f[k], dtype=np.float32)[onset] for k in _SHARED]
    cols += [np.asarray(d[k], dtype=np.float32) for k in _DRUM]
    return Units(part, res, np.column_stack(cols), tick, lane, onset, o_tick, sec, o_shape, o_size,
                 lo, duration_s, clock.bpm_median)  # fmt: skip


def ar_columns(prev_shape: np.ndarray, low: np.ndarray, prev_low: np.ndarray) -> np.ndarray:
    """The B-AR inputs of kept onsets: previous target shape (-1 none) and source lane delta."""
    return np.column_stack([prev_shape, low - prev_low]).astype(np.float32)
