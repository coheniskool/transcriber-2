"""Align a reference's onsets to audio (T15): one global offset, two independent estimators.

A reference (CH chart, tab, MIDI) has its own clock: seconds from chart tick 0, or from the score's
start. The audio has another. `audio_time = ref_time + offset_s`; the offset is whatever the charter's
`delay`, a lead-in or a tempo-map convention made it. This module finds it from the audio alone, never
from a detector's output (T10d showed STRUM's drum hits are the thing under test, so they cannot be the
yardstick).

Two estimators on the same onset envelope (log-mel flux, 512-sample window, 2.9 ms hop):
- `xcorr`: cross-correlation of the envelope with the reference's hits as 12 ms Gaussians over +-`max_lag_s`,
  parabolic peak. Coarse but global: needs no onset decisions.
- `peaks`: peak-pick the envelope, match every reference hit (shifted by the xcorr offset) to the nearest audio
  onset within +-60 ms, take the median difference. Fine: this is the number used.
Their gap, the residual after the final offset, and the spread of the offset over eight windows of the
song are reported. A tab or chart whose tempo drifts away from the recording shows up as a large spread.

Calibration: the envelope has a small systematic bias (a flux peak lands slightly before the attack).
`ENVELOPE_BIAS_S` is measured with synthetic noise bursts (`tests/unit/test_overrides_align.py`) and
removed, so a known shift is recovered to a few milliseconds.
"""

from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

#: Bumped when the aligner's decisions change; keys the bench's offset cache (R4 section 1). 2 = R16b, 3 = R18b grey zone.
ALIGNER_VERSION = "t15-r18b-3"
SR = 22050
HOP = 64  # 2.9 ms
N_FFT = 512
LAG = 2  # frames the flux looks back
FRAME_S = HOP / SR
#: envelope peak time minus true attack time, measured on synthetic noise bursts (subtracted).
ENVELOPE_BIAS_S = 0.0055
GAUSS_SIGMA_S = 0.012
PEAK_MATCH_S = 0.060
WINDOWS = 8
MIN_WINDOW_HITS = 12
DENSE_HITS = WINDOWS * MIN_WINDOW_HITS  # 96: eight equal-width windows
MID_HITS = 4 * MIN_WINDOW_HITS  # 48: four equal-count windows below DENSE_HITS
MIN_DRIFT_HITS = 16  # below this drift cannot be tested (R16b)
TIE_RATIO = 0.95  # a rival peak within 5% of the best counts as a tie
AMBIGUOUS_MIN_RATE = 0.80
# grey-zone accept rule (R18b, dev-tuned from Black Dog bass; Track00019 fails on peak ratio)
GREY_MIN_RATIO = 1.10
GREY_MIN_RATE = 0.95
GREY_MAX_GAP_S = 0.005
GREY_MAX_SPREAD_S = 0.010
GREY_MAX_RESIDUAL_S = 0.012


@dataclass(slots=True)
class WindowOffset:
    start_s: float
    end_s: float
    n_hits: int
    n_matched: int
    offset_s: float | None  # None when too few hits matched


@dataclass(slots=True)
class AlignResult:
    """`audio_time = ref_time + offset_s`. `ok` is true only when the offset is trustworthy."""

    offset_s: float  # final (peaks) offset
    xcorr_offset_s: float
    method_gap_s: float  # |peaks - xcorr|
    ncc: float  # normalised correlation at the xcorr peak, 0..1
    peak_ratio: float  # xcorr peak over the best peak at least 100 ms away (>= 1)
    n_ref: int
    n_matched: int  # reference hits within 60 ms of an audio onset at the final offset
    match_rate: float
    residual_median_s: float  # median |audio onset - (ref + offset)| over matched hits
    residual_p90_s: float
    n_audio_onsets: int
    windows: list[WindowOffset] = field(default_factory=list)
    window_spread_s: float | None = None  # max - min of window offsets (windows with enough hits)
    max_lag_s: float = 1.5
    ok: bool = False
    reason: str = ""
    drift_tested: bool = True  # false when the part has too few hits for any window comparison
    drift_note: str = ""
    rival_closer: bool = False  # a near-tied xcorr peak (beat multiple) lies nearer zero offset
    #: sparse part (< DENSE_HITS hits): the 10 ms spread check is judged on ~12-hit windows, so it is weak
    drift_check_weak: bool = False
    #: "ncc" = passed the normal ncc gate; "corroborated" = ncc in the grey zone [grey_ncc, min_ncc) but
    #: every independent check passed (R18b); "" = not accepted
    accepted_by: Literal["ncc", "corroborated", ""] = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        return {k: (round(v, 5) if isinstance(v, float) else v) for k, v in d.items()}


# ── Envelope ────────────────────────────────────────────────────────────────────


def load_mono(path: Path, sr: int = SR) -> np.ndarray:
    """Audio file -> mono float32 at `sr` (soundfile, ffmpeg fallback via `t2.audio_io`, R11)."""
    from t2.audio_io import load_mono as _load_mono

    return _load_mono(Path(path), sr)


def onset_envelope(y: np.ndarray, sr: int = SR) -> np.ndarray:
    """Positive log-mel spectral flux, one value per `HOP` samples (frame i is centred on i*HOP)."""
    import librosa

    env = librosa.onset.onset_strength(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP, lag=LAG, max_size=1, center=True
    )
    return np.asarray(env, dtype=np.float64)


def _flatten(env: np.ndarray) -> np.ndarray:
    """Remove the slow level (0.5 s moving mean) and negatives, so loud passages do not dominate."""
    from scipy.ndimage import uniform_filter1d

    size = max(3, int(0.5 / FRAME_S))
    out = env - uniform_filter1d(env, size=size, mode="nearest")
    return np.clip(out, 0.0, None)


def audio_onsets(env: np.ndarray) -> np.ndarray:
    """Onset times (s) of the envelope's peaks, at least 20 ms apart, above mean + 0.5 std."""
    from scipy.signal import find_peaks

    f = _flatten(env)
    if not len(f) or f.max() <= 0:
        return np.zeros(0)
    thr = f.mean() + 0.5 * f.std()
    idx, _ = find_peaks(f, height=thr, distance=max(1, int(0.020 / FRAME_S)))
    return idx * FRAME_S - ENVELOPE_BIAS_S


# ── Estimators ──────────────────────────────────────────────────────────────────


def _train(times: np.ndarray, n: int, shift_frames: int = 0) -> np.ndarray:
    """The reference as Gaussians on the envelope's frame grid (positions may be fractional)."""
    sig = GAUSS_SIGMA_S / FRAME_S
    x = np.zeros(n)
    half = int(4 * sig)
    for t in times:
        c = t / FRAME_S + shift_frames
        lo, hi = max(0, int(c) - half), min(n, int(c) + half + 1)
        if hi > lo:
            k = np.arange(lo, hi)
            x[lo:hi] += np.exp(-0.5 * ((k - c) / sig) ** 2)
    return x


def xcorr_offset(
    ref_times: np.ndarray, env: np.ndarray, max_lag_s: float
) -> tuple[float, float, float]:
    """(offset_s, normalised correlation at the peak, peak ratio) by FFT cross-correlation."""
    off, peak, ratio, _closer = xcorr_offset_ex(ref_times, env, max_lag_s)
    return off, peak, ratio


def xcorr_offset_ex(
    ref_times: np.ndarray, env: np.ndarray, max_lag_s: float
) -> tuple[float, float, float, bool]:
    """`xcorr_offset` plus `rival_closer`: a local peak within `TIE_RATIO` of the best, more than 100 ms
    away, whose offset is smaller in magnitude (the signature of a beat-multiple alias)."""
    from scipy.signal import fftconvolve, find_peaks

    f = _flatten(env)
    if len(ref_times) == 0 or f.max() <= 0:
        return 0.0, 0.0, 1.0, False
    n = len(f)
    train = _train(ref_times - ref_times.min(), n)  # anchor at 0 so lags stay in range
    base = ref_times.min()
    # corr[k] = sum_t f[t + k] * train[t]  -> lag k frames of the *anchored* train
    full = fftconvolve(f, train[::-1], mode="full")
    lags = np.arange(-(n - 1), n)
    norm = np.sqrt((f**2).sum() * (train**2).sum()) or 1.0
    ncc = full / norm
    # anchored lag k places the first hit at k*FRAME_S, so offset = k*FRAME_S - base
    centre = base / FRAME_S
    k_lo = round(centre - max_lag_s / FRAME_S)
    k_hi = round(centre + max_lag_s / FRAME_S)
    sel = (lags >= k_lo) & (lags <= k_hi)
    if not sel.any():
        return 0.0, 0.0, 1.0, False
    seg, seg_lags = ncc[sel], lags[sel]
    i = int(np.argmax(seg))
    peak = float(seg[i])
    frac = 0.0
    if 0 < i < len(seg) - 1:  # parabolic refinement
        a, b, c = seg[i - 1], seg[i], seg[i + 1]
        den = a - 2 * b + c
        frac = 0.5 * (a - c) / den if den else 0.0
    off = (seg_lags[i] + frac) * FRAME_S - base - ENVELOPE_BIAS_S
    far = np.abs(seg_lags - seg_lags[i]) > int(0.100 / FRAME_S)
    second = float(seg[far].max()) if far.any() else 0.0
    ratio = peak / second if second > 1e-12 else float("inf")
    pk, _ = find_peaks(seg, height=TIE_RATIO * peak, distance=max(1, int(0.020 / FRAME_S)))
    rival_off = (
        (seg_lags[pk] * FRAME_S - base - ENVELOPE_BIAS_S)[far[pk]] if len(pk) else np.zeros(0)
    )
    closer = bool(len(rival_off) and np.min(np.abs(rival_off)) < abs(off) - 0.100)
    return float(off), peak, float(min(ratio, 99.0)), closer


def _nearest_diffs(
    ref: np.ndarray, onsets: np.ndarray, offset: float, tol: float
) -> tuple[np.ndarray, np.ndarray]:
    """For each ref hit (shifted by `offset`) the signed difference to the nearest audio onset, and
    the mask of hits that have one within `tol`."""
    if len(onsets) == 0 or len(ref) == 0:
        return np.zeros(len(ref)), np.zeros(len(ref), dtype=bool)
    shifted = ref + offset
    j = np.searchsorted(onsets, shifted)
    left = onsets[np.clip(j - 1, 0, len(onsets) - 1)]
    right = onsets[np.clip(j, 0, len(onsets) - 1)]
    d_left, d_right = left - shifted, right - shifted
    d = np.where(np.abs(d_left) <= np.abs(d_right), d_left, d_right)
    return d, np.abs(d) <= tol


def peaks_offset(
    ref_times: np.ndarray, onsets: np.ndarray, coarse: float, tol: float = PEAK_MATCH_S
) -> tuple[float, int]:
    """Offset refined from `coarse`: coarse + median(nearest audio onset - shifted hit). (offset, n_matched)"""
    d, ok = _nearest_diffs(ref_times, onsets, coarse, tol)
    if ok.sum() == 0:
        return coarse, 0
    return float(coarse + np.median(d[ok])), int(ok.sum())


def estimate_offset(
    ref_times: list[float] | np.ndarray,
    y: np.ndarray | None = None,
    *,
    audio: Path | None = None,
    sr: int = SR,
    max_lag_s: float = 1.5,
    min_ncc: float = 0.25,
    min_ratio: float = 1.05,
    max_spread_s: float = 0.020,
    env: np.ndarray | None = None,
    grey_ncc: float = 0.20,
) -> AlignResult:
    """Find the global offset of `ref_times` (seconds) in `audio` (a path) or in samples `y`.

    `ok` needs: enough reference hits, a clear xcorr peak (`ncc >= min_ncc` and `peak_ratio >= min_ratio`),
    and at least 40% of the hits matched. The 20 ms criterion is not in `ok`; read `residual_median_s`,
    `method_gap_s` and `window_spread_s` (all three are reported, `aligned_within` combines them).

    Grey zone (R18b, dev-tuned on one case, Black Dog bass): `grey_ncc <= ncc < min_ncc` is still accepted
    (`accepted_by == "corroborated"`) when every independent check is tight: peak ratio >= 1.10, match rate
    >= 0.95, peaks/xcorr gap <= 5 ms, window spread <= 10 ms and median residual <= 12 ms.
    """
    ref = np.sort(np.asarray(ref_times, dtype=np.float64))
    if env is None:  # a caller that already has the envelope (the chart gate, R11) passes it in
        if y is None:
            if audio is None:
                raise ValueError("estimate_offset needs `audio`, `y` or `env`")
            y = load_mono(audio, sr)
        env = onset_envelope(y, sr)
    onsets = audio_onsets(env)
    if len(ref) < 8:
        return AlignResult(
            0.0, 0.0, 0.0, 0.0, 1.0, len(ref), 0, 0.0, 0.0, 0.0, len(onsets), max_lag_s=max_lag_s,
            reason=f"only {len(ref)} reference hits",
        )  # fmt: skip
    xc, ncc, ratio, closer = xcorr_offset_ex(ref, env, max_lag_s)
    final, n_match = peaks_offset(ref, onsets, xc)
    d, ok = _nearest_diffs(ref, onsets, final, PEAK_MATCH_S)
    resid = np.abs(d[ok])
    windows = _windows(ref, onsets, final)
    good = [w.offset_s for w in windows if w.offset_s is not None]
    spread = float(max(good) - min(good)) if len(good) >= 2 else None
    drift_tested = spread is not None
    drift_note = ""
    if len(ref) < MIN_DRIFT_HITS:
        drift_note = f"too few hits to test drift ({len(ref)} < {MIN_DRIFT_HITS})"
    elif spread is None:
        drift_note = "too few matched hits to test drift"
    rate = n_match / len(ref)
    gap = abs(final - xc)
    reason = ""
    if ncc < min_ncc:
        reason = f"no clear correlation peak (ncc {ncc:.3f}, peak ratio {ratio:.2f})"
        if ncc < 0.15 and len(ref) >= MID_HITS:
            reason += ": tab and recording differ in tempo (or are different material)"
    elif ratio < min_ratio and not (gap <= 0.020 and rate >= AMBIGUOUS_MIN_RATE and not closer):
        reason = (
            f"ambiguous between beat multiples (ncc {ncc:.3f}, peak ratio {ratio:.2f}, "
            f"offset {final:+.3f} s{', a tied peak lies nearer zero' if closer else ''})"
        )
    elif rate < 0.4:
        reason = f"only {rate:.0%} of reference hits have an audio onset within 60 ms"
    res = AlignResult(
        offset_s=final,
        xcorr_offset_s=xc,
        method_gap_s=abs(final - xc),
        ncc=ncc,
        peak_ratio=ratio,
        n_ref=len(ref),
        n_matched=int(ok.sum()),
        match_rate=float(ok.sum() / len(ref)),
        residual_median_s=float(np.median(resid)) if len(resid) else 0.0,
        residual_p90_s=float(np.percentile(resid, 90)) if len(resid) else 0.0,
        n_audio_onsets=len(onsets),
        windows=windows,
        window_spread_s=spread,
        max_lag_s=max_lag_s,
        ok=not reason,
        reason=reason,
        drift_tested=drift_tested,
        drift_note=drift_note,
        rival_closer=closer,
        drift_check_weak=len(ref) < DENSE_HITS,
    )
    if not reason:
        res.accepted_by = "ncc"
    elif grey_ncc <= ncc < min_ncc and _corroborated(res):
        res.ok, res.reason, res.accepted_by = True, "", "corroborated"
    return res


def _corroborated(r: AlignResult) -> bool:
    """The grey-zone accept rule: every independent test must be tight (a missing spread fails)."""
    return (
        r.peak_ratio >= GREY_MIN_RATIO
        and r.match_rate >= GREY_MIN_RATE
        and r.method_gap_s <= GREY_MAX_GAP_S
        and r.window_spread_s is not None
        and r.window_spread_s <= GREY_MAX_SPREAD_S
        and r.residual_median_s <= GREY_MAX_RESIDUAL_S
    )


def _windows(ref: np.ndarray, onsets: np.ndarray, offset: float) -> list[WindowOffset]:
    """Offsets for drift testing, each searched within +-80 ms of the global offset.

    >= 96 hits: eight equal-width windows. 48..95: four equal-count windows. 16..47: first and last
    quarter by count. Below 16 hits there is no drift test (R16b: sparse parts used to skip it)."""
    n = len(ref)
    if n < MIN_DRIFT_HITS:
        return []
    if n >= DENSE_HITS:
        edges = np.linspace(ref.min(), ref.max() + 1e-6, WINDOWS + 1)
        groups = [ref[(ref >= a) & (ref < b)] for a, b in itertools.pairwise(edges)]
        min_hits = MIN_WINDOW_HITS
    elif n >= MID_HITS:
        groups = list(np.array_split(ref, 4))
        min_hits = MIN_WINDOW_HITS
    else:
        q = n // 4
        groups = [ref[:q], ref[-q:]]
        min_hits = q
    out = []
    for sel in groups:
        a, b = (float(sel.min()), float(sel.max())) if len(sel) else (0.0, 0.0)
        if len(sel) < min_hits:
            out.append(WindowOffset(a, b, len(sel), 0, None))
            continue
        o, k = peaks_offset(sel, onsets, offset, tol=0.080)
        out.append(WindowOffset(a, b, len(sel), k, o if k >= max(3, min_hits // 2) else None))
    return out


#: Sparse parts (< `DENSE_HITS` hits) are judged against half the tolerance: their windows hold only ~12
#: hits and drift hides in the gaps (Track00015 guitar at x1.002 has 57 ms of drift between its first and
#: last note but a window spread of 13.5 ms, against 0.9 ms unmodified). Calibrated on one Slakh stem
#: (R16b); re-check on a bigger sparse set.
SPARSE_SPREAD_FRAC = 0.5


def _spread_tol(res: AlignResult, tol_s: float) -> float:
    return tol_s * SPARSE_SPREAD_FRAC if res.n_ref < DENSE_HITS else tol_s


def aligned_within(res: AlignResult, tol_s: float = 0.020) -> bool:
    """The T15 criterion: trustworthy offset, estimators agree, the median hit is within `tol_s` of an
    audio onset, and the offset does not drift across the song by more than `tol_s`."""
    return (
        res.ok
        and res.method_gap_s <= tol_s
        and res.residual_median_s <= tol_s
        and (res.window_spread_s is None or res.window_spread_s <= _spread_tol(res, tol_s))
        and (res.drift_tested or not res.drift_note)
    )


def apply_offset(times: list[float], offset_s: float) -> list[float]:
    return [t + offset_s for t in times]
