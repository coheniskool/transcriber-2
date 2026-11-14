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

import numpy as np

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

    def to_dict(self) -> dict:
        d = asdict(self)
        return {k: (round(v, 5) if isinstance(v, float) else v) for k, v in d.items()}


# ── Envelope ────────────────────────────────────────────────────────────────────


def load_mono(path: Path, sr: int = SR) -> np.ndarray:
    """Audio file -> mono float32 at `sr` (soundfile, ffmpeg fallback via `t2.separate.audio`)."""
    from t2.separate.audio import load_audio

    y = load_audio(Path(path), sr)  # (channels, samples)
    y = np.asarray(y, dtype=np.float32)
    return y.mean(axis=0) if y.ndim == 2 else y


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
    from scipy.signal import fftconvolve

    f = _flatten(env)
    if len(ref_times) == 0 or f.max() <= 0:
        return 0.0, 0.0, 1.0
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
        return 0.0, 0.0, 1.0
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
    return float(off), peak, float(min(ratio, 99.0))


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
) -> AlignResult:
    """Find the global offset of `ref_times` (seconds) in `audio` (a path) or in samples `y`.

    `ok` needs: enough reference hits, a clear xcorr peak (`ncc >= min_ncc` and `peak_ratio >= min_ratio`),
    and at least 40% of the hits matched. The 20 ms criterion is not in `ok`; read `residual_median_s`,
    `method_gap_s` and `window_spread_s` (all three are reported, `aligned_within` combines them).
    """
    ref = np.sort(np.asarray(ref_times, dtype=np.float64))
    if y is None:
        if audio is None:
            raise ValueError("estimate_offset needs `audio` or `y`")
        y = load_mono(audio, sr)
    env = onset_envelope(y, sr)
    onsets = audio_onsets(env)
    if len(ref) < 8:
        return AlignResult(
            0.0, 0.0, 0.0, 0.0, 1.0, len(ref), 0, 0.0, 0.0, 0.0, len(onsets), max_lag_s=max_lag_s,
            reason=f"only {len(ref)} reference hits",
        )  # fmt: skip
    xc, ncc, ratio = xcorr_offset(ref, env, max_lag_s)
    final, n_match = peaks_offset(ref, onsets, xc)
    d, ok = _nearest_diffs(ref, onsets, final, PEAK_MATCH_S)
    resid = np.abs(d[ok])
    windows = _windows(ref, onsets, final)
    good = [w.offset_s for w in windows if w.offset_s is not None]
    spread = float(max(good) - min(good)) if len(good) >= 2 else None
    rate = n_match / len(ref)
    reason = ""
    if ncc < min_ncc or ratio < min_ratio:
        reason = f"no clear correlation peak (ncc {ncc:.3f}, peak ratio {ratio:.2f})"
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
    )
    return res


def _windows(ref: np.ndarray, onsets: np.ndarray, offset: float) -> list[WindowOffset]:
    """Offset per eighth of the reference's span, searched within +-80 ms of the global offset."""
    if len(ref) < MIN_WINDOW_HITS:
        return []
    edges = np.linspace(ref.min(), ref.max() + 1e-6, WINDOWS + 1)
    out = []
    for a, b in itertools.pairwise(edges):
        sel = ref[(ref >= a) & (ref < b)]
        if len(sel) < MIN_WINDOW_HITS:
            out.append(WindowOffset(a, b, len(sel), 0, None))
            continue
        o, n = peaks_offset(sel, onsets, offset, tol=0.080)
        out.append(WindowOffset(a, b, len(sel), n, o if n >= MIN_WINDOW_HITS // 2 else None))
    return out


def aligned_within(res: AlignResult, tol_s: float = 0.020) -> bool:
    """The T15 criterion: trustworthy offset, estimators agree, the median hit is within `tol_s` of an
    audio onset, and the offset does not drift across the song by more than `tol_s`."""
    return (
        res.ok
        and res.method_gap_s <= tol_s
        and res.residual_median_s <= tol_s
        and (res.window_spread_s is None or res.window_spread_s <= tol_s)
    )


def apply_offset(times: list[float], offset_s: float) -> list[float]:
    return [t + offset_s for t in times]
