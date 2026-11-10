"""Separation metrics and their known-answer sanity checks.

Why these two numbers:
- `sdr` is the global signal-to-distortion ratio used by the MDX 2021/2023 challenges and the
  Demucs papers ("utterance-level SDR"): 10*log10(|s|^2 / |s - s_hat|^2) over the whole song,
  all channels together. No projection, no allowed filter, so gain errors count against a model.
- `sdr_frames_median` is the same ratio on 1-second frames, median over frames whose reference
  is not silent, which is how museval/SiSEC summarise a song (without BSSEval's filter projection).

Conventions: arrays are (channels, samples), float; eps keeps both ratios finite. A perfect
estimate therefore hits a finite ceiling (well above 60 dB for any audible stem) and a silent
estimate scores exactly 0 dB (the floor every useful separator must beat).
"""

from __future__ import annotations

import numpy as np

EPS = 1e-7
FRAME_S = 1.0
# A reference whose mean power is below this (-80 dBFS) is treated as absent: SDR is undefined.
SILENT_POWER = 1e-8
CEILING_DB = 60.0
FLOOR_TOL_DB = 0.01


def _pair(ref: np.ndarray, est: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ref = np.atleast_2d(np.asarray(ref, dtype=np.float64))
    est = np.atleast_2d(np.asarray(est, dtype=np.float64))
    if ref.shape[0] != est.shape[0]:
        if ref.shape[0] == 1:
            ref = np.repeat(ref, est.shape[0], axis=0)
        elif est.shape[0] == 1:
            est = np.repeat(est, ref.shape[0], axis=0)
        else:
            raise ValueError(f"channel mismatch: ref {ref.shape} vs est {est.shape}")
    n = max(ref.shape[1], est.shape[1])
    if ref.shape[1] < n:
        ref = np.pad(ref, ((0, 0), (0, n - ref.shape[1])))
    if est.shape[1] < n:
        est = np.pad(est, ((0, 0), (0, n - est.shape[1])))
    return ref, est


def is_silent(ref: np.ndarray) -> bool:
    """True when the reference carries no usable signal (SDR would be meaningless)."""
    ref = np.asarray(ref, dtype=np.float64)
    return ref.size == 0 or float(np.mean(ref**2)) < SILENT_POWER


def sdr(ref: np.ndarray, est: np.ndarray, eps: float = EPS) -> float:
    """Global SDR in dB (MDX definition). Length mismatches are zero-padded."""
    ref, est = _pair(ref, est)
    num = float(np.sum(ref**2))
    den = float(np.sum((ref - est) ** 2))
    return float(10.0 * np.log10((num + eps) / (den + eps)))


def sdr_frames_median(
    ref: np.ndarray, est: np.ndarray, sr: int, frame_s: float = FRAME_S, eps: float = EPS
) -> float | None:
    """Median of per-frame SDR over frames whose reference is not silent; None if none are."""
    ref, est = _pair(ref, est)
    hop = round(frame_s * sr)
    n_frames = ref.shape[1] // hop
    if n_frames == 0:
        return None
    r = ref[:, : n_frames * hop].reshape(ref.shape[0], n_frames, hop)
    e = est[:, : n_frames * hop].reshape(est.shape[0], n_frames, hop)
    num = np.sum(r**2, axis=(0, 2))
    den = np.sum((r - e) ** 2, axis=(0, 2))
    keep = num / (ref.shape[0] * hop) >= SILENT_POWER
    if not np.any(keep):
        return None
    vals = 10.0 * np.log10((num[keep] + eps) / (den[keep] + eps))
    return float(np.median(vals))


def score(ref: np.ndarray, est: np.ndarray, sr: int) -> dict:
    """Both metrics for one (reference, estimate) pair; None values when the reference is silent."""
    if is_silent(ref):
        return {"sdr": None, "sdr_frames_median": None, "skipped": "silent reference"}
    return {
        "sdr": round(sdr(ref, est), 3),
        "sdr_frames_median": _r(sdr_frames_median(ref, est, sr)),
    }


def _r(x: float | None) -> float | None:
    return None if x is None else round(x, 3)


def sanity_checks(refs: dict[str, np.ndarray], sr: int, seed: int = 0) -> list[dict]:
    """Known-answer checks; each entry has name, value, expected and ok.

    - every audible reference scored against itself must reach the ceiling (>= CEILING_DB),
    - a silent estimate must score the floor (0 dB within FLOOR_TOL_DB), for both metrics,
    - reference + white noise at exactly -20 dB relative power must score 20 dB (+-0.05).
    """
    out: list[dict] = []
    rng = np.random.default_rng(seed)
    for name, ref in refs.items():
        if is_silent(ref):
            continue
        ref = np.atleast_2d(np.asarray(ref, dtype=np.float64))
        zeros = np.zeros_like(ref)
        for metric, fn in (("sdr", sdr), ("sdr_frames_median", None)):
            ceil = fn(ref, ref) if fn else sdr_frames_median(ref, ref, sr)
            floor = fn(ref, zeros) if fn else sdr_frames_median(ref, zeros, sr)
            out.append(_check(f"{name}/{metric}/self", ceil, f">= {CEILING_DB}",
                              ceil is not None and ceil >= CEILING_DB))  # fmt: skip
            out.append(_check(f"{name}/{metric}/silent-estimate", floor, "0",
                              floor is not None and abs(floor) <= FLOOR_TOL_DB))  # fmt: skip
        noise = rng.standard_normal(ref.shape)
        noise *= np.sqrt(np.sum(ref**2) / np.sum(noise**2) / 100.0)
        val = sdr(ref, ref + noise)
        out.append(_check(f"{name}/sdr/noise-20dB", val, "20 +- 0.05", abs(val - 20.0) <= 0.05))
    return out


def _check(name: str, value: float | None, expected: str, ok: bool) -> dict:
    return {"name": name, "value": _r(value), "expected": expected, "ok": bool(ok)}
