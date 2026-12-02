"""Uncertainty, noise floor and the regression rule of `eval-v2` (R4 section 5; SPEC section 5).

Bootstrap: songs resampled with replacement, B = 10,000, `default_rng(20261201)`, percentile 2.5/97.5, one index
set per sample size so every metric of an instrument shares it. No interval below 8 songs. The regression rule
and the baseline file (written only through `accept_baseline`) live here.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

B = 10_000
SEED = 20261201
MIN_SONGS = 8
#: "1 point" by metric type, in the unit of the metric
POINT = {"rate": 0.01, "ms": 1.0, "word_ms": 10.0}
MIN_SHARE_DOWN = 0.70

_idx_cache: dict[tuple[int, int, int], np.ndarray] = {}


def boot_indices(n: int, *, b: int = B, seed: int = SEED) -> np.ndarray:
    """(b, n) resample indices; the same for every metric with `n` songs."""
    key = (n, b, seed)
    if key not in _idx_cache:
        _idx_cache[key] = np.random.default_rng(seed).integers(0, n, size=(b, n))
    return _idx_cache[key]


def bootstrap_mean(values: Sequence[float], *, b: int = B, seed: int = SEED) -> dict:
    """Mean with a percentile 95% interval; `lo`/`hi` are None below 8 songs (`n<8`)."""
    v = np.asarray([x for x in values if x is not None], dtype=float)
    n = len(v)
    if n == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    out = {"mean": float(v.mean()), "lo": None, "hi": None, "n": n}
    if n >= MIN_SONGS:
        means = v[boot_indices(n, b=b, seed=seed)].mean(axis=1)
        out["lo"], out["hi"] = (float(x) for x in np.percentile(means, [2.5, 97.5]))
    return out


def bootstrap_pooled(counts: Sequence[Mapping[str, int]], *, b: int = B, seed: int = SEED) -> dict:
    """Pooled F1 from tp/fp/fn counts, recomputed from the pooled counts in every resample."""
    n = len(counts)
    tp = np.array([c["tp"] for c in counts], dtype=float)
    fp = np.array([c["fp"] for c in counts], dtype=float)
    fn = np.array([c["fn"] for c in counts], dtype=float)

    def f1(t, p, f):
        d = 2 * t + p + f
        return np.where(d > 0, 2 * t / np.where(d > 0, d, 1), np.nan)

    out = {
        "f1": float(f1(tp.sum(), fp.sum(), fn.sum())) if n else None,
        "lo": None,
        "hi": None,
        "n": n,
    }
    if n >= MIN_SONGS:
        idx = boot_indices(n, b=b, seed=seed)
        vals = f1(tp[idx].sum(1), fp[idx].sum(1), fn[idx].sum(1))
        out["lo"], out["hi"] = (float(x) for x in np.nanpercentile(vals, [2.5, 97.5]))
    return out


def noise_floor(run_means: Sequence[float]) -> dict:
    """F = sample SD (ddof 1) of the repeat-run means; also the largest pairwise |delta mean|."""
    v = np.asarray(run_means, dtype=float)
    if len(v) < 2:
        return {"F": None, "max_pair": None, "n_runs": len(v)}
    return {
        "F": float(v.std(ddof=1)),
        "max_pair": float(max(abs(x - y) for i, x in enumerate(v) for y in v[i + 1 :])),
        "n_runs": len(v),
    }


def verdict(
    new: Mapping[str, float],
    base: Mapping[str, float],
    *,
    noise_f: float,
    point: float,
    higher_is_better: bool = True,
    b: int = B,
    seed: int = SEED,
) -> dict:
    """Regression rule (R4 section 5) over the songs present in both mappings (song id -> value)."""
    ids = sorted(set(new) & set(base))
    n = len(ids)
    if n == 0:
        return {"verdict": "inconclusive", "reason": "no common songs", "n": 0}
    sign = 1.0 if higher_is_better else -1.0
    d = np.array([sign * (new[i] - base[i]) for i in ids])  # negative = worse
    m = float(d.mean())
    t = max(2 * noise_f, point)
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    mde = 2.8 * sd / math.sqrt(n)
    ci = (None, None)
    if n >= 2:
        means = d[boot_indices(n, b=b, seed=seed)].mean(axis=1)
        ci = tuple(float(x) for x in np.percentile(means, [2.5, 97.5]))  # type: ignore[assignment]
    down = float((d < 0).mean())
    up = float((d > 0).mean())
    if ci[1] is not None and ci[1] < 0 and -m > t and down >= MIN_SHARE_DOWN:
        v = "regression"
    elif ci[0] is not None and ci[0] > 0 and m > t and up >= MIN_SHARE_DOWN:
        v = "improvement"
    elif abs(m) <= noise_f and mde <= t:
        v = "no change"
    else:
        v = "inconclusive"
    return {
        "verdict": v,
        "n": n,
        "mean_delta": m,
        "ci": ci,
        "songs_down": down,
        "F": noise_f,
        "T": t,
        "MDE": mde,
    }


# ── baseline file ───────────────────────────────────────────────────────────────


def write_baseline(
    path: Path,
    scores: Mapping[str, Mapping[str, Mapping[str, float]]],
    *,
    protocol: str,
    commit: str,
    provenance: Mapping,
    accepted_by: str,
    reason: str,
) -> None:
    """`scores[instrument][metric][song_id] = value`. Called only by `accept_baseline`."""
    if not accepted_by or not reason:
        raise ValueError("a baseline needs who accepted it and why")
    doc = {
        "protocol": protocol,
        "commit": commit,
        "accepted_by": accepted_by,
        "accepted_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "reason": reason,
        "provenance": dict(provenance),
        "scores": {i: {m: dict(s) for m, s in ms.items()} for i, ms in scores.items()},
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(doc, indent=1), encoding="utf-8")


def load_baseline(path: Path) -> dict | None:
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def accept_baseline(
    path: Path, scores, *, protocol, commit, provenance, who: str, reason: str
) -> None:
    """The `--accept-baseline` action: the only way a baseline file changes."""
    write_baseline(
        path,
        scores,
        protocol=protocol,
        commit=commit,
        provenance=provenance,
        accepted_by=who,
        reason=reason,
    )
