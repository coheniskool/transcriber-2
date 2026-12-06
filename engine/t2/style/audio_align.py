"""S3 / SPEC-chart-style section 3.6: the chart against the audio of its own stems (CPU only).

Tells the generator what a charter leaves out. For each charted part with a stem it reports, per difficulty:
- recall: share of detected stem onsets that have a charted note (after removing the song's sync lag);
- precision: share of charted onsets that have a stem onset near them;
- sync convention: median and spread of (audio onset - charted time), in ms, on the Expert chart;
- what is skipped, against what is charted: onset strength percentile (quiet), off-the-8th-grid share,
  fast runs (gap to a neighbouring onset under 0.12 s), and masking (other stems louder than this one);
- whether chart density tracks stem energy (Spearman over 4 s windows);
- fret contour: how often a higher pitch maps to a higher lane (pitch from `librosa.yin` at the charted
  onsets; fret parts only).

No GPU and no STRUM: onsets are `librosa.onset` on the stems that ship with the chart. A stem is the
`guitar`/`bass`/`drums`/`keys`/`vocals`/`rhythm` audio named in `ch-index`'s `stem_files` (several drum
files are summed). The mix (`song`) is never analysed. Chart time is `Onset.time + chart.audio_offset`;
whatever offset is left is the measured sync lag.
"""

from __future__ import annotations

import itertools
from math import gcd
from pathlib import Path
from typing import Any

import numpy as np

from t2.schema import Chart
from t2.schema.events import OPEN

SR = 22050
HOP = 256
TOL_S = 0.06  # an onset and a note within 60 ms are the same event
FAST_S = 0.12
STEM_OF = {
    "guitar": "guitar", "guitar_coop": "guitar", "rhythm": "rhythm", "bass": "bass",
    "drums": "drums", "keys": "keys", "vocals": "vocals", "harm1": "vocals", "harm2": "vocals",
    "harm3": "vocals",
}  # fmt: skip
INSTRUMENT_STEMS = ("guitar", "bass", "drums", "keys", "vocals", "rhythm")
FRET_PARTS = ("guitar", "bass", "rhythm", "guitar_coop", "keys")
NAN = float("nan")
# A stem file under this size is a stub, not audio: Rush - 2112 Pt. 3's `bass.opus` is 49,210 bytes, the same
# as its drums stubs (the real stems in the gold set start in the hundreds of kB).
MIN_STEM_BYTES = 50_000


def load_audio(paths: list[Path], sr: int = SR) -> np.ndarray:
    """Mono float32 at `sr`; several files are summed (multi-track drums)."""
    import soundfile as sf
    from scipy.signal import resample_poly

    mix = np.zeros(0, dtype=np.float32)
    for p in paths:
        try:
            y, fs = sf.read(str(p), dtype="float32", always_2d=True)
        except Exception:  # noqa: BLE001 - formats libsndfile lacks fall back to librosa
            import librosa

            y, fs = librosa.load(str(p), sr=None, mono=False)
            y = np.atleast_2d(y).T
        y = y.mean(axis=1)
        if fs != sr:
            g = gcd(int(fs), sr)
            y = resample_poly(y, sr // g, int(fs) // g).astype(np.float32)
        if len(y) > len(mix):
            mix = np.pad(mix, (0, len(y) - len(mix)))
        mix[: len(y)] += y
    return mix


class Stem:
    """Onsets and an RMS envelope of one stem."""

    def __init__(self, y: np.ndarray):
        import librosa

        self.y = y
        env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
        self.env = env
        frames = librosa.onset.onset_detect(
            onset_envelope=env, sr=SR, hop_length=HOP, backtrack=False
        )
        self.t = librosa.frames_to_time(frames, sr=SR, hop_length=HOP)
        self.strength = env[frames] if len(frames) else np.array([])
        self.rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=HOP)[0]

    @property
    def duration(self) -> float:
        return len(self.y) / SR

    def frame(self, t: np.ndarray) -> np.ndarray:
        return np.clip((np.asarray(t) * SR / HOP).astype(int), 0, len(self.rms) - 1)


def estimate_offset(
    chart_t: np.ndarray, audio_t: np.ndarray, max_lag: float = 0.25
) -> tuple[float, float, int]:
    """(median lag s, MAD s, pairs): lag = audio onset - charted time, from the 5 ms-bin mode of all pairs
    within +-`max_lag`, then the median of the pairs within 25 ms of that mode."""
    if not len(chart_t) or not len(audio_t):
        return NAN, NAN, 0
    lo = np.searchsorted(audio_t, chart_t - max_lag)
    hi = np.searchsorted(audio_t, chart_t + max_lag)
    deltas = np.concatenate([audio_t[a:b] - c for a, b, c in zip(lo, hi, chart_t, strict=True)])
    if not len(deltas):
        return NAN, NAN, 0
    hist, edges = np.histogram(deltas, bins=np.arange(-max_lag, max_lag + 0.005, 0.005))
    mode = (edges[hist.argmax()] + edges[hist.argmax() + 1]) / 2
    near = deltas[np.abs(deltas - mode) <= 0.025]
    med = float(np.median(near))
    return med, float(np.median(np.abs(near - med))), len(near)


def _matched(a: np.ndarray, b: np.ndarray, tol: float) -> np.ndarray:
    """For each element of sorted `a`, is there an element of sorted `b` within `tol`."""
    if not len(b):
        return np.zeros(len(a), dtype=bool)
    i = np.clip(np.searchsorted(b, a), 1, len(b) - 1) if len(b) > 1 else np.zeros(len(a), dtype=int)
    d = np.minimum(np.abs(b[i] - a), np.abs(b[np.maximum(i - 1, 0)] - a))
    return d <= tol


def f0_curve(y: np.ndarray) -> tuple[np.ndarray, float]:
    """Frame-wise f0 in Hz (yin, 65 Hz to 1.76 kHz); returns (f0, frames per second)."""
    import librosa

    f0 = librosa.yin(y, fmin=65.0, fmax=1760.0, sr=SR, frame_length=2048, hop_length=HOP)
    return f0, SR / HOP


def contour_agreement(
    onsets: list, f0: tuple[np.ndarray, float], delay: float = 0.10, shift: float = 0.0
) -> tuple[float, int]:
    """Share of consecutive single-lane note pairs, whose lane and pitch both changed, where both moved the
    same way; and the number of such pairs. Pairs more than 24 semitones apart (octave errors) are dropped."""
    curve, fps = f0
    sing = [o for o in onsets if len(o.lanes) == 1 and o.lanes[0] != OPEN]
    pitch = []
    for o in sing:
        i = int((o.time + shift + delay) * fps)
        pitch.append(12 * np.log2(curve[i] / 440.0) if 0 <= i < len(curve) else NAN)
    agree = total = 0
    pairs = list(zip(sing, pitch, strict=True))
    for (a, pa), (b, pb) in itertools.pairwise(pairs):
        dl, dp = b.lanes[0] - a.lanes[0], pb - pa
        if dl == 0 or np.isnan(dp) or abs(dp) < 1.0 or abs(dp) > 24.0:
            continue
        total += 1
        agree += (dl > 0) == (dp > 0)
    return (agree / total if total else NAN), total


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import spearmanr

    if len(a) < 8 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return NAN
    return float(spearmanr(a, b).statistic)


def _profile(
    t_audio: np.ndarray,
    stem: Stem,
    keep: np.ndarray,
    others: np.ndarray | None,
    anchors,
    res: int,
    to_chart,
) -> dict[str, float]:
    """Characteristics of the stem onsets in `keep`, as chart-time-independent shares."""
    out: dict[str, float] = {}
    if not keep.any():
        return dict.fromkeys(("strength_pct", "offbeat_share", "fast_share", "masked_share"), NAN)
    rank = stem.strength.argsort().argsort() / max(len(stem.strength) - 1, 1)
    out["strength_pct"] = float(rank[keep].mean())
    pos = (anchors.tick(to_chart(t_audio[keep])) % res) / res
    on_eighth = np.minimum(np.abs(pos * 2 - np.round(pos * 2)), 1.0) / 2 < 0.1
    out["offbeat_share"] = float((~on_eighth).mean())
    gap_prev = np.diff(t_audio, prepend=-9.0)
    gap_next = np.diff(t_audio, append=1e9)
    out["fast_share"] = float((np.minimum(gap_prev, gap_next)[keep] < FAST_S).mean())
    if others is None:
        out["masked_share"] = NAN
    else:
        fr = stem.frame(t_audio[keep])
        own = np.maximum(stem.rms[fr], 1e-6)
        oth = others[np.minimum(fr, len(others) - 1)]
        out["masked_share"] = float((oth > 2.0 * own).mean())  # +6 dB
    return out


def usable_stem_files(
    folder: Path,
    key: str,
    stem_files: dict[str, list[str]],
    skipped: list[dict[str, Any]] | None = None,
) -> list[Path]:
    """Existing files of stem `key`, minus stubs. A stub is a file under `MIN_STEM_BYTES`, or (for any stem
    but the drums) one whose size equals the size of one of the song's drums files (the Rush - 2112 Pt. 3
    `bass.opus` has the same 49,210 bytes as its drums stubs). Skipped files are appended to `skipped`."""
    files = [folder / f for f in stem_files.get(key, [])]
    files = [f for f in files if f.exists()]
    drums = (
        set()
        if key == "drums"
        else {
            (folder / f).stat().st_size
            for f in stem_files.get("drums", [])
            if (folder / f).exists()
        }
    )
    keep = []
    for f in files:
        size = f.stat().st_size
        why = (
            f"under {MIN_STEM_BYTES} bytes"
            if size < MIN_STEM_BYTES
            else "same size as a drums file"
            if size in drums
            else ""
        )
        if why and skipped is not None:
            skipped.append({"stem": key, "file": f.name, "bytes": size, "reason": "stub: " + why})
        if not why:
            keep.append(f)
    return keep


def rhythm_for_bass(chart_parts: set[str], usable_stems: set[str]) -> bool:
    """Static part of the rhythm-as-bass gate: the song charts a bass part (and no rhythm-guitar part, whose
    audio the `rhythm` stem would then be), and ships no usable `bass` stem but a usable `rhythm` stem."""
    return (
        "bass" in chart_parts
        and "rhythm" not in chart_parts
        and "bass" not in usable_stems
        and "rhythm" in usable_stems
    )


def stem_agreement(chart_t: np.ndarray, stem: Stem) -> dict[str, float]:
    """The S3 onset agreement of charted onsets (audio time) against `stem`, after removing the estimated sync
    lag: recall and precision as `audio_features` reports them, F1 of the two, and the stem's
    RMS-weighted spectral centroid in Hz."""
    import librosa

    lag, _, pairs = estimate_offset(chart_t, stem.t)
    ct = np.sort(chart_t + (0.0 if np.isnan(lag) else lag))
    rec = float(_matched(stem.t, ct, TOL_S).mean()) if len(stem.t) and len(ct) else 0.0
    pre = float(_matched(ct, stem.t, TOL_S).mean()) if len(stem.t) and len(ct) else 0.0
    c = librosa.feature.spectral_centroid(y=stem.y, sr=SR, hop_length=HOP)[0]
    n = min(len(c), len(stem.rms))
    centroid = float((c[:n] * stem.rms[:n]).sum() / max(float(stem.rms[:n].sum()), 1e-9))
    return {"f1": 2 * rec * pre / (rec + pre) if rec + pre > 0 else 0.0, "recall": rec,
            "precision": pre, "sync_pairs": float(pairs), "centroid_hz": centroid}  # fmt: skip


def rhythm_beats_guitar(rhythm: dict[str, float], guitar: dict[str, float]) -> bool:
    """Per-song check (c) of the rhythm-as-bass gate: the `rhythm` stem agrees with the bass chart better than
    the `guitar` stem does (higher onset-agreement F1) and has the lower spectral centroid."""
    return rhythm["f1"] > guitar["f1"] and rhythm["centroid_hz"] < guitar["centroid_hz"]


def _reference_times(
    chart: Chart, onsets: dict[tuple[str, str], list], part: str
) -> tuple[list[str], np.ndarray]:
    diffs = [d for d in ("expert", "hard", "medium", "easy", "none") if (part, d) in onsets]
    ref = next((d for d in diffs if d in ("expert", "none")), diffs[0])
    return diffs, np.array([o.time for o in onsets[part, ref]]) + chart.audio_offset


def _part_rows(
    chart: Chart,
    ctx: Any,
    onsets: dict[tuple[str, str], list],
    part: str,
    key: str,
    stem: Stem,
    cache: dict[str, Stem | None],
    source: str,
) -> dict[tuple[str, str], dict[str, float | str]]:
    """The `aud_*` row per difficulty of `part` against `stem` (the audio of stem `key`)."""
    res = ctx.res
    out: dict[tuple[str, str], dict[str, float | str]] = {}
    others = [s.rms for k, s in cache.items() if k != key and s is not None]
    oth_rms = None
    if others:
        n = len(stem.rms)
        oth_rms = np.sqrt(sum(np.pad(r, (0, max(0, n - len(r))))[:n] ** 2 for r in others))
    diffs, ref_t = _reference_times(chart, onsets, part)
    lag, mad, pairs = estimate_offset(ref_t, stem.t)
    shift = 0.0 if np.isnan(lag) else lag
    f0 = f0_curve(stem.y) if part in FRET_PARTS else None
    edges = np.arange(0.0, max(stem.duration, 1.0) + 4.0, 4.0)
    win_rms = np.array(
        [stem.rms[stem.frame(a) : stem.frame(b) + 1].mean() for a, b in itertools.pairwise(edges)]
    )
    a_counts = np.histogram(stem.t, bins=edges)[0]

    def to_chart(t: np.ndarray) -> np.ndarray:
        return t - shift - chart.audio_offset

    for d in diffs:
        on = onsets[part, d]
        ct = (
            np.array([o.time for o in on]) + chart.audio_offset + shift
        )  # chart onsets in stem time
        row: dict[str, float | str] = {
            "aud_stem": key,
            "aud_stem_source": source,
            "aud_n_audio_onsets": float(len(stem.t)),
            "aud_sync_offset_ms": lag * 1000 if not np.isnan(lag) else NAN,
            "aud_sync_mad_ms": mad * 1000 if not np.isnan(mad) else NAN,
            "aud_sync_pairs": float(pairs),
            "aud_recall": NAN, "aud_precision": NAN,
        }  # fmt: skip
        if len(ct):
            charted = _matched(stem.t, np.sort(ct), TOL_S)
            row["aud_recall"] = float(charted.mean())
            row["aud_precision"] = float(_matched(np.sort(ct), stem.t, TOL_S).mean())
            skipped = ~charted
            for name, keep in (("skipped", skipped), ("charted", charted)):
                for k, v in _profile(
                    stem.t, stem, keep, oth_rms, ctx.anchors, res, to_chart
                ).items():
                    row[f"aud_{name}_{k}"] = v
            c_counts = np.histogram(ct, bins=edges)[0]
            row["aud_density_energy_corr"] = _spearman(c_counts.astype(float), win_rms)
            row["aud_density_onset_corr"] = _spearman(
                c_counts.astype(float), a_counts.astype(float)
            )
        if f0 is not None:
            share, n_pairs = contour_agreement(on, f0, shift=chart.audio_offset + shift)
            row["aud_contour_agreement"], row["aud_contour_pairs"] = share, float(n_pairs)
        out[part, d] = row
    return out


def audio_features(
    chart: Chart,
    ctx: Any,
    onsets: dict[tuple[str, str], list],
    folder: Path,
    stem_files: dict[str, list[str]],
    *,
    rhythm_bass: bool = False,
    log: dict[str, Any] | None = None,
) -> dict[tuple[str, str], dict[str, float | str]]:
    """Section 3.6 columns (`aud_*`) per (part, difficulty) that has a stem. `{}` when nothing applies.

    `aud_stem_source` says whose audio a row was measured on: `bass` = the part's own stem (`STEM_OF`; the
    literal `bass` is used for every part, as the column was specified), `rhythm` = the bass part measured
    against the `rhythm` stem through the fallback below.

    `rhythm_bass=True` runs only that fallback, for the bass part. It applies when (a) there is no usable
    `bass` stem, (b) the chart has no `rhythm` part, and (c) on this song's bass Expert chart the `rhythm`
    stem has a higher onset-agreement F1 than the `guitar` stem and the lower spectral centroid. Stubs
    (`usable_stem_files`) never count as stems. `log` receives `skipped` (stub files), `gate` (the
    numbers behind check (c)) and `reason` (why nothing was produced).
    """
    log = log if log is not None else {}
    skipped: list[dict[str, Any]] = log.setdefault("skipped", [])
    usable = {k: usable_stem_files(folder, k, stem_files, skipped) for k in stem_files}
    if rhythm_bass:
        charted = {part for (part, _d), on in onsets.items() if on}
        if not rhythm_for_bass(charted, {k for k, v in usable.items() if v}):
            log["reason"] = (
                "gate (a)/(b): no bass part, a usable bass stem, a rhythm part, or no rhythm stem"
            )
            return {}
        if not usable.get("guitar"):
            log["reason"] = "gate (c) unverifiable: no usable guitar stem"
            return {}
        wanted = {"rhythm", "guitar"}
    else:
        wanted = {STEM_OF[p] for p, _ in onsets if p in STEM_OF and usable.get(STEM_OF[p])}
    if not wanted:
        return {}
    cache: dict[str, Stem | None] = {}

    def get(key: str) -> Stem | None:
        if key not in cache:
            files = usable.get(key, [])
            cache[key] = Stem(load_audio(files)) if files else None
        return cache[key]

    # envelope of every instrument stem, for masking (own stem excluded in `_part_rows`)
    for key in INSTRUMENT_STEMS:
        if usable.get(key):
            get(key)
    if rhythm_bass:
        rhy, gtr = get("rhythm"), get("guitar")
        if rhy is None or gtr is None or not len(rhy.t):
            log["reason"] = "gate (c) unverifiable: a stem has no onsets"
            return {}
        _, ref_t = _reference_times(chart, onsets, "bass")
        a, b = stem_agreement(ref_t, rhy), stem_agreement(ref_t, gtr)
        log["gate"] = {"rhythm": a, "guitar": b}
        if not rhythm_beats_guitar(a, b):
            log["reason"] = "gate (c) failed: rhythm does not beat guitar"
            return {}
        return _part_rows(chart, ctx, onsets, "bass", "rhythm", rhy, cache, "rhythm")
    out: dict[tuple[str, str], dict[str, float | str]] = {}
    for part in sorted({p for p, _ in onsets if p in STEM_OF}):
        key = STEM_OF[part]
        stem = get(key)
        if stem is None or not len(stem.t):
            continue
        out.update(_part_rows(chart, ctx, onsets, part, key, stem, cache, "bass"))
    return out
