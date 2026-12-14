"""The 13 per-window features (T18a section 2), computed from the run folder and `analysis.json`."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from t2.review.common import Window, gem_time, gems
from t2.schema.analysis import AnalysisFile
from t2.schema.events import Chart

SR = 22050
HOP = 512
MATCH_S = 0.030
DROPOUT_DB = -30.0
BACKEND = "librosa.onset_detect"

#: feature -> reason code (`log_n` is size, not a reason).
GROUPS = {
    "conf_min": "low_model_confidence",
    "conf_mean": "low_model_confidence",
    "conf_p10": "low_model_confidence",
    "rule_share": "rule_added_notes",
    "stem_rms_rel_db": "stem_quiet",
    "dropout_share": "stem_dropout",
    "notes_in_dropout": "stem_dropout",
    "bk_unconfirmed": "backend_disagreement",
    "bk_extra": "backend_disagreement",
    "tempo_dis": "tempo_disagreement",
    "dens_dev": "density_outlier",
    "dens_song": "density_outlier",
    "log_n": "size",
}
FEATURES = tuple(GROUPS)


@dataclass(slots=True)
class StemInfo:
    """Frame RMS in dB relative to the song median, and the second backend's onsets."""

    rms_rel_db: np.ndarray
    frame_s: float
    onsets: np.ndarray  # seconds
    strength: np.ndarray


def analyse_stem(y: np.ndarray, sr: int = SR) -> StemInfo:
    import librosa

    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=HOP)[0]
    med = max(float(np.median(rms)), 1e-10)
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP)
    frames = librosa.onset.onset_detect(
        onset_envelope=env, sr=sr, hop_length=HOP, backtrack=False, units="frames"
    )
    return StemInfo(
        rms_rel_db=20 * np.log10(np.maximum(rms, 1e-10) / med),
        frame_s=HOP / sr,
        onsets=frames * HOP / sr,
        strength=env[frames],
    )


def stem_path(analysis: AnalysisFile, run_dir: Path, part: str) -> Path:
    """The part's `htdemucs_6s` stem from the separation cache; a supplied stem is used as it is."""
    from t2.separate import cache
    from t2.separate.registry import get_spec

    det = analysis.stems.get(part)
    if det is not None and det.value is not None and det.value.model is None:
        return run_dir / det.value.path
    spec = get_spec("htdemucs_6s")
    source = run_dir / analysis.source.audio_path
    folder = cache.stems_dir(cache.audio_sha256(source), spec, spec.resolve_settings(None))
    p = cache.stem_file(folder, part)
    if not p.is_file():
        raise FileNotFoundError(f"htdemucs_6s {part} stem missing: {p} (re-run `t2 run`)")
    return p


def load_stem(path: Path) -> StemInfo:
    import librosa

    y, _ = librosa.load(str(path), sr=SR, mono=True)
    return analyse_stem(y)


def _near(times: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """For each of `times`: is there a `ref` time within 30 ms. `ref` sorted."""
    if not len(ref):
        return np.zeros(len(times), dtype=bool)
    i = np.searchsorted(ref, times)
    lo, hi = ref[np.clip(i - 1, 0, len(ref) - 1)], ref[np.clip(i, 0, len(ref) - 1)]
    return np.minimum(np.abs(times - lo), np.abs(times - hi)) <= MATCH_S + 1e-9


def density_prior(priors: dict, part: str, chart: Chart) -> float | None:
    """S4c median onsets per beat for (part, Expert, tempo bin); None when there is no prior."""
    from t2.style import bins
    from t2.style import features as facts
    from t2.style import priors as pr

    entry = priors["parts"].get(part, {}).get("expert")
    if not entry:
        return None
    tempo = bins.tempo_bin(facts.make_ctx(chart).bpm_median, bins.load_bins())
    stats = pr.lookup(entry, "density_per_beat", tempo=tempo)["stats"]
    return stats[pr.STATS.index("p50")] if stats else None


def window_features(
    part: str,
    chart: Chart,
    analysis: AnalysisFile,
    windows: list[Window],
    stem: StemInfo,
    prior_median: float | None,
) -> np.ndarray:
    """(windows, len(FEATURES)). Confidence and density come from the generated chart; the STRUM
    onsets the second backend is compared with come from the detector output."""
    track = chart.track(part, "expert")
    notes = gems(track) if track else []
    det = analysis.parts[part].value
    strum = np.unique(
        np.array([gem_time(g) for g in (det.hits if part == "drums" else det.notes)], dtype=float)
    )
    second = np.sort(stem.onsets)
    p50 = float(np.median(stem.strength)) if len(stem.strength) else 0.0
    strong = np.sort(stem.onsets[stem.strength > p50])
    extra = strong[~_near(strong, strum)]
    spans = [(r.start, r.end) for r in analysis.review if "tempo_disagreement" in r.flags]
    dropout = stem.rms_rel_db < DROPOUT_DB
    n_frames = len(dropout)

    res = chart.tempo.resolution
    beats = [(w.end_tick - w.start_tick) / res for w in windows]
    inside = [[g for g in notes if w.start_tick <= g.tick < w.end_tick] for w in windows]
    density = [
        len({g.tick for g in gs}) / max(b, 1e-9) for gs, b in zip(inside, beats, strict=True)
    ]
    song_med = float(np.median(density)) if density else 0.0

    known = [g.confidence for g in notes if g.confidence is not None]
    empty_conf = [float(np.median(known))] * 3 if known else [0.0] * 3

    rows = []
    for w, gs, b, d in zip(windows, inside, beats, density, strict=True):
        c = [g.confidence for g in gs if g.confidence is not None]
        conf = [min(c), float(np.mean(c)), float(np.percentile(c, 10))] if c else empty_conf
        rule = sum(g.confidence is None for g in gs) / len(gs) if gs else 0.0

        a = min(int(w.start_s / stem.frame_s), n_frames - 1)
        z = max(min(math.ceil(w.end_s / stem.frame_s), n_frames), a + 1)
        power = np.mean(10 ** (stem.rms_rel_db[a:z] / 10))
        rel_db = 10 * math.log10(max(float(power), 1e-20))
        in_drop = [dropout[min(round(gem_time(g) / stem.frame_s), n_frames - 1)] for g in gs]

        mine = strum[(strum >= w.start_s) & (strum < w.end_s)]
        unconfirmed = float((~_near(mine, second)).mean()) if len(mine) else 0.0
        bk_extra = int(((extra >= w.start_s) & (extra < w.end_s)).sum()) / max(b, 1e-9)

        dur = max(w.end_s - w.start_s, 1e-9)
        covered = sum(max(min(e, w.end_s) - max(s, w.start_s), 0.0) for s, e in spans)
        ref = prior_median if prior_median is not None else song_med
        rows.append(
            [
                *conf,
                rule,
                rel_db,
                float(dropout[a:z].mean()),
                float(np.mean(in_drop)) if in_drop else 0.0,
                unconfirmed,
                bk_extra,
                min(covered / dur, 1.0),
                abs(math.log((d + 0.1) / (ref + 0.1))),
                abs(math.log((d + 0.1) / (song_med + 0.1))),
                math.log1p(len(gs)),
            ]
        )
    return np.asarray(rows, dtype=float).reshape(len(windows), len(FEATURES))


def load_priors(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
