"""Frame features for the tempo-following aligner (R18b design section 1.3).

Both sides live on the same frame grid (hop 512 at 22.05 kHz). The tab side is rendered from tab
events on the tab's own clock (score seconds), so a frame index there means score time, not audio time.

Feature layout:
- pitched (bass, guitar, rhythm, keys, ...): 13 rows = 12 chroma + 1 onset strength.
- drums: 3 rows = low / mid / high band onset flux.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from t2.overrides.follow.settings import FollowSettings

if TYPE_CHECKING:
    from t2.overrides.follow.events import TabEvent

#: Per-lane band weights (low, mid, high) of the tab-side drum feature. Lane numbers: KICK 0, SNARE 1,
#: yellow 2, blue 3, green 4 (4-lane) or 5 (5-lane).
LANE_BANDS: dict[int, tuple[float, float, float]] = {
    0: (1.0, 0.0, 0.0),
    1: (0.0, 1.0, 0.6),
    2: (0.0, 0.4, 1.0),
    3: (0.0, 0.4, 1.0),
    4: (0.2, 0.5, 1.0),
    5: (0.2, 0.5, 1.0),
}
_DRUM_SMOOTH = (0.5, 1.0, 0.5)
_ONSET_SMOOTH = (1.0, 0.5, 0.25)
_BAND_EDGES_HZ = (150.0, 4000.0)
_CQT_FMIN_MIDI = 24
_CQT_OCTAVES = 6  # 72 bins = MIDI 24..95
#: Content window after an onset for the chroma evidence: 23 .. 160 ms (frames 1..6 at 23.2 ms).
_EVIDENCE_FRAMES = (1, 7)


@dataclass(slots=True)
class Layer:
    """One part, both sides on their own frame grids."""

    part: str
    tab: np.ndarray
    audio: np.ndarray
    audio_silent: np.ndarray


def is_drums(part: str) -> bool:
    return part == "drums"


def _norm95(x: np.ndarray) -> np.ndarray:
    pos = x[x > 0]
    s = float(np.percentile(pos, 95)) if pos.size else 1.0
    return np.clip(x / (s or 1.0), 0.0, 1.5)


def _smooth_rows(f: np.ndarray, kernel: tuple[float, ...]) -> np.ndarray:
    return np.stack([np.convolve(r, kernel, "same") for r in f])


def audio_features_with_evidence(
    y: np.ndarray, part: str, s: FollowSettings
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(features, silent, evidence) of one stem.

    `evidence` is what `onset_evidence` reads: the log CQT (72, n) for pitched parts and the unsmoothed
    band flux (3, n) for drums. Computing it with the features avoids a second CQT.
    """
    import librosa

    sr, hop = s.sr, s.hop
    if is_drums(part):
        from scipy.ndimage import uniform_filter1d

        m = librosa.feature.melspectrogram(y=y, sr=sr, hop_length=hop, n_mels=64)
        lm = np.log1p(1000.0 * m)
        flux = np.clip(np.diff(lm, axis=1, prepend=lm[:, :1]), 0, None)
        freqs = librosa.mel_frequencies(n_mels=64, fmax=sr / 2)
        lo, hi = _BAND_EDGES_HZ
        bands = [freqs < lo, (freqs >= lo) & (freqs < hi), freqs >= hi]
        size = max(1, int(0.5 * s.fps))
        rows = []
        for b in bands:
            f = flux[b].sum(axis=0)
            f = np.clip(f - uniform_filter1d(f, size=size, mode="nearest"), 0, None)
            rows.append(np.clip(_norm95(f), 0, 1))
        evidence = np.stack(rows)
        silent = np.zeros(evidence.shape[1], dtype=bool)
        return _smooth_rows(evidence, _DRUM_SMOOTH), silent, evidence

    c = np.abs(
        librosa.cqt(
            y,
            sr=sr,
            hop_length=hop,
            fmin=librosa.midi_to_hz(_CQT_FMIN_MIDI),
            n_bins=12 * _CQT_OCTAVES,
        )
    )
    logc = np.log1p(100.0 * c)
    chroma = logc.reshape(_CQT_OCTAVES, 12, -1).sum(axis=0)
    n = chroma.shape[1]
    rms = librosa.feature.rms(y=y, hop_length=hop)[0][:n]
    if rms.shape[0] < n:
        rms = np.pad(rms, (0, n - rms.shape[0]))
    silent = rms < 0.05 * (np.percentile(rms, 95) if rms.size else 0.0)
    chroma = chroma / (np.linalg.norm(chroma, axis=0, keepdims=True) + 1e-9)
    ons = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)[:n]
    if ons.shape[0] < n:
        ons = np.pad(ons, (0, n - ons.shape[0]))
    feat = np.vstack([chroma, _norm95(ons)[None, :]])
    return feat, silent, logc


def audio_features(y: np.ndarray, part: str, s: FollowSettings) -> tuple[np.ndarray, np.ndarray]:
    """(features, silent) of one stem: silence = RMS < 5% of its 95th percentile (pitched only)."""
    feat, silent, _ = audio_features_with_evidence(y, part, s)
    return feat, silent


def tab_features(
    events: list[TabEvent], part: str, n_frames: int, s: FollowSettings, shift: int = 0
) -> np.ndarray:
    """The tab rendered on its own clock. `shift` transposes pitched parts by that many semitones."""
    fps = s.fps
    if is_drums(part):
        f = np.zeros((3, n_frames))
        for e in events:
            i = round(e.score_s * fps)
            if not 0 <= i < n_frames:
                continue
            for ln in e.lanes:
                w = LANE_BANDS.get(ln)
                if w is not None:
                    f[:, i] = np.maximum(f[:, i], w)
        return _smooth_rows(f, _DRUM_SMOOTH)
    chroma = np.zeros((12, n_frames))
    on = np.zeros(n_frames)
    for e in events:
        a = round(e.score_s * fps)
        b = max(round(e.end_s * fps), a + 2)
        if a >= n_frames or b <= 0:
            continue
        a0, b0 = max(a, 0), min(b, n_frames)
        for p in e.pitches:
            chroma[(p + shift) % 12, a0:b0] += 1.0
        if 0 <= a < n_frames:
            on[a] = 1.0
    on = np.convolve(on, _ONSET_SMOOTH)[:n_frames]
    return np.vstack([chroma, on[None, :]])


def pool(
    feat: np.ndarray, silent: np.ndarray, part: str, factor: int
) -> tuple[np.ndarray, np.ndarray]:
    """Fine features -> coarse: max for onset and flux rows, sum for chroma. Silent only if all are."""
    n = feat.shape[1] // factor * factor
    blk = feat[:, :n].reshape(feat.shape[0], -1, factor)
    sil = silent[:n].reshape(-1, factor).all(axis=1)
    if is_drums(part):
        return blk.max(axis=2), sil
    return np.vstack([blk[:12].sum(axis=2), blk[12:].max(axis=2)]), sil


def frame_cost(
    tab: np.ndarray,
    audio: np.ndarray,
    audio_silent: np.ndarray,
    part: str,
    chroma_weight: float = 0.6,
) -> np.ndarray:
    """Cost matrix (tab frames x audio frames).

    Pitched: `chroma_weight` * (1 - cosine of chroma) + (1 - chroma_weight) * |onset difference|;
    both silent costs 0 and one silent costs 0.5 for the chroma term. Drums: mean over the three
    bands of the absolute difference.
    """
    if is_drums(part):
        acc = np.zeros((tab.shape[1], audio.shape[1]))
        for k in range(tab.shape[0]):
            acc += np.abs(tab[k][:, None] - audio[k][None, :])
        return acc / tab.shape[0]
    tn = np.linalg.norm(tab[:12], axis=0)
    tc = tab[:12] / (tn + 1e-9)
    ac = audio[:12] / (np.linalg.norm(audio[:12], axis=0, keepdims=True) + 1e-9)
    chroma_cost = 1.0 - tc.T @ ac
    t_sil = (tn < 1e-6)[:, None]
    a_sil = audio_silent[None, :]
    chroma_cost = np.where(t_sil & a_sil, 0.0, np.where(t_sil | a_sil, 0.5, chroma_cost))
    on_cost = np.clip(np.abs(tab[12][:, None] - audio[12][None, :]), 0, 1)
    return chroma_weight * chroma_cost + (1.0 - chroma_weight) * on_cost


def onset_evidence(
    y_feats: np.ndarray, t: float, part: str, fps: float = 22050 / 512
) -> np.ndarray:
    """Content evidence at an audio onset at `t` seconds.

    `y_feats` is the evidence array from `audio_features_with_evidence`. Pitched: a unit chroma(12)
    averaged over 23 to 160 ms after the onset (the last frames when the onset is at the end);
    drums: a unit vector of the three band peaks at the onset (+-1 frame).
    """
    n = y_feats.shape[1]
    i = round(t * fps)
    if is_drums(part):
        a, b = max(0, i - 1), min(n, i + 2)
        v = y_feats[:, a:b].max(axis=1) if b > a else y_feats[:, -1]
        return v / (np.linalg.norm(v) + 1e-9)
    a, b = i + _EVIDENCE_FRAMES[0], i + _EVIDENCE_FRAMES[1]
    v = y_feats[:, a:b].mean(axis=1) if 0 <= a and b <= n else y_feats[:, -1]
    ch = v.reshape(-1, 12).sum(axis=0)
    return ch / (np.linalg.norm(ch) + 1e-9)


def audible_window(y: np.ndarray, s: FollowSettings) -> tuple[int, int]:
    """(first, last+1) fine frame of the audible part of a stem, for the silence-aware start (R18c).

    A frame is silent when its RMS is below `silence_rms_frac` of the stem's 95th percentile. Leading and
    trailing silences shorter than `silence_min_s` are kept whole; longer ones are cut down to
    `silence_margin_s` before the first (after the last) audible frame. A stem with no audible frame
    returns the whole range."""
    import librosa

    rms = librosa.feature.rms(y=y, hop_length=s.hop)[0]
    n = int(rms.shape[0])
    if n == 0 or not s.trim_silence:
        return 0, n
    floor = s.silence_rms_frac * float(np.percentile(rms, 95))
    loud = np.flatnonzero(rms > max(floor, 1e-8))
    if loud.size == 0:
        return 0, n
    first, last = int(loud[0]), int(loud[-1]) + 1
    min_f, margin = int(s.silence_min_s * s.fps), int(s.silence_margin_s * s.fps)
    a = max(0, first - margin) if first >= min_f else 0
    b = min(n, last + margin) if n - last >= min_f else n
    return a, b


def tab_lead_in(events: list[TabEvent], s: FollowSettings) -> float:
    """Score seconds to cut from the front of a tab (R18c): the time before the first event when that
    is at least `silence_min_s`, less `silence_margin_s`; else 0."""
    if not s.trim_silence or not events:
        return 0.0
    first = min(e.score_s for e in events)
    return max(0.0, first - s.silence_margin_s) if first >= s.silence_min_s else 0.0
