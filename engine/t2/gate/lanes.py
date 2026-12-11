"""Check 5: lane plausibility, drums (R10 section 2.5).

Band energy (one summed drum stem; also the fallback for piece stems): low band 30-120 Hz over the first
30 ms for kick vs snare (`auc_ks`), 6-11 kHz over 30-200 ms for cymbal vs tom (`auc_ct`). Per-piece stems:
the kick stem is the file with the lowest spectral centroid (audio alone, never fitted from the chart, so a
swap cannot be absorbed). The features depend only on event times, so a lane mutation reuses them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from t2.gate.audiosig import SR, Signal
from t2.gate.events import Events, drum_classes
from t2.gate.sync import FAIL, PASS, UNTESTABLE, CheckResult, nearest_diff
from t2.overrides import align


@dataclass
class LaneFeatures:
    X: np.ndarray  # (n, 3): z-scored low, snare band, high-decay band
    piece_hit: list[np.ndarray] = field(default_factory=list)  # per piece: bool per event
    kick_piece: int | None = None


def band_features(y: np.ndarray, audio_t: np.ndarray) -> np.ndarray:
    import librosa

    n_fft, hop = 1024, 128
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop, center=True)) ** 2
    f = librosa.fft_frequencies(sr=SR, n_fft=n_fft)
    fs = hop / SR

    def band(lo, hi):
        return S[(f >= lo) & (f < hi)].sum(axis=0)

    low, sn, hi = band(30, 120), band(150, 300) + band(1000, 4000), band(6000, 11000)
    out = np.full((len(audio_t), 3), np.nan)
    w30 = max(1, int(0.030 / fs))
    for k, t in enumerate(audio_t):
        i0 = round(t / fs)
        j0, j1 = i0 + w30, i0 + int(0.200 / fs)
        if i0 < 0 or j1 >= S.shape[1]:
            continue
        out[k] = (
            np.log(low[i0 : i0 + w30].sum() + 1e-9),
            np.log(sn[i0 : i0 + w30].sum() + 1e-9),
            np.log(hi[j0:j1].sum() + 1e-9),
        )
    return (out - np.nanmean(out, 0)) / (np.nanstd(out, 0) + 1e-9)


def auc(pos: np.ndarray, neg: np.ndarray) -> float | None:
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    if len(pos) < 10 or len(neg) < 10:
        return None
    from scipy.stats import mannwhitneyu

    return float(mannwhitneyu(pos, neg).statistic / (len(pos) * len(neg)))


ACTIVE_DB = -30.0  # frames within 30 dB of the stem's loudest frame count for its centroid


def active_centroid(y: np.ndarray, librosa=None) -> float:
    """Median spectral centroid over the stem's active frames (gate-v2, R13).

    gate-v1 took the median over every frame. A sparse piece stem (the snare file of a Rock Band kit) is
    digital silence most of the time, where the centroid is 0 Hz, so its median fell below the kick's and it
    was taken for the kick stem. That inverted the per-piece kick/snare verdict: on the R12 rated set it
    passed a kick/snare-swapped chart (Oasis, `c_ks` +0.98 against `auc_ks` 0.00) and rejected a trusted one
    (Maroon 5, `c_ks` -0.92 against `auc_ks` 1.00). Frames are judged against the stem's own peak frame, not a
    percentile, because a snare stem can be silent in more than 95 % of its frames."""
    if librosa is None:
        import librosa
    cent = librosa.feature.spectral_centroid(y=y, sr=SR)[0]
    rms = librosa.feature.rms(y=y)[0]
    n = min(len(cent), len(rms))
    cent, rms = cent[:n], rms[:n]
    if n == 0 or rms.max() <= 0:
        return float("inf")
    act = rms >= rms.max() * 10 ** (ACTIVE_DB / 20)
    return float(np.median(cent[act]))


def lane_features(ev: Events, a: float, sig: Signal) -> LaneFeatures:
    at = ev.t + a
    feats = LaneFeatures(band_features(sig.y, at))
    if len(sig.pieces) >= 2:
        import librosa

        cents, hits = [], []
        for y in sig.pieces:
            if np.sqrt(np.mean(y.astype(np.float64) ** 2)) < 1e-5:
                cents.append(np.inf)
                hits.append(np.zeros(len(at), bool))
                continue
            cents.append(active_centroid(y[: SR * 180], librosa))
            ons = align.audio_onsets(align.onset_envelope(y))
            hits.append(np.abs(nearest_diff(at, ons)) <= 0.030)
        feats.piece_hit = hits
        feats.kick_piece = int(np.argmin(cents)) if np.isfinite(min(cents)) else None
    return feats


def lane_stats(ev: Events, feats: LaneFeatures, th: dict, pro: bool) -> dict:
    cl = drum_classes(ev)
    K, S, C, T = cl["K"], cl["S"], cl["C"], cl["T"]
    X = feats.X
    out = {
        "n_K": int(K.sum()),
        "n_S": int(S.sum()),
        "n_C": int(C.sum()),
        "n_T": int(T.sum()),
        "auc_ks": auc(X[K, 0], X[S, 0]),
        "auc_sk": auc(X[S, 1], X[K, 1]),  # recorded only
        "auc_ct": auc(X[C, 2], X[T, 2]) if pro else None,
        "c_ks": None,
    }
    if feats.kick_piece is not None and K.sum() >= 10 and S.sum() >= 10:
        h = feats.piece_hit[feats.kick_piece]
        out["c_ks"] = float(h[K].mean() - h[S].mean())
    return out


def check_lanes(
    ev: Events, feats: LaneFeatures, th: dict, *, pro: bool, mix_only: bool = False
) -> CheckResult:
    if mix_only:
        return CheckResult(UNTESTABLE, ["lanes_mix_only"], [], {})
    st = lane_stats(ev, feats, th, pro)
    vals = {k: (None if v is None else round(v, 4)) for k, v in st.items()}
    if st["c_ks"] is not None and abs(st["c_ks"]) >= th["piece_contrast"]:
        vals["kick_stem"] = feats.kick_piece
        if st["c_ks"] <= -th["piece_contrast"]:
            return CheckResult(FAIL, ["lanes_kick_snare"], [], vals)
        ks_ok = True
    else:
        ks_ok = None
    flags = []
    # band rule
    ak = st["auc_ks"]
    enough_ks = st["n_K"] >= th["min_ks"] and st["n_S"] >= th["min_ks"]
    if ks_ok is None:
        if ak is None or not enough_ks:
            return CheckResult(UNTESTABLE, ["lanes_few_events"], flags, vals)
        if abs(ak - 0.5) < th["uninformative"]:
            return CheckResult(UNTESTABLE, ["lanes_uninformative"], flags, vals)
        if ak < th["auc_ks_min"]:
            return CheckResult(FAIL, ["lanes_kick_snare"], flags, vals)
    elif ak is not None and abs(ak - 0.5) < th["uninformative"]:
        flags.append("band_uninformative")
    act = st["auc_ct"]
    enough = pro and st["n_C"] >= th["min_ct"] and st["n_T"] >= th["min_ct"] and act is not None
    if enough and act < th["auc_ct_min"]:
        return CheckResult(FAIL, ["lanes_cym_tom"], flags, vals)
    return CheckResult(PASS, [], flags, vals)
