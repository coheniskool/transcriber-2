"""R18b-design spike: tempo-following alignment of a user tab/MIDI to a recording (CPU, not wired).

A prototype of the method in `tasks/findings/R18b-design.md`, written to validate that design on the two
real fan MIDIs of R18. It is NOT production code: nothing in `t2` imports it, and R18b-build re-implements
the method under `t2/overrides/follow/` with tests. Pure numpy/librosa (no numba, no GPU).

Method (design section 1):
1. Tab events: tab notes grouped by onset (30 ms) -> content (drum lanes, or pitches) in score time.
2. Features on both sides at hop 512 (23.2 ms): pitched = CQT chroma + onset strength, drums = three-band
   onset flux (low / mid / high). Tab side is rendered from the events on its own clock.
3. Coarse DTW (4 frames = 93 ms) over the whole song, steps (1,1) (1,2) (2,1) so the local tempo ratio
   stays within [0.5, 2]; audio side open at both ends (subsequence). No global tempo fit anywhere.
4. Fine DTW (23 ms) in a +-0.35 s band around the coarse path.
5. Event DP: each tab event may take one audio onset (stem onset envelope), monotonic, one-to-one, with
   a score of content similarity minus a timing penalty around the path's prediction. Unmatched = tab-only.

Metrics (design section 2) need an audio-time content source. Here: the library chart for drum lanes
(stand-in for `detect.drums` output; no cached detector output exists for these songs) and a CQT pitch
estimate at each onset for pitched parts. The chart is also used for one diagnostic: whether a placed
tab event sits on a charted onset. That is a sanity check of the spike, not a quality metric.

Usage (from engine/, PYTHONPATH=.):
    python scripts/r18b_follow_spike.py real  --out F:\\transcriber-2\\out\\r18b-design
    python scripts/r18b_follow_spike.py synth --out F:\\transcriber-2\\out\\r18b-design
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SR = 22050
HOP = 512
FPS = SR / HOP
COARSE = 4  # fine frames per coarse frame (93 ms)
BAND_S = 0.35  # fine DTW band around the coarse path
CLUSTER_S = 0.030
MIDI_DIR = Path(r"F:\transcriber-2\inputs\r18-tabs")
SONGS = Path(r"M:\_Organized\Songs")
#: (song, part, MIDI track index, stem, chart part, chart offset s from R18 controls)
CASES = [
    ("Black Dog", "drums", 2, "drums", "drums", 0.0024),
    ("Black Dog", "bass", 3, "bass", "bass", 0.0033),
    ("Black Dog", "guitar", 4, "guitar", "guitar", 0.0049),
    ("Gallows Pole", "drums", 12, "drums", None, 0.0),
    ("Gallows Pole", "bass", 10, "bass", "bass", 0.0207),
    ("Gallows Pole", "guitar", 7, "guitar", "guitar", 0.0163),
]
RATIO_TOL = 1.25  # rhythm-ratio agreement tolerance (dev-chosen, design section 2)
SECTION_BEATS = 16


# ── Tab events ──────────────────────────────────────────────────────────────────


@dataclass
class Events:
    t: np.ndarray  # event times (s), sorted
    lanes: list[tuple[int, ...]]  # drums: lanes per event
    pitches: list[tuple[int, ...]]  # pitched: MIDI pitches per event
    off: np.ndarray  # pitched: latest offset per event (s)


def group(times, contents, offs=None) -> Events:
    order = np.argsort(times, kind="stable")
    t_out, c_out, o_out = [], [], []
    for k in order:
        t = float(times[k])
        if t_out and t - t_out[-1] <= CLUSTER_S:
            c_out[-1] = tuple(sorted(set(c_out[-1]) | {contents[k]}))
            o_out[-1] = max(o_out[-1], float(offs[k]) if offs is not None else t)
        else:
            t_out.append(t)
            c_out.append((contents[k],))
            o_out.append(float(offs[k]) if offs is not None else t)
    t_arr = np.array(t_out)
    return Events(t_arr, c_out, c_out, np.array(o_out))


def tab_events(song: str, part: str, track: int) -> tuple[Events, float]:
    from t2.overrides.tab import read_tab

    ref = read_tab(MIDI_DIR / f"Led Zeppelin - {song}.mid", part, track)
    tr = ref.track
    if part == "drums":
        return group(np.array([h.time for h in tr.hits]), [h.lane for h in tr.hits]), ref.tempo_bpm
    on = np.array([n.onset for n in tr.notes])
    return group(on, [n.pitch for n in tr.notes], np.array([n.offset for n in tr.notes])), (
        ref.tempo_bpm
    )


def chart_events(song: str, part: str, offset: float):
    from t2.overrides.chart_ref import read_chart_part

    tr = read_chart_part(SONGS / f"Led Zeppelin - {song}", part).track
    if part == "drums":
        return np.array([h.time + offset for h in tr.hits]), np.array([h.lane for h in tr.hits])
    return np.array([n.onset + offset for n in tr.notes]), np.array([n.lane for n in tr.notes])


# ── Features ────────────────────────────────────────────────────────────────────


def _norm95(x: np.ndarray) -> np.ndarray:
    s = np.percentile(x[x > 0], 95) if (x > 0).any() else 1.0
    return np.clip(x / (s or 1.0), 0.0, 1.5)


class Audio:
    """Everything the spike needs from one stem."""

    def __init__(self, y: np.ndarray, pitched: bool):
        import librosa

        from t2.overrides import align

        self.pitched = pitched
        self.dur = len(y) / SR
        self.onsets = align.audio_onsets(align.onset_envelope(y, SR))
        if pitched:
            c = np.abs(
                librosa.cqt(y, sr=SR, hop_length=HOP, fmin=librosa.midi_to_hz(24), n_bins=72)
            )
            self.logc = np.log1p(100.0 * c)  # bins = MIDI 24..95
            chroma = self.logc.reshape(6, 12, -1).sum(axis=0)
            rms = librosa.feature.rms(y=y, hop_length=HOP)[0][: chroma.shape[1]]
            self.silent = rms < 0.05 * np.percentile(rms, 95)
            self.chroma = chroma / (np.linalg.norm(chroma, axis=0, keepdims=True) + 1e-9)
            ons = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)[: chroma.shape[1]]
            self.on = _norm95(ons)
            self.n = chroma.shape[1]
            self.feat = np.vstack([self.chroma, self.on[None, :]])
        else:
            from scipy.ndimage import uniform_filter1d

            m = librosa.feature.melspectrogram(y=y, sr=SR, hop_length=HOP, n_mels=64)
            lm = np.log1p(1000.0 * m)
            flux = np.clip(np.diff(lm, axis=1, prepend=lm[:, :1]), 0, None)
            freqs = librosa.mel_frequencies(n_mels=64, fmax=SR / 2)
            bands = [freqs < 150, (freqs >= 150) & (freqs < 4000), freqs >= 4000]
            rows = []
            for b in bands:
                f = flux[b].sum(axis=0)
                f = np.clip(f - uniform_filter1d(f, size=int(0.5 * FPS), mode="nearest"), 0, None)
                rows.append(np.clip(_norm95(f), 0, 1))
            self.bands = np.stack(rows)
            self.n = self.bands.shape[1]
            self.silent = np.zeros(self.n, dtype=bool)
            self.feat = np.stack([np.convolve(r, [0.5, 1.0, 0.5], "same") for r in self.bands])

    def onset_profile(self, t: float) -> np.ndarray:
        """Content evidence at one onset: chroma (12) for pitched, band flux (3) for drums."""
        i = round(t * FPS)
        if self.pitched:
            a, b = i + 1, i + 7  # 23 .. 160 ms after the onset
            v = self.logc[:, a:b].mean(axis=1) if b <= self.logc.shape[1] else self.logc[:, -1]
            ch = v.reshape(6, 12).sum(axis=0)
            return ch / (np.linalg.norm(ch) + 1e-9)
        a, b = max(0, i - 1), i + 2
        v = self.bands[:, a:b].max(axis=1)
        return v / (np.linalg.norm(v) + 1e-9)

    def bass_pitch(self, t: float) -> int:
        i = round(t * FPS)
        v = self.logc[4:37, i + 1 : i + 7].mean(axis=1)  # MIDI 28..60
        return int(np.argmax(v)) + 28


LANE_BANDS = {0: (1, 0, 0), 1: (0, 1, 0.6), 2: (0, 0.4, 1), 3: (0, 0.4, 1), 4: (0.2, 0.5, 1)}


def tab_features(ev: Events, part: str, n: int) -> np.ndarray:
    """Tab rendered on its own clock at hop 512; same feature layout as the audio side."""
    if part == "drums":
        f = np.zeros((3, n))
        for t, lanes in zip(ev.t, ev.lanes, strict=True):
            i = round(t * FPS)
            for ln in lanes:
                f[:, i : i + 1] = np.maximum(f[:, i : i + 1], np.array(LANE_BANDS[ln])[:, None])
        return np.stack([np.convolve(r, [0.5, 1.0, 0.5], "same") for r in f])
    chroma = np.zeros((12, n))
    on = np.zeros(n)
    for t, ps, o in zip(ev.t, ev.pitches, ev.off, strict=True):
        a, b = round(t * FPS), max(round(o * FPS), round(t * FPS) + 2)
        for p in ps:
            chroma[p % 12, a:b] += 1.0
        on[a : a + 1] = 1.0
    on = np.convolve(on, [1.0, 0.5, 0.25])[:n]
    return np.vstack([chroma, on[None, :]])


def pool(feat: np.ndarray, silent: np.ndarray, part: str) -> tuple[np.ndarray, np.ndarray]:
    """Fine features -> coarse (COARSE frames): max for onset/flux rows, sum for chroma."""
    n = feat.shape[1] // COARSE * COARSE
    blk = feat[:, :n].reshape(feat.shape[0], -1, COARSE)
    sil = silent[:n].reshape(-1, COARSE).all(axis=1)
    if part == "drums":
        return blk.max(axis=2), sil
    return np.vstack([blk[:12].sum(axis=2), blk[12:].max(axis=2)]), sil


def cost_of(tf: np.ndarray, af: np.ndarray, a_sil: np.ndarray, part: str) -> np.ndarray:
    """Cost between every tab frame (columns of `tf`) and every audio frame (columns of `af`)."""
    if part == "drums":
        return np.abs(tf[:, :, None] - af[:, None, :]).mean(axis=0)
    tc = tf[:12]
    tn = np.linalg.norm(tc, axis=0)
    tc = tc / (tn + 1e-9)
    ac = af[:12] / (np.linalg.norm(af[:12], axis=0, keepdims=True) + 1e-9)
    chroma_cost = 1.0 - tc.T @ ac
    t_sil = (tn < 1e-6)[:, None]
    a_s = a_sil[None, :]
    chroma_cost = np.where(t_sil & a_s, 0.0, np.where(t_sil | a_s, 0.5, chroma_cost))
    on_cost = np.abs(tf[12][:, None] - af[12][None, :])
    return 0.6 * chroma_cost + 0.4 * np.clip(on_cost, 0, 1)


# ── DTW (row-vectorised; steps (1,1), (1,2), (2,1)) ─────────────────────────────


def dtw(cost: np.ndarray, lo: np.ndarray | None = None) -> np.ndarray:
    """Subsequence DTW over a (rows x cols) cost; `lo` = per-row column offset for a banded cost
    (cost[i, k] is column lo[i] + k). Returns the path as (row, col) pairs. Each step adds the cost of
    every cell it passes through, so a (1,2) or (2,1) step pays for its skipped cell."""
    r, w = cost.shape
    lo = np.zeros(r, dtype=int) if lo is None else lo
    inf = np.inf
    d = np.full((r, w), inf)
    step = np.zeros((r, w), dtype=np.int8)
    d[0] = cost[0]  # open begin on the audio axis
    for i in range(1, r):
        cand = np.full((3, w), inf)
        sh = lo[i] - lo[i - 1]  # column k in row i is column k + sh in row i-1
        prev = d[i - 1]
        k = np.arange(w)
        j1 = k + sh - 1
        ok = (j1 >= 0) & (j1 < w)
        cand[0, ok] = prev[j1[ok]]
        j2 = k + sh - 2
        ok2 = (j2 >= 0) & (j2 < w) & (k >= 1)
        cand[1, ok2] = prev[j2[ok2]] + cost[i, k[ok2] - 1]
        if i >= 2:
            sh2 = lo[i] - lo[i - 2]
            j3 = k + sh2 - 1
            ok3 = (j3 >= 0) & (j3 < w) & (j1 + 1 >= 0) & (j1 + 1 < w)
            cand[2, ok3] = d[i - 2][j3[ok3]] + cost[i - 1, (j1 + 1)[ok3]]
        best = cand.argmin(axis=0)
        d[i] = cand[best, k] + cost[i]
        step[i] = best
    i, k = r - 1, int(np.argmin(d[-1]))  # open end on the audio axis
    path = [(i, lo[i] + k)]
    while i > 0:
        s = step[i, k]
        j = lo[i] + k
        if s == 0:
            i, j = i - 1, j - 1
        elif s == 1:
            i, j = i - 1, j - 2
        else:
            path.append((i - 1, j))
            i, j = i - 2, j - 1
        if i < 0:
            break
        k = j - lo[i]
        path.append((i, j))
    return np.array(path[::-1])


def follow_path(tab: np.ndarray, aud: Audio, part: str) -> np.ndarray:
    """Coarse full DTW then a banded fine DTW. Returns fine (tab frame, audio frame) pairs."""
    return joint_path([(tab, aud, part)])


def joint_path(layers: list[tuple[np.ndarray, Audio, str]]) -> np.ndarray:
    """One warp for several parts of the same file (same tab clock, stems of the same recording): the
    cost is the mean of the per-part costs. A single layer is the per-part method."""
    nt = min(t.shape[1] for t, _a, _p in layers)
    na = min(a.n for _t, a, _p in layers)
    # coarse features: pool the fine ones over COARSE frames (onsets survive as maxima)
    coarse = 0.0
    for tab, aud, part in layers:
        tf, _ = pool(tab[:, :nt], np.zeros(nt, dtype=bool), part)
        af, a_sil = pool(aud.feat[:, :na], aud.silent[:na], part)
        coarse = coarse + cost_of(tf, af, a_sil, part) / len(layers)
    pc = dtw(coarse)
    # fine band: for each fine row, centre = coarse path column (interpolated) * COARSE
    centre = np.interp(np.arange(nt) / COARSE, pc[:, 0], pc[:, 1]) * COARSE
    half = int(BAND_S * FPS)
    w = 2 * half + 1
    lo = np.clip(np.round(centre).astype(int) - half, 0, max(0, na - w))
    cost = np.zeros((nt, w))
    for i0 in range(0, nt, 512):
        rows = np.arange(i0, min(nt, i0 + 512))
        cols = np.clip(lo[rows][:, None] + np.arange(w)[None, :], 0, na - 1)
        uniq = np.unique(cols)
        idx = np.searchsorted(uniq, cols)
        for tab, aud, part in layers:
            full = cost_of(tab[:, rows], aud.feat[:, uniq], aud.silent[uniq], part)
            cost[rows] += np.take_along_axis(full, idx, axis=1) / len(layers)
    return dtw(cost, lo)


def warp_fn(path: np.ndarray):
    """tab seconds -> predicted audio seconds (median audio frame per tab frame, interpolated)."""
    rows, cols = path[:, 0], path[:, 1]
    ur = np.unique(rows)
    med = np.array([np.median(cols[rows == r]) for r in ur])
    return lambda t: np.interp(np.asarray(t) * FPS, ur, med) / FPS


# ── Event DP ────────────────────────────────────────────────────────────────────


def sim(ev: Events, i: int, prof: np.ndarray, part: str) -> float:
    if part == "drums":
        v = np.max([LANE_BANDS[ln] for ln in ev.lanes[i]], axis=0)
        v = v / np.linalg.norm(v)
        return float(v @ prof)
    v = np.zeros(12)
    for p in ev.pitches[i]:
        v[p % 12] = 1.0
    return float(v @ prof / (np.linalg.norm(v) + 1e-9))


def match_events(ev: Events, pred: np.ndarray, aud: Audio, part: str) -> np.ndarray:
    """Monotonic one-to-one assignment of tab events to audio onsets. Returns, per tab event, the index
    of its audio onset or -1 (tab-only). Score: 1 + 0.8 (sim - 0.5) - 0.5 (dt / sigma)^2, kept when > 0."""
    on = aud.onsets
    na = len(on)
    ioi = np.diff(pred)
    loc = np.minimum(np.r_[ioi, np.inf], np.r_[np.inf, ioi])
    loc = np.where(np.isfinite(loc), loc, 0.5)
    sigma = np.clip(0.4 * loc, 0.03, 0.15)
    prof_cache: dict[int, np.ndarray] = {}
    best = np.zeros(na + 1)  # best[j+1]: best score using onsets <= j
    src = []
    for i in range(len(ev.t)):
        lo_t, hi_t = pred[i] - 2.5 * sigma[i], pred[i] + 2.5 * sigma[i]
        a, b = np.searchsorted(on, lo_t), np.searchsorted(on, hi_t)
        val = np.full(na + 1, -np.inf)
        for j in range(a, b):
            if j not in prof_cache:
                prof_cache[j] = aud.onset_profile(on[j])
            dt = (on[j] - pred[i]) / sigma[i]
            s = 1.0 + 0.8 * (sim(ev, i, prof_cache[j], part) - 0.5) - 0.5 * dt * dt
            if s > 0:
                val[j + 1] = best[j] + s
        comb = np.where(val > best, val, best)
        took = val > best
        run = np.maximum.accumulate(comb)
        pos = np.where(comb >= run, np.arange(na + 1), -1)
        pos = np.maximum.accumulate(pos)
        src.append((took, pos))
        best = run
    out = np.full(len(ev.t), -1)
    j = na
    for i in range(len(ev.t) - 1, -1, -1):
        took, pos = src[i]
        p = pos[j]
        if p > 0 and took[p]:
            out[i] = p - 1
            j = p - 1
        else:
            j = p if p >= 0 else j
    return out


# ── Metrics ─────────────────────────────────────────────────────────────────────


def metrics(ev, match, aud, part, bpm, chart=None, pred=None) -> dict:
    on = aud.onsets
    m = match >= 0
    placed = np.where(m, on[np.clip(match, 0, None)], np.nan)
    res: dict = {"events": len(ev.t), "placement": round(float(m.mean()), 3)}
    agree = np.zeros(len(ev.t), dtype=bool)
    known = np.zeros(len(ev.t), dtype=bool)
    if part == "drums" and chart is not None:
        ct, cl = chart
        hits = agree_hits = 0
        for i in np.flatnonzero(m):
            near = np.abs(ct - placed[i]) <= 0.035
            lanes = set(cl[near].tolist())
            known[i] = True
            got = [ln in lanes for ln in ev.lanes[i]]
            hits += len(got)
            agree_hits += sum(got)
            agree[i] = all(got)
        total_hits = sum(len(x) for x in ev.lanes)
        res["lane_agreement_matched_hits"] = round(agree_hits / max(hits, 1), 3)
        res["sequence_agreement_hits"] = round(agree_hits / max(total_hits, 1), 3)
    if part == "drums":  # detector-free evidence: the dominant band of the onset
        band = [band_agree(ev, i, aud.onset_profile(placed[i])) for i in np.flatnonzero(m)]
        res["band_agreement_matched"] = round(float(np.mean(band)), 3) if band else None
    if part != "drums":
        for i in np.flatnonzero(m):
            prof = aud.onset_profile(placed[i])
            known[i] = True
            agree[i] = int(np.argmax(prof)) in {p % 12 for p in ev.pitches[i]}
        if part == "bass":
            res["bass_pc_agreement_matched"] = round(
                float(
                    np.mean(
                        [
                            aud.bass_pitch(placed[i]) % 12 == min(ev.pitches[i]) % 12
                            for i in np.flatnonzero(m)
                        ]
                    )
                ),
                3,
            )
    if known.any():
        res["content_agreement_matched"] = round(float(agree[known].mean()), 3)
        res["sequence_agreement"] = round(float(agree.sum() / len(ev.t)), 3)
    # interval agreement (bass pitch) and rhythm-ratio agreement (all parts)
    if part == "bass":
        ok = tot = ok12 = 0
        for i in range(len(ev.t) - 1):
            if m[i] and m[i + 1]:
                dt_ = min(ev.pitches[i + 1]) - min(ev.pitches[i])
                da = aud.bass_pitch(placed[i + 1]) - aud.bass_pitch(placed[i])
                tot += 1
                ok += dt_ == da
                ok12 += (dt_ - da) % 12 == 0
        res["interval_agreement_exact"] = round(ok / max(tot, 1), 3)
        res["interval_agreement_mod12"] = round(ok12 / max(tot, 1), 3)
        res["interval_pairs"] = tot
    rr_ok = rr_tot = 0
    for i in range(len(ev.t) - 2):
        if m[i] and m[i + 1] and m[i + 2]:
            r_tab = (ev.t[i + 1] - ev.t[i]) / max(ev.t[i + 2] - ev.t[i + 1], 1e-6)
            r_aud = (placed[i + 1] - placed[i]) / max(placed[i + 2] - placed[i + 1], 1e-6)
            rr_tot += 1
            rr_ok += abs(np.log2(max(r_aud, 1e-6) / r_tab)) <= np.log2(RATIO_TOL)
    res["rhythm_ratio_agreement"] = round(rr_ok / max(rr_tot, 1), 3)
    # section coverage: 16-beat blocks of the tab's own clock
    sec_len = SECTION_BEATS * 60.0 / (bpm or 120.0)
    sec = ((ev.t - ev.t[0]) // sec_len).astype(int)
    cov = []
    for s in np.unique(sec):
        sel = sec == s
        if sel.sum() < 4:
            continue
        pl = m[sel].mean()
        ag = agree[sel].mean() if known.any() else pl
        cov.append(bool(pl >= 0.5 and ag >= 0.5))
    res["sections"] = len(cov)
    res["section_coverage"] = round(float(np.mean(cov)) if cov else 0.0, 3)
    # diagnostics only (never quality): local tempo ratio and on-chart placement
    if pred is not None and len(ev.t) > 10:
        w = []
        for a in np.arange(ev.t[0], ev.t[-1] - 8.0, 4.0):
            sel = (ev.t >= a) & (ev.t < a + 8.0)
            if sel.sum() >= 4:
                tt = ev.t[sel]
                w.append((pred[sel][-1] - pred[sel][0]) / max(tt[-1] - tt[0], 1e-6))
        if w:
            res["diag_local_ratio_min_med_max"] = [
                round(float(np.min(w)), 3),
                round(float(np.median(w)), 3),
                round(float(np.max(w)), 3),
            ]
    if chart is not None and m.any():
        ct = chart[0]
        d = np.array([np.min(np.abs(ct - placed[i])) for i in np.flatnonzero(m)])
        res["diag_on_chart_onset_35ms"] = round(float((d <= 0.035).mean()), 3)
    return res


def kappa(res: dict, chance: float) -> float | None:
    a = res.get("content_agreement_matched")
    if a is None:
        return None
    return round((a - chance) / (1 - chance), 3) if chance < 1 else None


def band_agree(ev: Events, i: int, prof: np.ndarray) -> bool:
    """Drum event i agrees with an onset when the onset's strongest band is the event's main band."""
    expect = np.max([LANE_BANDS[ln] for ln in ev.lanes[i]], axis=0)
    return int(np.argmax(prof)) == int(np.argmax(expect))


def band_kappa(res: dict, ev: Events, aud: Audio) -> None:
    """Chance-corrected band agreement (400 random event/onset pairs, fixed seed)."""
    a = res.get("band_agreement_matched")
    if a is None:
        return
    rng = np.random.default_rng(0)
    idx = rng.choice(len(aud.onsets), size=400, replace=True)
    evi = rng.choice(len(ev.t), size=400, replace=True)
    ch = float(
        np.mean(
            [
                band_agree(ev, i, aud.onset_profile(aud.onsets[j]))
                for i, j in zip(evi, idx, strict=True)
            ]
        )
    )
    res["chance_band"] = round(ch, 3)
    res["kappa_band"] = round((a - ch) / (1 - ch), 3)


def chance_level(ev: Events, aud: Audio, part: str, chart=None) -> float:
    """Content agreement expected by chance: random (tab event, audio onset) pairs, scored the same way
    (same content distributions, no correspondence). 400 pairs, fixed seed."""
    rng = np.random.default_rng(0)
    on = aud.onsets
    idx = rng.choice(len(on), size=min(400, len(ev.t)), replace=True)
    ev_idx = rng.choice(len(ev.t), size=len(idx), replace=True)
    ok = 0
    for i, j in zip(ev_idx, idx, strict=True):
        if part == "drums":
            if chart is None:
                return float("nan")
            near = np.abs(chart[0] - on[j]) <= 0.035
            ok += all(ln in set(chart[1][near].tolist()) for ln in ev.lanes[i])
        else:
            ok += int(np.argmax(aud.onset_profile(on[j]))) in {p % 12 for p in ev.pitches[i]}
    return ok / len(idx)


# ── Runs ────────────────────────────────────────────────────────────────────────


def joint_warp(parts: list[tuple[Events, Audio, str]]):
    """Song-level warp from every part of the file at once; returns raw tab seconds -> audio seconds."""
    shift = 0.5 - min(ev.t[0] for ev, _a, _p in parts)
    n = int((max(ev.off.max() for ev, _a, _p in parts) + shift + 1.0) * FPS)
    layers = []
    for ev, aud, part in parts:
        sev = Events(ev.t + shift, ev.lanes, ev.pitches, ev.off + shift)
        layers.append((tab_features(sev, part, n), aud, part))
    w = warp_fn(joint_path(layers))
    return lambda t: w(np.asarray(t) + shift)


def run_case(
    ev: Events, aud: Audio, part: str, bpm: float, chart=None, linear: bool = False, warp=None
):
    t0 = time.time()
    raw_t = ev.t
    ev = Events(ev.t - ev.t[0] + 0.5, ev.lanes, ev.pitches, ev.off - ev.t[0] + 0.5)
    if warp is not None:  # a song-level warp computed elsewhere (joint arm)
        pred = warp(raw_t)
    elif linear:  # the forbidden baseline: one global tempo + offset over the whole song
        a0, a1 = aud.onsets[0], aud.onsets[-1]
        pred = a0 + (ev.t - ev.t[0]) * (a1 - a0) / (ev.t[-1] - ev.t[0])
    else:
        n = int((ev.off.max() + 1.0) * FPS)
        tab = tab_features(ev, part, n)
        path = follow_path(tab, aud, part)
        pred = warp_fn(path)(ev.t)
    match = match_events(ev, pred, aud, part)
    res = metrics(ev, match, aud, part, bpm, chart, pred)
    if part == "drums":
        band_kappa(res, ev, aud)
    res["seconds"] = round(time.time() - t0, 1)
    return res, pred, match


def load_audio(song: str, stem: str) -> np.ndarray:
    from t2.overrides.align import load_mono

    return load_mono(SONGS / f"Led Zeppelin - {song}" / f"{stem}.opus", SR)


def cmd_real(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    audio: dict[tuple[str, str], Audio] = {}
    for song, part, trk, stem, cpart, coff in CASES:
        key = (song, stem)
        if key not in audio:
            audio[key] = Audio(load_audio(song, stem), pitched=part != "drums")
        aud = audio[key]
        ev, bpm = tab_events(song, part, trk)
        chart = chart_events(song, cpart, coff) if cpart else None
        drum_chart = chart if part == "drums" else None
        ch = chance_level(ev, aud, part, drum_chart)
        for arm, kw in (("follow", {}), ("linear_global_fit", {"linear": True})):
            res, _pred, _m = run_case(ev, aud, part, bpm, chart, **kw)
            res.update(song=song, part=part, track=trk, arm=arm, chance=round(ch, 3))
            res["kappa"] = kappa(res, ch)
            rows.append(res)
            print(json.dumps(res), flush=True)
    # joint arm: one song-level warp from all three parts, then per-part event matching
    for song in ("Black Dog", "Gallows Pole"):
        for other in (song, "Gallows Pole" if song == "Black Dog" else "Black Dog"):
            cases = [c for c in CASES if c[0] == song]
            evs = {c[1]: tab_events(song, c[1], c[2]) for c in cases}
            warp = joint_warp([(evs[c[1]][0], audio[(other, c[3])], c[1]) for c in cases])
            for _s, part, trk, stem, cpart, coff in cases:
                ev, bpm = evs[part]
                aud = audio[(other, stem)]
                if other == song:
                    chart = chart_events(song, cpart, coff) if cpart else None
                else:
                    chart = (
                        chart_events(other, "drums", 0.0024)
                        if (part == "drums" and other == "Black Dog")
                        else None
                    )
                drum_chart = chart if part == "drums" else None
                ch = chance_level(ev, aud, part, drum_chart)
                res, _p, _m = run_case(ev, aud, part, bpm, chart, warp=warp)
                arm = "joint" if other == song else "joint_cross_song"
                label = song if other == song else f"{song} tab vs {other} audio"
                res.update(song=label, part=part, track=trk, arm=arm, chance=round(ch, 3))
                res["kappa"] = kappa(res, ch)
                rows.append(res)
                print(json.dumps(res), flush=True)
    # cross-song negatives (refusal calibration): each tab against the other song's stem
    for (song, part, trk, stem, _cp, _co), other in (
        (CASES[0], "Gallows Pole"),
        (CASES[1], "Gallows Pole"),
        (CASES[2], "Gallows Pole"),
        (CASES[3], "Black Dog"),
        (CASES[4], "Black Dog"),
        (CASES[5], "Black Dog"),
    ):
        aud = audio[(other, stem)]
        ev, bpm = tab_events(song, part, trk)
        drum_chart = (
            chart_events(other, "drums", 0.0024)
            if part == "drums" and other == ("Black Dog")
            else None
        )
        ch = chance_level(ev, aud, part, drum_chart)
        res, _p, _m = run_case(ev, aud, part, bpm, drum_chart)
        res.update(song=f"{song} tab vs {other} audio", part=part, track=trk, arm="cross_song")
        res["chance"] = round(ch, 3)
        res["kappa"] = kappa(res, ch)
        rows.append(res)
        print(json.dumps(res), flush=True)
    (out / "real.json").write_text(json.dumps(rows, indent=1))


def _warp(t: np.ndarray, stretch: float, amp: float, period: float) -> np.ndarray:
    """A monotonic rubato: constant stretch plus a slow sinusoidal tempo swing."""
    return stretch * t + amp * np.sin(2 * np.pi * t / period)


def synth_audio(notes: list[tuple[float, float, int]], dur: float) -> np.ndarray:
    y = np.zeros(int(dur * SR))
    rng = np.random.default_rng(1)
    for on, off, p in notes:
        n = int((off - on) * SR)
        a = int(on * SR)
        tt = np.arange(n) / SR
        f0 = 440.0 * 2 ** ((p - 69) / 12)
        env = np.exp(-tt * 4.0) * np.minimum(1.0, tt / 0.005)
        tone = sum(np.sin(2 * np.pi * f0 * h * tt) / h for h in range(1, 6))
        y[a : a + n] += 0.2 * env * tone
    return (y + 0.001 * rng.standard_normal(len(y))).astype(np.float32)


def cmd_synth(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    # S1: real drum stem, library chart drums as a "tab" put through rubato + stretch + lead-in
    ct, cl = chart_events("Black Dog", "drums", 0.0024)
    aud = Audio(load_audio("Black Dog", "drums"), pitched=False)
    for name, stretch, amp, period in (
        ("S1a rubato +-12% swing, x1.06", 1.06, 0.5, 23.0),
        ("S1b stretch x0.90 only", 0.90, 0.0, 1.0),
        ("S1c rubato +-25% swing, x1.00", 1.00, 0.9, 20.0),
    ):
        score_t = _warp(ct - ct.min(), stretch, amp, period) + 2.0
        ev = group(score_t, cl.tolist())
        res, _pred, match = run_case(ev, aud, "drums", 150.0, (ct, cl))
        # recovery diagnostic: placed onset vs the hit's true recording time (first hit of the event)
        firsts = ct[np.argsort(score_t, kind="stable")][_first_idx(score_t)]
        m = match >= 0
        err = np.abs(aud.onsets[match[m]] - firsts[m])
        res["diag_placed_within_35ms_of_truth"] = round(float((err <= 0.035).mean()), 3)
        res.update(case=name)
        rows.append(res)
        print(json.dumps(res), flush=True)
    # S2: fully synthetic bass line, performed with rubato, a fermata and a stretch; tab = the score
    rng = np.random.default_rng(7)
    beats = np.cumsum(rng.choice([0.5, 0.5, 1.0, 0.25, 0.25], size=300))
    pitches = (36 + np.cumsum(rng.choice([-5, -2, 0, 2, 3, 5, 7], size=300))) % 24 + 33
    score_on = beats * 0.5  # 120 BPM
    perf = _warp(score_on, 0.9, 0.6, 17.0) + 1.5
    perf[150:] += 1.2  # a fermata before note 150
    perf_off = np.r_[perf[1:], perf[-1] + 0.4]
    notes = list(zip(perf, perf_off, pitches.tolist(), strict=True))
    y = synth_audio(notes, float(perf_off[-1] + 1.0))
    aud = Audio(y, pitched=True)
    ev = group(score_on, pitches.tolist(), np.r_[score_on[1:], score_on[-1] + 0.4])
    res, _pred, match = run_case(ev, aud, "bass", 120.0)
    m = match >= 0
    res["diag_placed_within_35ms_of_truth"] = round(
        float((np.abs(aud.onsets[match[m]] - perf[m]) <= 0.035).mean()), 3
    )
    res.update(case="S2 synthetic bass, rubato +-20%, x0.9, 1.2 s fermata")
    rows.append(res)
    print(json.dumps(res), flush=True)
    # S3: wrong song: a different random line against the same audio
    other = (36 + np.cumsum(rng.choice([-5, -2, 0, 2, 3, 5, 7], size=300))) % 24 + 33
    beats2 = np.cumsum(rng.choice([0.5, 1.0, 0.25, 0.75], size=300))
    ev2 = group(beats2 * 0.5, other.tolist(), np.r_[beats2[1:] * 0.5, beats2[-1] * 0.5 + 0.4])
    ch = chance_level(ev2, aud, "bass")
    res, _p, _m = run_case(ev2, aud, "bass", 120.0)
    res.update(case="S3 different synthetic line vs S2 audio", chance=round(ch, 3))
    res["kappa"] = kappa(res, ch)
    rows.append(res)
    print(json.dumps(res), flush=True)
    ch2 = chance_level(ev, aud, "bass")
    rows[-2]["chance"] = round(ch2, 3)
    rows[-2]["kappa"] = kappa(rows[-2], ch2)
    (out / "synth.json").write_text(json.dumps(rows, indent=1))


def _first_idx(score_t: np.ndarray) -> list[int]:
    """Index (into the sorted order) of the first hit of each 30 ms event, as `group` clusters them."""
    s = np.sort(score_t)
    out = [0]
    last = s[0]
    for k in range(1, len(s)):
        if s[k] - last > CLUSTER_S:
            out.append(k)
            last = s[k]
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("cmd", choices=["real", "synth"])
    p.add_argument("--out", type=Path, default=Path(r"F:\transcriber-2\out\r18b-design"))
    a = p.parse_args()
    (cmd_real if a.cmd == "real" else cmd_synth)(a.out)


if __name__ == "__main__":
    main()
