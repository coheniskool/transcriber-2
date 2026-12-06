"""R18b-build-a: follow settings, tab/audio events and frame features (synthetic, CPU only)."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from t2.overrides.follow import features as F
from t2.overrides.follow.events import (
    assign_sections,
    audio_events,
    tab_events,
    tab_sections,
)
from t2.overrides.follow.settings import FOLLOW_VERSION, FollowSettings
from t2.overrides.tab import TabRef
from t2.schema.events import DrumHit, Note, TextEvent, Track

S = FollowSettings()


def _drums(*hits: tuple[float, int, bool | None]) -> Track:
    return Track(
        part="drums", hits=[DrumHit(time=t, lane=ln, cymbal=c, velocity=90) for t, ln, c in hits]
    )


def _notes(*notes: tuple[float, float, int]) -> Track:
    return Track(part="bass", notes=[Note(onset=a, offset=b, pitch=p) for a, b, p in notes])


# -- settings ---------------------------------------------------------------------------


def test_settings_defaults_match_design():
    assert (S.sr, S.hop, S.coarse, S.band_s) == (22050, 512, 4, 0.35)
    assert (S.min_kappa_song, S.min_kappa_part, S.min_part_events) == (0.30, 0.30, 32)
    assert S.transpositions == (0, -1, 1, -2, 2)
    assert S.tab_only == "drop" and S.audio_only == "drop" and S.warp_parts is None
    assert FOLLOW_VERSION == "r18c-1"
    assert S.fps == pytest.approx(43.066, abs=1e-3)


def test_settings_frozen_and_validated():
    with pytest.raises(dataclasses.FrozenInstanceError):
        S.hop = 1  # type: ignore[misc]
    with pytest.raises(ValueError):
        FollowSettings(hop=0)
    with pytest.raises(ValueError):
        FollowSettings(sigma_min_s=0.2, sigma_max_s=0.1)
    assert dataclasses.replace(S, min_kappa_song=0.4).min_kappa_song == 0.4


# -- tab events -------------------------------------------------------------------------


def test_tab_events_group_by_first_note_not_chain():
    # 0.00, 0.02 join; 0.05 is 50 ms from the first note so it starts a new event (no chaining).
    ev = tab_events(_notes((0.0, 0.5, 40), (0.02, 0.4, 47), (0.05, 0.2, 52), (1.0, 1.2, 40)))
    assert [e.pitches for e in ev] == [(40, 47), (52,), (40,)]
    assert ev[0].end_s == 0.5 and [e.index for e in ev] == [0, 1, 2]


def test_tab_events_drums_lanes_and_cymbal():
    tr = _drums((0.0, 0, None), (0.01, 2, True), (0.5, 1, None), (0.505, 2, False), (0.51, 2, True))
    ev = tab_events(tr)
    assert ev[0].lanes == (0, 2) and ev[0].cymbal == (None, True)
    assert ev[1].lanes == (1, 2) and ev[1].cymbal == (None, True)  # any True wins
    assert ev[0].velocity == 90 and ev[0].end_s == ev[0].score_s


def test_tab_events_unsorted_and_empty():
    ev = tab_events(_notes((1.0, 1.1, 40), (0.0, 0.1, 41)))
    assert [e.score_s for e in ev] == [0.0, 1.0]
    assert tab_events(Track(part="bass")) == []


def test_tab_sections_from_markers_and_blocks():
    tr = _notes(*[(i * 1.0, i * 1.0 + 0.5, 40) for i in range(20)])
    tr.text_events = [
        TextEvent(time=5.0, text="section Verse"),
        TextEvent(time=12.0, text="[section Chorus]"),
    ]
    ref = TabRef(track=tr, path=Path("x.mid"), kind="midi", tempo_bpm=120.0)
    ev = tab_events(tr)
    sec = tab_sections(ref, ev)
    assert [lab for _, _, lab in sec] == ["(start)", "Verse", "Chorus"]
    assert sec[0][:2] == (0.0, 5.0) and sec[1][:2] == (5.0, 12.0) and sec[2][1] > 19.5
    placed = assign_sections(ev, sec)
    assert [placed[i].section for i in (0, 4, 5, 11, 12, 19)] == [0, 0, 1, 1, 2, 2]

    tr.text_events = []  # no markers: 16-beat blocks at 120 bpm = 8 s
    sec = tab_sections(ref, ev)
    assert [lab for _, _, lab in sec] == ["block 1", "block 2", "block 3"]
    assert sec[1][:2] == (8.0, 16.0)
    assert tab_sections(ref, []) == []


# -- audio events -----------------------------------------------------------------------


def test_audio_events_detector_first_then_far_onsets():
    det = _drums((1.0, 0, None), (1.01, 1, None), (2.0, 0, None))
    onsets = np.array([0.5, 1.02, 1.5, 2.2])  # 1.02 is within 30 ms of detector event 1.0
    ev = audio_events(det, onsets)
    assert [round(e.time_s, 3) for e in ev] == [0.5, 1.0, 1.5, 2.0, 2.2]
    assert [e.source for e in ev] == ["onset", "detector", "onset", "detector", "onset"]
    assert ev[1].lanes == (0, 1) and ev[1].detector_index == 0 and ev[3].detector_index == 1
    assert [e.index for e in ev] == list(range(5))


def test_audio_events_no_detector_and_pitched():
    ev = audio_events(None, np.array([2.0, 1.0]))
    assert [e.time_s for e in ev] == [1.0, 2.0] and all(e.source == "onset" for e in ev)
    ev = audio_events(_notes((0.0, 0.3, 40), (0.01, 0.3, 47)), np.zeros(0))
    assert len(ev) == 1 and ev[0].pitches == (40, 47)
    assert audio_events(None, np.zeros(0)) == []


# -- features ---------------------------------------------------------------------------


def test_tab_features_pitched_chroma_and_shift():
    ev = tab_events(_notes((0.0, 1.0, 40), (1.0, 2.0, 43)))
    n = int(2.5 * S.fps)
    f = F.tab_features(ev, "bass", n, S)
    assert f.shape == (13, n)
    mid = int(0.5 * S.fps)
    assert f[4, mid] == 1.0 and f[:12, mid].sum() == 1.0  # 40 % 12 = 4
    assert f[12, 0] == 1.0 and f[12, 1] == 0.5 and f[12, 2] == 0.25
    g = F.tab_features(ev, "bass", n, S, shift=-1)
    assert g[3, mid] == 1.0 and g[4, mid] == 0.0
    # events past the grid are ignored, not an error
    assert F.tab_features(ev, "bass", 5, S).shape == (13, 5)


def test_tab_features_drum_bands():
    ev = tab_events(_drums((0.0, 0, None), (0.5, 1, None)))
    n = int(1.0 * S.fps)
    f = F.tab_features(ev, "drums", n, S)
    assert f.shape == (3, n)
    k, sn = round(0.0), round(0.5 * S.fps)
    assert f[0, k] == 1.0 and f[1, k] == 0.0  # kick is low only
    assert f[1, sn] == 1.0 and f[2, sn] == 0.6  # snare is mid + some high
    assert f[1, sn - 1] == 0.5  # smoothed


def test_frame_cost_pitched_matches_and_silence():
    pcs = np.eye(12)
    tab = np.vstack([pcs[:, [0, 4, 7]], np.ones((1, 3))])  # tab chroma C, E, G with onsets
    aud = np.vstack([pcs[:, [0, 4, 7, 0]], np.ones((1, 4))])
    sil = np.array([False, False, False, True])
    c = F.frame_cost(tab, aud, sil, "bass")
    assert c.shape == (3, 4)
    assert np.allclose(np.diag(c[:, :3]), 0.0)
    assert c[0, 1] == pytest.approx(0.6)  # orthogonal chroma, equal onsets
    assert c[0, 3] == pytest.approx(0.6 * 0.5)  # audio silent, tab not
    both = F.frame_cost(np.zeros((13, 1)), np.zeros((13, 1)), np.array([True]), "bass")
    assert both[0, 0] == 0.0
    one = F.frame_cost(np.zeros((13, 1)), aud[:, :1], np.array([False]), "bass")
    assert one[0, 0] == pytest.approx(0.6 * 0.5 + 0.4)  # tab silent: 0.5 chroma term + onset gap


def test_frame_cost_drums_is_mean_abs():
    tab = np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    aud = np.array([[1.0], [0.3], [0.0]])
    c = F.frame_cost(tab, aud, np.zeros(1, dtype=bool), "drums")
    assert c[0, 0] == pytest.approx(0.1) and c[1, 0] == pytest.approx((1.0 + 0.3) / 3)


def test_pool_coarse():
    feat = np.arange(13 * 8, dtype=float).reshape(13, 8)
    p, sil = F.pool(feat, np.array([1, 1, 1, 1, 0, 1, 1, 1], dtype=bool), "bass", 4)
    assert p.shape == (13, 2) and sil.tolist() == [True, False]
    assert p[0, 0] == feat[0, :4].sum() and p[12, 0] == feat[12, :4].max()
    d, _ = F.pool(feat[:3], np.zeros(8, dtype=bool), "drums", 4)
    assert d[0, 1] == feat[0, 4:].max()


# -- audio features (real librosa on synthetic tones) -----------------------------------


def _tone(freqs_dur: list[tuple[float, float]], sr: int = 22050) -> np.ndarray:
    out = []
    for f, d in freqs_dur:
        t = np.arange(int(d * sr)) / sr
        env = np.exp(-3 * t)
        out.append(0.5 * env * np.sin(2 * np.pi * f * t))
    return np.concatenate(out).astype(np.float32)


def test_audio_features_pitched_chroma_peaks_at_note():
    pytest.importorskip("librosa")
    y = _tone([(110.0, 1.0), (164.81, 1.0)])  # A2 (pc 9), then E3 (pc 4)
    feat, sil, ev = F.audio_features_with_evidence(y, "bass", S)
    assert feat.shape[0] == 13 and feat.shape[1] == sil.shape[0] == ev.shape[1]
    assert ev.shape[0] == 72
    assert int(np.argmax(feat[:12, int(0.5 * S.fps)])) == 9
    assert int(np.argmax(feat[:12, int(1.5 * S.fps)])) == 4
    chroma = F.onset_evidence(ev, 0.0, "bass", S.fps)
    assert chroma.shape == (12,) and int(np.argmax(chroma)) == 9
    assert np.linalg.norm(chroma) == pytest.approx(1.0)
    f2, s2 = F.audio_features(y, "bass", S)
    assert np.array_equal(f2, feat) and np.array_equal(s2, sil)


def test_audio_features_drums_bands_and_evidence():
    pytest.importorskip("librosa")
    sr = 22050
    rng = np.random.default_rng(0)
    y = np.zeros(int(3 * sr), dtype=np.float32)
    n = int(0.05 * sr)
    for sec, freq in [(0.5, 60.0), (1.5, None)]:  # a low thud, then a noise burst (high)
        i = int(sec * sr)
        t = np.arange(n) / sr
        burst = np.sin(2 * np.pi * freq * t) if freq else rng.standard_normal(n)
        y[i : i + n] += (0.8 * burst * np.exp(-40 * t)).astype(np.float32)
    feat, sil, ev = F.audio_features_with_evidence(y, "drums", S)
    assert feat.shape[0] == 3 and ev.shape == feat.shape and not sil.any()
    low = F.onset_evidence(ev, 0.5, "drums", S.fps)
    high = F.onset_evidence(ev, 1.5, "drums", S.fps)
    assert int(np.argmax(low)) == 0 and high[2] > 0.5 and high[0] < high[2]
    assert np.linalg.norm(low) == pytest.approx(1.0)


def test_onset_evidence_edges_do_not_raise():
    ev = np.random.default_rng(1).random((72, 50))
    assert F.onset_evidence(ev, 100.0, "bass", S.fps).shape == (12,)
    assert F.onset_evidence(ev[:3], 100.0, "drums", S.fps).shape == (3,)
