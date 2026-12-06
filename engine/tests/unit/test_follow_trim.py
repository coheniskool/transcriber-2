"""R18c: the silence-aware start of the follow aligner (synthetic, fast)."""

from __future__ import annotations

import numpy as np
from test_follow_merge_api import SR, _world
from test_follow_null import _follow

from t2.overrides.follow.events import TabEvent
from t2.overrides.follow.features import audible_window, tab_lead_in
from t2.overrides.follow.settings import FollowSettings

S = FollowSettings()


def _tone(before_s, tone_s, after_s):
    t = np.arange(int(tone_s * SR)) / SR
    return np.concatenate(
        [
            np.zeros(int(before_s * SR)),
            0.5 * np.sin(2 * np.pi * 220 * t),
            np.zeros(int(after_s * SR)),
        ]
    ).astype(np.float32)


def test_audible_window_cuts_long_silences_and_keeps_a_margin():
    a, b = audible_window(_tone(30, 5, 20), S)
    assert abs(a / S.fps - 28.0) < 0.1  # 30 s silence, 2 s margin kept
    assert abs(b / S.fps - 37.0) < 0.1  # tone ends at 35 s, 2 s margin kept


def test_audible_window_keeps_short_silences_whole():
    a, b = audible_window(_tone(4, 5, 4), S)
    assert a == 0 and b >= int(8.9 * S.fps)  # both gaps are under silence_min_s


def test_audible_window_off_and_all_silent_return_everything():
    a, b = audible_window(np.zeros(SR * 40, dtype=np.float32), S)
    assert a == 0 and b > 0
    assert audible_window(_tone(30, 5, 0), FollowSettings(trim_silence=False))[0] == 0


def test_tab_lead_in():
    def ev(t):
        return TabEvent(0, t, t + 0.1)

    assert tab_lead_in([ev(30.0), ev(31.0)], S) == 28.0
    assert tab_lead_in([ev(5.0)], S) == 0.0
    assert tab_lead_in([], S) == 0.0
    assert tab_lead_in([ev(30.0)], FollowSettings(trim_silence=False)) == 0.0


def test_long_silent_lead_in_is_followed_and_emits_audio_times(tmp_path):
    """A 200 s silent lead-in on the tab and 205 s on the stem (the Stairway case): the follow accepts
    with the trim, and the emitted hits sit on the original audio timeline. Without the trim the open-ended
    DTW drifts through the silence and the part is lost (measured when this test was written)."""
    score, lanes, audio = _world(1)
    w = (score + 200.0, lanes, audio + 205.0)
    (tmp_path / "on").mkdir()
    (tmp_path / "off").mkdir()
    rep = _follow(tmp_path / "on", w, w)
    assert rep.applied, rep.reason
    assert rep.align["kappa"] >= 0.5
    assert not _follow(tmp_path / "off", w, w, settings=FollowSettings(trim_silence=False)).applied
