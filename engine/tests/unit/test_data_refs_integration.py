"""Integration: counts on the real datasets. Prints the numbers; skips if data is absent."""

import pytest

from t2.data import slakh, tierc
from t2.data.refs import refs_summary

pytestmark = pytest.mark.integration


def test_real_reference_counts(capsys):
    s = refs_summary()
    with capsys.disabled():
        print("\nREAL REFERENCE COUNTS:", s)
    if s["slakh_tracks"] == 0:
        pytest.skip("no Slakh data under T2_DATA")
    assert slakh.default_root().is_dir()
    assert (
        s["tierc_songs_with_audio"] + s["tierc_excerpts_with_audio"] >= 1 or not tierc.audio_root()
    )
