"""Unit tests for backing selection (T7b): no keys, reuse cap, seeded draws. No audio."""

import random
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from t2.data import backing as bk


def _row(tmp_path, name, stems, instruments=("guitar",), notes_keys=0, duration=240.0):
    folder = tmp_path / name
    folder.mkdir()
    for s in stems:
        (folder / f"{s}.ogg").write_bytes(b"")
    return {
        "id": f"Songs/{name}",
        "path": str(folder),
        "has_separate_stems": True,
        "excluded_reason": "",
        "dup": False,
        "stems": np.array(stems),
        "instruments": np.array(instruments),
        "notes_keys": notes_keys,
        "duration_s": duration,
    }


def test_eligible_songs_never_contain_keys(tmp_path):
    rows = [
        _row(tmp_path, "ok", ["drums", "guitar", "song"]),
        _row(tmp_path, "keys_stem", ["drums", "keys", "song"]),
        _row(
            tmp_path, "keys_chart", ["drums", "guitar", "song"], instruments=("guitar", "pro_keys")
        ),
        _row(tmp_path, "keys_notes", ["drums", "guitar", "song"], notes_keys=12),
        _row(tmp_path, "short", ["drums", "guitar", "song"], duration=100.0),
        _row(tmp_path, "crowd_only", ["crowd"]),
    ]
    p = tmp_path / "idx.parquet"
    pd.DataFrame(rows).to_parquet(p)
    songs = bk.eligible_songs(p)
    assert [s.song_id for s in songs] == ["Songs/ok"]
    assert "keys" not in songs[0].stem_files and "crowd" not in songs[0].stem_files


def _songs(n):
    return [bk.BackingSong(f"s{i}", f"/x/{i}", 240.0, {"song": ["song.ogg"]}) for i in range(n)]


def test_reuse_cap_and_ban_respected():
    songs, uses, rng = _songs(3), Counter(), random.Random(0)
    for _ in range(3 * bk.MAX_USES):
        song, start = bk.draw_backing(songs, rng, uses)
        uses[song.song_id] += 1
        assert 10.0 <= start <= 240.0 - 70.0
    assert max(uses.values()) == bk.MAX_USES
    with pytest.raises(RuntimeError):
        bk.draw_backing(songs, rng, uses)
    with pytest.raises(RuntimeError):
        bk.draw_backing(songs, rng, Counter(), banned={"s0", "s1", "s2"})


def test_draw_is_seeded():
    songs = _songs(20)
    a = [bk.draw_backing(songs, random.Random(7), Counter())[0].song_id for _ in range(1)]
    b = [bk.draw_backing(songs, random.Random(7), Counter())[0].song_id for _ in range(1)]
    assert a == b


def test_silence_is_not_audible():
    assert not bk.is_audible(np.zeros((2, 1000), np.float32))
    assert bk.is_audible(np.full((2, 1000), 0.1, np.float32))
