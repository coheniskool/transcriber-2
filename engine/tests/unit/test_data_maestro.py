"""Unit tests for the MAESTRO index and excerpt helpers (T7b). No audio decoding."""

import random

import pytest

from t2.bench.piano_stem import Note
from t2.data import maestro as mz

HEADER = "canonical_composer,canonical_title,split,year,midi_filename,audio_filename,duration\n"


def _root(tmp_path, rows):
    lines = [HEADER]
    for i, (split, has_audio) in enumerate(rows):
        a, m = f"2018/p{i}.wav", f"2018/p{i}.midi"
        lines.append(f"C,T{i},{split},2018,{m},{a},200.0\n")
        (tmp_path / "2018").mkdir(exist_ok=True)
        (tmp_path / m).write_bytes(b"")
        if has_audio:
            (tmp_path / a).write_bytes(b"")
    (tmp_path / "maestro-v3.0.0.csv").write_text("".join(lines), encoding="utf-8")
    return tmp_path


def test_index_is_test_split_with_audio_only(tmp_path):
    root = _root(tmp_path, [("test", True), ("train", True), ("validation", True), ("test", False)])
    pieces = mz.load_index(root)
    assert [p.piece_id for p in pieces] == ["2018/p0"]
    assert all(p.split == "test" for p in pieces)


@pytest.mark.parametrize("split", ["train", "validation"])
def test_train_and_validation_refused(tmp_path, split):
    with pytest.raises(ValueError, match="test split only"):
        mz.load_index(_root(tmp_path, [("test", True)]), split=split)


def test_clip_notes_clips_and_shifts():
    notes = [Note(60, 5.0, 8.0), Note(61, 9.0, 12.0), Note(62, 20.0, 21.0), Note(63, 31.0, 40.0)]
    got = mz.clip_notes(notes, 10.0, 20.0)  # window [10, 30)
    assert got == [Note(61, 0.0, 2.0), Note(62, 10.0, 11.0)]
    assert mz.count_onsets(notes, 10.0, 20.0) == 1  # only the 20 s note starts inside


def test_short_piece_skipped_and_start_in_range():
    assert mz.draw_start(random.Random(1), 69.0) is None
    rng = random.Random(2)
    starts = [mz.draw_start(rng, 200.0) for _ in range(200)]
    assert all(mz.START_MIN_S <= s <= 200.0 - mz.TAIL_S for s in starts)


def _piece(duration=200.0):
    return mz.Piece("p", "C", "T", "test", None, None, duration)


def test_excerpt_needs_enough_notes():
    dense = [Note(60 + i % 12, i * 0.1, i * 0.1 + 0.05) for i in range(2000)]
    start, notes = mz.choose_excerpt(_piece(), dense, random.Random(3))
    assert len(notes) >= mz.MIN_NOTES and mz.START_MIN_S <= start <= 130.0
    sparse = [Note(60, i * 5.0, i * 5.0 + 1) for i in range(40)]
    assert mz.choose_excerpt(_piece(), sparse, random.Random(3)) is None
    assert mz.choose_excerpt(_piece(60.0), dense, random.Random(3)) is None


def test_excerpt_draw_is_reproducible():
    dense = [Note(60 + i % 12, i * 0.1, i * 0.1 + 0.05) for i in range(2000)]
    a = mz.choose_excerpt(_piece(), dense, random.Random("20261110:p"))
    b = mz.choose_excerpt(_piece(), dense, random.Random("20261110:p"))
    assert a == b
