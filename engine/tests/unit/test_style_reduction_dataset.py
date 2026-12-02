"""S7b: reduction pairs, counts, and AC-S11 on the dataset (cap and splits, versions together)."""

from __future__ import annotations

import gzip
import json
import random

from t2.schema import Chart, DrumHit, Note, TempoChange, TempoMap, Track
from t2.style import index as sx
from t2.style import reduction_dataset as rd

TM = TempoMap(tempos=[TempoChange(time=0.0, bpm=120.0, tick=0)], resolution=192)


def fret(tick, lane=0, length=0):
    return Note(
        onset=tick / 384, offset=(tick + length) / 384, lane=lane, kind="strum",
        tick=tick, tick_end=tick + length,
    )  # fmt: skip


def chart(parts):
    """parts: {part: {difficulty: n_notes}}"""
    tracks = []
    for part, diffs in parts.items():
        for d, n in diffs.items():
            if part == "drums":
                tracks.append(
                    Track(
                        part, d, hits=[DrumHit(time=i / 2, lane=1, tick=192 * i) for i in range(n)]
                    )
                )
            else:
                tracks.append(Track(part, d, notes=[fret(192 * i, i % 5) for i in range(n)]))
    return Chart(tempo=TM, format="mid", tracks=tracks)


def test_pairs_chain_expert_to_easy():
    c = chart({"guitar": {"expert": 8, "hard": 6, "medium": 4, "easy": 2}})
    pairs = rd.pairs_from_chart(c)
    assert [(p["part"], p["src"], p["dst"]) for p in pairs] == [
        ("guitar", "expert", "hard"),
        ("guitar", "hard", "medium"),
        ("guitar", "medium", "easy"),
    ]
    assert len(pairs[0]["from"]) == 8 and len(pairs[0]["to"]) == 6
    assert pairs[0]["from"][0] == [0, 0, 0, "s"]  # tick, tick_end, lane, kind


def test_missing_or_empty_difficulty_skips_only_that_step():
    c = chart({"bass": {"expert": 5, "hard": 0, "medium": 3}, "drums": {"expert": 4, "hard": 3}})
    got = {(p["part"], p["src"], p["dst"]) for p in rd.pairs_from_chart(c)}
    assert got == {("drums", "expert", "hard")}  # bass hard is empty so both its steps drop


def test_drum_rows_and_unsupported_parts():
    c = chart({"drums": {"expert": 3, "hard": 2}, "vocals": {"expert": 3, "hard": 2}})
    pairs = rd.pairs_from_chart(c)
    assert [p["part"] for p in pairs] == ["drums"]
    assert pairs[0]["from"][1] == [192, 1, None, []]  # tick, lane, cymbal, flags


def song(i, artist, split, tier=1, key=None):
    return {
        "id": f"Songs/{artist}/{i}", "artist": artist, "title": f"t{i}", "tier": tier,
        "split": split, "song_key": key or f"{artist}|t{i}", "artist_parts": [artist],
    }  # fmt: skip


def test_build_counts_and_ac_s11(tmp_path):
    rng = random.Random(1)
    gold = []
    for i in range(60):
        a = f"artist{i % 12}"
        gold.append(song(i, a, ("train", "val", "test")[(i % 12) % 3]))
    gold.append(song(99, "other", "train", tier=2))  # tier 2 is not in the dataset
    loaded = []

    def load(s):
        loaded.append(s["id"])
        if s["id"].endswith("/7"):
            return None  # unreadable song
        return chart(
            {
                "guitar": {"expert": 9, "hard": 6, "medium": 4, "easy": 2},
                "drums": {"expert": 5, "hard": 4},
            }
        )

    res = rd.build_dataset(gold, load, tmp_path, tier=1)
    assert not any(i.endswith("/99") for i in loaded)
    assert res["counts"]["songs"] == 59 and res["counts"]["songs_failed"] == 1
    assert res["counts"]["pairs"]["guitar"] == {
        "expert>hard": 59,
        "hard>medium": 59,
        "medium>easy": 59,
    }
    assert res["counts"]["pairs"]["drums"] == {"expert>hard": 59}
    assert sum(res["counts"]["songs_per_split"].values()) == 59
    assert res["ac_s11_problems"] == []
    rows = []
    for sp in ("train", "val", "test"):
        with gzip.open(tmp_path / f"{sp}.jsonl.gz", "rt", encoding="utf-8") as f:
            rows += [json.loads(x) for x in f]
    assert len(rows) == 59 * 4
    assert all(r["alias"].startswith("S") and "title" not in r for r in rows)
    assert (tmp_path / "aliases.json").exists() and (tmp_path / "counts.json").exists()
    assert rng  # deterministic helper kept for symmetry with test_style_index


def test_ac_s11_catches_split_leak_and_cap():
    ok = [song(i, "a", "train") for i in range(10)]
    assert rd.check_dataset(ok, cap=10) == []
    assert any(
        "above" in p or ">" in p for p in rd.check_dataset([*ok, song(11, "a", "train")], cap=10)
    )
    leak = [song(1, "a", "train", key="k"), song(2, "b", "test", key="k")]
    assert any("two splits" in p for p in rd.check_dataset(leak, cap=10))
    gold = {s["id"]: s for s in ok}
    moved = [{**ok[0], "split": "test"}]
    assert any("differs from gold" in p for p in rd.check_dataset(moved, cap=10, gold=gold))


def test_check_dataset_agrees_with_s1_check_gold():
    recs = [song(i, f"a{i % 3}", "train") for i in range(9)]
    assert rd.check_dataset(recs, cap=3) == sx.check_gold(recs, 3)
