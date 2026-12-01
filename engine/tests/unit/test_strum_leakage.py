"""R8: STRUM leakage tags on a fake source set."""

from __future__ import annotations

import json

import pytest

from t2.data import strum_leakage as sl


def _src(tmp_path):
    (tmp_path / "paper").mkdir()
    (tmp_path / "configs").mkdir()
    inv = [
        {"name": "Bayside - Blame It On Bad Luck", "artist_in_train": False},
        {"name": "Foo - Bar", "artist_in_train": True},
        {"name": "Foo - Baz", "artist_in_train": True},
    ]
    gm = {
        "songs": [
            {"song_dir": "/x/C3/Alpha - Song One", "split": "train"},
            {"song_dir": "/x/C3/Foo - Baz", "split": "val"},
            {"song_dir": "/x/C3/Beta - Song Two", "split": "test"},
            {"song_dir": "/x/C3/Foo - Bar", "split": "test"},
        ]
    }
    (tmp_path / "paper/holdout_inventory.json").write_text(json.dumps(inv))
    (tmp_path / "configs/guitar_v1_manifest.json").write_text(json.dumps(gm))
    return sl.load_strum_sources(tmp_path)


def test_tags(tmp_path):
    src = _src(tmp_path)
    t = sl.tag_song
    assert t("Alpha", "Song One", src)["tag"] == "in-strum-train"
    assert t("The Alpha", "Song One (Live)", src)["tag"] == "in-strum-train"  # normalised
    assert t("Beta", "Song Two", src)["basis"] == "guitar-manifest-test-not-in-pool"
    assert t("Bayside", "Blame It On Bad Luck", src)["tag"] == "strum-holdout"
    assert t("Foo", "Baz", src)["tag"] == "in-strum-train"  # in pool but guitar-trained
    assert t("Foo", "Bar", src)["tag"] == "strum-holdout"  # in pool, guitar test only
    r = t("Zed", "Nothing", src)
    assert r["tag"] == "unknown" and not r["artist_in_strum_train"]
    assert t("Foo", "Other", src)["artist_in_strum_train"] is True


def test_dash_in_artist_name():
    assert sl.match_key("A - B", "C") in sl.name_keys("A - B - C")


def test_roundtrip_and_loader(tmp_path):
    src = _src(tmp_path)
    rows = [
        {"id": "s/1", "artist": "Alpha", "title": "Song One"},
        {"id": "s/2", "artist": "Q", "title": "R"},
    ]
    p = sl.write_tags(sl.tag_library(rows, src), tmp_path / "o" / "t.csv")
    tags = sl.load_tags(p)
    assert tags == {"s/1": "in-strum-train", "s/2": "unknown"}
    assert sl.tag_of("missing", tags) == "unknown"


def test_loader_rejects_bad_tag(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text("id,tag\nx,maybe\n")
    with pytest.raises(ValueError):
        sl.load_tags(p)
