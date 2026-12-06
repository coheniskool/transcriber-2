"""R12: the whole build on a synthetic library (no real songs, no GPU, no audio decoding)."""

from __future__ import annotations

import csv

import mido
import pandas as pd
import pytest
from test_ratings import IDS, INI, FakeSig, tiers_for, write_mid

from t2.ratings import build as rb
from t2.ratings import plan, sheet


@pytest.fixture
def library(tmp_path, monkeypatch):
    lib = tmp_path / "lib"
    rows = []
    tiers = tiers_for(IDS, 7)
    kept = ["id\tgroup\tr9_code"]
    for n, sid in enumerate(IDS):
        folder = lib / f"song {n:02d}"
        folder.mkdir(parents=True)
        write_mid(folder / "notes.mid")
        (folder / "song.ini").write_text(INI.replace("Some Song", f"Title {n:02d}"), encoding="utf-8")
        (folder / "drums.ogg").write_bytes(b"fake audio %d" % n)
        (folder / "video.mp4").write_bytes(b"video")
        rows.append(
            {"id": sid, "path": str(folder), "tier": tiers[sid], "diffs_drums": "EMHX",
             "charter": "Neversoft", "icon": "ghwtdlc", "title": f"Title {n:02d}", "artist": "Band"}
        )  # fmt: skip
        kept.append(f"{sid}\t{'familiar' if n % 3 == 0 else 'c-list'}\tC{n:02d}")
    kp = tmp_path / "kept.tsv"
    kp.write_text("\n".join(kept) + "\n", encoding="utf-8")
    monkeypatch.setattr("t2.gate.audiosig.load_signal", lambda folder, inst: FakeSig())
    return pd.DataFrame(rows), kp


def src_notes(tmp_path, play_id: str) -> bytes:
    n = int(play_id.rsplit(" ", 1)[1])
    return (tmp_path / "lib" / f"song {n:02d}" / "notes.mid").read_bytes()


def test_build_end_to_end(tmp_path, library):
    index, kp = library
    root = tmp_path / "out"
    info = rb.build(index, kp, root, log=lambda s: None)
    songs = root / "r12" / "for-aaron" / "Songs"
    assert sorted(p.name for p in songs.iterdir()) == [f"R{n:02d}" for n in range(1, 21)]
    for d in songs.iterdir():
        assert sorted(f.name for f in d.iterdir()) == ["drums.ogg", "notes.mid", "song.ini"]  # no video
        ini = (d / "song.ini").read_text(encoding="utf-8")
        assert ini.count(f"name = {d.name} - Title") == 1
        assert "Neversoft" not in ini and "ghwtdlc" not in ini
    plays = list(csv.DictReader((root / "r12" / "private" / "plays.csv").open(encoding="utf-8")))
    assert len(plays) == 20 and {p["kind"] for p in plays} == {"real", "damaged", "repeat"}
    assert {p["damage"] for p in plays if p["kind"] == "damaged"} == set(plan.DAMAGE_KINDS)
    assert all(v["verified"] for v in info["damage"].values())
    split = list(csv.DictReader((root / "r12-split.csv").open(encoding="utf-8")))
    assert [r["code"] for r in split] == [p["code"] for p in plays]
    assert info["leak_check"] == "clean" and len(info["sheet_sha256"]) == 64
    sheet_txt = (root / "r12" / "for-aaron" / sheet.SHEET_NAME).read_text(encoding="utf-8-sig")
    assert "DAYTIME ONLY" in sheet_txt
    real = next(p for p in plays if p["kind"] == "real")
    assert (songs / real["code"] / "notes.mid").read_bytes() == src_notes(tmp_path, real["id"])
    for dmg in (p for p in plays if p["kind"] == "damaged"):
        assert (songs / dmg["code"] / "notes.mid").read_bytes() != src_notes(tmp_path, dmg["id"])
        assert dmg["tier"] == "1"


def test_build_is_reproducible_and_refuses_to_change_a_fixed_order(tmp_path, library):
    index, kp = library
    root = tmp_path / "out"
    a = rb.build(index, kp, root, log=lambda s: None)
    b = rb.build(index, kp, root, log=lambda s: None)
    assert a["plays_sha256"] == b["plays_sha256"] and a["sheet_sha256"] == b["sheet_sha256"]
    with pytest.raises(rb.BuildError, match="fixed order"):
        rb.build(index, kp, root, seed=99, log=lambda s: None)


def test_build_writes_the_order_before_it_reads_tiers(tmp_path, library, monkeypatch):
    index, kp = library
    root = tmp_path / "out"
    seen = {}
    real_select = plan.select

    def spy(m, tiers, *a, **k):
        seen["order_file_existed"] = (root / "r12" / "private" / "order-manifest.json").is_file()
        return real_select(m, tiers, *a, **k)

    monkeypatch.setattr(plan, "select", spy)
    rb.build(index, kp, root, log=lambda s: None)
    assert seen["order_file_existed"]


def test_dry_run_writes_nothing(tmp_path, library):
    index, kp = library
    root = tmp_path / "out"
    rb.build(index, kp, root, dry_run=True, log=lambda s: None)
    assert not root.exists()


def test_build_fails_on_a_charter_leak(tmp_path, library):
    index, kp = library
    for folder in (tmp_path / "lib").iterdir():
        mf = mido.MidiFile(str(folder / "notes.mid"))
        mf.tracks[0].insert(1, mido.MetaMessage("text", text="charted by Neversoft", time=0))
        mf.save(str(folder / "notes.mid"))
    with pytest.raises(rb.BuildError, match="blindness leak"):
        rb.build(index, kp, tmp_path / "out", log=lambda s: None)
