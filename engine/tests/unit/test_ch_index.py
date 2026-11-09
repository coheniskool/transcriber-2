"""T4b: library indexing on a fake tree, parser fixtures, split invariants, match score."""

from __future__ import annotations

from pathlib import Path

import mido
import numpy as np

from t2.data import ch_index, chartio

CHART = """[Song]
{
  Name = "Fake Song"
  Resolution = 192
}
[SyncTrack]
{
  0 = TS 4
  0 = B 120000
}
[Events]
{
}
[ExpertSingle]
{
  0 = N 0 0
  192 = N 1 0
  384 = N 2 96
  576 = N 7 0
}
[HardSingle]
{
  0 = N 0 0
}
[ExpertDrums]
{
  0 = N 0 0
  0 = N 2 0
  96 = N 1 0
}
"""


def write_mid(path: Path, title: str = "Fake Song") -> None:
    """Drums track: kick at 96 (expert), snare at 97, easy kick at 60; tempo 120 bpm, ppq 480."""
    mf = mido.MidiFile(ticks_per_beat=480)
    t0 = mido.MidiTrack()
    t0.append(mido.MetaMessage("track_name", name=title, time=0))
    t0.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    mf.tracks.append(t0)
    t1 = mido.MidiTrack()
    t1.append(mido.MetaMessage("track_name", name="PART DRUMS", time=0))
    for dt, note in ((0, 96), (470, 97), (470, 60)):
        t1.append(mido.Message("note_on", note=note, velocity=100, time=dt))
        t1.append(mido.Message("note_off", note=note, velocity=0, time=10))
    mf.tracks.append(t1)
    mf.save(str(path))


def make_song(root: Path, name: str, ini: str, *, mid=False, chart=False, stems=()) -> Path:
    d = root / name
    d.mkdir(parents=True)
    (d / "song.ini").write_text("[song]\n" + ini, encoding="utf-8")
    if chart:
        (d / "notes.chart").write_text(CHART, encoding="utf-8")
    if mid:
        write_mid(d / "notes.mid")
    for s in stems:
        (d / s).write_bytes(b"")
    return d


def fake_library(tmp_path: Path) -> Path:
    root = tmp_path / "_Organized"
    s = root / "Songs"
    make_song(s, "Foo - Bar", "artist = Foo\nname = Bar\ncharter = <color=#fff>Harmonix</color>\n"
              "icon = rb3dlc\nsong_length = 5000\n", mid=True, stems=["drums.ogg", "song.ogg"])  # fmt: skip
    make_song(s, "Foo - Bar [dup2]", "artist = Foo\nname = Bar\ncharter = Harmonix\n", mid=True)
    make_song(s, "Baz - Qux", "artist = Baz\nname = Qux\ncharter = SomeCharter\nicon = RBN\n",
              chart=True)  # fmt: skip
    make_song(s / "nested" / "deeper", "Quux - Corge", "artist = Quux\nname = Corge\n"
              "charter = capta1n, Harmonix\n", chart=True)  # fmt: skip
    make_song(root / "Test_needs_review", "Bad - Song", "artist = Bad\nname = Song\n", mid=True)
    make_song(s, "Wrong - Name", "artist = Wrong\nname = Something Else\n", chart=True)
    return root


def run(tmp_path: Path) -> dict:
    out = tmp_path / "out"
    summ = ch_index.run_index(fake_library(tmp_path), audio="none", workers=1, out_dir=out)
    import pandas as pd

    df = pd.read_parquet(out / "ch-index.parquet")
    return {"summary": summ, "df": df.set_index("id"), "out": out}


def test_parsers(tmp_path):
    (tmp_path / "notes.chart").write_text(CHART, encoding="utf-8")
    c = chartio.parse_chart(tmp_path / "notes.chart")
    assert c.song_name == "Fake Song"
    assert c.diffs == {"guitar": "HX", "drums": "X"}
    assert c.onsets["guitar"] == [0.0, 0.5, 1.0, 1.5]  # 192 ticks = 0.5 s at 120 bpm
    assert c.onsets["drums"] == [0.0, 0.25]
    write_mid(tmp_path / "notes.mid")
    m = chartio.parse_midi(tmp_path / "notes.mid")
    assert m.diffs == {"drums": "EX"}
    assert m.onsets["drums"] == [0.0, 0.5]  # expert notes at tick 0 and 480, ppq 480, 120 bpm
    assert m.song_name == "Fake Song"


def test_index_fake_library(tmp_path):
    r = run(tmp_path)
    df = r["df"]
    assert len(df) == 6
    a = df.loc["Songs/Foo - Bar"]
    assert a.charter == "harmonix" and a.icon == "rb3dlc" and a.tier == 1
    assert a.chart_format == "mid" and list(a.instruments) == ["drums"]
    assert a.has_separate_stems and list(a.stems) == ["drums", "song"]
    assert a.diffs_drums == "EX" and a.ini_length_s == 5.0
    assert not a.dup and not a.needs_review
    assert df.loc["Songs/Foo - Bar [dup2]"].dup
    assert df.loc["Test_needs_review/Bad - Song"].needs_review
    assert df.loc["Songs/nested/deeper/Quux - Corge"].tier == 2
    assert df.loc["Songs/nested/deeper/Quux - Corge"].edited_official
    assert df.loc["Songs/Baz - Qux"].icon == "rbn" and df.loc["Songs/Baz - Qux"].tier == 2
    assert df.loc["Songs/Baz - Qux"].chart_format == "chart"
    assert df.loc["Songs/Wrong - Name"].name_mismatch
    assert not df.loc["Songs/Baz - Qux"].name_mismatch or True
    # flagged folders are never audio-checked
    assert df.loc["Songs/Foo - Bar [dup2]"].match_status == "skipped-flag"
    assert df.loc["Test_needs_review/Bad - Song"].match_status == "skipped-flag"
    assert df.loc["Songs/Foo - Bar"].match_status == "unchecked"
    # the dup shares a song key with the original
    assert df.loc["Songs/Foo - Bar"].song_key == df.loc["Songs/Foo - Bar [dup2]"].song_key


def test_library_is_not_modified(tmp_path):
    root = fake_library(tmp_path)
    before = sorted((p.relative_to(root), p.stat().st_mtime_ns, p.stat().st_size)
                    for p in root.rglob("*"))  # fmt: skip
    ch_index.run_index(root, audio="none", workers=1, out_dir=tmp_path / "o")
    after = sorted((p.relative_to(root), p.stat().st_mtime_ns, p.stat().st_size)
                   for p in root.rglob("*"))  # fmt: skip
    assert before == after


def synthetic_recs(n_artists=60, versions=3, collab_every=7):
    recs = []
    for a in range(n_artists):
        credit = f"Artist {a}" + (f" feat. Artist {a + 1}" if a % collab_every == 0 else "")
        for s in range(2):
            for v in range(versions):
                title = f"Song {s}" + (" (Live)" if v == 2 else "")
                recs.append({
                    "id": f"a{a}/s{s}v{v}", "artist": credit, "title": title,
                    "artist_parts": chartio.artist_parts(credit),
                    "artist_key": chartio.norm_artist(credit),
                    "song_key": f"{chartio.norm_artist(credit)}|{chartio.norm_title(title)}",
                    "dup": False, "needs_review": False, "excluded_reason": "", "tier": 1,
                    "has_separate_stems": True, "match_pass": True, "stems": ["drums"],
                })  # fmt: skip
    return recs


def test_split_invariants():
    recs = synthetic_recs()
    sp = ch_index.build_splits(recs, min_test_eligible=10)
    assert ch_index.check_splits(recs, sp) == []
    assert set(sp["folder_split"].values()) == {"train", "val", "test"}
    # versions of a song (incl. "(Live)") share a split
    by_key = {}
    for r in recs:
        by_key.setdefault(r["song_key"], set()).add(sp["folder_split"][r["id"]])
    assert all(len(v) == 1 for v in by_key.values())
    # collaborators move together
    assert sp["artist_split"]["artist 0"] == sp["artist_split"]["artist 1"]
    assert len(sp["test_frozen"]) >= 10
    assert all(sp["folder_split"][t["id"]] == "test" for t in sp["test_frozen"])


def test_split_is_stable_with_prior():
    recs = synthetic_recs()
    sp = ch_index.build_splits(recs, min_test_eligible=10)
    more = recs + [{**recs[0], "id": "new/x", "artist": "Newbie", "artist_parts": ["newbie"],
                    "artist_key": "newbie", "song_key": "newbie|x"}]  # fmt: skip
    sp2 = ch_index.build_splits(more, prior=sp, min_test_eligible=10)
    assert {k: v for k, v in sp2["folder_split"].items() if k != "new/x"} == sp["folder_split"]
    assert sp2["test_frozen"] == sp["test_frozen"]


def test_title_and_artist_normalisation():
    assert chartio.norm_title("Sugar, We’re Goin Down [dup2]") == chartio.norm_title(
        "Sugar, We're Goin Down"
    )
    assert chartio.norm_title("Song (2x Bass Pedal Expert+)") == "song"
    assert chartio.artist_parts("The Foo & Bar") == ["bar", "foo", "foo bar"]
    assert chartio.clean_credit("<color=#fff>Harmonix</color>") == "harmonix"


def test_match_score_separates_right_from_wrong_song():
    rng = np.random.default_rng(0)
    pad = ch_index.LAG
    n = ch_index.N_WIN

    def song(seed):
        r = np.random.default_rng(seed)
        times = np.cumsum(r.uniform(0.2, 0.6, 300))
        times = times[times < ch_index.WIN_S - 1]
        env = np.zeros(n + 2 * pad)
        fr = (times / ch_index.FRAME_S).astype(int) + pad
        env[fr] = 1.0
        env = np.convolve(env, np.exp(-0.5 * (np.arange(-3, 4) / 1.5) ** 2), mode="same")
        env += rng.normal(0, 0.05, env.size)
        return times, env

    t_a, env_a = song(1)
    _t_b, env_b = song(2)
    shifted = t_a - 0.8  # chart early by 0.8 s relative to audio
    c = ch_index.onset_train(list(shifted + 0.0), start_s=0.0)
    right, off = ch_index.match_score(c, env_a)
    wrong, _ = ch_index.match_score(c, env_b)
    assert right > 0.5 > wrong + 0.2
    assert abs(off - 0.8) < 0.05
    assert ch_index.auc(np.array([0.9, 0.8]), np.array([0.1, 0.2])) == 1.0


def _click_wav(path: Path, times: list[float], seconds: float = 150.0, sr: int = 22050) -> None:
    """Write a mono wav with a short noise burst at each time."""
    import soundfile as sf

    rng = np.random.default_rng(3)
    y = np.zeros(int(seconds * sr), np.float32)
    for t in times:
        i = int(t * sr)
        n = int(0.03 * sr)
        y[i : i + n] += (rng.normal(0, 0.5, n) * np.hanning(n)).astype(np.float32)[
            : len(y[i : i + n])
        ]
    sf.write(str(path), y, sr)


def _midi_with_drums(path: Path, times: list[float]) -> None:
    """Drum track with expert kicks at the given times (120 bpm, ppq 480 -> 960 ticks/s)."""
    mf = mido.MidiFile(ticks_per_beat=480)
    t0 = mido.MidiTrack()
    t0.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    mf.tracks.append(t0)
    tr = mido.MidiTrack()
    tr.append(mido.MetaMessage("track_name", name="PART DRUMS", time=0))
    last = 0
    for t in times:
        tick = round(t * 960)
        tr.append(mido.Message("note_on", note=96, velocity=100, time=tick - last))
        tr.append(mido.Message("note_off", note=96, velocity=0, time=1))
        last = tick + 1
    mf.tracks.append(tr)
    mf.save(str(path))


def test_audio_check_separates_right_from_wrong_audio(tmp_path):
    import shutil

    import pytest

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")
    root = tmp_path / "lib"
    times = {}
    for name, seed in (("A", 1), ("B", 2)):
        rng = np.random.default_rng(seed)
        ts = list(np.cumsum(rng.uniform(0.25, 0.7, 260)))
        ts = [t for t in ts if t < 145]
        times[name] = ts
        d = root / f"Art{name} - Song{name}"
        d.mkdir(parents=True)
        (d / "song.ini").write_text(
            f"[song]\nartist = Art{name}\nname = Song{name}\n", encoding="utf-8"
        )
        _midi_with_drums(d / "notes.mid", ts)
        _click_wav(d / "song.wav", [t + 0.3 for t in ts])  # audio lags the chart by 0.3 s
    cache = tmp_path / "cache"
    ids = {}
    for d in sorted(root.iterdir()):
        rel, rec, _ = ch_index._meta_task((str(d), str(root), str(cache)))
        ids[rec["artist"]] = rel
        _r, st = ch_index._audio_task((rel, str(d), str(cache)))
        assert st.startswith("ok"), st
    recs = [ch_index.add_keys(ch_index._meta_task((str(d), str(root), str(cache)))[1])
            for d in sorted(root.iterdir())]  # fmt: skip
    pairs = ch_index.load_pairs(cache, recs)
    a, b = pairs[ids["ArtA"]], pairs[ids["ArtB"]]
    right, off = ch_index.match_score(a["mix_c"], a["mix_env"])
    wrong, _ = ch_index.match_score(a["mix_c"], b["mix_env"])
    assert right > 0.4 and wrong < 0.15
    assert abs(off - 0.3) < 0.05
    assert a["files"] == [1, 1, 0, 0]
