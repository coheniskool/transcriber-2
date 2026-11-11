"""Unit tests for the T14 inputs (stems folder, YouTube) and failure isolation (F2.1, AC7)."""

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from test_run_pipeline import FakeSeparation, lines

from t2 import pipeline
from t2.ingest import InputError, resolve_input, stems_folder, youtube
from t2.jobs import Stage, run_stages
from t2.schema import io
from t2.util.errors import StageError

SR = 44100


def tone(path: Path, seed: int, *, channels: int = 2, sr: int = SR, seconds: float = 1.0) -> None:
    rng = np.random.default_rng(seed)
    data = (rng.standard_normal((int(sr * seconds), channels)) * 0.1).astype("float32")
    sf.write(str(path), data, sr)


def make_folder(root: Path, names: list[str]) -> Path:
    folder = root / "Artist - Title"
    folder.mkdir()
    for i, n in enumerate(names):
        tone(folder / n, i + 1, channels=1 if n.startswith("drums_1") else 2)
    return folder


def load_analysis(out: Path) -> dict:
    data = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    assert io.validate(data) == []
    return data


def run_folder(folder, out, monkeypatch, fake):
    monkeypatch.setattr(pipeline.runner, "separate_file", fake)
    return pipeline.run_song(folder, out)


# -- name matching -------------------------------------------------------------------------------


def test_scan_clone_hero_names(tmp_path):
    folder = make_folder(
        tmp_path,
        ["drums_1.wav", "drums_2.wav", "drums_3.wav", "guitar.wav", "rhythm.wav", "song.wav"]
        + ["vocals.wav", "keys.wav", "preview.wav", "crowd.wav"],
    )
    supplied, mix, extras = stems_folder.scan(folder)
    assert sorted(supplied) == ["bass", "drums", "guitar", "keys", "vocals"]
    assert [p.name for p in supplied["drums"].files] == [
        "drums_1.wav",
        "drums_2.wav",
        "drums_3.wav",
    ]
    assert supplied["bass"].via == "rhythm->bass"  # no bass file: rhythm is the bass
    assert mix is None  # song.* is a backing track in CH folders, not a full mix
    assert [p.name for p in extras] == ["song.wav"]  # preview and crowd are ignored


def test_scan_rhythm_is_extra_when_bass_exists_and_mix_is_recognised(tmp_path):
    folder = make_folder(tmp_path, ["bass.flac", "bass.ogg", "rhythm.wav", "Mix.wav", "Drums.wav"])
    supplied, mix, extras = stems_folder.scan(folder)
    assert supplied["bass"].via == ""
    assert [p.name for p in supplied["bass"].files] == [
        "bass.ogg"
    ]  # .ogg precedes .flac in AUDIO_EXTS
    assert mix is not None and mix.name == "Mix.wav"
    assert [p.name for p in extras] == ["rhythm.wav"]


def test_folder_without_stems_is_an_input_error(tmp_path):
    folder = make_folder(tmp_path, ["song.wav"])
    with pytest.raises(InputError):
        resolve_input(folder, tmp_path / "out")


# -- stems folder, end to end --------------------------------------------------------------------


def test_stems_folder_supplies_stems_and_separates_the_rest(tmp_path, monkeypatch, capsys):
    folder = make_folder(
        tmp_path, ["drums_1.wav", "drums_2.wav", "bass.wav", "guitar.wav", "vocals.wav", "song.wav"]
    )
    (folder / "song.ini").write_text("[song]\nname = Title\nartist = Artist\n", encoding="utf-8")
    fake = FakeSeparation(tmp_path / "fake")
    out = tmp_path / "out"
    assert run_folder(folder, out, monkeypatch, fake) == 0
    assert fake.calls == ["htdemucs"]  # only keys is left to separate
    data = load_analysis(out)
    assert data["source"]["kind"] == "stems"
    assert data["source"]["title"] == "Title" and data["source"]["artist"] == "Artist"
    for name in ("drums", "bass", "guitar", "vocals"):
        s = data["stems"][name]
        assert s["status"] == "ok" and s["by"]["source"] == "input"
        assert s["value"]["model"] is None
        assert (out / s["value"]["path"]).is_file()
    assert data["stems"]["drums"]["by"]["settings"]["files"] == ["drums_1.wav", "drums_2.wav"]
    assert data["stems"]["keys"]["by"]["source"] == "detector"
    assert data["stems"]["keys"]["value"]["model"] == "htdemucs"
    done = next(x for x in lines(capsys) if x["type"] == "done" and x.get("command") == "run")
    assert done["status"] == "complete"
    assert done["stages"][0]["stage"] == "input.stems"  # the mix step is timed too
    assert {s["stage"] for s in data["run"]["stages"]} >= {"input.stems", "ingest"}


def test_stems_folder_rerun_is_all_cache_hits(tmp_path, monkeypatch, capsys):
    folder = make_folder(
        tmp_path, ["drums.wav", "bass.wav", "guitar.wav", "vocals.wav", "keys.wav"]
    )
    fake = FakeSeparation(tmp_path / "fake")
    out = tmp_path / "out"
    assert run_folder(folder, out, monkeypatch, fake) == 0
    assert fake.calls == []  # every stem supplied: no separation at all
    first_hash = load_analysis(out)["source"]["audio_sha256"]
    assert run_folder(folder, out, monkeypatch, fake) == 0
    data = load_analysis(out)
    assert data["source"]["audio_sha256"] == first_hash
    assert all(s["hit"] for s in data["run"]["stages"])


def test_partly_supplied_stage_still_gives_supplied_stem_when_model_fails(
    tmp_path, monkeypatch, capsys
):
    folder = make_folder(tmp_path, ["drums.wav", "guitar.wav", "vocals.wav"])
    fake = FakeSeparation(tmp_path / "fake", fail=("htdemucs_ft",))
    out = tmp_path / "out"
    assert run_folder(folder, out, monkeypatch, fake) == 0
    data = load_analysis(out)
    assert (
        data["stems"]["drums"]["status"] == "ok"
        and data["stems"]["drums"]["by"]["source"] == "input"
    )
    assert data["stems"]["bass"]["status"] == "failed" and data["stems"]["bass"]["error"]
    assert data["stems"]["keys"]["status"] == "ok"  # the other models were unaffected


def test_corrupt_supplied_stem_fails_alone(tmp_path, monkeypatch):
    folder = make_folder(
        tmp_path, ["drums.wav", "bass.wav", "guitar.wav", "vocals.wav", "keys.wav"]
    )
    (folder / "bass.wav").write_bytes(b"not audio at all")
    fake = FakeSeparation(tmp_path / "fake")
    out = tmp_path / "out"
    assert run_folder(folder, out, monkeypatch, fake) == 0  # the mix is built from what decodes
    data = load_analysis(out)
    assert data["stems"]["bass"]["status"] == "failed" and data["stems"]["bass"]["error"]
    assert all(data["stems"][n]["status"] == "ok" for n in ("drums", "guitar", "keys", "vocals"))
    assert fake.calls == []  # every stem was supplied, so nothing is separated


def test_unreadable_supplied_stem_with_a_full_mix_fails_only_that_stem(tmp_path, monkeypatch):
    folder = make_folder(tmp_path, ["mix.wav", "drums.wav", "bass.wav", "guitar.wav", "vocals.wav"])
    (folder / "keys.wav").write_bytes(b"not audio at all")
    fake = FakeSeparation(tmp_path / "fake", fail=("htdemucs",))
    out = tmp_path / "out"
    assert run_folder(folder, out, monkeypatch, fake) == 0
    data = load_analysis(out)
    assert data["stems"]["keys"]["status"] == "failed"
    assert all(data["stems"][n]["status"] == "ok" for n in ("drums", "bass", "guitar", "vocals"))


# -- failure isolation (AC7) ---------------------------------------------------------------------


@pytest.mark.parametrize("exc", [StageError("b", "boom", remedy="fix it"), RuntimeError("boom")])
def test_failing_stage_is_recorded_and_others_finish(tmp_path, exc):
    audio = tmp_path / "a.wav"
    tone(audio, 1)
    ran: list[str] = []

    def ok(name):
        def run(ctx, inputs):
            ran.append(name)
            return {"n": name}

        return run

    def bad(ctx, inputs):
        raise exc

    stages = [
        Stage("a", "1", ok("a")),
        Stage("b", "1", bad, deps=("a",)),
        Stage("c", "1", ok("c"), deps=("b",)),  # depends on the failure: skipped
        Stage("d", "1", ok("d"), deps=("a",)),  # independent of it: runs
    ]
    rec = run_stages(stages, audio, tmp_path / "cache", emit_done=False)
    status = {r.stage: r.status for r in rec.stages}
    assert status == {"a": "ok", "b": "failed", "c": "skipped", "d": "ok"}
    assert ran == ["a", "d"]
    failed = rec.get("b")
    assert "boom" in failed.error and failed.remedy
    assert not (tmp_path / "cache" / "b" / failed.key).exists()  # failures are never cached


def test_injected_model_failure_leaves_other_outputs_intact(tmp_path, monkeypatch):
    audio = tmp_path / "in.wav"
    tone(audio, 3, seconds=2)
    fake = FakeSeparation(tmp_path / "fake", fail=("htdemucs_6s", "melband_roformer"))
    monkeypatch.setattr(pipeline.runner, "separate_file", fake)
    out = tmp_path / "out"
    assert pipeline.run_song(audio, out) == 0
    data = load_analysis(out)
    assert {n: s["status"] for n, s in data["stems"].items()} == {
        "drums": "ok",
        "bass": "ok",
        "guitar": "failed",
        "keys": "ok",
        "vocals": "failed",
    }
    assert (out / "stems" / "drums.flac").is_file() and not (out / "stems" / "guitar.flac").exists()
    stages = {s["stage"]: s for s in data["run"]["stages"]}
    assert (
        stages["separate.htdemucs_6s"]["status"] == "failed"
        and stages["separate.htdemucs_6s"]["remedy"]
    )


# -- YouTube -------------------------------------------------------------------------------------

URL = "https://www.youtube.com/watch?v=abc123"


@pytest.fixture
def fake_youtube(tmp_path, monkeypatch):
    monkeypatch.setenv("T2_DATA", str(tmp_path / "data"))
    calls = {"meta": 0, "download": 0}

    def metadata(url):
        calls["meta"] += 1
        return {"id": "abc123", "title": "A Song", "uploader": "Some Channel", "duration": 2.0}

    def download(url, folder):
        calls["download"] += 1
        folder.mkdir(parents=True, exist_ok=True)
        tone(folder / youtube.AUDIO_FILE.replace(".flac", ".wav"), 5, seconds=2)
        (folder / youtube.AUDIO_FILE.replace(".flac", ".wav")).replace(folder / youtube.AUDIO_FILE)
        return folder / youtube.AUDIO_FILE

    monkeypatch.setattr(youtube, "metadata", metadata)
    monkeypatch.setattr(youtube, "download", download)
    return calls


def test_youtube_run_records_url_title_uploader_and_caches(tmp_path, monkeypatch, fake_youtube):
    fake = FakeSeparation(tmp_path / "fake")
    monkeypatch.setattr(pipeline.runner, "separate_file", fake)
    out = tmp_path / "out"
    assert pipeline.run_song(URL, out) == 0
    data = load_analysis(out)
    src = data["source"]
    assert (src["kind"], src["uri"], src["title"], src["artist"]) == (
        "youtube",
        URL,
        "A Song",
        "Some Channel",
    )
    assert data["run"]["stages"][0]["stage"] == "input.youtube"
    assert data["run"]["stages"][0]["hit"] is False
    assert pipeline.run_song(URL, out) == 0  # second run: audio comes from the cache
    assert fake_youtube == {"meta": 2, "download": 1}
    assert load_analysis(out)["run"]["stages"][0]["hit"] is True


def test_youtube_download_failure_is_an_error_line_with_remedy(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("T2_DATA", str(tmp_path / "data"))

    def boom(url):
        raise InputError("yt-dlp metadata failed: Sign in to confirm you're not a bot", remedy="x")

    monkeypatch.setattr(youtube, "metadata", boom)
    assert pipeline.run_song(URL, tmp_path / "out") == 1
    err = next(x for x in lines(capsys) if x["type"] == "error")
    assert "not a bot" in err["message"] and err["remedy"] == "x"


def test_non_youtube_url_is_refused(tmp_path):
    with pytest.raises(InputError):
        resolve_input("https://example.com/song.mp3", tmp_path)
