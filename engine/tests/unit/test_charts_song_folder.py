"""T17c: song.ini and stem export. Synthetic short audio; needs ffmpeg."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from t2 import cli
from t2.charts.song_folder import CH_STEMS, song_ini_fields, write_song_folder
from t2.data.chartio import find_stems, parse_song_ini
from t2.schema import io
from t2.schema.analysis import (
    AnalysisFile,
    Detected,
    Provenance,
    RunInfo,
    SongAnalysis,
    Source,
    StemAudio,
)
from t2.util.errors import StageError

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not on PATH")
from t2.schema.events import Chart, TempoMap, Track

SR = 44100
SECONDS = 1.5


def tone(path: Path, hz: float = 220.0, seconds: float = SECONDS) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(round(SR * seconds)) / SR
    wave = 0.2 * np.sin(2 * np.pi * hz * t)
    sf.write(str(path), np.stack([wave, wave], axis=1), SR)
    return path


def make_run(
    root: Path, *, failed: tuple[str, ...] = (), uri: str = "song.flac", kind: str = "file"
) -> Path:
    """A `t2 run` output folder: source.flac, stems/*.flac, analysis.json."""
    tone(root / "source.flac")
    pending = Detected(by=Provenance(detector="x"))
    song = SongAnalysis(*(pending for _ in range(6)))
    stems = {}
    for i, name in enumerate(CH_STEMS):
        by = Provenance(detector="separation.fake")
        if name in failed:
            stems[name] = Detected(by=by, status="failed", error="boom")
            continue
        tone(root / "stems" / f"{name}.flac", 200.0 + 50 * i)
        model = None if kind == "stems" else "fake"
        value = StemAudio(f"stems/{name}.flac", model, model and name, SR, 2, SECONDS)
        stems[name] = Detected(by=by, status="ok", value=value)
    source = Source(
        kind, uri, "0" * 64, SECONDS, SR, 2, "source.flac", "A  Title\nHere", "An Artist", "LP"
    )
    run = RunInfo("test", "2026-01-01T00:00:00+00:00", "cpu", 0.0)
    io.dump(AnalysisFile(source=source, song=song, run=run, stems=stems), root / "analysis.json")
    return root


def audio_files(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.glob("*.ogg"))


def test_song_ini_fields() -> None:
    f = song_ini_fields(name="N", song_length_s=1.2345, hopo_frequency=170, eighthnote_hopo=False)
    assert f["artist"] == "Unknown Artist"
    assert f["song_length"] == "1234"
    assert f["delay"] == "0"
    assert f["hopo_frequency"] == "170"
    assert f["eighthnote_hopo"] == "False"
    assert "album" not in f
    assert "hopo_frequency" not in song_ini_fields(name="N")


def test_full_export(tmp_path: Path) -> None:
    out = make_run(tmp_path / "run")
    r = write_song_folder(out, tmp_path / "ch", delay_ms=-20, extra={"pro_drums": True})
    assert audio_files(r.folder) == sorted(f"{n}.ogg" for n in CH_STEMS)
    assert sorted(find_stems(r.folder)) == sorted(CH_STEMS)
    for a in r.audio:
        assert sf.info(str(r.folder / a.name)).format == "OGG"
        assert sf.info(str(r.folder / a.name)).duration == pytest.approx(SECONDS, abs=0.02)
    ini = parse_song_ini(r.folder / "song.ini")
    assert ini["name"] == "A Title Here"
    assert (ini["artist"], ini["album"]) == ("An Artist", "LP")
    assert (ini["delay"], ini["song_length"], ini["pro_drums"]) == ("-20", "1500", "True")
    assert r.album_art is None


def test_failed_stem_writes_only_the_mix_and_removes_earlier_stems(tmp_path: Path) -> None:
    write_song_folder(make_run(tmp_path / "a"), tmp_path / "ch")
    r = write_song_folder(make_run(tmp_path / "b", failed=("keys",)), tmp_path / "ch")
    assert audio_files(r.folder) == ["song.ogg"]
    assert "keys" in r.notes[0]


def test_stems_input_keeps_backing_and_art(tmp_path: Path) -> None:
    given = tmp_path / "given"
    tone(given / "guitar.ogg")
    # 3 s: ffmpeg does not end-trim a single-page Ogg, so a shorter input reads too long
    tone(given / "song.ogg", 330.0, seconds=3.0)
    (given / "album.jpg").write_bytes(b"jpg")
    (given / "song.ini").write_text(
        "[song]\ngenre = Rock\nyear = 1988\ncharter = Someone\ndelay = 500\n", encoding="utf-8"
    )
    out = make_run(tmp_path / "run", uri=str(given), kind="stems")
    r = write_song_folder(out, tmp_path / "ch")
    assert "song.ogg" in audio_files(r.folder)
    assert r.album_art == "album.jpg"
    ini = parse_song_ini(r.folder / "song.ini")
    assert (ini["genre"], ini["year"], ini["delay"]) == ("Rock", "1988", "0")
    assert ini["charter"] != "Someone"


def test_embedded_cover(tmp_path: Path) -> None:
    out = make_run(tmp_path / "run")
    pic = tmp_path / "c.png"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=red:s=16x16",
            "-frames:v",
            "1",
            str(pic),
        ],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(tmp_path / "run" / "stems" / "bass.flac"),
            "-i",
            str(pic),
            "-map",
            "0:a",
            "-map",
            "1:v",
            "-c:a",
            "flac",
            "-c:v",
            "png",
            "-disposition:v",
            "attached_pic",
            str(out / "source.flac"),
        ],
        check=True,
    )
    assert write_song_folder(out, tmp_path / "ch").album_art == "album.png"


def test_refuses_input_folder_and_foreign_song(tmp_path: Path) -> None:
    given = tmp_path / "given"
    tone(given / "guitar.ogg")
    out = make_run(tmp_path / "run", uri=str(given), kind="stems")
    with pytest.raises(StageError, match="input folder"):
        write_song_folder(out, given)
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "song.ini").write_text("[song]\ncharter = Someone\n", encoding="utf-8")
    with pytest.raises(StageError, match="did not write"):
        write_song_folder(out, foreign)


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = make_run(tmp_path / "run")
    assert cli.main(["export", str(out), str(tmp_path / "ch"), "--hopo-frequency", "170"]) == 0
    assert parse_song_ini(tmp_path / "ch" / "song.ini")["hopo_frequency"] == "170"
    assert '"command": "export"' in capsys.readouterr().out
    assert cli.main(["export", str(tmp_path / "nothing"), str(tmp_path / "ch2")]) == 1


def test_ini_defaults_for_notes_mid_markers(tmp_path: Path) -> None:
    # notes.mid marks star power with 116 and toms with 110-112; Clone Hero needs both keys
    r = write_song_folder(make_run(tmp_path / "run"), tmp_path / "ch")
    ini = parse_song_ini(r.folder / "song.ini")
    assert ini["multiplier_note"] == "116"
    assert ini["pro_drums"] == "True"


def test_no_pro_drums_without_ok_drums(tmp_path: Path) -> None:
    r = write_song_folder(make_run(tmp_path / "run", failed=("drums",)), tmp_path / "ch")
    ini = parse_song_ini(r.folder / "song.ini")
    assert ini["multiplier_note"] == "116"
    assert "pro_drums" not in ini


def test_pro_drums_follows_the_chart_drum_track(tmp_path: Path) -> None:
    run = make_run(tmp_path / "run")
    none = write_song_folder(run, tmp_path / "a", chart=Chart(tempo=TempoMap()))
    assert "pro_drums" not in none.ini
    drums = Track(part="drums", difficulty="expert", settings={"pro_drums": True})
    r = write_song_folder(run, tmp_path / "b", chart=Chart(tempo=TempoMap(), tracks=[drums]))
    assert r.ini["pro_drums"] == "True"


def test_explicit_extra_wins_over_defaults(tmp_path: Path) -> None:
    extra = {"multiplier_note": 99, "pro_drums": False}
    r = write_song_folder(make_run(tmp_path / "run"), tmp_path / "ch", extra=extra)
    ini = parse_song_ini(r.folder / "song.ini")
    assert (ini["multiplier_note"], ini["pro_drums"]) == ("99", "False")


def test_cli_eighthnote_hopo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = make_run(tmp_path / "run")
    assert cli.main(["export", str(out), str(tmp_path / "ch"), "--eighthnote-hopo"]) == 0
    assert parse_song_ini(tmp_path / "ch" / "song.ini")["eighthnote_hopo"] == "True"
    capsys.readouterr()
    assert cli.main(["export", str(out), str(tmp_path / "ch2")]) == 0
    assert "eighthnote_hopo" not in parse_song_ini(tmp_path / "ch2" / "song.ini")


def stereo(*hz: float) -> np.ndarray:
    t = np.arange(round(SR * SECONDS)) / SR
    wave = sum(0.15 * np.sin(2 * np.pi * f * t) for f in hz)
    return np.stack([wave, wave], axis=1)


def amount(part: np.ndarray, x: np.ndarray) -> float:
    """How many times `part` is inside `x` (projection; 1 = once)."""
    return float(np.sum(part * x) / np.sum(part * part))


def make_separated(root: Path, **kw: str) -> dict[str, np.ndarray]:
    """A run whose keys stem is htdemucs `other`: it holds the guitar as well as the rest."""
    make_run(root, **kw)
    hz = {"drums": 200.0, "bass": 250.0, "guitar": 300.0, "vocals": 400.0, "rest": 700.0}
    parts = {name: stereo(f) for name, f in hz.items()}
    sf.write(str(root / "source.flac"), sum(parts.values()), SR)
    for name in ("drums", "bass", "guitar", "vocals"):
        sf.write(str(root / "stems" / f"{name}.flac"), parts[name], SR)
    sf.write(str(root / "stems" / "keys.flac"), parts["guitar"] + parts["rest"], SR)
    af = io.load(root / "analysis.json")
    af.stems["keys"].value.model, af.stems["keys"].value.model_stem = "htdemucs", "other"
    io.dump(af, root / "analysis.json")
    return parts


def read_sum(folder: Path) -> np.ndarray:
    return sum(sf.read(str(folder / n), always_2d=True)[0] for n in audio_files(folder))


def test_separated_keys_does_not_play_the_guitar_twice(tmp_path: Path) -> None:
    parts = make_separated(tmp_path / "run")
    write_song_folder(make_run(tmp_path / "old"), tmp_path / "ch")  # leaves a keys.ogg behind
    r = write_song_folder(tmp_path / "run", tmp_path / "ch")
    assert audio_files(r.folder) == [
        "bass.ogg",
        "drums.ogg",
        "guitar.ogg",
        "song.ogg",
        "vocals.ogg",
    ]
    total = read_sum(r.folder)
    assert amount(parts["guitar"], total) == pytest.approx(1.0, abs=0.03)
    assert amount(parts["rest"], total) == pytest.approx(1.0, abs=0.03)
    song = sf.read(str(r.folder / "song.ogg"), always_2d=True)[0]
    assert amount(parts["guitar"], song) == pytest.approx(0.0, abs=0.03)
    assert any("keys.ogg" in n for n in r.notes)
    assert {a.name: a.source for a in r.audio}["song.ogg"] == tmp_path / "run" / "source.flac"


@pytest.mark.parametrize("with_extra", [True, False])
def test_stems_input_without_keys(tmp_path: Path, with_extra: bool) -> None:
    given = tmp_path / "given"
    tone(given / "guitar.ogg")
    if with_extra:
        tone(given / "song.ogg", 900.0, seconds=3.0)
    out = tmp_path / "run"
    parts = make_separated(out, uri=str(given), kind="stems")
    af = io.load(out / "analysis.json")
    for name in ("drums", "bass", "guitar", "vocals"):
        af.stems[name].value.model = af.stems[name].value.model_stem = None
    io.dump(af, out / "analysis.json")
    r = write_song_folder(out, tmp_path / "ch")
    assert "keys.ogg" not in audio_files(r.folder)
    # a real backing track wins; without one or a full-mix file, the source is only the stems' sum
    assert ("song.ogg" in audio_files(r.folder)) is with_extra
    if with_extra:
        backing = {a.name: a.source for a in r.audio}["song.ogg"]
        assert backing == given / "song.ogg"
    else:
        total = read_sum(r.folder)
        assert amount(parts["guitar"], total) == pytest.approx(1.0, abs=0.03)


def test_stems_input_with_full_mix_and_no_keys_gets_the_rest(tmp_path: Path) -> None:
    given = tmp_path / "given"
    tone(given / "guitar.ogg")
    tone(given / "mix.ogg")
    out = tmp_path / "run"
    parts = make_separated(out, uri=str(given), kind="stems")
    af = io.load(out / "analysis.json")
    for name in ("drums", "bass", "guitar", "vocals"):
        af.stems[name].value.model = af.stems[name].value.model_stem = None
    io.dump(af, out / "analysis.json")
    r = write_song_folder(out, tmp_path / "ch")
    song = sf.read(str(r.folder / "song.ogg"), always_2d=True)[0]
    assert amount(parts["rest"], song) == pytest.approx(1.0, abs=0.03)
