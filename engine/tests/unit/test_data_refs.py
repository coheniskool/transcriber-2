"""Unit tests for the Slakh and Tier C loaders, on fake directory trees."""

import wave
from pathlib import Path

import pytest

from t2.data import slakh, tierc
from t2.data.fixtures import (
    ANNOTATIONS_ROOT,
    FORBIDDEN_AUDIO_EXTENSIONS,
    assert_reference_is_permitted,
)
from t2.data.refs import refs_summary


def _wav(path: Path, rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * 10)


def _flac_header(path: Path, rate: int) -> None:
    """Minimal 'fLaC' + STREAMINFO block carrying only the sample rate."""
    path.parent.mkdir(parents=True, exist_ok=True)
    info = bytearray(34)
    info[10] = (rate >> 12) & 0xFF
    info[11] = (rate >> 4) & 0xFF
    info[12] = ((rate & 0xF) << 4) | 0x0
    path.write_bytes(b"fLaC" + bytes([0x80, 0, 0, 34]) + bytes(info))


def _track(root: Path, name: str, classes: list[str], rate: int = 44100, flac: bool = False):
    t = root / name
    (t / "stems").mkdir(parents=True)
    (t / "MIDI").mkdir()
    put = _flac_header if flac else _wav
    ext = ".flac" if flac else ".wav"
    put(t / f"mix{ext}", rate)
    meta = ["stems:"]
    for i, cls in enumerate(classes):
        sid = f"S{i:02d}"
        put(t / "stems" / f"{sid}{ext}", rate)
        (t / "MIDI" / f"{sid}.mid").write_bytes(b"MThd")
        meta += [
            f"  {sid}:",
            f"    inst_class: {cls}",
            "    is_drum: false",
            f"    midi_program_name: {cls} x",
        ]
    (t / "metadata.yaml").write_text("\n".join(meta), encoding="utf-8")


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    root = tmp_path / "slakh"
    _track(root / "train", "Track00001", ["Piano", "Bass", "Drums"])  # piano in band
    _track(root / "train", "Track00002", ["Piano", "Bass"])  # only one other
    _track(root / "train", "Track00003", ["Guitar", "Bass", "Drums"])  # no piano
    _track(root / "test", "Track00004", ["Piano", "Guitar", "Strings"], flac=True)
    _track(root / "omitted", "Track00005", ["Piano", "Bass", "Drums"])  # must be skipped
    return root


def test_iter_tracks_skips_omitted(tree: Path):
    ids = [t.track_id for t in slakh.iter_tracks(tree)]
    assert ids == ["Track00001", "Track00002", "Track00003", "Track00004"]


def test_piano_in_band_filter(tree: Path):
    ids = [t.track_id for t in slakh.iter_tracks(tree, piano_in_band=True)]
    assert ids == ["Track00001", "Track00004"]


def test_track_contents_and_sample_rate(tree: Path):
    t = next(slakh.iter_tracks(tree, piano_in_band=True))
    track_id, mix, stems, midis, classes, rate = t.as_tuple()
    assert track_id == "Track00001" and mix.name == "mix.wav" and rate == 44100
    assert classes == ["Piano", "Bass", "Drums"]
    assert set(stems) == set(midis) == {"S00", "S01", "S02"}


def test_sample_rate_filter(tree: Path):
    assert len(list(slakh.iter_tracks(tree, sample_rate=44100))) == 4
    assert list(slakh.iter_tracks(tree, sample_rate=16000)) == []


def test_flac_header_sample_rate(tree: Path):
    assert slakh.audio_sample_rate(tree / "test" / "Track00004" / "mix.flac") == 44100


def test_missing_root_yields_nothing(tmp_path: Path):
    assert list(slakh.iter_tracks(tmp_path / "nope")) == []


def test_refs_summary_on_fake_tree(tree: Path):
    s = refs_summary(tree)
    assert s["slakh_tracks"] == 4
    assert s["slakh_piano_in_band"] == 2
    assert s["slakh_piano_in_band_rates"] == [44100]
    assert set(s["slakh_sets"]) == {"train", "test"}  # omitted/ is not a set
    assert s["slakh_sets"]["test"]["piano_in_band_44100"] == 1


def test_nested_hf_layout_and_dot_dirs(tmp_path: Path):
    root = tmp_path / "slakh"
    _track(root / "slakh_flac" / "test", "Track01876", ["Piano", "Bass", "Drums"], flac=True)
    _track(root / "baby", "Track00001", ["Piano", "Bass", "Drums"], rate=16000)
    _track(root / "slakh_flac" / ".cache" / "x", "Track09999", ["Piano", "Bass", "Drums"])
    ids = [t.track_id for t in slakh.iter_tracks(root, piano_in_band=True)]
    assert ids == ["Track00001", "Track01876"]
    s = refs_summary(root)
    assert s["slakh_sets"]["slakh_flac"]["piano_in_band_44100"] == 1
    assert s["slakh_sets"]["baby"]["sample_rates"] == [16000]


# --- Tier C -------------------------------------------------------------------


def test_tier_c_resolves_audio_from_env(tmp_path: Path, monkeypatch):
    labs = tmp_path / "labs"
    labs.mkdir()
    (labs / "song_a.lab").write_text("0.0 1.5 N\n1.5 3.0 C:maj\n", encoding="utf-8")
    (labs / "song_b.lab").write_text("0.0 2.0 A:min\n", encoding="utf-8")
    audio = tmp_path / "audio"
    audio.mkdir()
    (audio / "song_a.wav").write_bytes(b"RIFF")
    monkeypatch.setenv("HAND_LABELLED_AUDIO_HOME", str(audio))
    fixtures = {f.id: f for f in tierc.load_tier_c(labs)}
    assert fixtures["hand_labelled:song_a"].chords == (
        [(0.0, 1.5), (1.5, 3.0)],
        ["N", "C:maj"],
    )
    assert fixtures["hand_labelled:song_a"].resolve_audio() == audio / "song_a.wav"
    assert fixtures["hand_labelled:song_b"].resolve_audio() is None  # missing is None, no raise


def test_tier_c_missing_label_dir(tmp_path: Path):
    assert tierc.load_tier_c(tmp_path / "nope") == []


def test_vendored_tier_c_labels_parse():
    fixtures = tierc.load_tier_c()
    assert len(fixtures) == 16
    assert all(f.chords and f.chords[0] for f in fixtures)


# --- v1's no-vendored-audio check, carried over --------------------------------


def test_annotations_tree_contains_no_audio_files():
    assert ANNOTATIONS_ROOT.is_dir(), "fixtures were not vendored"
    offenders = [
        p
        for p in ANNOTATIONS_ROOT.rglob("*")
        if p.is_file() and p.suffix.lower() in FORBIDDEN_AUDIO_EXTENSIONS
    ]
    assert offenders == [], f"audio committed to the repo: {offenders}"


def test_giantmidi_refused():
    with pytest.raises(ValueError):
        assert_reference_is_permitted("GiantMIDI-Piano")
