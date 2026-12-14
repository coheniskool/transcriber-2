# Audio-stem and album-art file names (CH_STEMS, ALBUM_ART_EXTENSIONS) copied from Aaron's Clone Hero library
# tool: C:/Users/aaron/Claude and Projects/backstage-hero/chart_rename.py (STEM_ROLES, ALBUM_ART_EXTENSIONS),
# last changed in 17722e0; MIT, Copyright (c) 2026 jmb988.
# Changes: only the roles T2 writes; chart_rename renames existing files, the writer below is new.
"""Write a Clone Hero song folder from a `t2 run` output (T17c, SPEC F3.2).

Writes `song.ini`, the stems as Ogg Vorbis under Clone Hero names, and album art when there is one.
It does not write notes (`notes.mid` is T17b).

Audio rule (Clone Hero plays every audio file in the folder at once, so nothing may be in twice):
- all five stems `ok`: the stem files (keys: see below). When every stem was supplied by a pre-split input folder
  that also has a backing track (`song.ogg`, `other`, ...), the backing goes to `song.ogg`.
- the keys stem is a model's `other` output (htdemucs, ADR-007): it holds the guitar, so there is
  no `keys.ogg`. `song.ogg` is the source mix minus the drums, bass, guitar and vocals stems (keys,
  anything else, and what those models missed). For a stems input the backing track is used instead
  when there is one, and nothing when the source is only the sum of the four supplied stems. The run
  output, which the piano transcriber reads, is not changed.
- any stem not `ok`: only `song.ogg`, the source mix.

`delay` is 0 by default: T2 charts are in audio time and the stems are not shifted.
"""

import shutil
import subprocess
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

import soundfile as sf

from t2.audio_io import load_audio
from t2.data.chartio import parse_song_ini
from t2.ingest import stems_folder
from t2.schema import io
from t2.schema.analysis import AnalysisFile
from t2.schema.events import Chart
from t2.util.errors import StageError

STAGE = "export.song_folder"
CH_STEMS = ("drums", "bass", "guitar", "keys", "vocals")
BACKING = "song"
ALBUM_ART_EXTENSIONS = (".png", ".jpg", ".jpeg")
CHARTER = "Transcriber 2.0"
#: libvorbis quality (0..10); 6 is about 192 kbit/s stereo.
VORBIS_QUALITY = 6
#: star power note in notes.mid (the toms are 110-112, so unmarked pads read as cymbals)
MULTIPLIER_NOTE = 116
#: An exported file may differ from its source by at most this much.
DURATION_TOLERANCE_S = 0.02


@dataclass(slots=True)
class ExportedAudio:
    name: str  # file name in the folder, e.g. "drums.ogg"
    source: Path
    duration: float
    source_duration: float


@dataclass(slots=True)
class SongFolder:
    folder: Path
    ini: dict[str, str]
    audio: list[ExportedAudio] = field(default_factory=list)
    album_art: str | None = None
    notes: list[str] = field(default_factory=list)  # anything the user should know


def _clean(value: object) -> str:
    """One ini line: no line breaks, no surrounding space."""
    return " ".join(str(value).split())


def song_ini_fields(
    *,
    name: str,
    artist: str | None = None,
    album: str | None = None,
    genre: str | None = None,
    year: str | None = None,
    charter: str = CHARTER,
    song_length_s: float | None = None,
    delay_ms: int = 0,
    hopo_frequency: int | None = None,
    eighthnote_hopo: bool | None = None,
    extra: Mapping[str, object] | None = None,
) -> dict[str, str]:
    """The `[song]` keys in file order; None and empty values are left out.

    `hopo_frequency` (ticks) and `eighthnote_hopo` must be the values the chart was written for; left
    out, Clone Hero uses its default threshold. `extra` adds other keys (`pro_drums`, `diff_*`).
    """
    values: dict[str, object] = {
        "name": name,
        "artist": artist or "Unknown Artist",
        "album": album,
        "genre": genre,
        "year": year,
        "charter": charter,
        "song_length": None if song_length_s is None else round(song_length_s * 1000),
        "delay": int(delay_ms),
        "hopo_frequency": hopo_frequency,
        "eighthnote_hopo": eighthnote_hopo,
        **(extra or {}),
    }
    out: dict[str, str] = {}
    for key, value in values.items():
        if value is None:
            continue
        text = ("True" if value else "False") if isinstance(value, bool) else _clean(value)
        if text:
            out[key] = text
    return out


def write_song_ini(path: Path, fields: Mapping[str, str]) -> None:
    text = "[song]\n" + "".join(f"{k} = {v}\n" for k, v in fields.items())
    path.write_text(text, encoding="utf-8", newline="\r\n")


def _ffmpeg(args: list[str], what: str) -> None:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise StageError(STAGE, "ffmpeg is not on PATH", remedy="install ffmpeg")
    try:
        subprocess.run([exe, "-y", "-v", "error", *args], check=True, capture_output=True)
    except subprocess.CalledProcessError as e:
        lines = e.stderr.decode("utf-8", "replace").strip().splitlines()
        raise StageError(STAGE, f"ffmpeg failed on {what}: {(lines or ['?'])[-1][:200]}") from e


def _encode(src: Path, dst: Path) -> ExportedAudio:
    """`src` -> Ogg Vorbis at `dst`, then check the duration against the source's."""
    tmp = dst.with_name(f"{dst.stem}.tmp.ogg")
    codec = ["-map", "0:a:0", "-map_metadata", "-1", "-c:a", "libvorbis"]
    try:
        _ffmpeg(["-i", str(src), *codec, "-q:a", str(VORBIS_QUALITY), str(tmp)], src.name)
        duration, want = sf.info(str(tmp)).duration, sf.info(str(src)).duration
        if abs(duration - want) > DURATION_TOLERANCE_S:
            raise StageError(STAGE, f"{dst.name} is {duration:.3f}s, {src.name} is {want:.3f}s")
        tmp.replace(dst)
    finally:
        tmp.unlink(missing_ok=True)
    return ExportedAudio(dst.name, src, duration, want)


def _residual(source: Path, stems: list[Path], dst: Path) -> None:
    """Float WAV (may pass +-1.0) of `source` minus `stems`, at the stems' sample rate."""
    rate = sf.info(str(stems[0])).samplerate
    rest = load_audio(source, rate).copy()  # the decoder the separation used: sample aligned
    for path in stems:
        part = load_audio(path, rate)
        n = min(rest.shape[1], part.shape[1])
        rest[:, :n] -= part[:, :n]
    sf.write(str(dst), rest.T, rate, subtype="FLOAT")


def _album_art(input_folder: Path | None, source: Path | None, dest: Path) -> str | None:
    """`album.*` from the input folder, else the cover embedded in the source file."""
    if input_folder is not None:
        for ext in ALBUM_ART_EXTENSIONS:
            art = input_folder / f"album{ext}"
            if art.is_file():
                shutil.copyfile(art, dest / art.name)
                return art.name
    if source is not None and source.is_file():
        target = dest / "album.png"
        try:  # no picture stream is the normal case, not an error
            _ffmpeg(["-i", str(source), "-map", "0:v:0", "-frames:v", "1", str(target)], "cover")
        except StageError:
            target.unlink(missing_ok=True)
        if target.is_file():
            return target.name
    return None


def _check_destination(dest: Path, input_folder: Path | None) -> None:
    """Never write over the input or over a song folder somebody else charted."""
    if input_folder is not None and dest.resolve() == input_folder.resolve():
        raise StageError(STAGE, f"{dest} is the input folder", remedy="choose another folder")
    ini = dest / "song.ini"
    if ini.is_file() and parse_song_ini(ini).get("charter") != CHARTER:
        raise StageError(
            STAGE,
            f"{dest} already holds a song that T2 did not write",
            remedy="choose an empty folder",
        )
    if not ini.is_file() and dest.is_dir():
        audio = [n for n in (*CH_STEMS, BACKING) if (dest / f"{n}.ogg").exists()]
        if audio:
            raise StageError(STAGE, f"{dest} already holds audio", remedy="choose an empty folder")


def write_song_folder(
    run_out: Path,
    dest: Path,
    *,
    delay_ms: int = 0,
    hopo_frequency: int | None = None,
    eighthnote_hopo: bool | None = None,
    extra: Mapping[str, object] | None = None,
    album_art: Path | None = None,
    chart: Chart | None = None,
) -> SongFolder:
    """Write `dest` from the `t2 run` output folder `run_out` (which is only read).

    `pro_drums` follows `chart`'s drum track when a chart is given, else the drums stem."""
    run_out, dest = Path(run_out), Path(dest)
    analysis = run_out / "analysis.json"
    if not analysis.is_file():
        raise StageError(STAGE, f"no analysis.json in {run_out}", remedy="run `t2 run` first")
    af: AnalysisFile = io.load(analysis)
    src = af.source
    source = run_out / src.audio_path if src.audio_path else None
    input_folder = Path(src.uri) if src.kind == "stems" and Path(src.uri).is_dir() else None
    _check_destination(dest, input_folder)

    notes: list[str] = []
    old = parse_song_ini(input_folder / "song.ini") if input_folder else {}
    title = src.title or old.get("name") or (Path(src.uri).stem if src.uri else run_out.name)
    # notes.mid marks star power with 116 and toms with 110-112; Clone Hero reads that only with these
    defaults: dict[str, object] = {"multiplier_note": MULTIPLIER_NOTE}
    drums = af.stems.get("drums")
    if chart is not None:
        pro = any(t.part == "drums" and t.settings.get("pro_drums") for t in chart.tracks)
    else:
        pro = drums is not None and drums.status == "ok" and drums.value is not None
    if pro:
        defaults["pro_drums"] = True
    fields = song_ini_fields(
        name=title,
        artist=src.artist or old.get("artist"),
        album=src.album or old.get("album"),
        genre=old.get("genre"),
        year=old.get("year"),
        song_length_s=src.duration,
        delay_ms=delay_ms,
        hopo_frequency=hopo_frequency,
        eighthnote_hopo=eighthnote_hopo,
        extra={**defaults, **(extra or {})},
    )

    ok = {n: d.value for n, d in af.stems.items() if d.status == "ok" and d.value is not None}
    missing = [n for n in CH_STEMS if n not in ok]
    jobs: dict[str, Path] = {}
    backing: list[Path] = []
    residual = False  # song.ogg = source minus the other stems
    if missing:
        if source is None or not source.is_file():
            raise StageError(STAGE, f"stems not ok ({', '.join(missing)}) and no source audio")
        jobs[BACKING] = source
        notes.append(f"stems not ok ({', '.join(missing)}): wrote the source mix as song.ogg only")
    else:
        jobs = {n: run_out / ok[n].path for n in CH_STEMS}
        lost = [str(p) for p in jobs.values() if not p.is_file()]
        if lost:
            raise StageError(
                STAGE, f"stem files missing: {', '.join(lost)}", remedy="re-run `t2 run`"
            )
        # a model's `other` output holds the guitar: never a playback stem
        other = ok["keys"].model_stem == "other"
        if other:
            del jobs["keys"]
        supplied = all(ok[n].model is None for n in jobs)
        mix = None
        if src.kind == "stems" and supplied:
            if input_folder is None:
                notes.append(f"input folder {src.uri} not found: no backing track or its album art")
            else:
                _, mix, backing = stems_folder.scan(input_folder)
        # without a full-mix file, supplied stems' source is their own sum: nothing is left over
        residual = (
            other and not backing and (src.kind != "stems" or not supplied or mix is not None)
        )
        if residual and (source is None or not source.is_file()):
            raise StageError(STAGE, "no source audio for song.ogg", remedy="re-run `t2 run`")
        if other:
            notes.append("no keys.ogg: the separated keys stem also holds the guitar")

    dest.mkdir(parents=True, exist_ok=True)
    result = SongFolder(dest, fields, notes=notes)
    # ini first: it marks the folder as ours, so a failed export can be run again
    write_song_ini(dest / "song.ini", fields)
    written = set(jobs) | ({BACKING} if backing or residual else set())
    for name in (*CH_STEMS, BACKING):  # our own earlier export: a leftover would play twice
        if name not in written:
            (dest / f"{name}.ogg").unlink(missing_ok=True)
    for name, path in jobs.items():
        result.audio.append(_encode(path, dest / f"{name}.ogg"))
    if residual:
        with tempfile.TemporaryDirectory() as tmp:
            rest = Path(tmp) / "rest.wav"
            _residual(source, list(jobs.values()), rest)
            done = _encode(rest, dest / f"{BACKING}.ogg")
        result.audio.append(replace(done, source=source))
    elif len(backing) == 1:
        result.audio.append(_encode(backing[0], dest / f"{BACKING}.ogg"))
    elif backing:
        with tempfile.TemporaryDirectory() as tmp:
            mix = Path(tmp) / "backing.flac"
            stems_folder.write_flac(mix, stems_folder.sum_files(backing))
            result.audio.append(_encode(mix, dest / f"{BACKING}.ogg"))

    if album_art is not None:
        ext = Path(album_art).suffix.lower()
        if ext not in ALBUM_ART_EXTENSIONS:
            raise StageError(STAGE, f"album art must be png or jpg, not {ext!r}")
        shutil.copyfile(album_art, dest / f"album{ext}")
        result.album_art = f"album{ext}"
    else:
        result.album_art = _album_art(input_folder, source, dest)
    return result
