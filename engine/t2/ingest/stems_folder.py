"""Pre-split stems folder input (SPEC F2.1), e.g. a Clone Hero song folder or an export.

Name matching (case-insensitive, extension and a trailing `_N` / `-N` / ` N` index ignored; the
audio extensions are .ogg .opus .wav .flac .mp3 .m4a):

    drums      drums, drum, kick/snare/toms/cymbals-style Clone Hero splits `drums_1` .. `drums_4`
               (all files that match are summed)
    bass       bass
    guitar     guitar, lead, lead_guitar, electric_guitar, acoustic_guitar (summed if several)
    keys       keys, piano, keyboard, keyboards, synth, organ
    vocals     vocals, vocal, voice, vocals_1, vocals_2 (summed)
    rhythm     Clone Hero's `rhythm.ogg` is the bass in Rock Band conversions and rhythm guitar
               elsewhere. It becomes `bass` only when there is no `bass` file (recorded in the
               stem's provenance as `via: "rhythm->bass"`); otherwise it is an extra.
    full mix   mix, full, full_mix, master, mixdown, original. Used as the `source` audio.
    ignored    preview, crowd (never in the mix)
    extras     any other audio (`song.ogg` is the backing track in CH folders, `other`, ...)

The `source` audio is the full-mix file when there is one; otherwise the sum of every supplied stem
and extra (`<out>/.cache/input/<hash>/mix.flac`, 44.1 kHz stereo FLAC). Stems that are not supplied
are separated from that mix as usual. `Source.audio_sha256` is the sha256 of the sorted
`name:sha256` lines of every audio file used (ADR-008 note on `Source`).

Supplied stems go through `adapt_stage`: a `separate.<model>` stage whose stems are all supplied
does no separation; with only some supplied the model still runs and the supplied files replace
those stems. Either way the stage keeps its name and output shape (plus `supplied: true` per stem),
and the stem is marked `source="input"`, `model=None` in `analysis.json`.
"""

import configparser
import dataclasses
import hashlib
import re
import subprocess
import tempfile
import time
from math import gcd
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from t2.emit import emit
from t2.ingest import InputError, Resolved, SuppliedStem
from t2.jobs import Outputs, Stage, StageContext, StageRecord
from t2.schema.analysis import Detected, Provenance, StemAudio
from t2.separate.cache import audio_sha256
from t2.util.errors import StageError

AUDIO_EXTS = (".ogg", ".opus", ".wav", ".flac", ".mp3", ".m4a")
SR = 44100
STAGE = "input.stems"
REMEDY = "re-encode the stem file as wav or flac, or remove it to have the stem separated"

ALIASES: dict[str, tuple[str, ...]] = {
    "drums": ("drums", "drum"),
    "bass": ("bass",),
    "guitar": ("guitar", "lead", "lead_guitar", "electric_guitar", "acoustic_guitar"),
    "keys": ("keys", "piano", "keyboard", "keyboards", "synth", "organ"),
    "vocals": ("vocals", "vocal", "voice"),
}
MIX_NAMES = ("mix", "full", "full_mix", "master", "mixdown", "original")
IGNORED = ("preview", "crowd")
_INDEX = re.compile(r"^(.*?)[ _-]?(\d+)$")


def _base(path: Path) -> str:
    """Lower-case name without extension or trailing index: `Drums_2.ogg` -> `drums`."""
    name = re.sub(r"[ -]+", "_", path.stem.lower())
    m = _INDEX.match(name)
    return m.group(1) if m and m.group(1) else name


def scan(folder: Path) -> tuple[dict[str, SuppliedStem], Path | None, list[Path]]:
    """(supplied stems, full-mix file or None, extra files) found in `folder` (top level only)."""
    groups: dict[str, dict[str, list[Path]]] = {}  # base -> file stem -> same part in each format
    for p in sorted(folder.iterdir()):
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
            groups.setdefault(_base(p), {}).setdefault(p.stem.lower(), []).append(p)
    # Same part in several formats (drums.ogg + drums.opus): keep the first extension in AUDIO_EXTS.
    files = {
        base: [min(v, key=lambda q: AUDIO_EXTS.index(q.suffix.lower())) for v in variants.values()]
        for base, variants in groups.items()
    }
    supplied: dict[str, SuppliedStem] = {}
    used: set[str] = set()
    for name, aliases in ALIASES.items():
        hits = [p for a in aliases for p in files.get(a, [])]
        if hits:
            supplied[name] = SuppliedStem(name, hits)
            used.update(a for a in aliases if a in files)
    if "bass" not in supplied and files.get("rhythm"):
        supplied["bass"] = SuppliedStem("bass", files["rhythm"], via="rhythm->bass")
        used.add("rhythm")
    mix: Path | None = None
    for m in MIX_NAMES:
        if files.get(m):
            mix = files[m][0]
            used.add(m)
            break
    extras = [
        p for base, ps in files.items() if base not in used and base not in IGNORED for p in ps
    ]
    return supplied, mix, extras


# -- audio helpers -------------------------------------------------------------------------------


def _why(e: Exception) -> str:
    """Short reason from a failed ffmpeg call (its command line is noise)."""
    err = getattr(e, "stderr", None)
    text = err.decode("utf-8", "replace") if isinstance(err, bytes) else str(err or "")
    return (text.strip().splitlines() or [type(e).__name__])[-1][:200]


def load_stereo(path: Path) -> np.ndarray:
    """Decode to float32 (n, 2) at 44.1 kHz; soundfile first, ffmpeg for formats it cannot read."""
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception:  # noqa: BLE001 - unknown container: let ffmpeg try
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "x.wav"
            cmd = [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(path),
                "-ar",
                str(SR),
                "-ac",
                "2",
                str(wav),
            ]
            try:
                subprocess.run(cmd, check=True, capture_output=True)
                data, sr = sf.read(str(wav), dtype="float32", always_2d=True)
            except (OSError, subprocess.CalledProcessError, RuntimeError) as e:
                raise StageError(
                    STAGE,
                    f"cannot decode {path.name}: {_why(e)}",
                    remedy="re-encode the file as wav/flac",
                ) from e
    if sr != SR:
        g = gcd(sr, SR)
        data = resample_poly(data, SR // g, sr // g, axis=0).astype("float32")
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    return data[:, :2]


def sum_files(files: list[Path], *, skip_bad: bool = False) -> np.ndarray:
    """Sum decoded files (padded to the longest); scaled down only if the sum would clip.

    `skip_bad` drops files that cannot be decoded (each reported on the protocol) so one corrupt
    stem does not cost the whole mix; it still raises when nothing decodes.
    """
    arrays = []
    for p in files:
        try:
            arrays.append(load_stereo(p))
        except Exception as e:
            if not skip_bad:
                raise
            emit(type="info", stage=STAGE, status="skipped_file", file=p.name, message=str(e)[:200])
    if not arrays:
        raise StageError(STAGE, "no stem could be decoded", remedy="check the files are audio")
    out = np.zeros((max(len(a) for a in arrays), 2), dtype="float32")
    for a in arrays:
        out[: len(a)] += a
    peak = float(np.abs(out).max()) if out.size else 0.0
    return out / peak if peak > 1.0 else out


def write_flac(path: Path, data: np.ndarray) -> None:
    """24-bit FLAC, same format the separation stages write."""
    sf.write(str(path), data, SR, subtype="PCM_24", format="FLAC")


# -- input resolution ----------------------------------------------------------------------------


def _song_ini(folder: Path) -> dict[str, str]:
    cp = configparser.ConfigParser(interpolation=None, strict=False)
    try:
        cp.read(folder / "song.ini", encoding="utf-8-sig")
        sec = cp["song"] if cp.has_section("song") else {}
        return {k: sec[k].strip() for k in ("name", "artist", "album") if sec.get(k, "").strip()}
    except (configparser.Error, OSError, UnicodeError):
        return {}


def resolve(folder: Path, out: Path) -> Resolved:
    """Scan `folder`, build the `source` mix if needed, and describe the supplied stems."""
    t0 = time.perf_counter()
    supplied, mix_file, extras = scan(folder)
    if not supplied:
        raise InputError(
            f"no stems recognised in {folder}",
            remedy="name files drums/bass/guitar/keys/vocals (.ogg .opus .wav .flac .mp3), or pass "
            "a single audio file",
        )
    used = sorted(
        {p for s in supplied.values() for p in s.files}
        | set(extras)
        | ({mix_file} if mix_file else set()),
        key=lambda p: p.name,
    )
    digest = hashlib.sha256(
        "\n".join(f"{p.name}:{audio_sha256(p)}" for p in used).encode()
    ).hexdigest()
    if mix_file is not None:
        audio, hit = mix_file, True
    else:
        audio = out / ".cache" / "input" / digest[:16] / "mix.flac"
        hit = audio.is_file()
        if not hit:
            try:
                audio.parent.mkdir(parents=True, exist_ok=True)
                tmp = audio.with_name("tmp_mix.flac")
                write_flac(tmp, sum_files(used, skip_bad=True))
                tmp.replace(audio)
            except StageError as e:
                raise InputError(e.message, remedy=e.remedy) from e
    ini = _song_ini(folder)
    meta = {k: ini.get(v) for k, v in (("title", "name"), ("artist", "artist"), ("album", "album"))}
    prep = StageRecord(STAGE, digest[:16], "ok", hit, time.perf_counter() - t0)
    return Resolved("stems", str(folder), audio, digest, meta, supplied, prep)


# -- stage adaptation ----------------------------------------------------------------------------


def _write_stem(ctx: StageContext, stem: SuppliedStem) -> dict[str, Any]:
    from t2.pipeline import rms_median  # lazy: pipeline imports this package

    dst = ctx.entry_dir / f"{stem.name}.flac"
    write_flac(dst, sum_files(stem.files))
    info = sf.info(str(dst))
    return {
        "file": dst.name,
        "model_stem": None,
        "sample_rate": info.samplerate,
        "channels": info.channels,
        "duration": round(info.duration, 3),
        "rms_median": rms_median(dst),
        "sha256": audio_sha256(dst),
        "supplied": True,
        "files": [p.name for p in stem.files],
        "via": stem.via,
    }


def adapt_stage(stage: Stage, supplied: dict[str, SuppliedStem]) -> Stage:
    """Wrap a `separate.<model>` stage so supplied stems replace (or skip) its work."""
    plan = stage.settings.get("stems")
    if not stage.name.startswith("separate.") or not isinstance(plan, dict):
        return stage
    mine = [s for s in plan if s in supplied]
    if not mine:
        return stage
    full = len(mine) == len(plan)
    settings = {
        **stage.settings,
        "supplied": {s: [p.name for p in supplied[s].files] for s in mine},
    }

    def run(ctx: StageContext, inputs: dict[str, Outputs]) -> Outputs:
        empty: Outputs = {"model": None, "settings": {}, "device": None, "fallback": None}
        empty |= {"runtime_s": 0.0, "peak_vram_mb": None, "stems": {}}
        out = empty
        if not full:
            try:
                out = stage.run(ctx, inputs)
            except StageError as e:  # the stems we were given still finish (AC7)
                out = {**empty, "remedy": e.remedy}
                out["errors"] = {s: e.message for s in plan if s not in supplied}
        failed: dict[str, str] = {}
        for s in mine:
            try:
                out["stems"][s] = _write_stem(ctx, supplied[s])
            except Exception as e:  # noqa: BLE001 - one bad file must not cost the other stems
                failed[s] = f"{type(e).__name__}: {str(e)[:300]}"
        if failed and not any(s in out["stems"] for s in plan):
            raise StageError(
                stage.name, "; ".join(f"{k}: {v}" for k, v in failed.items()), remedy=REMEDY
            )
        if failed:  # a separated stem (partial case) stays; otherwise the stem is recorded failed
            out["errors"] = {**out.get("errors", {}), **failed}
            out.setdefault("remedy", REMEDY)
        return out

    return dataclasses.replace(stage, run=run, settings=settings)


def supplied_field(name: str, s: dict[str, Any], version: str) -> Detected[StemAudio]:
    """The `stems.<name>` field of a supplied stem, from its stage output."""
    by = Provenance(
        detector="input.stems_folder",
        version=version,
        source="input",
        settings={"files": s["files"], **({"via": s["via"]} if s.get("via") else {})},
    )
    audio = StemAudio(
        path=f"stems/{s['file']}",
        model=None,
        model_stem=None,
        sample_rate=s["sample_rate"],
        channels=s["channels"],
        duration=s["duration"],
        rms_median=s["rms_median"],
        sha256=s["sha256"],
    )
    return Detected(by=by, status="ok", value=audio)
