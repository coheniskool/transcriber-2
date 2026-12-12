"""`t2 run`: ingest, separate per stem, write the `analysis.json` skeleton (SPEC F2.1, AC5-AC7).

Stages (T8c runner, cached under `<out>/.cache`):

    ingest                    hash, probe and tag-read the file. The input itself (file, YouTube URL,
                              stems folder) is resolved first by `t2.ingest` (T14); supplied stems
                              replace the matching separation work, see `t2.ingest.stems_folder`
    separate.<model>          one stage per model ADR-007 needs, each wrapping `t2.separate.runner`
                              (its stems cache and `gpu.lock` are reused, not reimplemented) and
                              keeping only the stems that model supplies:
                                htdemucs_ft -> drums, bass     htdemucs_6s -> guitar
                                melband_roformer -> vocals     htdemucs `other` -> keys

A failed model never stops the others (AC7): its stems become `failed` in the file and the rest are
`ok`. Everything written outside the cache (`source.*`, `stems/*.flac`, `analysis.json`) happens after
the stages, so a cache hit still leaves a complete song folder. The skeleton has every song-level and
part field `pending` with `value=None`, each naming its default detector (ADR-008, F2.3); detector
tasks T9-T15 fill them.

Final protocol line: exactly one `done` with `command="run"` (the stage runner's and the separation
runner's own `done` lines are suppressed here), preceded by a `stem` line per stem available.
"""

import contextlib
import json
import os
import shutil
import subprocess
import time
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from t2.detect import drums as drums_detect
from t2.detect import guitar_bass, strum_tempo, tempo_map
from t2.detect import keys as keys_detect
from t2.detect import song as song_detect
from t2.detect import vocals as vocals_detect
from t2.emit import emit
from t2.ingest import InputError, adapt_stages, resolve_input
from t2.ingest.stems_folder import supplied_field
from t2.jobs import Outputs, RunRecord, Stage, StageContext, StageRecord, run_stages
from t2.schema import io
from t2.schema.analysis import (
    AnalysisFile,
    Detected,
    Provenance,
    ReviewSpan,
    RunInfo,
    SongAnalysis,
    Source,
    StageTiming,
    StemAudio,
    StemName,
)
from t2.schema.events import Part
from t2.separate import cache as sep_cache
from t2.separate import runner
from t2.separate.registry import get_spec
from t2.util.errors import StageError

STAGE_VERSION = "1"
ANALYSIS_FILE = "analysis.json"
CACHE_DIR = ".cache"
RMS_FRAME = 2048

#: ADR-007: model -> {stem we keep: that model's output name}. Order is the stage order.
STEM_PLAN: dict[str, dict[StemName, str]] = {
    "htdemucs_ft": {"drums": "drums", "bass": "bass"},
    "htdemucs_6s": {"guitar": "guitar"},
    "melband_roformer": {"vocals": "vocals"},
    "htdemucs": {"keys": "other"},
}
STEM_ORDER: tuple[StemName, ...] = ("drums", "bass", "guitar", "keys", "vocals")


def engine_version() -> str:
    """Installed `t2` package version (`t2` has no `__version__`); "unknown" if not installed."""
    try:
        return metadata.version("t2")
    except metadata.PackageNotFoundError:
        return "unknown"


def stage_name(model: str) -> str:
    """Stage name of one separation model, e.g. `separate.htdemucs_ft`."""
    return f"separate.{model}"


def all_stage_names() -> list[str]:
    """Every stage `t2 run` has, in order (valid `--force` values)."""
    return [
        "ingest",
        *(stage_name(m) for m in STEM_PLAN),
        strum_tempo.STAGE_NAME,
        *song_detect.SONG_STAGES,
        tempo_map.TEMPO_STAGE,
        tempo_map.SECTIONS_STAGE,
        drums_detect.STAGE_NAME,
        *(guitar_bass.stage_name(p) for p in guitar_bass.PARTS),
        vocals_detect.STAGE_NAME,
        keys_detect.STAGE_NAME,
    ]


# -- helpers -------------------------------------------------------------------------------------


def link_or_copy(src: Path, dst: Path) -> None:
    """Make `dst` a copy of `src`: hardlink when on one volume, else copy. No-op if identical."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        with contextlib.suppress(OSError):
            if os.path.samefile(src, dst):
                return
        if dst.stat().st_size == src.stat().st_size and _sha(dst) == _sha(src):
            return
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        tmp = dst.with_name(dst.name + ".tmp")
        shutil.copyfile(src, tmp)
        tmp.replace(dst)


def _sha(path: Path) -> str:
    return sep_cache.audio_sha256(path)


def rms_median(path: Path) -> float | None:
    """Median RMS over non-overlapping 2048-sample frames of the mono mix of the file."""
    data, _ = sf.read(str(path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    n = len(mono) // RMS_FRAME
    if n == 0:
        return None
    frames = mono[: n * RMS_FRAME].reshape(n, RMS_FRAME).astype(np.float64)
    return round(float(np.median(np.sqrt((frames**2).mean(axis=1)))), 6)


def _probe(path: Path) -> tuple[float, int, int]:
    """(duration s, sample rate, channels) via soundfile, else ffprobe."""
    with contextlib.suppress(Exception):  # unknown container: fall through to ffprobe
        info = sf.info(str(path))
        return info.duration, info.samplerate, info.channels
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise StageError(
            "ingest",
            f"cannot read {path.name}: unsupported format and no ffprobe on PATH",
            remedy="install ffmpeg, or convert the file to wav, flac, ogg or mp3",
        )
    cmd = [ffprobe, "-v", "error", "-select_streams", "a:0", "-show_entries"]
    cmd += ["stream=sample_rate,channels:format=duration", "-of", "json", str(path)]
    try:
        out = json.loads(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)
        return (
            float(out["format"]["duration"]),
            int(out["streams"][0]["sample_rate"]),
            int(out["streams"][0]["channels"]),
        )
    except (subprocess.CalledProcessError, KeyError, IndexError, ValueError) as e:
        raise StageError(
            "ingest", f"cannot read {path.name}: {e}", remedy="check the file is audio"
        ) from e


def _tags(path: Path) -> dict[str, str | None]:
    """title, artist, album from the file's tags; None for anything missing or unreadable."""
    out: dict[str, str | None] = {"title": None, "artist": None, "album": None}
    with contextlib.suppress(Exception):  # tags are a nicety, never a failure
        import mutagen

        f = mutagen.File(str(path), easy=True)
        for key in out:
            vals = f.tags.get(key) if f is not None and f.tags else None
            out[key] = str(vals[0]) if vals else None
    return out


# -- stages --------------------------------------------------------------------------------------


def ingest_stage() -> Stage:
    """Probe the file: hash, duration, sample rate, channels, tags (F2.1)."""

    def run(ctx: StageContext, _inputs: dict[str, Outputs]) -> Outputs:
        duration, sr, channels = _probe(ctx.audio_path)
        return {
            "audio_sha256": ctx.audio_hash,
            "duration": round(duration, 3),
            "sample_rate": sr,
            "channels": channels,
            "ext": ctx.audio_path.suffix.lower(),
            **_tags(ctx.audio_path),
        }

    return Stage("ingest", STAGE_VERSION, run)


def separation_stage(model: str) -> Stage:
    """Run one model through `t2.separate.runner` and keep the stems ADR-007 takes from it.

    Output: model facts (device, runtime, `peak_vram_mb` for AC5) and, per kept stem, its file in
    the stage's cache entry plus sample rate, channels, duration, `rms_median` and sha256.
    """
    spec = get_spec(model)
    plan = STEM_PLAN[model]
    name = stage_name(model)
    settings = {"model": model, "model_settings": spec.resolve_settings(), "stems": plan}

    def run(ctx: StageContext, _inputs: dict[str, Outputs]) -> Outputs:
        try:
            result = runner.separate_file(
                ctx.audio_path, model, announce=False, refresh=ctx.refresh
            )
        except Exception as e:
            raise StageError(
                name,
                f"{type(e).__name__}: {str(e)[:300]}",
                remedy="run `t2 doctor`; check GPU memory and `t2 models fetch`, then re-run",
            ) from e
        folder = Path(result["folder"])
        stems: dict[str, Any] = {}
        for stem, model_stem in plan.items():
            if model_stem not in result["stems"]:
                raise StageError(name, f"{model} produced no {model_stem!r} stem")
            src = sep_cache.stem_file(folder, model_stem)
            dst = ctx.entry_dir / f"{stem}{src.suffix}"
            link_or_copy(src, dst)
            info = sf.info(str(dst))
            stems[stem] = {
                "file": dst.name,
                "model_stem": model_stem,
                "sample_rate": info.samplerate,
                "channels": info.channels,
                "duration": round(info.duration, 3),
                "rms_median": rms_median(dst),
                "sha256": _sha(dst),
            }
        return {
            "model": model,
            "settings": result["settings"],
            "device": result.get("device"),
            "fallback": result.get("fallback"),
            "runtime_s": result.get("runtime_s"),
            "peak_vram_mb": result.get("peak_vram_mb"),
            "stems": stems,
        }

    return Stage(name, STAGE_VERSION, run, settings=settings, deps=("ingest",))


def build_stages(
    meta: dict[str, Any] | None = None, tempo_method: str = tempo_map.DEFAULT_METHOD
) -> list[Stage]:
    """The `t2 run` stage list: ingest, one separation stage per model, STRUM tempo, the song
    detectors, drums, guitar, bass, vocals and keys (listed in run order: `order_stages` runs
    dependency waves). `meta` is the input's title/artist (stems folder, YouTube) for the lyrics lookup.
    `tempo_method` is the `detect.tempo` method (`baseline_clamp` by default; `strum` or `beatmap`)."""
    return [
        ingest_stage(),
        *(separation_stage(m) for m in STEM_PLAN),
        strum_tempo.strum_tempo_stage(),
        *song_detect.song_stages(),
        *tempo_map.stages(tempo_method),
        drums_detect.drums_stage(),
        *(guitar_bass.part_stage(p) for p in guitar_bass.PARTS),
        vocals_detect.vocals_stage(meta=meta),
        keys_detect.keys_stage(),
    ]


# -- assembly ------------------------------------------------------------------------------------

#: Default detector (F2.3) and the fields it reads, per song-level field (ADR-008 table).
_SONG_DETECTORS: dict[str, tuple[str, tuple[str, ...]]] = {
    "tuning": ("v1.tuning", ("source",)),
    "tempo": ("strum.tempo", ("source", "stems.drums")),
    "key": ("v1.key", ("source",)),
    "chords": ("v1.chords.chroma", ("source",)),
    "sections": ("strum.sections", ("source",)),
    "lyrics": ("lrclib", ("source", "stems.vocals")),
}

#: Song fields filled by a T9 stage (the rest stay `pending` until their task lands).
_SONG_STAGE_FIELDS = {
    "tuning": song_detect.TUNING,
    "key": song_detect.KEY,
    "chords": song_detect.CHORDS,
}

#: Default detector per part, reading its stem.
_PART_DETECTORS: dict[Part, tuple[str, StemName]] = {
    "drums": ("strum.drums", "drums"),
    "guitar": ("strum.guitar", "guitar"),
    "bass": ("strum.bass", "bass"),
    "keys": ("v1.piano", "keys"),
    "vocals": ("strum.vocals", "vocals"),
}


def _pending(detector: str, inputs: tuple[str, ...]) -> Detected[Any]:
    return Detected(by=Provenance(detector=detector, inputs=inputs))


def _stem_field(name: StemName, model: str, rec: StageRecord | None) -> Detected[StemAudio]:
    """The `stems.<name>` field from its model stage's record."""
    by = Provenance(
        detector=f"separation.{model}",
        version=engine_version(),
        settings=dict(rec.outputs["settings"]) if rec and rec.outputs else {},
        inputs=("source",),
    )
    if rec is None or rec.status != "ok" or rec.outputs is None:
        status = rec.status if rec and rec.status in ("failed", "skipped") else "failed"
        return Detected(
            by=by,
            status=status,
            error=(rec.error if rec else "") or "stage did not run",
            remedy=(rec.remedy if rec else "") or None,
        )
    s = rec.outputs["stems"].get(name)
    if s is None:  # a partly supplied stage whose model failed: only the supplied stems exist
        return Detected(
            by=by,
            status="failed",
            error=rec.outputs.get("errors", {}).get(name, "stem missing"),
            remedy=rec.outputs.get("remedy") or None,
        )
    if s.get("supplied"):
        return supplied_field(name, s, engine_version())
    audio = StemAudio(
        path=f"stems/{s['file']}",
        model=model,
        model_stem=s["model_stem"],
        sample_rate=s["sample_rate"],
        channels=s["channels"],
        duration=s["duration"],
        rms_median=s["rms_median"],
        sha256=s["sha256"],
    )
    return Detected(by=by, status="ok", value=audio)


def assemble(
    uri: str,
    record: RunRecord,
    ingest: Outputs,
    *,
    seconds: float,
    source_path: str,
    kind: str = "file",
) -> AnalysisFile:
    """Build the `AnalysisFile` skeleton from the stage records (ADR-008, F2.2)."""
    source = Source(
        kind=kind,  # type: ignore[arg-type]
        uri=uri,
        audio_sha256=ingest["audio_sha256"],
        duration=ingest["duration"],
        sample_rate=ingest["sample_rate"],
        channels=ingest["channels"],
        audio_path=source_path,
        title=ingest.get("title"),
        artist=ingest.get("artist"),
        album=ingest.get("album"),
    )
    stems = _stem_fields(record)
    song, review = _song_fields(record)
    parts, keys_review = _part_fields(record, song, ingest["duration"])
    review += keys_review
    run = _run_info(record, seconds)
    return AnalysisFile(source=source, song=song, run=run, stems=stems, parts=parts, review=review)


def _first_record(record: RunRecord, stage: str) -> StageRecord | None:
    return next((r for r in record.stages if r.stage == stage), None)


def _stem_fields(record: RunRecord) -> dict[StemName, Detected[StemAudio]]:
    stems: dict[StemName, Detected[StemAudio]] = {}
    for model, plan in STEM_PLAN.items():
        rec = _first_record(record, stage_name(model))
        for stem in plan:
            stems[stem] = _stem_field(stem, model, rec)
    return {k: stems[k] for k in STEM_ORDER if k in stems}


def _song_fields(record: RunRecord) -> tuple[SongAnalysis, list[ReviewSpan]]:
    """The song-level fields except lyrics, and the tempo review spans."""
    song = SongAnalysis(**{k: _pending(d, i) for k, (d, i) in _SONG_DETECTORS.items()})
    for fld, stage in _SONG_STAGE_FIELDS.items():  # T9: tuning, key, chords
        det, inputs = _SONG_DETECTORS[fld]
        rec = _first_record(record, stage)
        setattr(song, fld, song_detect.detected(fld, det, rec, engine_version(), inputs))
    review: list[ReviewSpan] = []  # T13c: tempo disagreement spans
    by_stage = {r.stage: r for r in record.stages}
    song.tempo, tempo_review = tempo_map.tempo_field(
        by_stage.get(tempo_map.TEMPO_STAGE),
        by_stage.get(strum_tempo.STAGE_NAME),
        engine_version(),
        _SONG_DETECTORS["tempo"][1],
    )
    review += tempo_review
    song.sections = tempo_map.sections_field(
        by_stage.get(tempo_map.SECTIONS_STAGE), engine_version(), _SONG_DETECTORS["sections"][1]
    )
    return song, review


def _part_fields(
    record: RunRecord, song: SongAnalysis, duration: float
) -> tuple[dict, list[ReviewSpan]]:
    """The instrument parts (and `song.lyrics`, which the vocals stage produces), plus the keys
    review spans."""
    by_stage = {r.stage: r for r in record.stages}
    parts = {p: _pending(d, (f"stems.{s}",)) for p, (d, s) in _PART_DETECTORS.items()}
    drums_rec = _first_record(record, drums_detect.STAGE_NAME)
    parts["drums"] = drums_detect.drums_field(drums_rec, engine_version())
    for part in guitar_bass.PARTS:
        rec = _first_record(record, guitar_bass.stage_name(part))
        parts[part] = guitar_bass.part_field(part, rec, engine_version())
    voc_rec = by_stage.get(vocals_detect.STAGE_NAME)  # T12: vocals (+ harmony line) and lyrics
    parts["vocals"] = vocals_detect.vocals_field(voc_rec, engine_version())
    harm = vocals_detect.harmony_field(voc_rec, engine_version())
    if harm is not None:
        parts["harm1"] = harm
    song.lyrics = vocals_detect.lyrics_field(voc_rec, engine_version())
    keys_rec = by_stage.get(keys_detect.STAGE_NAME)
    parts["keys"] = keys_detect.keys_field(keys_rec, engine_version())
    return parts, keys_detect.keys_review(keys_rec, duration)


def _run_info(record: RunRecord, seconds: float) -> RunInfo:
    outs = [r.outputs for r in record.stages if r.outputs and "peak_vram_mb" in r.outputs]
    peaks = [o["peak_vram_mb"] for o in outs if o["peak_vram_mb"] is not None]
    device = "cuda" if any(o.get("device") == "cuda" for o in outs) else "cpu"
    timings = [
        StageTiming(
            r.stage, r.key, r.status, r.hit, round(r.seconds, 3), r.error or None, r.remedy or None
        )
        for r in record.stages
    ]
    return RunInfo(
        engine_version=engine_version(),
        created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        device=device,
        seconds=round(seconds, 3),
        peak_vram_mb=max(peaks) if peaks else None,
        stages=timings,
    )


def write_analysis(af: AnalysisFile, path: Path) -> None:
    """Write `analysis.json` with the schema's own serialiser (T8b), atomically; ADR-008 item 8.

    Validates first, so `t2 run` never leaves a file the app or later stages would reject (AC5).
    """
    data = io.to_dict(af)
    errors = io.validate(data)
    if errors:
        raise io.SchemaError(errors)
    path.parent.mkdir(parents=True, exist_ok=True)
    io.dump(af, path)


# -- entry point ---------------------------------------------------------------------------------


def _apply_level_override(
    af: AnalysisFile, explicit: "Path | None", record: "RunRecord | None" = None
) -> None:
    """Apply this song's saved tempo level override, if any (`t2.tempo.level_override`)."""
    from t2.tempo import level_override as lo

    try:
        ov = lo.find(lo.load_all(explicit), af.source.audio_sha256)
        if ov is not None:
            rhythm = _first_record(record, song_detect.RHYTHM) if record is not None else None
            raw = (
                song_detect.beats_from_outputs(rhythm.outputs)
                if rhythm is not None and rhythm.status == "ok" and rhythm.outputs
                else None
            )
            info = lo.apply_level_override(af, ov, engine_version(), raw_beats=raw)
            emit(type="info", check="tempo_level_override", **info)
    except ValueError as e:  # a bad file or a tempo that failed: the run still finishes
        emit(type="info", check="tempo_level_override", error=str(e))


def run_song(
    audio: "str | Path",
    out: Path,
    force: tuple[str, ...] = (),
    overrides: "list | tuple" = (),
    reference_tempo: "Path | None" = None,
    reference_part: "str | None" = None,
    level_overrides: "Path | None" = None,
) -> int:
    """Run the pipeline on one input (file, YouTube URL or stems folder); returns the exit code.

    Writes `<out>/source.<ext>`, `<out>/stems/<stem>.flac` and `<out>/analysis.json`. Exit 0 when
    the file was written (even if some stems failed, AC7); 1 when it could not be (missing file,
    unreadable audio). Emits progress, a `stem` per stem available, then one `done`.
    """
    t0 = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    try:  # a file, a YouTube URL or a stems folder (t2.ingest)
        resolved = resolve_input(audio, out)
    except InputError as e:
        emit(type="error", message=e.message, remedy=e.remedy)
        return 1
    audio = resolved.audio
    stages = adapt_stages(build_stages(resolved.meta), resolved)
    try:
        record = run_stages(
            stages,
            audio,
            out / CACHE_DIR,
            force=force,
            audio_hash=resolved.audio_hash,
            emit_done=False,
        )
    except ValueError as e:  # unknown --force name
        emit(type="error", message=str(e))
        return 1
    if resolved.prep is not None:  # the download / stems mix is timed like a stage
        record.stages.insert(0, resolved.prep)
    ing = record.get("ingest")
    if ing.status != "ok" or ing.outputs is None:
        return 1  # run_stages already emitted the error line

    source_rel = f"source{ing.outputs['ext']}"
    link_or_copy(audio, out / source_rel)
    ing.outputs.update({k: v for k, v in resolved.meta.items() if v})
    af = assemble(
        resolved.uri,
        record,
        ing.outputs,
        seconds=time.perf_counter() - t0,
        source_path=source_rel,
        kind=resolved.kind,
    )
    for name, field in af.stems.items():
        if field.status != "ok" or field.value is None:
            continue
        rec = record.get(stage_name(next(m for m, plan in STEM_PLAN.items() if name in plan)))
        src = out / CACHE_DIR / rec.stage / rec.key / Path(field.value.path).name
        link_or_copy(src, out / field.value.path)
        emit(
            type="stem",
            name=name,
            path=field.value.path,
            model=field.value.model,
            cached=rec.hit,
            supplied=field.by.source == "input",
        )
    if overrides:  # T15: tab / MIDI / reference-chart overrides (cheap, CPU, not cached)
        from t2.overrides.apply import apply_overrides
        from t2.overrides.cli import report_line

        for rep in apply_overrides(af, out, list(overrides), version=engine_version()):
            emit(type="info", check="override", **report_line(rep))
    if reference_tempo is not None:  # R21d D6: the reference's tempo map replaces song.tempo
        from t2.tempo.reference import apply_to_run

        apply_to_run(af, out, reference_tempo, reference_part, engine_version())
    _apply_level_override(af, level_overrides, record)  # R30 D5: persisted per-song octave override
    target = out / ANALYSIS_FILE
    write_analysis(af, target)
    failed = sorted(n for n, f in af.stems.items() if f.status != "ok")
    emit(
        type="done",
        command="run",
        analysis=str(target),
        status="partial" if failed else "complete",
        failed_stems=failed,
        seconds=round(time.perf_counter() - t0, 3),
        stages=[
            {"stage": r.stage, "status": r.status, "hit": r.hit, "seconds": round(r.seconds, 3)}
            for r in record.stages
        ],
    )
    return 0
