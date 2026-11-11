"""Run one separation job: cache check, GPU lock, OOM fallback, VRAM and runtime log."""

import contextlib
import gc
import shutil
import time
from pathlib import Path

import filelock

from t2 import config
from t2.emit import emit
from t2.separate import cache
from t2.separate.audio import load_audio, write_stem
from t2.separate.registry import DEMUCS, ModelSpec, get_spec


def gpu_lock_path() -> Path:
    """Shared lock so agents and jobs take turns on the single GPU."""
    return config.data_root() / "gpu.lock"


def _backend(spec: ModelSpec):
    if spec.kind == DEMUCS:
        from t2.separate import demucs_backend

        return demucs_backend
    from t2.separate import roformer_backend

    return roformer_backend


def _is_oom(e: BaseException) -> bool:
    import torch

    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()


def _progress(stage: str):
    last = {"pct": -1}

    def cb(frac: float) -> None:
        pct = int(frac * 100)
        if pct != last["pct"]:
            last["pct"] = pct
            emit(type="progress", stage=stage, pct=pct)

    return cb


def _separate_on_device(spec, settings, audio, device):
    """Run the backend; returns (stems, peak_vram_mb or None)."""
    import torch

    on_cuda = device == "cuda"
    if on_cuda:
        torch.cuda.reset_peak_memory_stats()
    stems = _backend(spec).separate(spec, settings, audio, device, _progress("separate"))
    peak = round(torch.cuda.max_memory_allocated() / 2**20, 1) if on_cuda else None
    return stems, peak


def separate_file(
    audio_path: Path,
    model: str,
    overrides: dict | None = None,
    out: Path | None = None,
    device: str = "auto",
    announce: bool = True,
    refresh: bool = False,
) -> dict:
    """Separate audio_path with a model; returns the manifest plus cache_hit and folder.

    `announce=False` suppresses the `stem` and `done` protocol lines, for callers (`t2 run`,
    F2.1) that emit their own so the app sees one unambiguous final `done`.
    `refresh=True` ignores a cached result and overwrites it (`t2 run --force separate.X`).
    """
    spec = get_spec(model)
    settings = spec.resolve_settings(overrides)
    audio_hash = cache.audio_sha256(audio_path)
    folder = cache.stems_dir(audio_hash, spec, settings)
    manifest = None if refresh else cache.lookup(folder, spec, settings)
    cache_hit = manifest is not None
    if cache_hit:
        emit(type="progress", stage="cache", pct=100, message="cache hit")
    else:
        manifest = _compute(audio_path, audio_hash, spec, settings, folder, device, announce)
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        for stem in manifest["stems"]:
            src = cache.stem_file(folder, stem)
            shutil.copyfile(src, out / src.name)
    result = {**manifest, "cache_hit": cache_hit, "folder": str(folder)}
    if announce:
        emit(type="done", command="separate", **result)
    return result


def _compute(audio_path, audio_hash, spec, settings, folder, device, announce=True) -> dict:
    import torch

    emit(type="progress", stage="load", pct=0, message=f"decoding {audio_path.name}")
    audio = load_audio(audio_path, spec.samplerate)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    config.data_root().mkdir(parents=True, exist_ok=True)
    lock = filelock.FileLock(str(gpu_lock_path())) if device == "cuda" else contextlib.nullcontext()
    fallback = None
    emit(type="progress", stage="lock", pct=0, message=f"waiting for GPU lock ({device})")
    with lock:
        started = time.time()
        try:
            stems, peak = _separate_on_device(spec, settings, audio, device)
        except Exception as e:
            if device != "cuda" or not _is_oom(e):
                raise
            fallback = f"cuda out of memory ({str(e)[:120]}); reran on cpu"
            emit(type="info", check="fallback", message=fallback)
            gc.collect()
            torch.cuda.empty_cache()
            peak = round(torch.cuda.max_memory_allocated() / 2**20, 1)
            device = "cpu"
            stems, _ = _separate_on_device(spec, settings, audio, device)
        runtime = round(time.time() - started, 1)

    folder.mkdir(parents=True, exist_ok=True)
    (folder / cache.MANIFEST).unlink(missing_ok=True)
    for name, data in stems.items():
        write_stem(folder / f"{name}.flac", data, spec.samplerate)
        if announce:
            emit(type="stem", name=name)
    manifest = {
        "model": spec.name,
        "settings": settings,
        "audio_sha256": audio_hash,
        "source_file": audio_path.name,
        "stems": list(stems),
        "samplerate": spec.samplerate,
        "device": device,
        "fallback": fallback,
        "runtime_s": runtime,
        "peak_vram_mb": peak,
        "audio_seconds": round(audio.shape[-1] / spec.samplerate, 1),
    }
    cache.write_manifest(folder, manifest)
    emit(
        type="info",
        check="separate",
        model=spec.name,
        device=device,
        runtime_s=runtime,
        peak_vram_mb=peak,
    )
    return manifest
