"""Mel-Band Roformer vocal backend.

Adapted from StemKit python/roformer.py: PARAMS, chunked overlap-add inference and the
resumable checkpoint download are copied from there. Model code is in ./_vendor.
"""

import gc
import os
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path

import numpy as np

from t2.emit import emit
from t2.separate.registry import ModelSpec
from t2.separate.weights import roformer_dir

CKPT_NAME = "MelBandRoformer.ckpt"
CKPT_URL = "https://huggingface.co/KimberleyJSN/melbandroformer/resolve/main/MelBandRoformer.ckpt"
MIN_CKPT_BYTES = 500_000_000

# KimberleyJensen mel-band roformer vocal model (SDR vocals 10.98 on Multisong).
PARAMS = {
    "dim": 384,
    "depth": 6,
    "stereo": True,
    "num_stems": 1,
    "time_transformer_depth": 1,
    "freq_transformer_depth": 1,
    "num_bands": 60,
    "dim_head": 64,
    "heads": 8,
    "attn_dropout": 0,
    "ff_dropout": 0,
    "flash_attn": True,
    "dim_freqs_in": 1025,
    "sample_rate": 44100,
    "stft_n_fft": 2048,
    "stft_hop_length": 441,
    "stft_win_length": 2048,
    "stft_normalized": False,
    "mask_estimator_depth": 2,
    "multi_stft_resolution_loss_weight": 1.0,
    "multi_stft_resolutions_window_sizes": (4096, 2048, 1024, 512, 256),
    "multi_stft_hop_size": 147,
    "multi_stft_normalized": False,
}
CHUNK_SIZE = 352800  # 8 s at 44100


def ensure_checkpoint() -> Path:
    """Return the checkpoint path, downloading it (resumable, with progress) if absent."""
    dest = roformer_dir() / CKPT_NAME
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = Path(str(dest) + ".part")
    start = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": "transcriber-2"}
    if start:
        headers["Range"] = f"bytes={start}-"
    req = urllib.request.Request(CKPT_URL, headers=headers)
    emit(type="progress", stage="download", pct=0, message="downloading Roformer vocals weights")
    last = 0.0
    with urllib.request.urlopen(req, timeout=60) as res:
        resumed = res.status == 206 and start > 0
        total = int(res.headers.get("Content-Length", 0)) + (start if resumed else 0)
        with open(part, "ab" if resumed else "wb") as f:
            while chunk := res.read(1 << 20):
                f.write(chunk)
                now = time.time()
                if now - last >= 1.0 and total > 0:
                    emit(type="progress", stage="download", pct=int(f.tell() / total * 100))
                    last = now
    if part.stat().st_size < MIN_CKPT_BYTES:
        raise RuntimeError(f"Roformer checkpoint download incomplete ({part.stat().st_size} bytes)")
    os.replace(part, dest)
    return dest


def _load_model(ckpt_path: Path, device: str, use_half: bool):
    import torch

    from t2.separate._vendor.models.bs_roformer.mel_band_roformer import MelBandRoformer

    model = MelBandRoformer(**PARAMS)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        ckpt = ckpt["state_dict"]
    model.load_state_dict(ckpt, strict=True)
    del ckpt
    gc.collect()
    model.to(device)
    if use_half:
        model.half()
        # band_split accumulates large stft magnitudes and overflows fp16
        model.band_split.to(torch.float32)
    model.train(False)
    return model


def _run(model, mix, device: str, use_half: bool, num_overlap: int, on_progress):
    """Chunked inference with overlap-add; mix is a (2, n) tensor on device."""
    import torch
    import torch.nn.functional as F

    total = mix.shape[-1]
    step = CHUNK_SIZE // num_overlap
    border = CHUNK_SIZE - step
    fade = CHUNK_SIZE // 10
    padded = total > 2 * border and border > 0
    if padded:
        mix = F.pad(mix, (border, border), mode="reflect")
    window = torch.ones(CHUNK_SIZE, device=device)
    window[:fade] = torch.linspace(0, 1, fade, device=device)
    window[-fade:] = torch.linspace(1, 0, fade, device=device)
    result = torch.zeros(mix.shape, device=device)
    counter = torch.zeros(mix.shape, device=device)
    n = mix.shape[-1]
    with torch.inference_mode():
        i = 0
        while i < n:
            part = mix[:, i : i + CHUNK_SIZE]
            seg = part.shape[-1]
            mode = "reflect" if seg > CHUNK_SIZE // 2 else "constant"
            part = F.pad(part, (0, CHUNK_SIZE - seg), mode=mode, value=0)
            if use_half:
                part = part.to(torch.float16)
            x = model(part[None])
            start = i
            i += step
            win = window[:seg].clone()
            if start == 0:
                win[:fade] = 1
            elif i >= n:
                win[-fade:] = 1
            result[..., start : start + seg] += x[0, :, :seg].float() * win
            counter[..., start : start + seg] += win
            on_progress(min(1.0, i / n))
    est = result / counter.clamp(min=1e-8)
    return est[..., border:-border] if padded else est


def separate(
    spec: ModelSpec,
    settings: dict,
    audio: np.ndarray,
    device: str,
    on_progress: Callable[[float], None],
) -> dict[str, np.ndarray]:
    """Separate (2, n) float32 audio at 44.1 kHz into {"vocals": (2, n) array}."""
    import torch

    ckpt = ensure_checkpoint()
    use_half = device == "cuda"
    model = _load_model(ckpt, device, use_half)
    mix = torch.from_numpy(audio).to(device)
    try:
        est = _run(model, mix, device, use_half, settings["num_overlap"], on_progress)
        vocals = est.cpu().numpy()
    finally:
        del model, mix
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
    if np.isnan(vocals).any():
        raise RuntimeError("Roformer produced invalid audio (NaN)")
    return {"vocals": vocals}
