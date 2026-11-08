"""Demucs backend (htdemucs, htdemucs_ft, htdemucs_6s).

Adapted from StemKit python/separate.py: the torch.load weights_only shim and the
global tqdm-to-progress mapping come from there; the WAV I/O and CLI do not.
"""

import contextlib
import gc
import time
import types
from collections.abc import Callable

import numpy as np

from t2.separate.registry import ModelSpec
from t2.separate.weights import point_torch_at_data_root


@contextlib.contextmanager
def _legacy_torch_load():
    """torch>=2.6 defaults to weights_only=True, which rejects demucs full-model
    checkpoints. The weights come from the official demucs releases."""
    import torch

    original = torch.load

    def load_any(*a, **k):
        k.setdefault("weights_only", False)
        return original(*a, **k)

    torch.load = load_any
    try:
        yield
    finally:
        torch.load = original


@contextlib.contextmanager
def _progress_patch(legs_ref: dict, on_progress: Callable[[float], None]):
    """demucs runs one tqdm per bag-model x shift leg, each sweeping 0-100.
    Count legs globally so callers see one monotonic fraction."""
    import demucs.apply as dapply

    raw = dapply.tqdm
    is_module = not hasattr(raw, "update")
    real = raw.tqdm if is_module else raw
    state = {"done": 0, "total": 0, "last": -1.0}

    class ProgressTqdm(real):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            if self.total:
                state["total"] = self.total

        def update(self, n=1):
            super().update(n)
            self._report(False)

        def close(self):
            self._report(True)
            if self.total and self.n >= self.total:
                state["done"] += 1
            super().close()

        def _report(self, force):
            legs = legs_ref["legs"]
            total = state["total"] or self.total or 0
            if not legs or not total:
                return
            now = time.time()
            if force or now - state["last"] >= 0.5:
                frac = min(1.0, max(0.0, self.n / total))
                on_progress(min(0.99, (state["done"] + frac) / legs))
                state["last"] = now

    dapply.tqdm = types.SimpleNamespace(tqdm=ProgressTqdm) if is_module else ProgressTqdm
    try:
        yield
    finally:
        dapply.tqdm = raw


def separate(
    spec: ModelSpec,
    settings: dict,
    audio: np.ndarray,
    device: str,
    on_progress: Callable[[float], None],
) -> dict[str, np.ndarray]:
    """Separate (2, n) float32 audio at 44.1 kHz; returns {stem name: (2, n) array}."""
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    point_torch_at_data_root()
    legs_ref = {"legs": 0}
    with _legacy_torch_load(), _progress_patch(legs_ref, on_progress):
        model = get_model(spec.name)
        model.to(device)
        model.train(False)  # inference mode for layers like dropout
        legs_ref["legs"] = max(1, len(getattr(model, "models", [1]))) * max(1, settings["shifts"])
        mix = torch.from_numpy(audio).to(device)[None]
        try:
            with torch.no_grad():
                sources = apply_model(
                    model,
                    mix,
                    device=device,
                    shifts=settings["shifts"],
                    split=True,
                    overlap=settings["overlap"],
                    progress=True,
                )
            names = list(model.sources)
            out = sources[0].cpu().numpy()
        finally:
            del model, mix
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
    return {name: out[i] for i, name in enumerate(names)}
