"""Load STRUM's drum models on CUDA through the loader and measure peak VRAM.

Needs `t2 models fetch` to have run. Holds the shared GPU lock while on the GPU.
"""

import importlib
import json
from pathlib import Path

import pytest

from t2 import config, models
from t2.transcribe import strum_loader

pytestmark = pytest.mark.integration

VRAM_LIMIT = 6 * 1024**3
# STRUM's ensemble lists 7 classifiers, but configs/onset_classifier_v4.yaml and
# _v17.yaml are not in the repo @ 9f420cb, so STRUM itself skips those two.
EXPECTED_ENSEMBLE = ["V2", "V6", "V12c", "V15", "V16"]


def test_strum_drum_models_load_on_cuda_within_6gb(tmp_path):
    torch = pytest.importorskip("torch")
    from filelock import FileLock

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    if not (models.checkpoints_dir() / "drums_v14" / "best.pt").is_file():
        pytest.skip("STRUM checkpoints missing: run `t2 models fetch`")

    bp = strum_loader.load_batch_pipeline()
    bih = importlib.import_module("batch_infer_hybrid")
    lock = config.data_root() / "gpu.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    cwd = Path.cwd()

    with FileLock(str(lock)), strum_loader.strum_workdir():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()

        pipe = bp.BatchPipeline(
            output_dir=tmp_path / "out",
            include_guitar=False,
            include_bass=False,
            include_vocals=False,
            device="cuda",
        )
        dm = pipe.drums_models  # STRUM swallows load errors and returns {}
        assert dm, "STRUM failed to load its drum models (see its log warning)"
        load_peak = torch.cuda.max_memory_allocated() - base
        resident = torch.cuda.memory_allocated() - base

        # One 10 s segment through each frame model, as detect_onsets_v14 runs it.
        frames = int(10.0 * bih.V14_SR / bih.V14_HOP)
        x = torch.randn(1, 1, bih.V14_N_MELS, frames, device="cuda")
        with torch.no_grad():
            dm["v14"](x)
            dm["phase3"](x)
        infer_peak = torch.cuda.max_memory_allocated() - base

        names = [m["name"] for m in dm["ensemble"]]
        report = {
            "gpu": torch.cuda.get_device_name(0),
            "ensemble": names,
            "phase3": dm["phase3"] is not None,
            "tom_refinement": dm["tom_refinement"] is not None,
            "v14_mc_head": hasattr(dm["v14"], "multiclass_onset_detector"),
            "resident_mb": round(resident / 2**20),
            "load_peak_mb": round(load_peak / 2**20),
            "infer_peak_mb": round(infer_peak / 2**20),
        }
        print("STRUM_VRAM " + json.dumps(report))
        del pipe, dm, x
        torch.cuda.empty_cache()

    assert Path.cwd() == cwd
    assert names == EXPECTED_ENSEMBLE
    assert report["phase3"] and report["tom_refinement"] and report["v14_mc_head"]
    assert infer_peak < VRAM_LIMIT
