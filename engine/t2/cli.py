"""`t2` command line entry point."""

import argparse
import platform
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from t2 import config, models
from t2.bench import charts_bench as bench_charts
from t2.bench import drum_score as bench_drums
from t2.bench import eval_run as bench_eval_v2
from t2.bench import piano_mix as bench_piano_mix
from t2.bench import piano_stem as bench_piano_stem
from t2.bench import separation as bench_separation
from t2.bench import tempo_bench as bench_tempo
from t2.charts import diff as chart_diff
from t2.charts import export_cli
from t2.charts import lint as chart_lint
from t2.data import ch_index
from t2.emit import emit
from t2.gate import batch as gate_batch
from t2.notation import cli as notation_cli
from t2.overrides import cli as override_cli
from t2.ratings import build as ratings_build
from t2.review import cli as review_cli
from t2.separate import cli as separate_cli
from t2.style import index as style_index
from t2.tempo import cli as tempo_cli
from t2.tempo import reference as tempo_reference

GB = 1024**3


def _torch_info() -> dict:
    """Report torch/CUDA/GPU state; missing pieces are reported, never raised."""
    try:
        import torch
    except Exception as e:  # noqa: BLE001 - doctor must never crash
        return {"torch": None, "torch_error": str(e)[:200], "cuda_available": False}
    info: dict = {
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": False,
    }
    try:
        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["gpu_vram_gb"] = round(props.total_memory / GB, 2)
    except Exception as e:  # noqa: BLE001 - doctor must never crash
        info["gpu_error"] = str(e)[:200]
    return info


def _ffmpeg_info() -> dict:
    """Locate ffmpeg on PATH and read its version line."""
    path = shutil.which("ffmpeg")
    if not path:
        return {"ffmpeg": None}
    try:
        out = subprocess.run(
            [path, "-version"], check=False, capture_output=True, text=True, timeout=15
        ).stdout.splitlines()
        version = out[0] if out else None
    except Exception as e:  # noqa: BLE001 - doctor must never crash
        version = f"error: {e}"[:200]
    return {"ffmpeg": path, "ffmpeg_version": version}


def _data_info() -> dict:
    """Report the data root, whether it exists, and free space on its drive."""
    root = config.data_root()
    info: dict = {"t2_data": str(root), "t2_data_exists": root.exists(), "free_gb": None}
    probe = root
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        info["free_gb"] = round(shutil.disk_usage(probe).free / GB, 1)
    except Exception as e:  # noqa: BLE001 - doctor must never crash
        info["free_error"] = str(e)[:200]
    return info


def doctor() -> int:
    """Emit one info line per check, then done. Always exits 0 unless the CLI itself breaks."""
    emit(
        type="info",
        check="python",
        version=platform.python_version(),
        executable=sys.executable,
    )
    emit(type="info", check="torch", **_torch_info())
    emit(type="info", check="ffmpeg", **_ffmpeg_info())
    emit(type="info", check="data", **_data_info())
    emit(type="done", command="doctor")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments and dispatch the subcommand."""
    parser = argparse.ArgumentParser(prog="t2", description="Transcriber 2.0 engine")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="report environment: Python, torch/CUDA, GPU, ffmpeg, data root")
    models.add_parser(sub)
    run_p = sub.add_parser("run", help="ingest, separate, write the analysis.json skeleton")
    run_p.add_argument("audio", help="audio file, stems folder, or YouTube URL")
    run_p.add_argument("--out", type=Path, required=True, help="song folder to write into")
    run_p.add_argument(
        "--force", nargs="+", default=[], metavar="STAGE", help="re-run these stages and later ones"
    )
    override_cli.add_run_args(run_p)
    tempo_reference.add_run_args(run_p)
    run_p.add_argument(
        "--level-overrides",
        type=Path,
        default=None,
        help="per-song tempo level override file (default: env T2_LEVEL_OVERRIDES or <data>/tempo_level_overrides.json)",
    )
    run_p.set_defaults(func=_run)
    separate_cli.add_parser(sub)
    data_p = sub.add_parser("data", help="reference datasets and library index")
    data_sub = data_p.add_subparsers(dest="data_command", required=True)
    data_p._t2_sub = data_sub  # ch_index.register reuses this subparser group
    data_sub.add_parser("list-refs", help="count Slakh and Tier C reference songs").set_defaults(
        func=_list_refs
    )
    ch_index.register(sub)
    gate_batch.register(sub)
    ratings_build.register(sub)
    schema_p = sub.add_parser("schema", help="analysis.json JSON Schema")
    schema_sub = schema_p.add_subparsers(dest="schema_command", required=True)
    export_p = schema_sub.add_parser("export", help="write the generated JSON Schema")
    export_p.add_argument("--out", type=Path, default=None, help="default: print to stdout")
    export_p.set_defaults(func=_schema_export)
    bench_separation.register(sub)
    bench_piano_stem.register(sub)
    bench_piano_mix.register(sub)
    bench_drums.register(sub)
    bench_eval_v2.register(sub)
    bench_charts.register(sub)
    bench_tempo.register(sub)
    override_cli.register(sub)
    tempo_cli.register(sub)
    tempo_reference.register(sub)
    chart_diff.register(sub)
    style_index.register(sub)
    notation_cli.register(sub)
    export_cli.register(sub)
    chart_lint.register(sub)
    review_cli.register(sub)
    args = parser.parse_args(argv)
    if args.command == "doctor":
        return doctor()
    return args.func(args) if hasattr(args, "func") else 2


def _schema_export(args: argparse.Namespace) -> int:
    """Write `json_schema()` (T24 generates TypeScript types from it). Lazy import, like `_list_refs`."""
    from t2.schema.io import schema_text

    if args.out is None:
        sys.stdout.write(schema_text())
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(schema_text(), encoding="utf-8", newline="\n")
        emit(type="done", command="schema export", path=str(args.out))
    return 0


def _run(args: argparse.Namespace) -> int:
    """Lazy import so `t2 doctor` never loads the separation stack."""
    from t2.pipeline import run_song

    return run_song(
        args.audio,
        args.out,
        tuple(args.force),
        overrides=override_cli.specs_from_run_args(args),
        reference_tempo=args.reference_tempo,
        reference_part=args.reference_part,
        level_overrides=args.level_overrides,
    )


def _list_refs(_args: argparse.Namespace) -> int:
    """Lazy import so `t2 doctor` never loads dataset code."""
    from t2.data.refs import list_refs

    return list_refs()


if __name__ == "__main__":
    sys.exit(main())
