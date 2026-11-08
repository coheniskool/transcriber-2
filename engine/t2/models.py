"""`t2 models fetch`: download STRUM's checkpoints from Hugging Face.

Why: STRUM's weights (~1.8 GB, MIT) live on HF `opria123/strum`, not in git. They
go to T2_DATA/models/strum/checkpoints in the layout STRUM's code expects
(`checkpoints/drums_v14/best.pt`, ...), which differs from the HF repo layout
(`drums/drums_v14/best.pt`); the mapping below is copied from STRUM's own
`scripts/push_to_hf.py`.

The HF revision is pinned to a commit, so the sizes and sha256 recorded in
`manifest.json` after a verified download stay valid: a second run checks only
local file sizes and makes no network call. Downloads resume from `.part` files.
Scope: STRUM checkpoints only; separation weights are fetched elsewhere.
"""

import hashlib
import json
import os
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from filelock import FileLock

from t2 import config
from t2.emit import emit

REPO_ID = "opria123/strum"
# HF commit of opria123/strum checked on 2026-11-08 (lastModified 2026-05-10).
REVISION = "6f8997f53c6eb04e0cb38f679c593d27ae89ab7f"

# (path in the HF repo, path under checkpoints/ that STRUM loads), from push_to_hf.py @ 9f420cb.
FILES: tuple[tuple[str, str], ...] = (
    ("drums/drums_v14/best.pt", "drums_v14/best.pt"),
    ("drums/drums_mc_onset/best.pt", "drums_mc_onset/best.pt"),
    ("drums/drums_phase3/best.pt", "drums_phase3/best.pt"),
    ("drums/drums_cymbal_onset/best_union_f1.pt", "drums_cymbal_onset/best_union_f1.pt"),
    ("drums/tom_refinement_demucs/best.pt", "tom_refinement_demucs/best.pt"),
    *(
        (f"drums_classifier_ensemble/{name}/best_f1.pt", f"{name}/best_f1.pt")
        for name in (
            "onset_classifier",
            "onset_classifier_v4",
            "onset_classifier_v6",
            "onset_classifier_v12_clean",
            "onset_classifier_v12c_community",
            "onset_classifier_v15",
            "onset_classifier_v16",
            "onset_classifier_v17",
        )
    ),
    ("guitar/guitar_v2_onset/best.pt", "guitar_v2/guitar_v2_onset/best.pt"),
    ("guitar/fret_mapper_v4.pt", "fret_mapper_v4.pt"),
    ("section_classifier/best.pt", "section_classifier/best.pt"),
)

CHUNK = 1024 * 1024
PROGRESS_EVERY_S = 1.0


@dataclass(frozen=True)
class Expected:
    """What HF says a file should be."""

    size: int
    sha256: str | None


Metadata = Callable[[list[str]], dict[str, Expected]]
Downloader = Callable[[str, Path, int], None]  # (hf_path, part_file, expected_size)


def strum_dir() -> Path:
    """STRUM's working folder: holds checkpoints/, manifest.json and the configs link."""
    return config.models_dir() / "strum"


def checkpoints_dir() -> Path:
    """Where STRUM's checkpoints live, in STRUM's own layout."""
    return strum_dir() / "checkpoints"


def hf_metadata(paths: list[str]) -> dict[str, Expected]:
    """Ask the HF API for size and LFS sha256 of each file at the pinned revision."""
    from huggingface_hub import HfApi

    infos = HfApi().get_paths_info(REPO_ID, paths, revision=REVISION)
    out = {}
    for info in infos:
        lfs = getattr(info, "lfs", None)
        out[info.path] = Expected(size=int(info.size), sha256=lfs.sha256 if lfs else None)
    missing = set(paths) - set(out)
    if missing:
        raise RuntimeError(f"not on HF at {REVISION[:8]}: {sorted(missing)}")
    return out


def http_download(hf_path: str, part: Path, expected_size: int) -> None:
    """Download one file into `part`, resuming from its current size."""
    from huggingface_hub import hf_hub_url

    url = hf_hub_url(REPO_ID, hf_path, revision=REVISION)
    have = part.stat().st_size if part.exists() else 0
    if have > expected_size:
        part.unlink()
        have = 0
    if have == expected_size:
        return
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    with urllib.request.urlopen(req, timeout=60) as resp:
        if have and resp.status != 206:  # server ignored the range: start over
            have = 0
        mode = "ab" if have else "wb"
        last = 0.0
        with part.open(mode) as f:
            while chunk := resp.read(CHUNK):
                f.write(chunk)
                have += len(chunk)
                now = time.monotonic()
                if now - last >= PROGRESS_EVERY_S or have == expected_size:
                    last = now
                    emit(
                        type="progress",
                        stage="models",
                        file=hf_path,
                        bytes=have,
                        total=expected_size,
                        pct=round(100 * have / expected_size, 1),
                    )


def sha256_of(path: Path) -> str:
    """Hash a file in chunks."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def _load_manifest(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"revision": REVISION, "files": {}}
    if data.get("revision") != REVISION:  # pin changed: old hashes say nothing
        return {"revision": REVISION, "files": {}}
    return data


def _save_manifest(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _verified(dest: Path, exp: Expected, manifest: dict, local: str) -> bool:
    """True when the file is present at the right size and its hash was checked before."""
    rec = manifest["files"].get(local)
    return (
        dest.is_file()
        and dest.stat().st_size == exp.size
        and rec is not None
        and rec.get("size") == exp.size
        and rec.get("sha256") == exp.sha256
    )


def fetch(
    root: Path | None = None,
    *,
    verify: bool = False,
    metadata: Metadata = hf_metadata,
    download: Downloader = http_download,
) -> dict:
    """Make every STRUM checkpoint present and verified under `root`; return a summary.

    `verify` re-hashes files already recorded. `metadata` and `download` are
    injectable so tests run without the network.
    """
    root = root or strum_dir()
    ckpt = root / "checkpoints"
    ckpt.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    summary = {"downloaded": 0, "present": 0, "downloaded_bytes": 0, "total_bytes": 0}

    with FileLock(str(root / ".fetch.lock")):
        manifest = _load_manifest(manifest_path)
        recorded = {
            local: Expected(rec["size"], rec.get("sha256"))
            for local, rec in manifest["files"].items()
            if "size" in rec
        }
        # Offline fast path: every file already recorded at this pinned revision.
        if all(local in recorded for _, local in FILES):
            expected = {hf: recorded[local] for hf, local in FILES}
        else:
            expected = metadata([hf for hf, _ in FILES])

        for hf_path, local in FILES:
            exp = expected[hf_path]
            dest = ckpt / local
            summary["total_bytes"] += exp.size
            if _verified(dest, exp, manifest, local) and not verify:
                summary["present"] += 1
                emit(type="info", stage="models", file=local, status="present", size=exp.size)
                continue
            # On disk but not recorded (or --verify): hash it rather than download again.
            if (
                dest.is_file()
                and dest.stat().st_size == exp.size
                and (exp.sha256 is None or sha256_of(dest) == exp.sha256)
            ):
                manifest["files"][local] = {"size": exp.size, "sha256": exp.sha256}
                _save_manifest(manifest_path, manifest)
                summary["present"] += 1
                emit(type="info", stage="models", file=local, status="present", size=exp.size)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            part = dest.with_name(dest.name + ".part")
            t0 = time.monotonic()
            start_bytes = part.stat().st_size if part.exists() else 0
            download(hf_path, part, exp.size)
            got = part.stat().st_size if part.exists() else -1
            if got != exp.size:
                part.unlink(missing_ok=True)
                raise RuntimeError(f"{hf_path}: size {got} != expected {exp.size}")
            if exp.sha256 is not None and (digest := sha256_of(part)) != exp.sha256:
                part.unlink()
                raise RuntimeError(f"{hf_path}: sha256 {digest} != expected {exp.sha256}")
            os.replace(part, dest)
            manifest["files"][local] = {"size": exp.size, "sha256": exp.sha256}
            _save_manifest(manifest_path, manifest)
            summary["downloaded"] += 1
            summary["downloaded_bytes"] += exp.size - start_bytes
            emit(
                type="info",
                stage="models",
                file=local,
                status="downloaded",
                size=exp.size,
                seconds=round(time.monotonic() - t0, 1),
            )
    return summary


def add_parser(sub) -> None:
    """Register `t2 models fetch` on the CLI's subparsers."""
    models = sub.add_parser("models", help="manage model weights")
    msub = models.add_subparsers(dest="models_command", required=True)
    f = msub.add_parser("fetch", help="download STRUM checkpoints to T2_DATA/models/strum")
    f.add_argument("--verify", action="store_true", help="re-hash files already downloaded")
    f.set_defaults(func=_cmd_fetch)


def _cmd_fetch(args) -> int:
    t0 = time.monotonic()
    try:
        summary = fetch(verify=args.verify)
    except Exception as e:  # noqa: BLE001 - report to the app as an error line
        emit(type="error", command="models fetch", message=str(e)[:500])
        return 1
    emit(
        type="done",
        command="models fetch",
        dir=str(strum_dir()),
        seconds=round(time.monotonic() - t0, 1),
        **summary,
    )
    return 0
