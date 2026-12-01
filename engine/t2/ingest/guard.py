"""Input guard (R1): never score or analyse a drumless backing track by accident.

Why: T10d fed `t2 run` a lone Clone Hero `song.ogg`. In a CH folder with separately recorded stems,
`song.ogg` is the backing track with the stems taken out, so the drums were not in the input and
every score was below the random floor. Rules, applied by `t2 run` and the benches:

* a single audio file that has instrument stems beside it is refused (`check_lone_backing`), or,
  where the caller asks for it, replaced by the summed folder (`on_lone="sum"` in `resolve_input`);
* a summed mix holds every `drums_N` and leaves out `crowd`/`preview` (`stems_folder.scan`);
* the scored instrument must be non-silent in the input (`require_instrument`);
* the drum stem's median RMS is logged next to STRUM's in-envelope screen (`drum_envelope`,
  median of 1 s windows of the 22.05 kHz mono stem, in-envelope when >= 0.018). Out-of-envelope
  songs are reported, not dropped.
"""

from __future__ import annotations

from math import gcd
from pathlib import Path

import numpy as np

from t2.ingest import InputError
from t2.ingest import stems_folder as sf_mod

SILENT_DBFS = -50.0  # mean power below this counts as silence (same floor as t2.data.backing)
ENVELOPE_RMS = 0.018  # STRUM's operating envelope: median drum-stem RMS (SPEC AC9)
ENVELOPE_SR = 22050
_NOT_BACKING = (
    {a for aliases in sf_mod.ALIASES.values() for a in aliases} | set(sf_mod.MIX_NAMES) | {"rhythm"}
)


def lone_backing(path: Path) -> list[Path]:
    """Instrument stem files beside `path`, when `path` is a lone backing/other audio file.

    Empty when `path` is itself an instrument stem or a full-mix file (the caller chose it
    knowingly) or when nothing else is beside it.
    """
    path = Path(path)
    if sf_mod._base(path) in _NOT_BACKING:
        return []
    try:
        supplied, _mix, _extras = sf_mod.scan(path.parent)
    except OSError:
        return []
    return sorted({p for s in supplied.values() for p in s.files if p != path})


def check_lone_backing(path: Path) -> None:
    """Raise `InputError` when `path` is a lone backing file with instrument stems beside it."""
    beside = lone_backing(path)
    if beside:
        names = ", ".join(p.name for p in beside[:6]) + (" ..." if len(beside) > 6 else "")
        raise InputError(
            f"{Path(path).name} is a lone backing track: instrument stems sit beside it ({names}), "
            "so the instruments are not in this file",
            remedy=f"pass the folder {Path(path).parent} so every stem is summed into the mix",
        )


def mean_power_dbfs(audio: np.ndarray) -> float:
    p = float(np.mean(np.square(audio, dtype=np.float64))) if audio.size else 0.0
    return -200.0 if p <= 0 else 10 * float(np.log10(p))


def is_silent(files: list[Path]) -> bool:
    """True when the summed audio of `files` is silence (or nothing decodes)."""
    try:
        return mean_power_dbfs(sf_mod.sum_files(files, skip_bad=True)) <= SILENT_DBFS
    except Exception:  # noqa: BLE001 - undecodable counts as unusable
        return True


def require_instrument(folder: Path, instrument: str) -> list[Path]:
    """Audible files of `instrument` in `folder`. Raises `InputError` if there are none.

    For drums this means at least one non-silent `drums*` file; silent siblings are tolerated.
    A folder with a full-mix file and no stem for `instrument` passes (the mix is the input).
    """
    supplied, mix, _extras = sf_mod.scan(Path(folder))
    stem = supplied.get(instrument)
    if stem is None:
        if mix is not None:
            return [mix]
        raise InputError(
            f"no {instrument} stem in {folder}: the summed mix would not contain {instrument}",
            remedy=f"add a {instrument} stem, or score an instrument that is in the folder",
        )
    audible = [p for p in stem.files if not is_silent([p])]
    if not audible:
        raise InputError(
            f"every {instrument} file in {folder} is silent "
            f"({', '.join(p.name for p in stem.files)})",
            remedy="the scored instrument must be audible in the input; pick another song",
        )
    return audible


def strum_rms(audio: np.ndarray, sr: int) -> float | None:
    """STRUM's screen measure: median RMS of 1 s windows of the 22.05 kHz mono signal."""
    from scipy.signal import resample_poly

    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    if sr != ENVELOPE_SR:
        g = gcd(sr, ENVELOPE_SR)
        mono = resample_poly(mono, ENVELOPE_SR // g, sr // g)
    n = len(mono) // ENVELOPE_SR
    if n == 0:
        return None
    frames = mono[: n * ENVELOPE_SR].reshape(n, ENVELOPE_SR).astype(np.float64)
    return round(float(np.median(np.sqrt((frames**2).mean(axis=1)))), 6)


def drum_envelope(stem: Path) -> dict:
    """`{"drum_rms", "in_envelope", "envelope_rms"}` for a separated or supplied drum stem."""
    import soundfile as sf

    data, sr = sf.read(str(stem), dtype="float32", always_2d=True)
    rms = strum_rms(data, sr)
    return {
        "drum_rms": rms,
        "in_envelope": bool(rms is not None and rms >= ENVELOPE_RMS),
        "envelope_rms": ENVELOPE_RMS,
    }
