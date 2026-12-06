"""Real-release arm (R14): align a chart's drum part to a commercial recording and report the result.

`audio_time = chart_time + a` (`t2.overrides.align`). Two independent checks decide whether a recording counts:

1. The T15 aligner, chart drum hits against the recording (`align_release`): offset, residual, method gap,
   eight-window drift spread, the `aligned_within` 20 ms rule (judged by `offsets.judge`, R4 section 1).
2. A waveform cross-check that never reads the chart's notes (`waveform_check`): the recording against the
   chart's own audio (the sum of its stems). The lag of the recording against the chart audio, plus the chart's
   own drums-vs-drum-stems offset, must predict the aligner's offset, and the lag must stay constant over the
   song (same master, same tempo, no edit). This is an objective stand-in for listening; the by-ear check is
   left to the user.

`decide` combines length, both checks and the drift rules into a pass or a failure reason. The index
(`build_index`) holds only hashes, URLs, lengths and offsets; the audio is never copied into it.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from t2.bench.offsets import (
    OffsetRecord,
    SignalSpec,
    estimate_independent,
    sha256_file,
    stems_of,
)
from t2.overrides.align import ALIGNER_VERSION, SR, load_mono

#: a recording longer or shorter than the chart's audio by more than this is a different edit (seconds)
LENGTH_TOL_S = 10.0
#: the chart's own cut is exact for the one row that names its length (Money for Nothing, 5:41)
STRICT_LENGTH_TOL_S = 5.0
TOL_S = 0.020


@dataclass(slots=True)
class WaveformCheck:
    """Recording vs the chart's own audio, by waveform cross-correlation, over five windows."""

    global_lag_s: float | None = None  # recording_time = chart_audio_time + lag
    window_lags_s: list[float] = field(default_factory=list)
    window_corr: list[float] = field(
        default_factory=list
    )  # normalised correlation per window, 0..1
    spread_s: float | None = None  # max - min of window lags
    min_corr: float | None = None
    chart_drum_offset_s: float | None = (
        None  # chart drums vs the chart's own drum stems (R4 signal 1)
    )
    predicted_offset_s: float | None = None  # chart_drum_offset + global_lag
    aligner_offset_s: float | None = None
    prediction_error_s: float | None = None  # |predicted - aligner|
    reason: str = ""

    def to_dict(self) -> dict:
        return {k: (round(v, 5) if isinstance(v, float) else v) for k, v in asdict(self).items()}


def chart_audio_files(folder: Path) -> list[Path]:
    """Every full-length audio file of a chart folder except preview and crowd (what a player hears)."""
    out = []
    for p in sorted(Path(folder).iterdir()):
        if p.is_file() and p.suffix.lower() in (".ogg", ".opus", ".mp3", ".wav", ".flac"):
            if p.stem.lower() in ("preview", "crowd"):
                continue
            out.append(p)
    return out


def _env_lag(seg: np.ndarray, env: np.ndarray, centre: int, radius: int) -> tuple[int, float]:
    """Lag (frames) of `seg` inside `env` within centre +- radius frames, with the normalised correlation."""
    from scipy.signal import fftconvolve

    c = fftconvolve(env, seg[::-1], mode="full")
    lags = np.arange(-(len(seg) - 1), len(env))  # position in `env` where seg starts
    sel = (lags >= centre - radius) & (lags <= centre + radius)
    if not sel.any():
        return 0, 0.0
    i = int(np.argmax(np.where(sel, c, -np.inf)))
    pos = int(lags[i])
    lo, hi = max(pos, 0), min(pos + len(seg), len(env))
    a, b = env[lo:hi], seg[lo - pos : hi - pos]
    denom = float(np.sqrt((a**2).sum() * (b**2).sum())) or 1.0
    return pos, float(c[i] / denom)


def waveform_check(
    release: Path,
    chart_audio: Sequence[Path],
    *,
    chart_drum_offset_s: float | None = None,
    aligner_offset_s: float | None = None,
    window_s: float = 20.0,
    n_windows: int = 7,
    max_lag_s: float = 20.0,
) -> WaveformCheck:
    """Lag of `release` against the sum of `chart_audio`, from onset-envelope cross-correlation in `n_windows`
    windows of the chart audio, each searched over +-`max_lag_s` in the whole recording. No chart notes are read.

    The envelope (T15's log-mel flux) is used rather than the raw waveform: it survives a different master, EQ
    and the lossy encodes on both sides, which plain waveform correlation does not."""
    from t2.bench.offsets import load_sum
    from t2.overrides.align import FRAME_S, _flatten, onset_envelope

    out = WaveformCheck(chart_drum_offset_s=chart_drum_offset_s, aligner_offset_s=aligner_offset_s)
    rel = _flatten(onset_envelope(load_mono(Path(release), SR)))
    mix = _flatten(onset_envelope(load_sum(list(chart_audio), SR)))
    w = int(window_s / FRAME_S)
    if len(mix) < 2 * w or len(rel) < 2 * w:
        out.reason = "audio too short for the window check"
        return out
    starts = (np.linspace(0.06, 0.94, n_windows) * (len(mix) - w)).astype(int)
    # pass 1: each window searched over the whole +-max_lag_s; the median is the song's coarse lag
    wide = int(max_lag_s / FRAME_S)
    coarse = [_env_lag(mix[s0 : s0 + w], rel, int(s0), wide)[0] - int(s0) for s0 in starts]
    l0 = int(np.median(coarse))
    # pass 2: every window again within +-1 s of that lag; a window that cannot hold it shows as spread
    for s0 in starts:
        pos, corr = _env_lag(mix[s0 : s0 + w], rel, int(s0) + l0, int(1.0 / FRAME_S))
        out.window_lags_s.append((pos - int(s0)) * FRAME_S)
        out.window_corr.append(corr)
    out.global_lag_s = float(np.median(out.window_lags_s))
    out.spread_s = float(max(out.window_lags_s) - min(out.window_lags_s))
    out.min_corr = float(min(out.window_corr))
    if chart_drum_offset_s is not None:
        out.predicted_offset_s = chart_drum_offset_s + out.global_lag_s
        if aligner_offset_s is not None:
            out.prediction_error_s = abs(out.predicted_offset_s - aligner_offset_s)
    return out


@dataclass(slots=True)
class ReleaseResult:
    """One row of the arm: the recording, its lengths, both checks and the verdict."""

    row: int
    song: str
    url: str
    video_id: str
    channel: str
    audio: str  # path on F:, never committed
    audio_sha256: str
    chart_dir: str
    chart_sha256: str
    chart_audio_s: float
    release_s: float
    length_diff_s: float
    offset: OffsetRecord
    chart_drum_offset_s: float | None
    waveform: WaveformCheck
    passed: bool = False
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["offset"] = self.offset.to_dict()
        d["waveform"] = self.waveform.to_dict()
        return d


def duration_s(path: Path) -> float:
    import soundfile as sf

    try:
        return float(sf.info(str(path)).duration)
    except (RuntimeError, OSError):
        import subprocess

        r = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "csv=p=0",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        return float(r.stdout.strip())


def decide(
    *,
    length_diff_s: float,
    offset: OffsetRecord,
    waveform: WaveformCheck,
    strict_length: bool = False,
) -> tuple[bool, list[str]]:
    """Pass only when the length matches, the aligner accepts (aligned_within, drift spread <= 20 ms) and the
    waveform check agrees (constant lag, prediction within 20 ms). Every failed test is listed."""
    reasons: list[str] = []
    tol = STRICT_LENGTH_TOL_S if strict_length else LENGTH_TOL_S
    if abs(length_diff_s) > tol:
        reasons.append(
            f"length: upload differs from the chart audio by {length_diff_s:+.1f} s (limit {tol:.0f} s)"
        )
    if not offset.available:
        reasons.append("aligner: " + "; ".join(offset.reasons or ["no offset"]))
    else:
        if offset.window_spread_s is not None and offset.window_spread_s > TOL_S:
            reasons.append(f"drift: window spread {offset.window_spread_s * 1000:.1f} ms > 20 ms")
        if "drift_untested" in offset.flags:
            reasons.append("drift: untested by the aligner")
    if waveform.spread_s is None:
        reasons.append("waveform: no window lags (" + (waveform.reason or "no result") + ")")
    else:
        if waveform.spread_s > TOL_S:
            reasons.append(
                f"waveform: lag varies by {waveform.spread_s * 1000:.1f} ms over the song (edit or tempo change)"
            )
        if waveform.min_corr is not None and waveform.min_corr < 0.3:
            reasons.append(
                f"waveform: weak correlation {waveform.min_corr:.2f} (different recording or mix)"
            )
        if waveform.prediction_error_s is not None and waveform.prediction_error_s > TOL_S:
            reasons.append(
                f"waveform: chart-audio lag predicts {waveform.predicted_offset_s * 1000:.1f} ms, "
                f"aligner says {waveform.aligner_offset_s * 1000:.1f} ms"
            )
        elif waveform.prediction_error_s is None and offset.available:
            reasons.append("waveform: no prediction to compare with the aligner")
    return (not reasons), reasons


def align_release(
    chart_dir: Path,
    release: Path,
    *,
    row: int,
    song: str,
    url: str,
    video_id: str,
    channel: str,
    strict_length: bool = False,
    chart_audio_len_s: float | None = None,
    waveform_audio: Sequence[Path] | None = None,
) -> ReleaseResult:
    """Align one chart's Expert drums to `release` and run the waveform cross-check."""
    from t2.overrides.chart_ref import _chart_file, read_chart_part

    chart_dir = Path(chart_dir)
    times = read_chart_part(chart_dir, "drums", raw_sustains=True).times
    chart_audio = chart_audio_files(chart_dir)
    # `waveform_audio` swaps the envelope reference (R14b: a separated drum stem against the chart's drum stems)
    wf_audio = list(waveform_audio) if waveform_audio else chart_audio
    wf0 = waveform_check(Path(release), wf_audio)
    # The aligner searches +-1.5 s; the recording can start seconds away from the chart audio, so the waveform
    # envelope lag seeds it (rounded to 0.1 s) and the T15 aligner does the fine work around that seed.
    seed = round(wf0.global_lag_s or 0.0, 1) if (wf0.min_corr or 0) >= 0.15 else 0.0
    sig = SignalSpec("release_mix", [t + seed for t in times], [Path(release)])
    rec = estimate_independent([sig])
    if rec.a is not None:
        rec.a += seed
        rec.flags = [*rec.flags, f"seeded_by_envelope_lag_{seed:+.1f}s"]
    # the chart's own drums vs its drum stems: the chart-audio clock (R4 signal 1)
    stems = stems_of(chart_dir, "drums")
    own_signals = [SignalSpec("drums_stems", times, stems)] if stems else []
    own_signals.append(SignalSpec("chart_mix", times, chart_audio))
    own = estimate_independent(own_signals)
    wf = waveform_check(Path(release), wf_audio, chart_drum_offset_s=own.a, aligner_offset_s=rec.a)
    chart_len = chart_audio_len_s or max(duration_s(p) for p in chart_audio)
    rel_len = duration_s(Path(release))
    diff = rel_len - chart_len
    ok, reasons = decide(length_diff_s=diff, offset=rec, waveform=wf, strict_length=strict_length)
    return ReleaseResult(
        row=row,
        song=song,
        url=url,
        video_id=video_id,
        channel=channel,
        audio=str(release),
        audio_sha256=sha256_file(Path(release)),
        chart_dir=str(chart_dir),
        chart_sha256=sha256_file(_chart_file(chart_dir)),
        chart_audio_s=chart_len,
        release_s=rel_len,
        length_diff_s=diff,
        offset=rec,
        chart_drum_offset_s=own.a,
        waveform=wf,
        passed=ok,
        reasons=reasons,
    )


def build_index(results: Sequence[ReleaseResult], *, min_pass: int = 5) -> dict:
    """The arm's index: passing rows with their offsets and drift checks, failing rows with reasons.
    No audio and no chart notes, only paths on F:/M:, hashes, URLs and numbers."""
    passing = [r for r in results if r.passed]
    return {
        "arm": "release",
        "task": "R14",
        "aligner_version": ALIGNER_VERSION,
        "convention": "audio_time = chart_time + a",
        "n_rows": len(results),
        "n_pass": len(passing),
        "ac9_min": min_pass,
        "ac9_ok": len(passing) >= min_pass,
        "rows": [r.to_dict() for r in results],
    }


def write_index(index: dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(index, indent=1) + "\n", encoding="utf-8")


__all__ = [
    "ReleaseResult",
    "WaveformCheck",
    "align_release",
    "build_index",
    "chart_audio_files",
    "decide",
    "waveform_check",
    "write_index",
]
