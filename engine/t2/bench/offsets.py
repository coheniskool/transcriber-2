"""The independent offset of `eval-v2` (R4 section 1): one offset per (song, arm), fixed before any detector
output is read.

The stage receives the chart's hit times and audio, never an `analysis.json`. `estimate_independent` walks the
signal list of the arm in order, judges each aligner result with `judge` (the table in R4 section 1, as amended
by R16b) and takes the first accepted one; it never falls back to a fitted offset. When every signal fails, the
song's primary cell is `offset unavailable` (`OffsetRecord.a is None`) with the aligner's reasons.

Convention: `audio_time = chart_time + a` (`t2.overrides.align`); the scorer compares `pred - a` to the chart.

Records are cached in a JSON-lines file keyed by the chart sha256, the audio sha256 of every signal and
`ALIGNER_VERSION`, so a scored run reads offsets and never recomputes them mid-run.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from t2.overrides.align import ALIGNER_VERSION, AlignResult, aligned_within, estimate_offset

TOL_S = 0.020
EDGE_S = 0.020
SENSITIVE_S = 0.010
AUDIO_SUFFIXES = (".ogg", ".opus", ".mp3", ".wav", ".flac")
MAX_MISSING_SHARE = 0.10


@dataclass(slots=True)
class SignalSpec:
    """One thing to align: the chart hit times against the audio files (summed when several)."""

    name: str  # e.g. "drums_stems", "mix", "non_drum:guitar", "registered", "separated_drums"
    ref_times: Sequence[float]
    audio: Sequence[Path]
    non_drum: bool = False


@dataclass(slots=True)
class OffsetRecord:
    """Everything R4 section 10 asks of a song's offset. `a` is None when no signal was accepted."""

    a: float | None = None
    source: str | None = None
    rule: str | None = None
    flags: list[str] = field(default_factory=list)
    ncc: float | None = None
    peak_ratio: float | None = None
    method_gap_s: float | None = None
    residual_median_s: float | None = None
    window_spread_s: float | None = None
    reasons: list[str] = field(default_factory=list)
    #: signal -> offset (s) for the other non-fallback signals, when asked for (R5 ruling 2026-12-01)
    alt_offsets: dict[str, float] = field(default_factory=dict)
    #: max |alt - a| over `alt_offsets`: how much the offset depends on the signal used. Recorded, no threshold.
    signal_dependence_s: float | None = None
    aligner_version: str = ALIGNER_VERSION

    @property
    def offset_signal(self) -> str | None:
        """Provenance field: which signal gave `a` (`mix` marks a fallback alignment)."""
        return self.source

    @property
    def available(self) -> bool:
        return self.a is not None

    def to_dict(self) -> dict:
        return asdict(self)


def judge(res: AlignResult, tol_s: float = TOL_S) -> tuple[bool, str, list[str]]:
    """(accepted, rule or reason, flags) for one aligner result, per the R4 section 1 table."""
    if abs(res.xcorr_offset_s) >= res.max_lag_s - EDGE_S:
        return (
            False,
            "align_edge: the xcorr lag is at the edge of the search window",
            ["align_edge"],
        )
    flags: list[str] = []
    if res.ok and aligned_within(res, tol_s):
        if res.peak_ratio < 1.05:
            flags.append("offset_ambiguous_accepted")
        if res.drift_check_weak:
            flags.append("drift_check_weak")
        if res.method_gap_s > SENSITIVE_S or (
            res.window_spread_s is not None and res.window_spread_s > SENSITIVE_S
        ):
            flags.append("pm25_sensitive")
        return True, "aligned_within", flags
    if (
        res.ok
        and res.method_gap_s <= tol_s
        and res.residual_median_s <= tol_s
        and not res.drift_tested
        and res.drift_note.startswith("too few hits")
    ):
        flags.append("drift_untested")
        if res.drift_check_weak:
            flags.append("drift_check_weak")
        if res.peak_ratio < 1.05:
            flags.append("offset_ambiguous_accepted")
        return True, "drift_untested", flags
    if res.ok:
        why = (
            f"ok but not within {tol_s * 1000:.0f} ms (residual {res.residual_median_s * 1000:.1f} ms, "
            f"method gap {res.method_gap_s * 1000:.1f} ms, spread "
            f"{(res.window_spread_s or 0) * 1000:.1f} ms)"
        )
        return False, why, []
    return False, res.reason or "refused", []


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_sum(paths: Sequence[Path], sr: int | None = None) -> np.ndarray:
    """Mono samples of the files summed with no delay and no normalisation (the `amix` assumption)."""
    from t2.overrides.align import SR, load_mono

    sr = sr or SR
    out: np.ndarray | None = None
    for p in paths:
        y = load_mono(Path(p), sr)
        if out is None:
            out = y.copy()
        else:
            n = max(len(out), len(y))
            out = np.pad(out, (0, n - len(out)))
            out[: len(y)] += y
    if out is None:
        raise ValueError("no audio files")
    return out


def run_signal(spec: SignalSpec) -> AlignResult:
    """The aligner on one signal, with `max_lag_s` 1.5 s and the T15 thresholds (R16b)."""
    return estimate_offset(list(spec.ref_times), load_sum(spec.audio))


def estimate_independent(
    signals: Sequence[SignalSpec],
    *,
    runner: Callable[[SignalSpec], AlignResult] = run_signal,
    record_alternates: bool = False,
) -> OffsetRecord:
    """The first accepted signal wins; no fallback to a fitted offset (R4 section 1)."""
    rec = OffsetRecord()
    for spec in signals:
        if not spec.ref_times or not all(Path(p).is_file() for p in spec.audio):
            rec.reasons.append(f"{spec.name}: no reference hits or audio file missing")
            continue
        res = runner(spec)
        ok, why, flags = judge(res)
        if not ok:
            rec.reasons.append(f"{spec.name}: {why}")
            continue
        rec.a = res.offset_s
        rec.source = spec.name
        rec.rule = why
        rec.flags = flags + (["offset_non_drum"] if spec.non_drum else [])
        rec.ncc, rec.peak_ratio = res.ncc, res.peak_ratio
        rec.method_gap_s, rec.residual_median_s = res.method_gap_s, res.residual_median_s
        rec.window_spread_s = res.window_spread_s
        if record_alternates:
            _alternates(rec, [x for x in signals if x is not spec and not x.non_drum], runner)
        return rec
    return rec


def _alternates(rec: OffsetRecord, others: Sequence[SignalSpec], runner) -> None:
    """Offsets of the other drum signals that the aligner accepts, kept as an estimate of signal dependence."""
    for spec in others:
        if (
            spec.name == rec.source
            or not spec.ref_times
            or not all(Path(p).is_file() for p in spec.audio)
        ):
            continue
        res = runner(spec)
        if judge(res)[0]:
            rec.alt_offsets[spec.name] = res.offset_s
    if rec.alt_offsets and rec.a is not None:
        rec.signal_dependence_s = max(abs(v - rec.a) for v in rec.alt_offsets.values())


def stems_of(folder: Path, prefix: str) -> list[Path]:
    """Chart-folder audio files whose stem name starts with `prefix` (`drums*`: drums_1, drums_2, ...)."""
    return sorted(
        p
        for p in Path(folder).iterdir()
        if p.is_file() and p.suffix.lower() in AUDIO_SUFFIXES and p.stem.lower().startswith(prefix)
    )


def summed_arm_signals(
    folder: Path,
    drum_times: Sequence[float],
    other_times: dict[str, Sequence[float]],
    mix: Path | None,
) -> list[SignalSpec]:
    """R4 signals for the summed-stems arm: drums vs the chart's `drums*` stems, drums vs the summed mix, then
    the busiest of guitar, bass, keys vs its own chart stem (flagged `offset_non_drum`)."""
    sigs: list[SignalSpec] = []
    drum_stems = stems_of(folder, "drums")
    if drum_times and drum_stems:
        sigs.append(SignalSpec("drums_stems", drum_times, drum_stems))
    if drum_times and mix is not None:
        sigs.append(SignalSpec("mix", drum_times, [mix]))
    for part, times in sorted(other_times.items(), key=lambda kv: -len(kv[1])):
        stems = stems_of(folder, part)
        if times and stems:
            sigs.append(SignalSpec(f"non_drum:{part}", times, stems, non_drum=True))
            break
    return sigs


def release_arm_signals(
    registered: OffsetRecord | None,
    drum_times: Sequence[float],
    separated_drums: Path | None,
) -> list[SignalSpec | OffsetRecord]:
    """Release arm: R14's registered offset first (a record), then chart drums vs the separated drums stem."""
    out: list[SignalSpec | OffsetRecord] = []
    if registered is not None:
        out.append(registered)
    if separated_drums is not None and drum_times:
        out.append(SignalSpec("separated_drums", drum_times, [separated_drums]))
    return out


# ── cache ───────────────────────────────────────────────────────────────────────


def cache_key(chart_sha: str, audio_shas: Sequence[str], arm: str) -> str:
    raw = json.dumps([chart_sha, sorted(audio_shas), arm, ALIGNER_VERSION])
    return hashlib.sha256(raw.encode()).hexdigest()


class OffsetCache:
    """`offsets.jsonl`: one `{key, ...record}` per line. Reads never recompute."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._rows: dict[str, dict] = {}
        if self.path.is_file():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self._rows[row["key"]] = row

    def get(self, key: str) -> OffsetRecord | None:
        row = self._rows.get(key)
        if row is None:
            return None
        return OffsetRecord(**{k: v for k, v in row.items() if k != "key"})

    def put(self, key: str, rec: OffsetRecord) -> None:
        row = {"key": key, **rec.to_dict()}
        self._rows[key] = row
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")


def headline_blocked(n_songs: int, n_missing: int) -> bool:
    """R4 section 1: more than 10% of a set without an offset blocks the run's headline."""
    return n_songs > 0 and n_missing / n_songs > MAX_MISSING_SHARE
