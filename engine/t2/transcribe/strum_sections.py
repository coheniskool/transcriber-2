"""STRUM song-structure adapter (T13b): full mix -> `Section`s in audio time.

Calls `ChartEnhancer.detect_song_sections` from the vendored STRUM, unmodified, through
`strum_loader`. This is the function STRUM's chart pipeline uses to write `[section ...]` events.

Final signature:

    detect_sections(mix, *, tempo_bpm, phase_offset_ms=0.0, device="auto") -> SectionResult

Findings (details in `tasks/findings/T13b.md`):

- **Not the "section classifier".** `src/inference/section_router.py` and the `section_classifier`
  checkpoint label 1-second windows by *playing style* (silence, constant_strum, chord_stab,
  lead_line, single_notes, mixed) to route guitar/bass onset detection. They say nothing about verse
  or chorus, and are not used here. Song structure comes from `ChartEnhancer.detect_song_sections`,
  a librosa heuristic: chroma + MFCC self-similarity novelty peaks (>= 8 s apart, none within 5 s of
  either end), boundaries rounded to the nearest beat of a constant `tempo_bpm`, then labelled by
  position and RMS energy.
- **Inputs.** Audio (the full mix, loaded mono at 22.05 kHz) and `tempo_bpm` (only used to round
  boundaries). `phase_offset_ms` and `device` are accepted so T13c can pass STRUM's tempo dict
  through, but STRUM ignores both: the rounding is relative to t = 0, not to the first downbeat, so a
  boundary can sit up to half a beat from the true beat grid. CPU only, so no GPU lock and no
  `strum_workdir()` are needed (no cwd-relative paths are read).
- **Labels.** Intro, Verse, Chorus, Bridge, Outro. STRUM numbers repeats itself and leaves the first
  one bare ("Verse", "Verse 2", "Chorus", "Chorus 2"); we keep that text unchanged.
- **Audio time.** Times are seconds from the start of the audio passed in. STRUM applies no phase
  shift here. The last section's end is replaced with the real file duration (STRUM rounds it to a
  beat).
- **Confidence is None.** The heuristic produces no probability.
- **Fail loudly.** STRUM can fail inside librosa (unreadable file) or return nothing; both raise
  `SectionDetectionError` with a remedy.
"""

import contextlib
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from t2.schema.events import Section
from t2.transcribe import strum_loader

DETECTOR = "strum.sections"
#: Bumped whenever the mapping or the call changes what the sections mean (cache key input).
ADAPTER_VERSION = "1"

#: The names STRUM's heuristic can produce (before its own " N" numbering suffix).
KNOWN_BASE_LABELS = ("Intro", "Verse", "Chorus", "Bridge", "Outro")


class SectionDetectionError(RuntimeError):
    """STRUM could not detect sections; `remedy` says what to do."""

    def __init__(self, message: str, remedy: str):
        super().__init__(message)
        self.remedy = remedy


@dataclass
class SectionResult:
    sections: list[Section] = field(default_factory=list)
    device_used: str = "cpu"
    peak_vram_mb: float | None = None
    seconds: float = 0.0
    warnings: list[str] = field(default_factory=list)
    settings: dict[str, Any] = field(default_factory=dict)


class _Capture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(record.getMessage().strip())


@contextlib.contextmanager
def _captured_warnings():
    handler = _Capture()
    lg = logging.getLogger("chart_enhancer")
    lg.addHandler(handler)
    try:
        yield handler.lines
    finally:
        lg.removeHandler(handler)


def _load_enhancer(tempo_bpm: float):
    """STRUM's `ChartEnhancer` (loading the batch pipeline puts STRUM's scripts on sys.path)."""
    import importlib

    strum_loader.load_batch_pipeline()
    module = importlib.import_module("chart_enhancer")
    return module.ChartEnhancer(tempo_bpm=tempo_bpm)


def map_sections(
    strum_sections, duration: float | None = None
) -> tuple[list[Section], dict[str, int]]:
    """STRUM `Section(name, start_time, end_time)` -> schema `Section`s, sorted, plus drop counts.

    Zero-length or inverted sections (two boundaries rounded to the same beat) are dropped and the
    previous section runs to the next start, so the sections stay contiguous. The last end becomes
    `duration` (the real file length) when given and later than the last start.
    """
    dropped: dict[str, int] = {}
    kept: list[tuple[float, str]] = []
    ordered = sorted(strum_sections, key=lambda s: s.start_time)
    for s in ordered:
        start = round(float(s.start_time), 3)
        if float(s.end_time) <= float(s.start_time) or (kept and start <= kept[-1][0]):
            dropped["empty"] = dropped.get("empty", 0) + 1
            continue
        kept.append((start, str(s.name)))
    out: list[Section] = []
    for i, (start, name) in enumerate(kept):
        if i + 1 < len(kept):
            end = kept[i + 1][0]
        else:
            last_end = float(ordered[-1].end_time)
            end = round(duration, 3) if duration and duration > start else round(last_end, 3)
        out.append(Section(start=start, name=name, end=end, confidence=None))
    return out, dropped


def detect_sections(
    mix: Path, *, tempo_bpm: float, phase_offset_ms: float = 0.0, device: str = "auto"
) -> SectionResult:
    """Detect song sections in the full `mix` with STRUM's structure heuristic.

    `tempo_bpm` (use `strum_drums.strum_tempo(mix)["tempo_bpm"]`) only sets the beat that boundaries
    are rounded to. `phase_offset_ms` and `device` are accepted but unused (STRUM ignores the phase
    here and the code runs on CPU); they are recorded in `settings`. Times are audio seconds.
    Raises `SectionDetectionError` when the file is missing or STRUM yields nothing.
    """
    mix = Path(mix)
    if not mix.is_file():
        raise SectionDetectionError(f"audio not found: {mix}", remedy="check the song path")
    if not tempo_bpm or tempo_bpm <= 0:
        raise SectionDetectionError(
            f"invalid tempo {tempo_bpm!r}", remedy="run the tempo stage first"
        )

    started = time.perf_counter()
    exc: BaseException | None = None
    strum_sections = None
    duration: float | None = None
    with _captured_warnings() as lines:
        try:
            enhancer = _load_enhancer(float(tempo_bpm))
            strum_sections = enhancer.detect_song_sections(str(mix.resolve()))
            with contextlib.suppress(Exception):
                import librosa

                duration = float(librosa.get_duration(path=str(mix.resolve())))
        except Exception as e:  # noqa: BLE001 - STRUM/librosa can raise anything
            exc = e
        warnings = list(lines)
    seconds = round(time.perf_counter() - started, 2)

    if exc is not None or not strum_sections:
        detail = (str(exc) if exc else "") or "; ".join(warnings[-3:]) or "no sections returned"
        raise SectionDetectionError(
            f"STRUM section detection failed: {detail[:300]}",
            remedy="check the audio decodes (try a wav copy); run `t2 doctor`",
        )
    sections, dropped = map_sections(strum_sections, duration)
    if not sections:
        raise SectionDetectionError(
            "STRUM returned only empty sections", remedy="check the audio is not silent"
        )
    settings = {
        "tempo_bpm": round(float(tempo_bpm), 3),
        "phase_offset_ms": round(float(phase_offset_ms), 2),
        "phase_used": False,
        "device_requested": device,
        "method": "chart_enhancer.detect_song_sections",
        "dropped": dropped,
        "confidence": "none (STRUM's heuristic gives no probability)",
        "adapter_version": ADAPTER_VERSION,
    }
    return SectionResult(
        sections=sections,
        device_used="cpu",
        peak_vram_mb=None,
        seconds=seconds,
        warnings=warnings,
        settings=settings,
    )
