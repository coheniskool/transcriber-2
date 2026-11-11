"""Result type of the STRUM drum adapter (T10a implements `strum_drums.transcribe_drums`, T10b calls it).

Why a separate module: the stage (`t2.detect.drums`) and the adapter must agree on this shape without
importing each other, so the stage works before the adapter lands.
"""

from dataclasses import dataclass, field

from t2.schema.events import DrumHit


@dataclass
class DrumResult:
    """What `transcribe_drums(stem, *, tempo_bpm, phase_offset_ms, device)` returns."""

    hits: list[DrumHit] = field(default_factory=list)
    device_used: str = "cpu"
    peak_vram_mb: float | None = None
    seconds: float = 0.0
