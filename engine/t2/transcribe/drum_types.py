"""Result type of the STRUM drum adapter (T10a implements `strum_drums.transcribe_drums`, T10b calls it).

Why a separate module: the stage (`t2.detect.drums`) and the adapter must agree on this shape without
importing each other (or loading STRUM and torch), so the stage works before the adapter lands.
"""

from dataclasses import dataclass, field

from t2.schema.events import DrumHit


@dataclass
class DrumResult:
    """What `transcribe_drums(stem, *, tempo_bpm, phase_offset_ms, device)` returns.

    The first four fields are the T10 interface; the rest (added by T10a) default to empty so a fake
    adapter may leave them out.
    """

    hits: list[DrumHit] = field(default_factory=list)
    device_used: str = "cpu"
    peak_vram_mb: float | None = None
    seconds: float = 0.0
    #: Why the device changed (e.g. CUDA out of memory, re-ran on CPU); None when it did not.
    fallback: str | None = None
    #: STRUM's own warnings during the call (its passes log and carry on instead of raising).
    warnings: list[str] = field(default_factory=list)
    #: Hits the adapter dropped, counted by reason.
    dropped: dict[str, int] = field(default_factory=dict)
    #: What shaped the result (models loaded, flags, grid phase), for provenance.
    settings: dict[str, object] = field(default_factory=dict)
    #: R21e: STRUM's snapped time per hit (same order as `hits`); `hits[i].time` is the pre-snap onset
    #: when one matched. Empty when the adapter does not know (fakes, v4 files).
    strum_times: list[float] = field(default_factory=list)
    #: R21e: onset-timed vs rule-added counts (`rule_added_share`), for every run's drum stats.
    stats: dict[str, object] = field(default_factory=dict)
