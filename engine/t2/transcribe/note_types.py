"""Result type of the STRUM guitar/bass adapter (T11).

Kept apart from the adapter so the stage can be imported and tested without loading STRUM or torch
(same reason as `drum_types`).
"""

from dataclasses import dataclass, field

from t2.schema.events import Note


@dataclass
class NoteResult:
    """What `strum_guitar.transcribe_guitar` / `transcribe_bass` return. Note times are audio seconds."""

    notes: list[Note] = field(default_factory=list)
    device_used: str = "cpu"
    peak_vram_mb: float | None = None
    seconds: float = 0.0
    #: Why the device changed (e.g. CUDA out of memory, re-ran on CPU); None when it did not.
    fallback: str | None = None
    #: STRUM's own warnings during the call (it logs and carries on instead of raising).
    warnings: list[str] = field(default_factory=list)
    #: Fields or notes the adapter dropped, counted by reason.
    dropped: dict[str, int] = field(default_factory=dict)
    #: What shaped the result (backend, checkpoints, fret mapper in use, env), for provenance.
    settings: dict[str, object] = field(default_factory=dict)
