"""Settings for the tempo-following tab aligner (R18b, design section 5).

Every threshold marked DEV-TUNED was set on two songs (Black Dog, Gallows Pole) and nothing else;
R18b-run must re-measure them before they count as settled.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

FOLLOW_VERSION = "r18b-1"


@dataclass(frozen=True, slots=True)
class FollowSettings:
    # Frame grid: hop 512 at 22.05 kHz = 23.2 ms; the coarse pass pools `coarse` frames (93 ms).
    sr: int = 22050
    hop: int = 512
    coarse: int = 4
    band_s: float = 0.35
    # Event clustering (same 30 ms as the existing drum clustering).
    cluster_s: float = 0.030
    # Matching window: sigma = clip(sigma_frac * local IOI, min, max); candidates within window_sigmas.
    sigma_frac: float = 0.4
    sigma_min_s: float = 0.030
    sigma_max_s: float = 0.150
    window_sigmas: float = 2.5
    w_content: float = 0.8
    w_time: float = 0.5
    pitched_chroma_weight: float = 0.6  # the onset term gets 1 - this
    # Chroma rotations tried on the coarse pass (not spiked; a non-zero choice is reported).
    transpositions: tuple[int, ...] = (0, -1, 1, -2, 2)
    # DEV-TUNED on two songs (design section 3).
    min_kappa_song: float = 0.30
    min_kappa_part: float = 0.30
    min_part_events: int = 32
    # DEV-TUNED: spike definition of a covered section.
    section_min_placement: float = 0.5
    section_min_agreement: float = 0.5
    rhythm_ratio_tol: float = 1.25  # dev-chosen, not tuned
    tab_only: Literal["drop", "emit_flagged"] = "drop"
    audio_only: Literal["drop", "keep"] = "drop"  # inside covered sections only
    warp_parts: tuple[str, ...] | None = None  # None = every part present

    def __post_init__(self) -> None:
        if self.hop <= 0 or self.sr <= 0 or self.coarse < 1:
            raise ValueError("sr, hop and coarse must be positive")
        if not 0.0 <= self.pitched_chroma_weight <= 1.0:
            raise ValueError("pitched_chroma_weight must be in [0, 1]")
        if self.sigma_min_s > self.sigma_max_s:
            raise ValueError("sigma_min_s must not exceed sigma_max_s")
        if self.cluster_s < 0:
            raise ValueError("cluster_s must be >= 0")

    @property
    def fps(self) -> float:
        """Fine frames per second."""
        return self.sr / self.hop
