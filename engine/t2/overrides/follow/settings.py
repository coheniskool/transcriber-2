"""Settings for the tempo-following tab aligner (R18b, design section 5).

Every threshold marked DEV-TUNED was set on two songs (Black Dog, Gallows Pole) and nothing else;
R18b-run must re-measure them before they count as settled.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

FOLLOW_VERSION = "r18c-1"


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
    # Null test (R18b-null): a part is accepted only when its real kappa beats the 95th percentile of the
    # null alignments (relabelled, shuffled, audio shifted; `null_k` replicates cycled over the three
    # kinds) by `null_margin` (kappa units). K and seed make the verdict deterministic. DEV-TUNED margin,
    # set on synthetic controls and library material only (tasks/findings/R18b-null.md).
    # null_k = 0 turns the null off (the old, selection-biased rule); never do that for real use.
    null_k: int = 21
    null_seed: int = 0
    null_margin: float = 0.05
    # floor of the null spread in the z-score, so a tiny spread cannot blow up z
    null_min_std: float = 0.02
    null_coarse_only: bool = True  # altered-tab nulls re-warp on the coarse pass only
    # Silence-aware start (R18c): before the DTW, the stem's leading/trailing silence (frame RMS below
    # `silence_rms_frac` of the stem's own 95th percentile) and the tab's leading time with no events are
    # cut, each only when at least `silence_min_s` long, keeping `silence_margin_s` of lead. All times are
    # mapped back to the original timelines. DEV-TUNED on one song (Stairway To Heaven, 264 s lead-in).
    trim_silence: bool = True
    silence_rms_frac: float = 0.02
    silence_min_s: float = 10.0
    silence_margin_s: float = 2.0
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
        if self.null_k < 0 or self.null_margin < 0 or self.null_min_std <= 0:
            raise ValueError("null_k and null_margin must be >= 0 and null_min_std > 0")
        if (
            not 0.0 <= self.silence_rms_frac < 1.0
            or self.silence_min_s < 0
            or self.silence_margin_s < 0
        ):
            raise ValueError(
                "silence_rms_frac must be in [0, 1); silence_min_s, silence_margin_s >= 0"
            )
        if self.cluster_s < 0:
            raise ValueError("cluster_s must be >= 0")

    @property
    def fps(self) -> float:
        """Fine frames per second."""
        return self.sr / self.hop
