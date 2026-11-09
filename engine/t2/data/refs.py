"""`t2 data list-refs`: counts for the M1 reference sets."""

from __future__ import annotations

from pathlib import Path

from t2.data import slakh, tierc
from t2.emit import emit


def refs_summary(slakh_root: Path | None = None) -> dict:
    """Counts for Slakh (piano-in-band, sample rates) and Tier C (songs with audio)."""
    root = Path(slakh_root) if slakh_root else slakh.default_root()
    tracks = list(slakh.iter_tracks(root))
    band = [t for t in tracks if t.is_piano_in_band()]
    sets = {}
    if root.is_dir():
        for child in sorted(
            p
            for p in root.iterdir()
            if p.is_dir() and not p.name.startswith(".") and p.name != "omitted"
        ):
            ts = list(slakh.iter_tracks(child))
            if ts:
                pb = [t for t in ts if t.is_piano_in_band()]
                sets[child.name] = {
                    "tracks": len(ts),
                    "piano_in_band": len(pb),
                    "sample_rates": sorted({t.sample_rate for t in ts}),
                    "piano_in_band_44100": sum(t.sample_rate == 44100 for t in pb),
                }
    fixtures = tierc.load_tier_c()
    full, excerpts, total = tierc.count_with_audio(fixtures)
    return {
        "slakh_root": str(root),
        "slakh_sets": sets,
        "slakh_piano_in_band_44100": sum(t.sample_rate == 44100 for t in band),
        "slakh_tracks": len(tracks),
        "slakh_piano_in_band": len(band),
        "slakh_sample_rates": sorted({t.sample_rate for t in tracks}),
        "slakh_piano_in_band_rates": sorted({t.sample_rate for t in band}),
        "tierc_labels": total,
        "tierc_songs_with_audio": full,
        "tierc_excerpts_with_audio": excerpts,
        "tierc_audio_root": str(tierc.audio_root()) if tierc.audio_root() else None,
    }


def list_refs(slakh_root: Path | None = None) -> int:
    """Emit the summary as one info line, then done."""
    emit(type="info", check="refs", **refs_summary(slakh_root))
    emit(type="done", command="data list-refs")
    return 0
