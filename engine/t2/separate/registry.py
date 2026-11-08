"""Model registry for the separation stage.

Why: one table says which models exist, which stems each yields and what
settings change the output (and so the cache key). No torch import here, so
cache lookups and the unit tests stay GPU-free.
"""

from dataclasses import dataclass, field

DEMUCS = "demucs"
ROFORMER = "roformer"


@dataclass(frozen=True)
class ModelSpec:
    """One separation model."""

    name: str
    kind: str  # DEMUCS or ROFORMER
    stems: tuple[str, ...]
    samplerate: int = 44100
    # settings that change the audio and therefore the cache key, with defaults
    defaults: dict = field(default_factory=dict)

    def resolve_settings(self, overrides: dict | None = None) -> dict:
        """Defaults overlaid with the caller's non-None overrides; unknown keys are an error."""
        settings = dict(self.defaults)
        for key, value in (overrides or {}).items():
            if value is None:
                continue
            if key not in self.defaults:
                raise ValueError(f"model {self.name!r} has no setting {key!r}")
            settings[key] = value
        return settings


_DEMUCS_SETTINGS = {"shifts": 1, "overlap": 0.25}

REGISTRY: dict[str, ModelSpec] = {
    spec.name: spec
    for spec in (
        ModelSpec(
            "htdemucs", DEMUCS, ("drums", "bass", "other", "vocals"), defaults=_DEMUCS_SETTINGS
        ),
        ModelSpec(
            "htdemucs_ft", DEMUCS, ("drums", "bass", "other", "vocals"), defaults=_DEMUCS_SETTINGS
        ),
        ModelSpec(
            "htdemucs_6s",
            DEMUCS,
            ("drums", "bass", "other", "vocals", "guitar", "piano"),
            defaults=_DEMUCS_SETTINGS,
        ),
        # Mel-Band Roformer (KimberleyJensen) vocal model: one stem out, fixed chunking.
        ModelSpec("melband_roformer", ROFORMER, ("vocals",), defaults={"num_overlap": 2}),
    )
}


def get_spec(name: str) -> ModelSpec:
    """Look up a model by name."""
    try:
        return REGISTRY[name]
    except KeyError:
        raise ValueError(f"unknown model {name!r}; choose from {', '.join(REGISTRY)}") from None
