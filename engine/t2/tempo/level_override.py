"""Persisted per-song tempo level override (D5, R30): "this song's map is an octave off, always scale it".

Why: the level target is the chart's convention (`beatmap` module comment, ADR-010), and no method gets
every song's octave right (Underoath "In Division": beat-this 176 BPM, chart 90). The fix is a decision
by a person, so it is stored once and applied on every run: the stage cache (`detect.tempo`) stays the
detector's own answer, and the override is applied after it in `t2 run`, like T15's overrides, so it
survives reruns, `--force` and cache invalidation.

File: JSON, `{"version": 1, "songs": [{"id", "audio_sha256": [..], "factor": 0.5|2, "note"}]}`.
A song matches by any `audio_sha256` listed (the hash of the ingested audio, `source.audio_sha256`;
a song run from a mix and from a stems folder has two). Sources, later ones win per song:

1. the shipped seed `t2/data/tempo_level_overrides.json` (Underoath "In Division" x0.5);
2. the user file `<data root>/tempo_level_overrides.json`, or the file named by env
   `T2_LEVEL_OVERRIDES`, or `t2 run --level-overrides FILE` (CLI wins).

`t2 tempo-scale --analysis A --tempo-scale F --remember [--id NAME]` scales an existing analysis and
adds its audio hash to the user file. Only whole-song x0.5 and x2 are stored.

The scale is `t2.tempo.scale.scale_analysis` for provenance and for maps of other methods. A
`baseline_clamp` map (one tempo event per beat interval) is instead REBUILT from the detector's beats
with the level target moved an octave (`beatmap.choose_level(level_factor=...)`): scaling each event's
BPM would leave the events on the old beats, and thinning every other beat of beat-this's irregular beats
lands on the wrong phase (Underoath: hit35 0.30 to 0.40 against 0.70 for the fold).
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from t2 import config
from t2.schema.analysis import AnalysisFile
from t2.schema.events import Beat, TempoMap
from t2.tempo import beatmap, scale

VERSION = 1
SEED = Path(__file__).resolve().parent.parent / "data" / "tempo_level_overrides.json"
ENV = "T2_LEVEL_OVERRIDES"
USER_NAME = "tempo_level_overrides.json"
LEVEL_FLAG = beatmap.LEVEL_FLAG


@dataclass(frozen=True, slots=True)
class LevelOverride:
    id: str
    audio_sha256: tuple[str, ...]
    factor: float
    note: str = ""


def user_path(explicit: Path | None = None) -> Path:
    """The user override file: `explicit`, else env `T2_LEVEL_OVERRIDES`, else under the data root."""
    if explicit is not None:
        return Path(explicit)
    env = os.environ.get(ENV)
    return Path(env) if env else config.data_root() / USER_NAME


def _parse(data: dict, where: Path) -> list[LevelOverride]:
    if data.get("version") != VERSION:
        raise ValueError(f"{where}: tempo level overrides must have version {VERSION}")
    out = []
    for row in data.get("songs", []):
        hashes = row.get("audio_sha256", [])
        hashes = [hashes] if isinstance(hashes, str) else list(hashes)
        if not row.get("id") or not hashes:
            raise ValueError(f"{where}: every entry needs an id and an audio_sha256")
        out.append(
            LevelOverride(
                row["id"], tuple(hashes), scale.check_factor(row["factor"]), row.get("note", "")
            )
        )
    return out


def load_file(path: Path) -> list[LevelOverride]:
    """Entries of one file; a missing file is an empty list, a malformed one a ValueError."""
    if not path.is_file():
        return []
    try:
        return _parse(json.loads(path.read_text(encoding="utf-8")), path)
    except json.JSONDecodeError as e:
        raise ValueError(f"{path}: not valid JSON ({e})") from e


def load_all(explicit: Path | None = None, seed: Path | None = SEED) -> list[LevelOverride]:
    """Seed entries, then the user file's (an entry with the same `id` replaces the seed's)."""
    merged: dict[str, LevelOverride] = {}
    for src in ([seed] if seed is not None else []) + [user_path(explicit)]:
        for o in load_file(src):
            merged[o.id] = o
    return list(merged.values())


def find(overrides: Sequence[LevelOverride], audio_sha256: str) -> LevelOverride | None:
    return next((o for o in overrides if audio_sha256 in o.audio_sha256), None)


def remember(
    path: Path, song_id: str, audio_sha256: str, factor: float, note: str = ""
) -> LevelOverride:
    """Add (or update) an entry in the user file; the audio hash joins an existing `song_id` entry."""
    factor = scale.check_factor(factor)
    entries = load_file(path)
    prior = next((o for o in entries if o.id == song_id), None)
    hashes = tuple(dict.fromkeys([*(prior.audio_sha256 if prior else ()), audio_sha256]))
    new = LevelOverride(song_id, hashes, factor, note or (prior.note if prior else ""))
    entries = [o for o in entries if o.id != song_id] + [new]
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"id": o.id, "audio_sha256": list(o.audio_sha256), "factor": o.factor, "note": o.note}
        for o in entries
    ]
    path.write_text(
        json.dumps({"version": VERSION, "songs": rows}, indent=2) + "\n", encoding="utf-8"
    )
    return new


# -- applying ------------------------------------------------------------------------------------


def rebuild_at_level(beats: Sequence[Beat], factor: float) -> TempoMap:
    """`baseline_clamp` rebuilt with the target level moved an octave: x0.5 reads the whole song as a
    double-rate stretch and folds it (`fold_beats` tracking, not every other beat), x2 inserts
    midpoints; then the plausibility clamp and one event per interval. Best fed the detector's raw
    beats; the clamped beats of an analysis work but score lower (Underoath, R30)."""
    return beatmap.build_baseline_clamp(beats, level_factor=scale.check_factor(factor)).tempo_map


def apply_level_override(
    af: AnalysisFile,
    ov: LevelOverride,
    version: str = "",
    raw_beats: Sequence[Beat] | None = None,
) -> dict:
    """Scale `song.tempo` by the override and drop the now-decided `tempo_level` ambiguous spans.

    A `baseline_clamp` map is rebuilt from `raw_beats` (the detector's beats; `t2 run` passes them) or,
    failing that, from the map's own beats; any other map is scaled by `scale.scale_analysis`. Returns
    what changed. Raises ValueError when `song.tempo` is not ok, like `scale.scale_analysis`.
    """
    field = af.song.tempo
    interval = (field.by.settings or {}).get("method") == "baseline_clamp"
    src_map = field.value
    before = src_map.tempos if src_map else []
    info = scale.scale_analysis(af, ov.factor, version=version)  # marks provenance, checks status
    if interval and src_map is not None:
        rebuilt = rebuild_at_level(raw_beats or src_map.beats, ov.factor)
        rebuilt.time_signatures = list(src_map.time_signatures)
        field.value = rebuilt
    field.by.settings = {
        **field.by.settings,
        "level_override": {"id": ov.id, "factor": ov.factor, "note": ov.note},
    }
    af.review = [
        r
        for r in af.review
        if not (r.target == beatmap.TARGET and tuple(r.flags) == (LEVEL_FLAG, "ambiguous"))
    ]
    after = field.value.tempos if field.value else []
    return {
        "id": ov.id,
        "factor": ov.factor,
        "bpm_before": _median_bpm(before),
        "bpm_after": _median_bpm(after),
        "tempo_events": len(after),
        "scale": info["ranges"],
    }


def _median_bpm(tempos: Sequence) -> float | None:
    if not tempos:
        return None
    b = sorted(c.bpm for c in tempos)
    return round(b[len(b) // 2], 3)
