"""S7d: the learned difficulty reducer (design: tasks/findings/S7a.md, sections 2 and 9).

Each step down (Expert>Hard>Medium>Easy) keeps or drops source units with a GBDT (`p_keep >= tau`),
holds the kept-onset density inside the human p10-p90 band (the band guard) and, for fret and keys parts,
picks the target lane shape of each kept onset with a second GBDT. Onsets of every step are a subset of
the step above.

Entry points: `reduce(expert, to)`, `reduce_step(source, chart)`, `reduce_default(expert, to)` (T18) and
`REDUCERS`. Models live in `<data>/style/reducer/<version>/` (`T2_REDUCER_DIR` overrides); a missing file
raises and names the path. `joblib` files are trusted local artifacts written by `reducer_train`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from t2 import config
from t2.schema import Chart, Difficulty, Note, NoteFlag, Track
from t2.schema.events import OPEN
from t2.style import baselines
from t2.style.reducer_features import (
    OPEN_BIT,
    Units,
    ar_columns,
    end_seconds,
    unit_features,
)
from t2.style.reduction_dataset import _rows, _song_meta, _spans

VERSION = "v1"
ORDER: tuple[Difficulty, ...] = ("expert", "hard", "medium", "easy")
TARGETS: tuple[Difficulty, ...] = ORDER[1:]
MODEL_PARTS = ("drums", "guitar", "bass", "keys")
REDUCIBLE = ("drums", "guitar", "bass", "keys", "rhythm", "guitar_coop")
_AS_GUITAR = {"rhythm": "guitar", "guitar_coop": "guitar"}
DEFAULT_TABLE = Path(__file__).with_name("reducer_default.json")
TEMPO_BINS = ("slow", "mid", "fast")
_FORCE = (NoteFlag.FORCE_FLIP, NoteFlag.FORCE_HOPO, NoteFlag.FORCE_STRUM, NoteFlag.TAP)


def model_part(part: str) -> str:
    return _AS_GUITAR.get(part, part)


def tempo_bin(bpm: float) -> str:
    return "slow" if bpm < 100 else "mid" if bpm < 140 else "fast"


@dataclass(frozen=True)
class Setting:
    """What dev may choose per (part, step) (S7a section 7.2)."""

    tau: float = 0.5
    ar: bool = False
    guard: bool = True


class Constant:
    """Stands in for a classifier when training saw a single class."""

    def __init__(self, value: int):
        self.classes_ = np.array([value])

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.ones((len(X), 1))


class Bundle:
    """The artifacts of one reducer version, loaded lazily."""

    def __init__(
        self,
        root: Path | None = None,
        *,
        models: dict[str, Any] | None = None,
        bands: dict | None = None,
        settings: dict[str, dict] | None = None,
    ):
        self.root = Path(root) if root else None
        self._models: dict[str, Any] = dict(models or {})
        self._bands = bands
        self._settings = settings

    def _path(self, name: str) -> Path:
        if self.root is None:
            raise FileNotFoundError(f"reducer artifact not available: {name}")
        p = self.root / name
        if not p.is_file():
            raise FileNotFoundError(f"reducer artifact missing: {p}")
        return p

    def manifest(self) -> dict:
        return json.loads(self._path("manifest.json").read_text(encoding="utf-8"))

    def model(self, name: str) -> Any:
        """`keep-<part>-<step>` or `shape-<part>-<step>-{b0,bar}`."""
        if name not in self._models:
            import joblib

            self._models[name] = joblib.load(self._path(f"{name}.joblib"))
        return self._models[name]

    def setting(self, part: str, to: str) -> Setting:
        if self._settings is None:
            self._settings = self.manifest()["settings"]
        return Setting(**self._settings.get(f"{part}-{to}", {}))

    def band(self, part: str, to: str, bpm: float) -> dict | None:
        """`{feature: [p10, p90]}` for (part, difficulty, tempo bin), or None."""
        if self._bands is None:
            self._bands = json.loads(self._path("bands.json").read_text(encoding="utf-8"))["bands"]
        return self._bands.get(part, {}).get(to, {}).get(tempo_bin(bpm))


def reducer_dir() -> Path:
    return Path(
        os.environ.get("T2_REDUCER_DIR") or config.data_root() / "style" / "reducer" / VERSION
    )


_LOADED: dict[Path, Bundle] = {}


def default_bundle() -> Bundle:
    root = reducer_dir()
    if root not in _LOADED:
        _LOADED[root] = Bundle(root)
    return _LOADED[root]


def reducer_info(bundle: Bundle | None = None) -> dict[str, Any]:
    """Provenance: never written into a chart's `meta` or `settings`."""
    b = bundle or default_bundle()
    m = b.manifest()
    hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(b.root.glob("*.joblib"))  # type: ignore[union-attr]
    }
    return {
        "version": m.get("version"),
        "gate_version": m.get("gate_version"),
        "settings": m.get("settings"),
        "models": hashes,
    }


# ── One step ────────────────────────────────────────────────────────────────────


@dataclass
class Prepared:
    """One source track, its features and the model outputs that do not depend on the setting."""

    source: Track  # drums: without double kicks, in row order
    units: Units
    p_keep: np.ndarray
    b0: np.ndarray | None = None  # B-0 shape per onset, filled on first use


def _sorted_source(source: Track) -> Track:
    if source.part != "drums":
        return source
    hits = [h for h in source.hits if NoteFlag.DOUBLE_KICK not in h.flags]  # pre-rule
    return replace(source, hits=sorted(hits, key=lambda h: (h.tick or 0, h.lane)))


def prepare(source: Track, meta: dict, keep_model: Any, duration_s: float | None) -> Prepared:
    """`meta` = `{res, tempos, ts}` as S7b writes it; `duration_s` = the Expert track's end."""
    src = _sorted_source(source)
    units = unit_features(
        src.part,
        _rows(src),
        res=meta["res"],
        tempos=meta["tempos"],
        ts=meta["ts"],
        spans=_spans(src),
        duration_s=duration_s,
    )
    if len(units.X) == 0:
        return Prepared(src, units, np.zeros(0))
    proba = keep_model.predict_proba(units.X)
    classes = list(keep_model.classes_)
    p = proba[:, classes.index(1)] if 1 in classes else np.zeros(len(units.X))
    return Prepared(src, units, p)


def keep_mask(prep: Prepared, setting: Setting, band: dict | None) -> np.ndarray:
    """Units kept: `p_keep >= tau`, then the density guard (S7a section 2.2 point 3)."""
    u, p = prep.units, prep.p_keep
    keep = p >= setting.tau
    if not setting.guard or not band or not len(p):
        return keep
    n = u.n_onsets
    kept = np.zeros(n, dtype=bool)
    kept[u.onset[keep]] = True
    density = kept.sum() / u.duration_s
    p10, p90 = band["density"]
    if density < p10:
        k = min(math.ceil(p10 * u.duration_s - 1e-9), n)
    elif density > p90:
        k = max(math.floor(p90 * u.duration_s + 1e-9), 0)
    else:
        return keep
    best = np.zeros(n)
    np.maximum.at(best, u.onset, p)
    chosen = np.zeros(n, dtype=bool)
    chosen[np.argsort(-best, kind="stable")[:k]] = True  # ties broken by tick
    out = keep & chosen[u.onset]
    have = np.zeros(n, dtype=bool)
    have[u.onset[out]] = True
    # a chosen onset with nothing above tau keeps its most likely unit
    for i in np.flatnonzero(chosen & ~have):
        at = np.flatnonzero(u.onset == i)
        out[at[np.argmax(p[at])]] = True
    return out


def _masked_shapes(model: Any, X: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Most likely shape per row among those no larger than the source onset; -1 if none fits."""
    classes = np.asarray(model.classes_).astype(np.int64)
    proba = model.predict_proba(X)
    csize = np.array([int(c).bit_count() for c in classes])
    proba = np.where(csize[None, :] <= sizes[:, None], proba, -1.0)
    best = proba.argmax(axis=1)
    return np.where(proba[np.arange(len(X)), best] >= 0, classes[best], -1)


def _fallback(shape: int) -> int:
    return shape & -shape  # the source onset's lowest lane


def choose_shapes(
    preps: list[Prepared], keeps: list[np.ndarray], model: Any, ar: bool
) -> list[np.ndarray]:
    """Per song: the target shape of every onset (-1 for dropped ones). `keeps` index fret onsets."""
    idx = [np.flatnonzero(k) for k in keeps]
    out = [np.full(p.units.n_onsets, -1, dtype=np.int64) for p in preps]
    if not sum(len(i) for i in idx):
        return out
    sizes = np.concatenate([p.units.o_size[i] for p, i in zip(preps, idx, strict=True)])
    src = np.concatenate([p.units.o_shape[i] for p, i in zip(preps, idx, strict=True)])
    if not ar:
        for p, i, o in zip(preps, idx, out, strict=True):
            if p.b0 is None:
                p.b0 = _masked_shapes(model, p.units.X, p.units.o_size) if p.units.n_onsets else o
            s = p.b0[i]
            o[i] = np.where(s >= 0, s, [_fallback(int(x)) for x in p.units.o_shape[i]])
        return out
    X = np.concatenate([p.units.X[i] for p, i in zip(preps, idx, strict=True)])
    low = np.concatenate([p.units.o_low[i] for p, i in zip(preps, idx, strict=True)])
    prev = np.arange(len(X)) - 1
    start = 0
    for i in idx:
        if len(i):
            prev[start] = -1
        start += len(i)
    has = prev >= 0
    prev_low = np.where(has, low[prev], np.nan)
    fallback = np.array([_fallback(int(x)) for x in src], dtype=np.int64)
    # Greedy decoding in batches: predict all rows with a guess of the previous shape, then redo only the
    # rows whose previous prediction differs from the guess. The fixed point is the greedy sequence.
    used = np.where(has, src[prev], -1)
    pred = np.zeros(len(X), dtype=np.int64)
    todo = np.arange(len(X))
    while len(todo):
        Xa = np.hstack([X[todo], ar_columns(used[todo], low[todo], prev_low[todo])])
        s = _masked_shapes(model, Xa, sizes[todo])
        pred[todo] = np.where(s >= 0, s, fallback[todo])
        now = np.where(has, pred[prev], -1)
        todo = np.flatnonzero(now != used)
        used = now
    start = 0
    for i, o in zip(idx, out, strict=True):
        o[i] = pred[start : start + len(i)]
        start += len(i)
    return out


def _lanes(shape: int) -> list[int]:
    return [OPEN if b == OPEN_BIT else b for b in range(OPEN_BIT + 1) if shape >> b & 1]


def build_track(prep: Prepared, keep: np.ndarray, shapes: np.ndarray | None, to: str) -> Track:
    """The output track. `keep` is per unit; `shapes` is per onset (None for drums)."""
    src = prep.source
    base = Track(
        part=src.part,
        difficulty=to,  # type: ignore[arg-type]
        spans=list(src.spans),
        text_events=list(src.text_events),
        settings=dict(src.settings),
    )
    if src.part == "drums":
        base.hits = [replace(h) for h, k in zip(src.hits, keep, strict=True) if k]
        return base
    by: dict[int, list[Note]] = {}
    for n in src.notes:
        by.setdefault(n.tick, []).append(n)  # type: ignore[arg-type]
    res = prep.units.res
    threshold = int(src.settings.get("hopo_threshold_ticks") or (65 * res) // 192)
    prev: tuple[int, frozenset[int]] | None = None
    for i, tick in enumerate(prep.units.o_tick.tolist()):
        if not keep[i]:
            continue
        group = by[tick]
        lanes = _lanes(int(shapes[i]))  # type: ignore[index]
        longest = max(group, key=lambda n: n.tick_end if n.tick_end is not None else tick)
        flags: tuple[NoteFlag, ...] = ()
        kind = "strum"
        if (
            to == "hard"
        ):  # keep the source's forcing; natural HOPO is re-resolved on the new sequence
            flags = tuple(f for f in _FORCE if any(f in n.flags for n in group))
            natural = (
                prev is not None
                and tick - prev[0] <= threshold
                and len(lanes) == 1
                and not (len(prev[1]) == 1 and frozenset(lanes) == prev[1])
            )
            if NoteFlag.TAP in flags:
                kind = "tap"
            elif NoteFlag.FORCE_HOPO in flags:
                kind = "hopo"
            elif NoteFlag.FORCE_STRUM in flags:
                kind = "strum"
            elif natural != (NoteFlag.FORCE_FLIP in flags):
                kind = "hopo"
        for lane in lanes:
            base.notes.append(
                Note(
                    onset=group[0].onset,
                    offset=longest.offset,
                    lane=lane,
                    kind=kind,  # type: ignore[arg-type]
                    flags=flags + ((NoteFlag.OPEN,) if lane == OPEN else ()),
                    tick=tick,
                    tick_end=longest.tick_end,
                )
            )
        prev = (tick, frozenset(lanes))
    return base


def step_batch(
    preps: list[Prepared],
    part: str,
    to: str,
    setting: Setting,
    bundle: Bundle,
) -> list[Track]:
    """One step for many songs of one part (the dev tuner batches; `reduce_step` passes one)."""
    keeps = [
        keep_mask(p, setting, bundle.band(part, to, p.units.bpm_median) if setting.guard else None)
        for p in preps
    ]
    if part == "drums":
        return [build_track(p, k, None, to) for p, k in zip(preps, keeps, strict=True)]
    model = bundle.model(f"shape-{part}-{to}-{'bar' if setting.ar else 'b0'}")
    shapes = choose_shapes(preps, keeps, model, setting.ar)
    return [build_track(p, k, s, to) for p, k, s in zip(preps, keeps, shapes, strict=True)]


def chart_meta(chart: Chart) -> dict[str, Any]:
    tm = chart.tempo
    if not tm.resolution:
        raise ValueError(
            "chart.tempo.resolution is required (write detector tracks to ticks first)"
        )
    if any(c.tick is None for c in tm.tempos):
        raise ValueError("every tempo change needs a tick")
    return _song_meta(chart)


def duration_of(chart: Chart, source: Track, meta: dict) -> float:
    """The end of the part's Expert track (the source itself when the chart has none)."""
    exp = chart.track(source.part, "expert") or source
    return end_seconds(_rows(exp), exp.part, meta["res"], meta["tempos"])


def _check_ticks(track: Track) -> None:
    if any(g.tick is None for g in [*track.notes, *track.hits]):
        raise ValueError(f"{track.part} {track.difficulty}: every gem needs a tick")


def reduce_step(source: Track, chart: Chart, bundle: Bundle | None = None) -> Track:
    """One step down from `source.difficulty` with the learned models (hop rows and `reduce`)."""
    bundle = bundle or default_bundle()
    if source.difficulty not in ORDER[:-1]:
        raise ValueError(f"cannot reduce from difficulty {source.difficulty!r}")
    _check_ticks(source)
    to = ORDER[ORDER.index(source.difficulty) + 1]
    part = model_part(source.part)
    meta = chart_meta(chart)
    prep = prepare(
        source, meta, bundle.model(f"keep-{part}-{to}"), duration_of(chart, source, meta)
    )
    return step_batch([prep], part, to, bundle.setting(part, to), bundle)[0]


def _shell(chart: Chart) -> Chart:
    return Chart(
        tempo=chart.tempo,
        format=chart.format,
        sections=chart.sections,
        events=chart.events,
        audio_offset=chart.audio_offset,
        meta=dict(chart.meta),
    )


def _expert_tracks(chart: Chart) -> list[Track]:
    return [
        t
        for t in chart.tracks
        if t.difficulty == "expert" and t.part in REDUCIBLE and (t.notes or t.hits)
    ]


def reduce(expert: Chart, to: Difficulty, bundle: Bundle | None = None) -> Chart:
    """Every reducible Expert track that has gems, chained down to `to` (S7a section 9.1)."""
    if to not in TARGETS:
        raise ValueError("target must be below expert")
    chart_meta(expert)
    out = _shell(expert)
    for track in _expert_tracks(expert):
        _check_ticks(track)
        cur = track
        for _ in TARGETS[: TARGETS.index(to) + 1]:
            cur = reduce_step(cur, expert, bundle)
        out.tracks.append(cur)
    return out


def identity(expert: Chart, to: Difficulty) -> Chart:
    """The floor: the Expert tracks unchanged, relabelled `to`."""
    if to not in TARGETS:
        raise ValueError("target must be below expert")
    out = _shell(expert)
    out.tracks = [replace(t, difficulty=to) for t in _expert_tracks(expert)]
    return out


REDUCERS: dict[str, Callable[[Chart, Difficulty], Chart]] = {
    "learned": reduce,
    "strum": baselines.reduce,
    "identity": identity,
}


def load_default_table(path: Path = DEFAULT_TABLE) -> dict[str, dict[str, str]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def reduce_default(
    expert: Chart, to: Difficulty, table: dict[str, dict[str, str]] | None = None
) -> Chart:
    """T18's entry point: each part reduced by the method the committed verdict table names."""
    if to not in TARGETS:
        raise ValueError("target must be below expert")
    table = table or load_default_table()
    out = _shell(expert)
    for track in _expert_tracks(expert):
        method = table.get(model_part(track.part), {}).get(to, "strum")
        one = _shell(expert)
        one.tracks = [track]
        got = REDUCERS[method](one, to).tracks
        if (
            method == "strum" and not got
        ):  # STRUM's port does not list guitar_coop: use its guitar rules
            one.tracks = [replace(track, part="guitar")]
            got = [replace(t, part=track.part) for t in REDUCERS[method](one, to).tracks]
        out.tracks += got
    return out


def settings_dict(settings: dict[str, Setting]) -> dict[str, dict]:
    return {k: asdict(v) for k, v in settings.items()}
