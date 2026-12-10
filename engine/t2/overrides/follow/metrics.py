"""Quality metrics for the tempo-following aligner (R18b design section 2).

Quality is content, never clock: placement, content and sequence agreement, chance-corrected
agreement (kappa), interval agreement, local rhythm ratios and section coverage. Timing error is a
diagnostic only. Not computed, by rule: whole-song tempo or BPM comparison, onset F1 or any +-ms hit
rate of the tab's own times, global offset, drift spread.

The one 35 ms window below pairs two *audio-side* events at the same onset (a placed onset and a
detector or chart hit); it is not a test of the tab's timing.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from t2.overrides.follow.features import is_drums, onset_evidence
from t2.overrides.follow.match import expected_vector
from t2.overrides.follow.settings import FollowSettings

if TYPE_CHECKING:
    from t2.overrides.follow.dtw import Warp
    from t2.overrides.follow.events import AudioEvent, TabEvent
    from t2.overrides.follow.match import Match
    from t2.schema.events import Track

_PAIR_S = 0.035  # audio-side pairing window (placed onset vs detector/chart hit)
_CHANCE_PAIRS = 400
_MIN_SECTION_EVENTS = 4
_AUDIO_ONLY_MIN_S = 8.0
_PINNED_LO, _PINNED_HI = 0.52, 1.9


@dataclass(slots=True)
class SectionMetrics:
    label: str
    score_start_s: float
    score_end_s: float
    events: int
    placement: float
    agreement: float  # agreeing events / all events of the section, on the primary content source
    covered: bool


@dataclass(slots=True)
class NullStats:
    """The real audio kappa against `k` null alignments of three kinds (`null.KINDS`).

    The binding null is the kind with the highest 95th percentile: `mean`, `std`, `p95`, `kind` describe
    it, `z` uses its spread floored at `null_min_std`, and `excess` (real minus that p95) is what the
    accept rule compares with `null_margin`. `by_kind` lists every kind as (mean, std, p95, n)."""

    k: int
    real: float
    mean: float
    std: float
    p95: float
    z: float
    excess: float
    kind: str = ""
    by_kind: dict[str, tuple[float, float, float, int]] = field(default_factory=dict)


def null_stats(
    real: float, nulls: dict[str, np.ndarray] | np.ndarray, s: FollowSettings
) -> NullStats:
    if not isinstance(nulls, dict):
        nulls = {"null": np.asarray(nulls, dtype=float)}
    by = {
        k: (float(v.mean()), float(v.std()), float(np.percentile(v, 95)), len(v))
        for k, v in nulls.items()
        if len(v)
    }
    kind = max(by, key=lambda k: by[k][2])
    mean, std, p95, _ = by[kind]
    z = (real - mean) / max(std, s.null_min_std)
    k = sum(v[3] for v in by.values())
    return NullStats(k, float(real), mean, std, p95, float(z), float(real - p95), kind, by)


@dataclass(slots=True)
class PartMetrics:
    part: str
    events: int
    placement: float
    agreement: dict[str, float]  # by content source: "audio", "detector", "chart"
    sequence_agreement: dict[str, float]
    chance: float
    kappa: float
    interval_exact: float | None
    interval_mod12: float | None
    interval_pairs: int
    rhythm_ratio: float
    section_coverage: float
    sections: list[SectionMetrics]
    audio_only_spans: list[tuple[float, float]]
    diagnostics: dict[str, Any]
    null: NullStats | None = None


def _audio_agrees(event: TabEvent, profile: np.ndarray, part: str) -> bool:
    """Audio evidence agrees with the tab event: pitched = the strongest pitch class of the onset is
    one of the event's; drums = the onset's strongest band is the event's main band."""
    if is_drums(part):
        v = expected_vector(event, part)
        return bool(v.any()) and int(np.argmax(profile)) == int(np.argmax(v))
    return int(np.argmax(profile)) in {p % 12 for p in event.pitches}


def _source_agrees(event: TabEvent, t: float, source: Track, part: str) -> bool:
    """Detector or chart content at the placed time: every tab lane (drums) / the tab's pitch classes
    containing a source note's pitch class (pitched), among source events within 35 ms of `t`."""
    if is_drums(part):
        have = {h.lane for h in source.hits if abs(h.time - t) <= _PAIR_S}
        return bool(event.lanes) and all(ln in have for ln in event.lanes)
    classes = {p % 12 for p in event.pitches}
    return any(
        n.pitch is not None and n.pitch % 12 in classes
        for n in source.notes
        if abs(n.onset - t) <= _PAIR_S
    )


def _source_pitch(source: Track, t: float) -> int | None:
    near = [n.pitch for n in source.notes if n.pitch is not None and abs(n.onset - t) <= _PAIR_S]
    return int(min(near)) if near else None


def _chance(
    tab: list[TabEvent], audio: list[AudioEvent], profiles: dict[int, np.ndarray], evidence, part, s
) -> float:
    """The audio content test on 400 random (tab event, audio event) pairs, fixed seed."""
    if not tab or not audio:
        return 0.0
    rng = np.random.default_rng(0)
    ev_i = rng.choice(len(tab), size=_CHANCE_PAIRS, replace=True)
    au_j = rng.choice(len(audio), size=_CHANCE_PAIRS, replace=True)
    ok = 0
    for i, j in zip(ev_i, au_j, strict=True):
        if int(j) not in profiles:
            profiles[int(j)] = onset_evidence(evidence, audio[int(j)].time_s, part, s.fps)
        ok += _audio_agrees(tab[int(i)], profiles[int(j)], part)
    return ok / _CHANCE_PAIRS


def audio_kappa(
    tab: list[TabEvent],
    audio: list[AudioEvent],
    matches: list[Match],
    evidence: np.ndarray,
    part: str,
    s: FollowSettings,
) -> float:
    """Just the audio kappa of `part_metrics` (content agreement of the matched events against the
    random-pair chance), without the rest. The null alignments score with this; same formula."""
    profiles: dict[int, np.ndarray] = {}
    ok = n_m = 0
    for i, mt in enumerate(matches):
        j = mt.audio_index
        if j is None:
            continue
        if j not in profiles:
            profiles[j] = onset_evidence(evidence, audio[j].time_s, part, s.fps)
        n_m += 1
        ok += _audio_agrees(tab[i], profiles[j], part)
    agreement = ok / n_m if n_m else 0.0
    chance = _chance(tab, audio, profiles, evidence, part, s)
    return float((agreement - chance) / (1.0 - chance)) if chance < 1.0 else 0.0


def _sections_of(
    tab: list[TabEvent], sections: list[tuple[float, float, str]] | None
) -> list[tuple[float, float, str, np.ndarray]]:
    """(start, end, label, member indices) per section; falls back to the events' own `section`."""
    if sections:
        starts = np.array([a for a, _, _ in sections])
        k = np.clip(
            np.searchsorted(starts, [e.score_s for e in tab], side="right") - 1,
            0,
            len(sections) - 1,
        )
        return [(a, b, lab, np.flatnonzero(k == q)) for q, (a, b, lab) in enumerate(sections)]
    ids = sorted({e.section for e in tab})
    out = []
    for q in ids:
        idx = np.array([i for i, e in enumerate(tab) if e.section == q])
        out.append((tab[idx[0]].score_s, tab[idx[-1]].end_s, f"section {q}", idx))
    return out


def _audio_only_spans(placed: np.ndarray, audio: list[AudioEvent]) -> list[tuple[float, float]]:
    """Stretches >= 8 s of the recording where the stem has onsets but no tab event was placed: gaps
    between consecutive placed times (and to the first / last audio event) that hold an onset."""
    if not audio:
        return []
    times = np.array([a.time_s for a in audio])
    marks = np.sort(placed[~np.isnan(placed)])
    edges = np.r_[times[0], marks, times[-1]] if len(marks) else np.array([times[0], times[-1]])
    spans = []
    for a, b in itertools.pairwise(edges):
        if b - a >= _AUDIO_ONLY_MIN_S and np.any((times > a) & (times < b)):
            spans.append((float(a), float(b)))
    return spans


def part_metrics(
    tab: list[TabEvent],
    audio: list[AudioEvent],
    matches: list[Match],
    evidence: np.ndarray,
    part: str,
    s: FollowSettings,
    *,
    reference: Track | None = None,
    detector: Track | None = None,
    sections: list[tuple[float, float, str]] | None = None,
    warp: Warp | None = None,
) -> PartMetrics:
    """All design-section-2 metrics for one part.

    `reference` is a chart (bench only, content source "chart"), `detector` the detector's own track
    (content source "detector"); audio evidence is always used. `sections` are score-time spans
    (`events.tab_sections`); without them the events' own `section` field groups them. `warp` only
    feeds the diagnostics block.
    """
    n = len(tab)
    m = np.array([x.audio_index is not None for x in matches], dtype=bool)
    placed = np.array([np.nan if x.placed_s is None else x.placed_s for x in matches])
    pred = np.array([x.predicted_s for x in matches])
    profiles: dict[int, np.ndarray] = {}
    ok_by = {"audio": _audio_ok(tab, audio, matches, m, profiles, evidence, part, s)}
    for name, src in (("detector", detector), ("chart", reference)):
        if _speaks(src, part):
            ok_by[name] = np.array(
                [
                    bool(m[i]) and _source_agrees(tab[i], float(placed[i]), src, part)
                    for i in range(n)
                ]
            )
    n_m = int(m.sum())
    placement = n_m / n if n else 0.0
    agreement = {k: (float(v[m].mean()) if n_m else 0.0) for k, v in ok_by.items()}
    sequence = {k: (float(v.sum()) / n if n else 0.0) for k, v in ok_by.items()}
    chance = _chance(tab, audio, profiles, evidence, part, s)
    kappa = (agreement["audio"] - chance) / (1.0 - chance) if chance < 1.0 else 0.0

    # interval agreement: pitched parts with a pitch source only (detector, else chart)
    ivals_src = detector if detector is not None else reference
    iv_exact, iv_12, pairs = _intervals(tab, m, placed, None if is_drums(part) else ivals_src)

    # section coverage on the most specific content source available
    primary = "chart" if "chart" in ok_by else "detector" if "detector" in ok_by else "audio"
    sec_out, coverage = _section_coverage(tab, sections, m, ok_by[primary], s)
    return PartMetrics(
        part=part,
        events=n,
        placement=placement,
        agreement=agreement,
        sequence_agreement=sequence,
        chance=chance,
        kappa=float(kappa),
        interval_exact=iv_exact,
        interval_mod12=iv_12,
        interval_pairs=pairs,
        rhythm_ratio=_rhythm_ratio(tab, m, placed, s),
        section_coverage=coverage,
        sections=sec_out,
        audio_only_spans=_audio_only_spans(placed, audio),
        diagnostics=_diagnostics(m, placed, pred, reference, warp),
    )


def _audio_ok(
    tab: list[TabEvent],
    audio: list[AudioEvent],
    matches: list[Match],
    m: np.ndarray,
    profiles: dict[int, np.ndarray],
    evidence: np.ndarray,
    part: str,
    s: FollowSettings,
) -> np.ndarray:
    """Per tab event: it is matched and the audio evidence there agrees. Fills `profiles`."""
    ok = np.zeros(len(tab), dtype=bool)
    for i in np.flatnonzero(m):
        j = matches[i].audio_index
        assert j is not None
        if j not in profiles:
            profiles[j] = onset_evidence(evidence, audio[j].time_s, part, s.fps)
        ok[i] = _audio_agrees(tab[i], profiles[j], part)
    return ok


def _speaks(src: Track | None, part: str) -> bool:
    """A source that carries no content for this part (5-fret gems have no pitch) is not a content
    source: counting it would read as 0% agreement and make every section uncovered (R18b-run)."""
    if src is None:
        return False
    return bool(src.hits) if is_drums(part) else any(n.pitch is not None for n in src.notes)


def _intervals(
    tab: list[TabEvent], m: np.ndarray, placed: np.ndarray, source: Track | None
) -> tuple[float | None, float | None, int]:
    """(exact agreement, agreement mod 12, pairs compared) of adjacent matched events."""
    ex = e12 = pairs = 0
    if source is not None:
        for i in range(len(tab) - 1):
            if not (m[i] and m[i + 1]) or not tab[i].pitches or not tab[i + 1].pitches:
                continue
            a, b = _source_pitch(source, placed[i]), _source_pitch(source, placed[i + 1])
            if a is None or b is None:
                continue
            d_tab = min(tab[i + 1].pitches) - min(tab[i].pitches)
            d_src = b - a
            pairs += 1
            ex += d_tab == d_src
            e12 += (d_tab - d_src) % 12 == 0
    return (ex / pairs if pairs else None), (e12 / pairs if pairs else None), pairs


def _rhythm_ratio(
    tab: list[TabEvent], m: np.ndarray, placed: np.ndarray, s: FollowSettings
) -> float:
    """Rhythm-ratio agreement over adjacent triples that are all matched (score vs placed time)."""
    tol = np.log2(s.rhythm_ratio_tol)
    rr_ok = rr_n = 0
    for i in range(len(tab) - 2):
        if m[i] and m[i + 1] and m[i + 2]:
            r_tab = (tab[i + 1].score_s - tab[i].score_s) / max(
                tab[i + 2].score_s - tab[i + 1].score_s, 1e-6
            )
            r_aud = (placed[i + 1] - placed[i]) / max(placed[i + 2] - placed[i + 1], 1e-6)
            rr_n += 1
            rr_ok += abs(np.log2(max(r_aud, 1e-6) / max(r_tab, 1e-6))) <= tol
    return rr_ok / rr_n if rr_n else 0.0


def _section_coverage(
    tab: list[TabEvent],
    sections: list[tuple[float, float, str]] | None,
    m: np.ndarray,
    ok: np.ndarray,
    s: FollowSettings,
) -> tuple[list[SectionMetrics], float]:
    """The per-section table and the share of big-enough sections that are covered."""
    out: list[SectionMetrics] = []
    eligible = covered = 0
    for a, b, lab, idx in _sections_of(tab, sections):
        cnt = len(idx)
        pl = float(m[idx].mean()) if cnt else 0.0
        ag = float(ok[idx].mean()) if cnt else 0.0
        cov = (
            cnt >= _MIN_SECTION_EVENTS
            and pl >= s.section_min_placement
            and ag >= s.section_min_agreement
        )
        eligible += cnt >= _MIN_SECTION_EVENTS
        covered += cov
        out.append(SectionMetrics(lab, float(a), float(b), cnt, pl, ag, bool(cov)))
    return out, (covered / eligible if eligible else 0.0)


def _diagnostics(
    m: np.ndarray,
    placed: np.ndarray,
    pred: np.ndarray,
    reference: Track | None,
    warp: Warp | None,
) -> dict[str, Any]:
    """Diagnostics only: never a quality measure, never a gate."""
    diag: dict[str, Any] = {}
    matched = bool(m.any())
    if matched:
        diag["median_abs_placed_minus_predicted_s"] = float(np.median(np.abs(placed[m] - pred[m])))
    if reference is not None and matched:
        ref_t = np.array([h.time for h in reference.hits] or [n.onset for n in reference.notes])
        if len(ref_t):
            d = np.abs(placed[m][:, None] - ref_t[None, :]).min(axis=1)
            diag["placed_on_reference_onset_35ms"] = float((d <= _PAIR_S).mean())
    if warp is not None:
        r = warp.local_ratio(8.0)
        if len(r):
            diag["local_ratio_min_med_max"] = [float(r.min()), float(np.median(r)), float(r.max())]
            diag["pinned_share"] = float(((r < _PINNED_LO) | (r > _PINNED_HI)).mean())
    return diag
