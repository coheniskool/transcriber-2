"""Apply a tab, MIDI or reference-chart override to an `AnalysisFile` (T15; SPEC F2.3, ADR-008).

An override either **replaces** a part's detector output or **checks** it (`mode`):

- replace: the reference is aligned to the part's stem audio (`t2.overrides.align`), shifted into audio
  time, and becomes `parts.<part>` with `by.source` = `"reference"` (CH chart) or `"override"` (tab, MIDI),
  `by.detector` = `reference.chart` / `override.gp` / `override.midi`, and the offset and alignment numbers
  in `by.settings`. The detector's output it displaced is compared with the reference and kept as a
  `Check` (`prior_detector_onset_f1_100ms`), so the file shows both who made the notes and how the detector
  would have done.
- check: the detector output stays; a `Check` (`onset_f1_100ms`) is added to its field and every 10 s window
  where the detector disagrees with the aligned reference gets a `review` span flagged `override_mismatch`.

Nothing is replaced when the alignment is not trustworthy (no clear correlation peak, too few matches) or
the reference cannot be read: the detector output stays, a review span says why, and the report says
`applied=False`. A tab is score time, not recording time, so its alignment is judged the same way and a tab
that drifts fails the check instead of being applied crooked.

Audio for alignment is the part's own stem when `stems.<part>` is ok (drums, bass, guitar, keys, vocals),
else the source mix. Detector output is never used to align (T10d: STRUM's drum hits are what is under test).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from t2.bench.onset_f1 import onset_f1, search_offset
from t2.overrides import align as align_mod
from t2.overrides.chart_ref import ChartRef, UnsupportedPart, read_chart_part
from t2.overrides.tab import TabRef, UnsupportedTab, read_tab
from t2.schema.analysis import AnalysisFile, Check, Detected, Provenance, ReviewSpan
from t2.schema.events import Part, Track

Mode = Literal["replace", "check"]
Kind = Literal["chart", "tab"]
WINDOW_S = 10.0
MIN_WINDOW_HITS = 8
MISMATCH_F1 = 0.25
_STEM_FOR_PART = {
    "drums": "drums",
    "bass": "bass",
    "guitar": "guitar",
    "keys": "keys",
    "vocals": "vocals",
}


@dataclass(slots=True)
class OverrideSpec:
    part: Part
    kind: Kind  # "chart": a CH song folder (or notes.mid/.chart); "tab": .gp3-.gp5 or MIDI
    path: Path
    mode: Mode = "replace"
    track: int | str | None = None  # tab track index or name
    max_lag_s: float = 1.5


@dataclass(slots=True)
class OverrideReport:
    part: str
    mode: str
    applied: bool
    reason: str = ""
    source: str = ""  # reference.chart / override.gp / override.midi
    audio: str = ""  # file the reference was aligned to
    align: dict[str, Any] = field(default_factory=dict)
    aligned_within_20ms: bool = False
    f1: float | None = None  # detector vs aligned reference, onset only, +-100 ms, no offset search
    f1_searched: float | None = None
    f1_offset_s: float | None = None


Estimator = Callable[..., align_mod.AlignResult]


def apply_overrides(
    af: AnalysisFile,
    song_dir: Path,
    specs: list[OverrideSpec],
    *,
    version: str = "",
    estimate: Estimator | None = None,
) -> list[OverrideReport]:
    """Apply `specs` in order to `af` in place; returns one report per spec. `estimate` replaces the
    audio aligner (tests)."""
    claims: dict[tuple[Path, int], str] = {}  # (tab file, track) -> the part that took it
    return [
        _apply_one(af, Path(song_dir), s, version, estimate or align_mod.estimate_offset, claims)
        for s in specs
    ]


# ── One override ────────────────────────────────────────────────────────────────


def _load(
    spec: OverrideSpec, claims: dict[tuple[Path, int], str] | None = None
) -> tuple[Track, list[float], str, str, dict[str, Any]]:
    """(chart-time track, its times, detector name, source kind, settings about the reference)"""
    if spec.kind == "chart":
        ref: ChartRef = read_chart_part(spec.path, spec.part)
        info = {"fmt": ref.fmt, "delay_ms": ref.delay_ms, **ref.meta}
        return ref.track, ref.times, "reference.chart", "reference", info
    tab: TabRef = read_tab(spec.path, spec.part, spec.track)
    if claims is not None and tab.track_index is not None:
        key = (Path(spec.path).resolve(), tab.track_index)
        owner = claims.get(key)
        if owner is not None and owner != spec.part and spec.track is None:
            # one track must not silently feed several parts; an explicit --track says it is meant
            raise UnsupportedTab(
                f"track {tab.track_index} ({tab.track_name!r}) of {Path(spec.path).name} is already "
                f"used for {owner}; pass --track {spec.part}=INDEX|NAME to pick another track "
                "(or the same index explicitly if one track really should feed both)"
            )
        claims.setdefault(key, spec.part)
    det = "override.gp" if tab.kind == "guitarpro" else "override.midi"
    info = {
        "format": tab.kind,
        "title": tab.title,
        "track": tab.track_name,
        "tempo_bpm": tab.tempo_bpm,
    }
    if tab.dropped:
        info["dropped"] = tab.dropped
    return tab.track, tab.times, det, "override", info


def _audio_for(af: AnalysisFile, song_dir: Path, part: str) -> tuple[Path | None, str]:
    stem = _STEM_FOR_PART.get(part)
    if stem:
        f = af.stems.get(stem)  # type: ignore[call-overload]
        if f is not None and f.status == "ok" and f.value is not None:
            p = song_dir / f.value.path
            if p.is_file():
                return p, f"stems.{stem}"
    if af.source.audio_path and (song_dir / af.source.audio_path).is_file():
        return song_dir / af.source.audio_path, "source"
    return None, ""


def _apply_one(
    af: AnalysisFile,
    song_dir: Path,
    spec: OverrideSpec,
    version: str,
    estimate: Estimator,
    claims: dict[tuple[Path, int], str] | None = None,
) -> OverrideReport:
    rep = OverrideReport(spec.part, spec.mode, False)
    try:
        track, times, detector, source, info = _load(spec, claims)
    except (UnsupportedPart, UnsupportedTab, FileNotFoundError) as e:
        rep.reason = f"cannot read the reference: {e}"
        _flag(af, spec, f"override_mismatch: {rep.reason}", detector=f"override.{spec.kind}")
        return rep
    rep.source = detector
    audio, audio_name = _audio_for(af, song_dir, spec.part)
    if audio is None:
        rep.reason = "no audio to align to (no stem and no source file)"
        _flag(af, spec, rep.reason, detector=detector)
        return rep
    rep.audio = audio_name
    res = estimate(times, audio=audio, max_lag_s=spec.max_lag_s)
    rep.align = res.to_dict()
    rep.aligned_within_20ms = align_mod.aligned_within(res)
    if not res.ok:
        rep.reason = f"alignment failed: {res.reason}"
        _flag(af, spec, rep.reason, detector=detector)
        return rep
    shifted, dropped = _shift(track, res.offset_s)
    prior = af.parts.get(spec.part)
    prior_track = prior.value if prior is not None and prior.status == "ok" else None
    check = _compare(prior_track, shifted, spec.part)
    if check:
        rep.f1, rep.f1_searched, rep.f1_offset_s = (
            check["f1"],
            check["f1_searched"],
            check["offset"],
        )
    by = Provenance(
        detector=detector,
        version=version,
        source=source,  # type: ignore[arg-type]
        settings={
            "path": str(spec.path),
            "mode": spec.mode,
            "offset_s": round(res.offset_s, 5),
            "audio": audio_name,
            "align": {
                k: rep.align[k]
                for k in (
                    "xcorr_offset_s",
                    "method_gap_s",
                    "ncc",
                    "peak_ratio",
                    "match_rate",
                    "residual_median_s",
                    "residual_p90_s",
                    "window_spread_s",
                )
            },
            "aligned_within_20ms": rep.aligned_within_20ms,
            "reference": info,
            **({"dropped_before_zero": dropped} if dropped else {}),
            **({"replaces": prior.by.detector} if prior is not None else {}),
        },
        inputs=(audio_name,) if audio_name != "source" else ("source",),
    )
    if spec.mode == "check":
        if prior is None or prior_track is None:
            rep.reason = "no detector output to check (part not ok)"
            return rep
        prior.checks.append(_check(by, "onset_f1_100ms", check))
        af.review.extend(_mismatch_spans(prior_track, shifted, spec.part, detector))
        rep.applied = True
        return rep
    field_ = Detected(by=by, status="ok", value=shifted)
    if check and prior is not None:
        field_.checks.append(_check(prior.by, "prior_detector_onset_f1_100ms", check))
    if not rep.aligned_within_20ms:
        span = ReviewSpan(
            target=f"parts.{spec.part}",
            start=0.0,
            end=af.source.duration,
            detector=detector,
            flags=("override_mismatch",),
            message=_why_not_tight(res),
        )
        af.review.append(span)
    af.parts[spec.part] = field_
    rep.applied = True
    return rep


def _why_not_tight(res: align_mod.AlignResult) -> str:
    bits = []
    if res.method_gap_s > 0.02:
        bits.append(f"estimators differ by {res.method_gap_s * 1000:.0f} ms")
    if res.residual_median_s > 0.02:
        bits.append(f"median residual {res.residual_median_s * 1000:.0f} ms")
    if res.window_spread_s is not None and res.window_spread_s > align_mod._spread_tol(res, 0.02):
        bits.append(f"offset drifts {res.window_spread_s * 1000:.0f} ms across the song")
    if res.drift_note:
        bits.append(res.drift_note)
    return "aligned but not within 20 ms: " + ", ".join(bits)


def _flag(af: AnalysisFile, spec: OverrideSpec, message: str, *, detector: str) -> None:
    af.review.append(
        ReviewSpan(
            target=f"parts.{spec.part}",
            start=0.0,
            end=af.source.duration,
            detector=detector,
            flags=("override_mismatch",),
            message=message,
        )
    )


# ── Shifting and comparing ──────────────────────────────────────────────────────


def _shift(track: Track, offset: float) -> tuple[Track, int]:
    """Copy of `track` moved into audio time; events that land before 0 are dropped (counted)."""
    hits = [dataclasses.replace(h, time=h.time + offset) for h in track.hits]
    notes = [
        dataclasses.replace(n, onset=n.onset + offset, offset=n.offset + offset)
        for n in track.notes
    ]
    dropped = sum(1 for h in hits if h.time < 0) + sum(1 for n in notes if n.onset < 0)
    return (
        dataclasses.replace(
            track,
            difficulty=None,
            hits=[h for h in hits if h.time >= 0],
            notes=[n for n in notes if n.onset >= 0],
            settings={**track.settings, "reference_difficulty": "expert"},
        ),
        dropped,
    )


def _onsets(track: Track, with_lane: bool) -> list[tuple[float, Any]]:
    if track.hits:
        return [(h.time, h.lane if with_lane else None) for h in track.hits]
    return [(n.onset, n.lane if with_lane else None) for n in track.notes]


def _has_lanes(track: Track) -> bool:
    if track.hits:
        return True
    return bool(track.notes) and all(n.lane is not None for n in track.notes)


def _compare(detected: Track | None, ref: Track, part: str) -> dict[str, Any] | None:
    """Detector vs aligned reference: onset F1 at +-100 ms with no offset, and with the usual search."""
    if detected is None:
        return None
    d_on, r_on = _onsets(detected, False), _onsets(ref, False)
    if not d_on or not r_on:
        return {
            "f1": 0.0,
            "f1_searched": 0.0,
            "offset": 0.0,
            "n_ref": len(r_on),
            "n_pred": len(d_on),
        }
    fixed = onset_f1(r_on, d_on)
    searched = search_offset(r_on, d_on)
    out: dict[str, Any] = {
        "f1": round(fixed.f1, 4),
        "precision": round(fixed.micro.precision, 4),
        "recall": round(fixed.micro.recall, 4),
        "f1_searched": round(searched.f1, 4),
        "offset": searched.best_offset_s,
        "n_ref": len(r_on),
        "n_pred": len(d_on),
    }
    if _has_lanes(detected) and _has_lanes(ref):
        lane = onset_f1(_onsets(ref, True), _onsets(detected, True))
        out["lane_f1"] = round(lane.f1, 4)
        out["per_lane_f1"] = {str(k): round(v.f1, 4) for k, v in lane.per_label.items()}
    return out


def _check(by: Provenance, metric: str, c: dict[str, Any] | None) -> Check:
    c = c or {}
    details = {k: v for k, v in c.items() if k != "f1"}
    return Check(by=by, metric=metric, value=float(c.get("f1", 0.0)), details=details)


def _mismatch_spans(
    detected: Track, ref: Track, part: str, detector: str, window_s: float = WINDOW_S
) -> list[ReviewSpan]:
    r_on = sorted(t for t, _ in _onsets(ref, False))
    d_on = sorted(t for t, _ in _onsets(detected, False))
    if not r_on:
        return []
    out = []
    t = 0.0
    end = r_on[-1]
    while t <= end:
        r_w = [(x, None) for x in r_on if t <= x < t + window_s]
        d_w = [(x, None) for x in d_on if t - 0.1 <= x < t + window_s + 0.1]
        if len(r_w) >= MIN_WINDOW_HITS:
            f = onset_f1(r_w, d_w).f1
            if f < MISMATCH_F1:
                out.append(
                    ReviewSpan(
                        target=f"parts.{part}",
                        start=t,
                        end=t + window_s,
                        detector=detector,
                        score=round(f, 3),
                        flags=("override_mismatch",),
                        message=f"detector and reference agree on {f:.0%} of onsets here",
                    )
                )
        t += window_s
    return out
