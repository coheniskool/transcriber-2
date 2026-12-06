"""Null alignments for the accept rule (R18b-null, tasks/findings/R18b-null.md).

Audio-only kappa is selection-biased: the matcher picks the onsets whose content agrees with the tab and
the warp is fitted to the tab's content, so dense, content-poor audio scores well against almost any tab.
The cure is a null, not a better threshold: score the same pipeline on tabs that cannot follow the
recording and accept only a real score that beats them.

Three kinds of null, cycled over `FollowSettings.null_k` replicates, seeded and deterministic:
- relabelled content (`relabel`): every part's lanes (drums) or pitch classes (pitched) are permuted by a
  derangement, timing kept; the file is re-warped (joint, coarse pass by default) and matched again, so
  the warp's own fitting bias is in the null;
- shuffled content (`shuffle`): the events' contents are dealt out to the event times in random order, so
  the lane or pitch frequencies and the timing are the real ones and only the sequence is destroyed.
  This is what a different song's tab looks like (a kick-snare-hat pattern has the same lane mix in any
  rock song), and `relabel` alone does not catch it: a Black Dog tab scored kappa 0.475 against
  Stairway To Heaven's drums, 0.27 over the relabel null (R18b-null.md). Re-warped like `relabel`;
- shifted audio (`shift`): the recording's onset stream and its content evidence are circularly shifted
  against the real warp's predictions, so the content at each predicted place is unrelated.

Only content and sequence are scored; tab time never enters.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import numpy as np

from t2.overrides.follow.events import AudioEvent, TabEvent
from t2.overrides.follow.features import LANE_BANDS, is_drums
from t2.overrides.follow.settings import FollowSettings


def _derangement(items: list[int], rng: np.random.Generator) -> dict[int, int]:
    """A random permutation of `items` with no fixed point (needs >= 2 items)."""
    while True:
        perm = [int(x) for x in rng.permutation(items)]
        if all(a != b for a, b in zip(items, perm, strict=True)):
            return dict(zip(items, perm, strict=True))


def permute_events(events: list[TabEvent], part: str, rng: np.random.Generator) -> list[TabEvent]:
    """The tab with its lanes (drums) or pitch classes (pitched) permuted by a random derangement; the
    events, their times and their counts are untouched. Drums permute among the lanes the tab uses
    (all known lanes when it uses one); pitched permute the 12 pitch classes, keeping the octave."""
    if is_drums(part):
        used = sorted({ln for e in events for ln in e.lanes})
        pool = used if len(used) >= 2 else sorted(set(used) | set(LANE_BANDS))
        if len(pool) < 2:
            return list(events)
        m = _derangement(pool, rng)
        return [dataclasses.replace(e, lanes=tuple(m[ln] for ln in e.lanes)) for e in events]
    m = _derangement(list(range(12)), rng)
    return [
        dataclasses.replace(e, pitches=tuple(p - p % 12 + m[p % 12] for p in e.pitches))
        for e in events
    ]


def shuffle_events(events: list[TabEvent], rng: np.random.Generator) -> list[TabEvent]:
    """The events' contents (lanes with their cymbal flags, pitches) dealt to the event times in a random
    order: lane and pitch frequencies and the timing are unchanged, the sequence is not."""
    order = rng.permutation(len(events))
    return [
        dataclasses.replace(
            e,
            lanes=events[j].lanes,
            cymbal=events[j].cymbal,
            pitches=events[j].pitches,
            velocity=events[j].velocity,
        )
        for e, j in zip(events, order, strict=True)
    ]


def shift_audio(
    audio: list[AudioEvent], evidence: np.ndarray, fps: float, rng: np.random.Generator
) -> tuple[list[AudioEvent], np.ndarray]:
    """The onset stream and its evidence circularly shifted by a random 20 to 80% of the stem."""
    n = evidence.shape[1]
    frames = int(rng.integers(int(0.2 * n), int(0.8 * n) + 1))
    total, d = n / fps, frames / fps
    moved = sorted(
        (dataclasses.replace(a, time_s=float((a.time_s + d) % total)) for a in audio),
        key=lambda a: a.time_s,
    )
    out = [dataclasses.replace(a, index=i) for i, a in enumerate(moved)]
    return out, np.roll(evidence, frames, axis=1)


def transpose_events(events: list[TabEvent], part: str, shift: int) -> list[TabEvent]:
    if shift == 0 or is_drums(part):
        return events
    return [dataclasses.replace(e, pitches=tuple(x + shift for x in e.pitches)) for e in events]


KINDS = ("relabel", "shuffle", "shift")


def null_kappas(
    parts: list[str],
    events: dict[str, list[TabEvent]],
    audio: dict[str, list[AudioEvent]],
    evidence: dict[str, np.ndarray],
    warp: Any,
    rewarp: Callable[[dict[str, list[TabEvent]]], Any],
    match: Callable[..., list],
    kappa: Callable[..., float],
    s: FollowSettings,
) -> dict[str, dict[str, np.ndarray]]:
    """`s.null_k` null audio kappas per part and kind (`KINDS`, cycled over the replicates; a replicate
    that cannot be fitted is skipped).

    `events` are the tab's own events (not transposed), `warp` the real warp. `rewarp(events_by_part)`
    returns the warp fitted to altered events, or None when it cannot be fitted; `match(tab, audio,
    warp, evidence, part)` and `kappa(tab, audio, matches, evidence, part)` are the real pipeline's own
    matching and scoring."""
    out: dict[str, dict[str, list[float]]] = {p: {k: [] for k in KINDS} for p in parts}
    for r in range(s.null_k):
        kind = KINDS[r % len(KINDS)]
        if kind == "shift":  # audio shifted against the real warp
            for q, p in enumerate(parts):
                rng = np.random.default_rng((s.null_seed, r, q))
                aud, ev = shift_audio(audio[p], evidence[p], s.fps, rng)
                tab = transpose_events(events[p], p, warp.transposition)
                out[p][kind].append(kappa(tab, aud, match(tab, aud, warp, ev, p), ev, p))
            continue
        rng = np.random.default_rng((s.null_seed, r))
        if kind == "relabel":
            alt = {p: permute_events(events[p], p, rng) for p in parts}
        else:
            alt = {p: shuffle_events(events[p], rng) for p in parts}
        w = rewarp(alt)
        if w is None:
            continue
        for p in parts:
            tab = transpose_events(alt[p], p, w.transposition)
            m = match(tab, audio[p], w, evidence[p], p)
            out[p][kind].append(kappa(tab, audio[p], m, evidence[p], p))
    return {p: {k: np.array(v) for k, v in d.items() if v} for p, d in out.items()}
