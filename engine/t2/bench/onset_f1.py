"""Generic onset F1 per label with a global offset search (T10c).

Why generic: T11 (guitar/bass), S5 (human ceiling), S6c, S7c and T20 all compare two lists of
"something happened at time t with label L" (a drum lane, a fret, a MIDI pitch). The drum scorer
(`t2.bench.drum_score`) is only the first caller, so nothing here knows about drums: an onset list is
`[(time_s, label), ...]` with any hashable label (use `None` for unlabelled onsets).

Method (follows STRUM's `vendor/strum/scripts/eval_benchmark.py`, `onset_f1` and
`_search_best_offset`, which is the number T10-T11 are judged against):
- a predicted onset is a true positive when it lies within +-`tolerance_s` of a reference onset of the
  same label, and each onset is used at most once (one-to-one);
- precision = tp / predicted, recall = tp / reference, F1 = their harmonic mean;
- a global offset is added to every predicted time and the offset with the best micro F1 is kept,
  searched over +-`max_offset_s` in `step_s` steps (STRUM: +-0.2 s, 0.01 s).

Differences from STRUM, on purpose:
- STRUM matches greedily per reference onset, picking the nearest free prediction. Here the pairing
  per label is the earliest-first sweep over two sorted lists, which is a maximum-cardinality matching
  for equal windows (the same tp as mir_eval's bipartite matching on 1-D data) and is O(n). tp, and so
  F1, can differ from STRUM's greedy by a fraction of a percent on very dense passages; it is never lower.
- STRUM searches an offset per instrument; here one offset is searched over all labels together
  (a recording has one sync error, not one per lane). Per-label numbers are reported at that offset.
- Offset ties (a sparse song is at 100% for a whole plateau of offsets) are broken by the smallest mean
  absolute timing error of the matched pairs, then by the smaller |offset|, so a pure shift is recovered
  exactly instead of landing anywhere on the plateau.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable, Iterable
from dataclasses import asdict, dataclass, field

DEFAULT_TOLERANCE_S = 0.100
DEFAULT_MAX_OFFSET_S = 0.200
DEFAULT_STEP_S = 0.010

Onset = tuple[float, Hashable]


@dataclass(slots=True)
class OnsetScore:
    """Counts and rates for one label (or for all labels pooled)."""

    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    tp: int = 0
    fp: int = 0
    fn: int = 0
    n_ref: int = 0
    n_pred: int = 0
    #: mean |pred + offset - ref| over matched pairs, seconds; None with no matches
    mean_abs_error_s: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(slots=True)
class OnsetResult:
    """Per-label scores, the pooled (micro) score, and the offset used."""

    per_label: dict[Hashable, OnsetScore] = field(default_factory=dict)
    micro: OnsetScore = field(default_factory=OnsetScore)
    #: seconds added to every predicted time to get this result (0.0 when no search was run)
    best_offset_s: float = 0.0
    tolerance_s: float = DEFAULT_TOLERANCE_S
    searched: bool = False

    @property
    def f1(self) -> float:
        return self.micro.f1

    def to_dict(self) -> dict:
        return {
            "per_label": {str(k): v.to_dict() for k, v in self.per_label.items()},
            "micro": self.micro.to_dict(),
            "best_offset_s": self.best_offset_s,
            "tolerance_s": self.tolerance_s,
            "searched": self.searched,
        }


def _prf(tp: int, n_ref: int, n_pred: int, err_sum: float) -> OnsetScore:
    fp, fn = n_pred - tp, n_ref - tp
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_ref if n_ref else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return OnsetScore(p, r, f, tp, fp, fn, n_ref, n_pred, err_sum / tp if tp else None)


def match_times(
    ref: list[float], pred: list[float], tolerance_s: float, offset_s: float = 0.0
) -> tuple[int, float]:
    """One-to-one matches between two sorted time lists: (tp, sum of |pred+offset-ref|).

    Earliest-first sweep: an onset that can no longer be matched by anything later is skipped, so
    the number of pairs is the maximum possible within the window.
    """
    i = j = tp = 0
    err = 0.0
    nr, npd = len(ref), len(pred)
    eps = 1e-9  # a pair exactly at the tolerance counts (float grids make 0.1 land on 0.1000000001)
    while i < nr and j < npd:
        d = pred[j] + offset_s - ref[i]
        if d < -tolerance_s - eps:
            j += 1
        elif d > tolerance_s + eps:
            i += 1
        else:
            tp += 1
            err += abs(d)
            i += 1
            j += 1
    return tp, err


def match_pairs(
    ref: list[float], pred: list[float], tolerance_s: float, offset_s: float = 0.0
) -> list[tuple[int, int, float]]:
    """The pairs behind `match_times`: `(ref index, pred index, signed error)` for two sorted time lists.

    The signed error is `pred + offset - ref` (negative: the prediction is early). R4 section 2.2 needs the
    signed error of every matched pair for the timing metrics; `match_times` keeps only the count and the sum.
    """
    i = j = 0
    out: list[tuple[int, int, float]] = []
    nr, npd = len(ref), len(pred)
    eps = 1e-9
    while i < nr and j < npd:
        d = pred[j] + offset_s - ref[i]
        if d < -tolerance_s - eps:
            j += 1
        elif d > tolerance_s + eps:
            i += 1
        else:
            out.append((i, j, d))
            i += 1
            j += 1
    return out


def _group(onsets: Iterable[Onset]) -> dict[Hashable, list[float]]:
    out: dict[Hashable, list[float]] = defaultdict(list)
    for t, label in onsets:
        out[label].append(float(t))
    for v in out.values():
        v.sort()
    return out


def _score_at(
    ref: dict[Hashable, list[float]],
    pred: dict[Hashable, list[float]],
    tolerance_s: float,
    offset_s: float,
) -> OnsetResult:
    per: dict[Hashable, OnsetScore] = {}
    tot_tp = tot_ref = tot_pred = 0
    tot_err = 0.0
    for label in sorted(set(ref) | set(pred), key=lambda x: (str(type(x)), str(x))):
        r, p = ref.get(label, []), pred.get(label, [])
        tp, err = match_times(r, p, tolerance_s, offset_s)
        per[label] = _prf(tp, len(r), len(p), err)
        tot_tp, tot_ref, tot_pred, tot_err = (
            tot_tp + tp,
            tot_ref + len(r),
            tot_pred + len(p),
            tot_err + err,
        )
    return OnsetResult(per, _prf(tot_tp, tot_ref, tot_pred, tot_err), offset_s, tolerance_s, False)


def onset_f1(
    reference: Iterable[Onset],
    predicted: Iterable[Onset],
    *,
    tolerance_s: float = DEFAULT_TOLERANCE_S,
    offset_s: float = 0.0,
) -> OnsetResult:
    """Score `predicted` against `reference` at a fixed offset (no search).

    Labels must be equal to match. A label present on only one side scores 0 on that label and still
    counts in the micro score.
    """
    return _score_at(_group(reference), _group(predicted), tolerance_s, offset_s)


def search_offset(
    reference: Iterable[Onset],
    predicted: Iterable[Onset],
    *,
    tolerance_s: float = DEFAULT_TOLERANCE_S,
    max_offset_s: float = DEFAULT_MAX_OFFSET_S,
    step_s: float = DEFAULT_STEP_S,
) -> OnsetResult:
    """Best global offset (added to predicted times) by micro F1, then mean error, then |offset|.

    Returns the full `OnsetResult` at that offset with `searched=True`. The grid is
    `k * step_s` for k in -n..n, n = round(max_offset_s / step_s); `max_offset_s=0` scores offset 0 only.
    """
    if step_s <= 0:
        raise ValueError("step_s must be > 0")
    ref, pred = _group(reference), _group(predicted)
    n = round(max_offset_s / step_s) if max_offset_s > 0 else 0
    best: OnsetResult | None = None
    best_key: tuple[float, float, float] | None = None
    for k in range(-n, n + 1):
        off = round(k * step_s, 9)
        res = _score_at(ref, pred, tolerance_s, off)
        err = res.micro.mean_abs_error_s
        key = (-res.micro.f1, err if err is not None else float("inf"), abs(off))
        if best_key is None or key < best_key:
            best, best_key = res, key
    assert best is not None
    best.searched = True
    return best


def score_onsets(
    reference: Iterable[Onset],
    predicted: Iterable[Onset],
    *,
    tolerance_s: float = DEFAULT_TOLERANCE_S,
    max_offset_s: float = DEFAULT_MAX_OFFSET_S,
    step_s: float = DEFAULT_STEP_S,
    search: bool = True,
) -> OnsetResult:
    """`search_offset` when `search`, else `onset_f1` at offset 0. The usual entry point."""
    if search:
        return search_offset(
            reference, predicted, tolerance_s=tolerance_s, max_offset_s=max_offset_s, step_s=step_s
        )
    return onset_f1(reference, predicted, tolerance_s=tolerance_s)
