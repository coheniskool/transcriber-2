"""Vocals, keys (five-fret) and sustain metrics for `eval-v2` (R27, SPEC F3.4 A2; parameters from R4 §3-§4).

Every function takes `Note`/`Lyric`/`Span` lists or `Track`s as read by `t2.overrides.chart_ref` (reference,
chart seconds) and from `analysis.json` (prediction, audio seconds). The alignment offset `a` follows R4 §1:
`audio_time = chart_time + a`, so the prediction is compared as `pred_time - a` (`offset_s=a`). R5 wires these
into the bench; they are standalone so they can be tested and used without it.

Conventions shared by all results:
- one-to-one matching, inclusive at the boundary (`EPS`);
- precision is `None` when there are no predictions; recall and F1 are `None` when the reference is empty
  (the song is "not scored" for that part, R4 §2.2); with predictions missing, recall and F1 are 0.0;
- a rate that has no cases (for example pitchless agreement with no matched notes) is `None`, never 1.0.

Vocals (PART VOCALS, harmonies ignored): COnP = onset within 50 ms and pitch within 1 semitone, as a maximum
bipartite matching; octave-folded COnP replaces the pitch difference by its distance to the nearest multiple
of 12; COn = onset only (reported at 100 ms, STRUM's comparison); pitchless agreement over COn-50 ms pairs;
phrase-boundary F1 at 250 ms; word onset error over words aligned by `difflib`. Notes flagged PITCHLESS (`#`,
`^`, percussion 96/97) are not pitch-judged: they are left out of COnP on both sides and kept in COn.

Sustains: `canonicalise_sustains` applies the scan-chart rules quoted in SPEC A2 (>= 40 ms before the next
onset of the part, then a length under 100 ms is a tap) to both sides. `score_sustains` reports sustain-vs-tap
F1 over the two-stage pairs, the share of both-sustained pairs whose length agrees within one 1/16 step
(0.25 beat, beats from the reference tempo map), and mean interval IoU.

Five-fret (guitar set, used for 5-lane keys): lane-agnostic onset F1 at several tolerances, lane-correct F1,
two-stage lane accuracy, per-lane F1, chord agreement and fret-direction agreement (R4 §3).

R31a lane diagnostics (`lane_stats`): two-stage accuracy pairs same-lane notes first, so it has a chance level
far above 0.2. `lane_null` is that accuracy with the predicted lanes shuffled within the song (marginals kept,
mean of `NULL_DRAWS` seeded draws) and `lane_lift` is accuracy minus null. The other numbers use one-stage
(lane-blind) pairs: exact and within-one-lane accuracy, the best constant lane shift (register error), and
Spearman of the lanes. `lane_share_l1` compares lane marginals; `open_recall` is over reference open notes.
"""

from __future__ import annotations

import bisect
import difflib
import itertools
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.stats import spearmanr

from t2.schema.events import OPEN, Lyric, Note, NoteFlag, Span, SpanKind, Track

EPS = 1e-9
CONP_ONSET_S = 0.050
CONP_PITCH_SEMITONES = 1
CON_LOOSE_S = 0.100
PHRASE_TOL_S = 0.250
WORD_NEAR_S = 0.300
LANE_TOL_S = 0.050
ONSET_TOLS_S = (0.025, 0.050, 0.100)
SUSTAIN_MIN_GAP_S = 0.040
SUSTAIN_MIN_LEN_S = 0.100
SIXTEENTH_BEATS = 0.25
CHORD_JOIN_S = 0.005
NULL_DRAWS = 20
NULL_SEED = 31
MAX_SHIFT = 4  # lanes 0..4

_MARKUP = set("-#^=+$%/")


# ── shared pieces ───────────────────────────────────────────────────────────────


@dataclass(slots=True)
class PRF:
    """Precision, recall, F1 with the `None` conventions of the module docstring."""

    precision: float | None
    recall: float | None
    f1: float | None
    tp: int
    n_ref: int
    n_pred: int

    def to_dict(self) -> dict:
        return asdict(self)


def prf(tp: int, n_ref: int, n_pred: int) -> PRF:
    p = tp / n_pred if n_pred else None
    r = tp / n_ref if n_ref else None
    if not n_ref:
        f = None
    elif not tp:
        f = 0.0
    else:
        f = 2 * tp / (n_ref + n_pred)
    return PRF(p, r, f, tp, n_ref, n_pred)


def sweep_pairs(ref: Sequence[float], pred: Sequence[float], tol: float) -> list[tuple[int, int]]:
    """One-to-one (ref index, pred index) pairs, earliest first; both lists must be sorted."""
    i = j = 0
    out: list[tuple[int, int]] = []
    while i < len(ref) and j < len(pred):
        d = pred[j] - ref[i]
        if d < -tol - EPS:
            j += 1
        elif d > tol + EPS:
            i += 1
        else:
            out.append((i, j))
            i += 1
            j += 1
    return out


def max_matching(
    ref_t: Sequence[float],
    pred_t: Sequence[float],
    tol: float,
    edge_ok: Callable[[int, int], bool] | None = None,
) -> int:
    """Size of a maximum bipartite matching: edges where |dt| <= tol and `edge_ok(i, j)` (default all)."""
    rows: list[int] = []
    cols: list[int] = []
    for j, t in enumerate(pred_t):
        lo = bisect.bisect_left(ref_t, t - tol - EPS)
        hi = bisect.bisect_right(ref_t, t + tol + EPS)
        for i in range(lo, hi):
            if edge_ok is None or edge_ok(i, j):
                rows.append(j)
                cols.append(i)
    if not rows:
        return 0
    g = csr_matrix(
        (np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(len(pred_t), len(ref_t))
    )
    m = maximum_bipartite_matching(g, perm_type="row")
    return int((m >= 0).sum())


def _times(notes: Sequence[Note], offset_s: float = 0.0) -> list[float]:
    return sorted(n.onset - offset_s for n in notes)


def _pitchless(n: Note) -> bool:
    return n.pitch is None or NoteFlag.PITCHLESS in n.flags


def _folded(d: int) -> int:
    d = abs(d) % 12
    return min(d, 12 - d)


# ── vocals ──────────────────────────────────────────────────────────────────────


def lyric_words(lyrics: Sequence[Lyric]) -> list[tuple[float, str]]:
    """(time of first syllable, cleaned word) with `-`/`=` continuations joined.

    Text is lower-cased and stripped of markup (`- # ^ = + $ % /`) and punctuation. Bracketed events and
    tokens with no letters or digits left (`+` slides) are not words.
    """
    out: list[tuple[float, str]] = []
    cur: str | None = None
    cur_t = 0.0
    for ly in sorted(lyrics, key=lambda x: x.time):
        raw = ly.text.strip()
        if raw.startswith("["):
            continue
        clean = "".join(c for c in raw.lower() if c.isalnum() and c not in _MARKUP)
        if not clean:
            continue
        if cur is None:
            cur, cur_t = clean, ly.time
        else:
            cur += clean
        if raw.endswith(("-", "=")):
            continue
        out.append((cur_t, cur))
        cur = None
    if cur is not None:
        out.append((cur_t, cur))
    return out


def _phrase_boundaries(spans: Sequence[Span]) -> list[float]:
    ts = sorted(t for s in spans if s.kind == SpanKind.PHRASE for t in (s.start, s.end))
    out: list[float] = []
    for t in ts:
        if not out or t - out[-1] > 0.001:
            out.append(t)
    return out


@dataclass(slots=True)
class VocalScore:
    conp: PRF
    conp_folded: PRF
    con100: PRF
    #: share of COn-50 ms pairs whose pitchless flag agrees; None with no pairs
    pitchless_agreement: float | None
    pitchless_pairs: int
    phrase_f1: PRF
    #: mean |dt| over aligned words, seconds; None with none aligned
    word_mean_abs_err_s: float | None
    word_share_within: float | None  # share of aligned words within 0.3 s
    words_aligned_share: float | None  # aligned / reference words; None with no reference words
    n_words_ref: int = 0
    n_words_pred: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def score_vocals(ref: Track, pred: Track, offset_s: float = 0.0) -> VocalScore:
    """A2 vocals metrics of `pred` against `ref` (`offset_s` = alignment `a`, removed from `pred`)."""
    r_pitched = sorted((n for n in ref.notes if not _pitchless(n)), key=lambda n: n.onset)
    p_pitched = sorted(
        (n for n in pred.notes if not _pitchless(n)), key=lambda n: n.onset - offset_s
    )
    rt, pt = [n.onset for n in r_pitched], [n.onset - offset_s for n in p_pitched]

    def conp(folded: bool) -> PRF:
        def ok(i: int, j: int) -> bool:
            d = p_pitched[j].pitch - r_pitched[i].pitch  # type: ignore[operator]
            return (_folded(d) if folded else abs(d)) <= CONP_PITCH_SEMITONES

        return prf(max_matching(rt, pt, CONP_ONSET_S, ok), len(rt), len(pt))

    r_all = sorted(ref.notes, key=lambda n: n.onset)
    p_all = sorted(pred.notes, key=lambda n: n.onset - offset_s)
    ra, pa = [n.onset for n in r_all], [n.onset - offset_s for n in p_all]
    con = prf(max_matching(ra, pa, CON_LOOSE_S), len(ra), len(pa))
    pairs = sweep_pairs(ra, pa, CONP_ONSET_S)
    agree = sum(_pitchless(r_all[i]) == _pitchless(p_all[j]) for i, j in pairs)

    rb, pb = _phrase_boundaries(ref.spans), [t - offset_s for t in _phrase_boundaries(pred.spans)]
    phrase = prf(len(sweep_pairs(rb, pb, PHRASE_TOL_S)), len(rb), len(pb))

    rw, pw = lyric_words(ref.lyrics), lyric_words(pred.lyrics)
    sm = difflib.SequenceMatcher(None, [w for _, w in rw], [w for _, w in pw], autojunk=False)
    errs = [
        abs((pw[b + k][0] - offset_s) - rw[a + k][0])
        for a, b, size in sm.get_matching_blocks()
        for k in range(size)
    ]
    return VocalScore(
        conp=conp(False),
        conp_folded=conp(True),
        con100=con,
        pitchless_agreement=agree / len(pairs) if pairs else None,
        pitchless_pairs=len(pairs),
        phrase_f1=phrase,
        word_mean_abs_err_s=float(np.mean(errs)) if errs else None,
        word_share_within=sum(e <= WORD_NEAR_S + EPS for e in errs) / len(errs) if errs else None,
        words_aligned_share=(len(errs) / len(rw)) if rw else None,
        n_words_ref=len(rw),
        n_words_pred=len(pw),
    )


# ── sustains ────────────────────────────────────────────────────────────────────


def canonicalise_sustains(notes: Sequence[Note]) -> list[Note]:
    """Copies of `notes` (sorted by onset) with scan-chart's sustain rules applied.

    The end is trimmed so that at least 40 ms remain before the next onset of the part (any lane); a length
    under 100 ms then becomes a tap (`offset == onset`). The same function is used on both sides.
    """
    ns = sorted(notes, key=lambda n: (n.onset, n.lane if n.lane is not None else -1))
    onsets = sorted({n.onset for n in ns})
    out: list[Note] = []
    for n in ns:
        end = n.offset
        if end > n.onset:
            k = bisect.bisect_right(onsets, n.onset + 0.001 + EPS)
            if k < len(onsets):
                end = min(end, onsets[k] - SUSTAIN_MIN_GAP_S)
        if end - n.onset < SUSTAIN_MIN_LEN_S - EPS:
            end = n.onset
        out.append(Note(n.onset, end, n.pitch, n.lane, n.velocity, n.confidence, n.kind, n.flags))
    return out


def pair_notes(
    ref: Sequence[Note], pred: Sequence[Note], tol: float = LANE_TOL_S, offset_s: float = 0.0
) -> tuple[list[tuple[int, int]], int]:
    """Two-stage pairs (R4 §3): same lane first, then the leftovers lane-agnostically.

    `ref` and `pred` must be sorted by onset. Returns (pairs of indexes, number of stage-1 pairs).
    """
    pairs: list[tuple[int, int]] = []
    used_r: set[int] = set()
    used_p: set[int] = set()
    lanes = {n.lane for n in ref} | {n.lane for n in pred}
    for lane in sorted(lanes, key=lambda x: (x is None, x)):
        ri = [i for i, n in enumerate(ref) if n.lane == lane]
        pj = [j for j, n in enumerate(pred) if n.lane == lane]
        for a, b in sweep_pairs(
            [ref[i].onset for i in ri], [pred[j].onset - offset_s for j in pj], tol
        ):
            pairs.append((ri[a], pj[b]))
            used_r.add(ri[a])
            used_p.add(pj[b])
    n1 = len(pairs)
    ri = [i for i in range(len(ref)) if i not in used_r]
    pj = [j for j in range(len(pred)) if j not in used_p]
    for a, b in sweep_pairs(
        [ref[i].onset for i in ri], [pred[j].onset - offset_s for j in pj], tol
    ):
        pairs.append((ri[a], pj[b]))
    return pairs, n1


@dataclass(slots=True)
class SustainScore:
    #: positive = sustained, over the two-stage pairs
    tap_f1: PRF
    #: both-sustained pairs
    length_n: int
    #: share of those with |length difference| <= 1/16 step (0.25 beat); None with none
    length_within: float | None
    #: mean interval IoU (seconds) of those pairs; None with none
    iou: float | None
    n_pairs: int = 0
    n_ref_sustains: int = 0
    n_pred_sustains: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def score_sustains(
    ref: Sequence[Note],
    pred: Sequence[Note],
    beat_of: Callable[[float], float],
    offset_s: float = 0.0,
    tol_s: float = LANE_TOL_S,
) -> SustainScore:
    """Sustain metrics (module docstring). `beat_of` maps chart seconds to beats (reference tempo map)."""
    r = canonicalise_sustains(ref)
    p = canonicalise_sustains(pred)
    pairs, _ = pair_notes(r, p, tol_s, offset_s)
    rs = lambda n: n.offset > n.onset
    tp = fp = fn = 0
    within: list[bool] = []
    ious: list[float] = []
    for i, j in pairs:
        a, b = r[i], p[j]
        sa, sb = rs(a), rs(b)
        if sa and sb:
            tp += 1
            b0, b1 = b.onset - offset_s, b.offset - offset_s
            la = beat_of(a.offset) - beat_of(a.onset)
            lb = beat_of(b1) - beat_of(b0)
            within.append(abs(la - lb) <= SIXTEENTH_BEATS + EPS)
            inter = max(0.0, min(a.offset, b1) - max(a.onset, b0))
            union = (a.offset - a.onset) + (b1 - b0) - inter
            ious.append(inter / union if union > 0 else 0.0)
        elif sb:
            fp += 1
        elif sa:
            fn += 1
    n_ref_sus = sum(rs(n) for n in r)
    n_pred_sus = sum(rs(n) for n in p)
    if tp + fp + fn == 0:
        tap = PRF(None, 0.0 if n_ref_sus else None, 0.0 if n_ref_sus else None, 0, n_ref_sus, 0)
    else:
        tap = PRF(
            tp / (tp + fp) if tp + fp else None,
            tp / (tp + fn) if tp + fn else None,
            2 * tp / (2 * tp + fp + fn) if (tp or fp or fn) else None,
            tp,
            tp + fn,
            tp + fp,
        )
    return SustainScore(
        tap_f1=tap,
        length_n=len(within),
        length_within=sum(within) / len(within) if within else None,
        iou=float(np.mean(ious)) if ious else None,
        n_pairs=len(pairs),
        n_ref_sustains=n_ref_sus,
        n_pred_sustains=n_pred_sus,
    )


# ── five-fret (guitar set; 5-lane keys) ─────────────────────────────────────────


def _events(notes: Sequence[Note], offset_s: float = 0.0) -> list[tuple[float, list[Note]]]:
    """Notes whose onsets are within 5 ms of the group's first become one event."""
    out: list[tuple[float, list[Note]]] = []
    for n in sorted(notes, key=lambda n: n.onset):
        t = n.onset - offset_s
        if out and t - out[-1][0] <= CHORD_JOIN_S + EPS:
            out[-1][1].append(n)
        else:
            out.append((t, [n]))
    return out


def _position(ev: list[Note]) -> float | None:
    lanes = [n.lane for n in ev]
    if any(x is None or x == 7 for x in lanes):  # open note: no fret position
        return None
    return float(np.mean(lanes))


def _direction(a: float, b: float) -> int:
    return (b > a + 1e-9) - (b < a - 1e-9)


def _shifted(lane: int, k: int) -> int:
    """`lane` moved by `k` frets, clipped to green..orange; open notes do not move."""
    return lane if lane == OPEN else min(4, max(0, lane + k))


def lane_stats(
    ref: Sequence[Note],
    pred: Sequence[Note],
    offset_s: float = 0.0,
    *,
    null_draws: int = NULL_DRAWS,
    seed: int = NULL_SEED,
) -> dict:
    """R31a lane diagnostics (module docstring). Notes without a lane are ignored; `None` = no cases."""
    key = lambda n: (n.onset, n.lane)
    r = sorted((n for n in ref if n.lane is not None), key=key)
    p = sorted((n for n in pred if n.lane is not None), key=key)
    out: dict = dict.fromkeys(LANE_STAT_KEYS)
    n_open = sum(n.lane == OPEN for n in r)
    if n_open:
        rt = [n.onset for n in r if n.lane == OPEN]
        pt = [n.onset - offset_s for n in p if n.lane == OPEN]
        out["open_recall"] = len(sweep_pairs(rt, pt, LANE_TOL_S)) / n_open
    if r and p:
        cr, cp = Counter(n.lane for n in r), Counter(n.lane for n in p)
        out["lane_share_l1"] = sum(
            abs(cr[x] / len(r) - cp[x] / len(p)) for x in sorted(set(cr) | set(cp))
        )
    pairs, n1 = pair_notes(r, p, LANE_TOL_S, offset_s)
    if not pairs:
        return out
    out["lane_accuracy"] = n1 / len(pairs)

    rng = np.random.default_rng(seed)
    lanes = [n.lane for n in p]
    nulls = []
    for _ in range(null_draws):
        perm = rng.permutation(len(p))
        sp = [Note(n.onset, n.offset, lane=lanes[k]) for n, k in zip(p, perm, strict=True)]
        q, m1 = pair_notes(r, sp, LANE_TOL_S, offset_s)
        nulls.append(m1 / len(q))
    out["lane_null"] = float(np.mean(nulls))
    out["lane_lift"] = out["lane_accuracy"] - out["lane_null"]

    blind = sweep_pairs([n.onset for n in r], [n.onset - offset_s for n in p], LANE_TOL_S)
    both = [(r[i].lane, p[j].lane) for i, j in blind]
    out["one_stage"] = sum(a == b for a, b in both) / len(both)
    out["within_one"] = sum(
        a == b if OPEN in (a, b) else abs(a - b) <= 1 for a, b in both
    ) / len(both)
    acc = {
        k: sum(a == _shifted(b, k) for a, b in both) / len(both)
        for k in sorted(range(-MAX_SHIFT, MAX_SHIFT + 1), key=abs)  # ties: smallest shift
    }
    best = max(acc, key=acc.__getitem__)
    out["best_shift"], out["best_shift_accuracy"] = best, acc[best]
    fretted = [(a, b) for a, b in both if OPEN not in (a, b)]
    if len({a for a, _ in fretted}) > 1 and len({b for _, b in fretted}) > 1:
        out["spearman"] = float(spearmanr(*zip(*fretted, strict=True)).statistic)
    return out


LANE_STAT_KEYS = (
    "lane_accuracy",
    "lane_null",
    "lane_lift",
    "one_stage",
    "within_one",
    "best_shift",
    "best_shift_accuracy",
    "spearman",
    "lane_share_l1",
    "open_recall",
)


@dataclass(slots=True)
class FiveFretScore:
    onset: dict[float, PRF] = field(default_factory=dict)  # tolerance (s) -> lane-agnostic PRF
    lane_f1: PRF = field(default_factory=lambda: prf(0, 0, 0))  # lane-correct at LANE_TOL_S
    per_lane: dict[int | None, PRF] = field(default_factory=dict)
    lane_accuracy: float | None = None  # stage-1 pairs / all pairs
    chord_agreement: float | None = None
    chord_share_ref: float | None = None
    chord_share_pred: float | None = None
    direction_agreement: float | None = None
    direction_chance: float | None = None
    direction_n: int = 0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["onset"] = {str(k): v for k, v in d["onset"].items()}
        d["per_lane"] = {str(k): v for k, v in d["per_lane"].items()}
        return d


def five_fret_metrics(
    ref: Sequence[Note],
    pred: Sequence[Note],
    offset_s: float = 0.0,
    tols_s: Sequence[float] = ONSET_TOLS_S,
) -> FiveFretScore:
    """Guitar-set metrics (R4 §3) for fret-lane notes; keys use it on 5-lane PART KEYS."""
    r = sorted(ref, key=lambda n: n.onset)
    p = sorted(pred, key=lambda n: n.onset - offset_s)
    out = FiveFretScore()
    rt, pt = [n.onset for n in r], [n.onset - offset_s for n in p]
    for tol in tols_s:
        out.onset[tol] = prf(len(sweep_pairs(rt, pt, tol)), len(r), len(p))
    pairs, n1 = pair_notes(r, p, LANE_TOL_S, offset_s)
    out.lane_f1 = prf(n1, len(r), len(p))
    for lane in sorted({n.lane for n in r} | {n.lane for n in p}, key=lambda x: (x is None, x)):
        rl = [n.onset for n in r if n.lane == lane]
        pl = [n.onset - offset_s for n in p if n.lane == lane]
        out.per_lane[lane] = prf(len(sweep_pairs(rl, pl, LANE_TOL_S)), len(rl), len(pl))
    out.lane_accuracy = n1 / len(pairs) if pairs else None

    re_, pe = _events(r), _events(p, offset_s)
    epairs = sweep_pairs([t for t, _ in re_], [t for t, _ in pe], LANE_TOL_S)
    if re_:
        out.chord_share_ref = sum(len(e) >= 2 for _, e in re_) / len(re_)
    if pe:
        out.chord_share_pred = sum(len(e) >= 2 for _, e in pe) / len(pe)
    if epairs:
        out.chord_agreement = sum(
            (len(re_[i][1]) >= 2) == (len(pe[j][1]) >= 2) for i, j in epairs
        ) / len(epairs)
    ref_d: list[int] = []
    pred_d: list[int] = []
    for (i, j), (i2, j2) in itertools.pairwise(epairs):
        if i2 != i + 1 or j2 != j + 1:
            continue
        pos = [
            _position(re_[i][1]),
            _position(re_[i2][1]),
            _position(pe[j][1]),
            _position(pe[j2][1]),
        ]
        if any(x is None for x in pos):
            continue
        ref_d.append(_direction(pos[0], pos[1]))
        pred_d.append(_direction(pos[2], pos[3]))
    out.direction_n = len(ref_d)
    if ref_d:
        out.direction_agreement = sum(a == b for a, b in zip(ref_d, pred_d, strict=True)) / len(
            ref_d
        )
        cr, cp = Counter(ref_d), Counter(pred_d)
        n = len(ref_d)
        out.direction_chance = sum(cr[d] / n * cp[d] / n for d in (-1, 0, 1))
    return out
