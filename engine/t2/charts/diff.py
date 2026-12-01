"""`t2 chart diff A B`: how many edits turn a draft chart A into a finished chart B (R26).

HTER-style: the share of the finished chart's notes a human had to touch. Per
instrument and difficulty, every gem (one note on one lane) in A and B is paired
or left over, in this order:

1. **kept**: same lane, onset within ``EPS_S`` (10 ms); if the sustains differ the
   pair also counts one **sustain_changed**. A sustain of a third of a beat or
   less is "no sustain"; two sustains differ when they are more than an eighth
   of a beat apart, or only one side has one.
2. **relaned**: leftover gems at the same onset (within ``EPS_S``) on different
   lanes (before "moved", because a human re-laning a note keeps its time).
3. **moved**: same lane, onset moved by more than ``EPS_S`` and at most one beat
   (a beat is the local beat length in A). Closest pairs first. A moved note
   whose sustain also changed counts both edits.
4. Leftovers in A are **deleted**; leftovers in B are **added**.

``edits`` = added + deleted + moved + relaned + sustain_changed (edit operations;
a note that is moved and re-sustained counts 2). ``hter`` = edits / notes in B.
Tracks present in only one file are listed, not counted. Forced/tap flags, star
power, sections and lyrics are not compared.
"""

from __future__ import annotations

import json
from argparse import Namespace
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from t2.charts.notes import Gem, Tracks, read_notes

EPS_S = 0.010
SUSTAIN_NONE_BEATS = 1 / 3
SUSTAIN_DIFF_BEATS = 1 / 8
MOVE_MAX_BEATS = 1.0
SPAN_GAP_S = 2.0
EDIT_TYPES = ("added", "deleted", "moved", "relaned", "sustain_changed")
DIFF_NAME = {"E": "easy", "M": "medium", "H": "hard", "X": "expert"}
_DIFF_ORDER = {d: i for i, d in enumerate("EMHX")}


@dataclass
class Edit:
    kind: str
    t: float  # seconds: B's time, except `deleted`, which has A's
    lane: str
    detail: str = ""


@dataclass
class TrackDiff:
    instrument: str
    difficulty: str
    notes_a: int
    notes_b: int
    kept: int
    counts: dict[str, int]
    edits: list[Edit] = field(default_factory=list)

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    @property
    def hter(self) -> float | None:
        return self.total / self.notes_b if self.notes_b else None

    def spans(self, gap_s: float = SPAN_GAP_S) -> list[dict]:
        """Group edits less than ``gap_s`` apart into spans with per-type counts."""
        out: list[dict] = []
        for e in sorted(self.edits, key=lambda e: e.t):
            if out and e.t - out[-1]["end_s"] <= gap_s:
                out[-1]["end_s"] = e.t
            else:
                out.append({"start_s": e.t, "end_s": e.t, "counts": dict.fromkeys(EDIT_TYPES, 0)})
            out[-1]["counts"][e.kind] += 1
        for sp in out:
            sp["start_s"], sp["end_s"] = round(sp["start_s"], 3), round(sp["end_s"], 3)
            sp["edits"] = sum(sp["counts"].values())
        return out

    def to_dict(self) -> dict:
        return {
            "instrument": self.instrument,
            "difficulty": self.difficulty,
            "notes_draft": self.notes_a,
            "notes_final": self.notes_b,
            "kept": self.kept,
            "counts": self.counts,
            "edits": self.total,
            "hter": None if self.hter is None else round(self.hter, 4),
            "spans": self.spans(),
        }


def _sus_none(g: Gem) -> bool:
    return g.sus <= g.beat_s * SUSTAIN_NONE_BEATS


def _sus_differs(a: Gem, b: Gem) -> bool:
    na, nb = _sus_none(a), _sus_none(b)
    if na or nb:
        return na != nb
    return abs(a.sus - b.sus) > a.beat_s * SUSTAIN_DIFF_BEATS


def diff_gems(a: list[Gem], b: list[Gem], instrument: str = "", difficulty: str = "") -> TrackDiff:
    """Pair the gems of two tracks (see module docstring) and count edits by type."""
    counts = dict.fromkeys(EDIT_TYPES, 0)
    edits: list[Edit] = []

    def add(kind: str, t: float, lane: str, detail: str = "") -> None:
        counts[kind] += 1
        edits.append(Edit(kind, round(t, 4), lane, detail))

    left_a = set(range(len(a)))
    left_b = set(range(len(b)))
    kept = 0

    def pairs(
        same_lane: bool, tol_s: float, tol_beats: float = 0.0
    ) -> list[tuple[float, int, int]]:
        """Candidate (distance, i, j) over the gems still unpaired, closest first."""
        return sorted(
            (abs(a[i].t - b[j].t), i, j)
            for i in left_a
            for j in left_b
            if (a[i].lane == b[j].lane) == same_lane
            and abs(a[i].t - b[j].t) <= tol_s + tol_beats * a[i].beat_s + 1e-9
        )

    def take(i: int, j: int) -> bool:
        if i not in left_a or j not in left_b:
            return False
        left_a.discard(i)
        left_b.discard(j)
        return True

    # 1. kept: same lane, same onset
    for _d, i, j in pairs(True, EPS_S):
        if take(i, j):
            kept += 1
            if _sus_differs(a[i], b[j]):
                add("sustain_changed", b[j].t, b[j].lane, f"{a[i].sus:.3f}s -> {b[j].sus:.3f}s")
    # 2. relaned: same onset, different lane (before moved: a human keeps the time)
    for _d, i, j in pairs(False, EPS_S):
        if take(i, j):
            add("relaned", b[j].t, b[j].lane, f"{a[i].lane} -> {b[j].lane}")
    # 3. moved: same lane, onset moved by up to one beat
    for d, i, j in pairs(True, 0.0, MOVE_MAX_BEATS):
        if take(i, j):
            add("moved", b[j].t, b[j].lane, f"{b[j].t - a[i].t:+.3f}s")
            if _sus_differs(a[i], b[j]):
                add("sustain_changed", b[j].t, b[j].lane, f"{a[i].sus:.3f}s -> {b[j].sus:.3f}s")
    # 4. leftovers
    for i in sorted(left_a):
        add("deleted", a[i].t, a[i].lane)
    for j in sorted(left_b):
        add("added", b[j].t, b[j].lane)
    return TrackDiff(instrument, difficulty, len(a), len(b), kept, counts, edits)


def _label(k: tuple[str, str]) -> str:
    return f"{k[0]}/{DIFF_NAME[k[1]]}"


def diff_tracks(
    ta: Tracks, tb: Tracks, instrument: str | None = None, difficulty: str | None = None
) -> dict:
    """Diff every instrument/difficulty present in both; list the rest as unmatched."""

    def wanted(k: tuple[str, str]) -> bool:
        return (instrument is None or k[0] == instrument) and (
            difficulty is None or difficulty in (DIFF_NAME[k[1]], k[1])
        )

    both = sorted(
        (k for k in set(ta) & set(tb) if wanted(k)), key=lambda k: (k[0], -_DIFF_ORDER[k[1]])
    )
    tracks = [diff_gems(ta[k], tb[k], *k) for k in both]
    totals = dict.fromkeys(EDIT_TYPES, 0)
    for t in tracks:
        for kind, n in t.counts.items():
            totals[kind] += n
    notes_b = sum(t.notes_b for t in tracks)
    edits = sum(totals.values())
    return {
        "tracks": [t.to_dict() for t in tracks],
        "totals": {
            "counts": totals,
            "edits": edits,
            "notes_final": notes_b,
            "hter": round(edits / notes_b, 4) if notes_b else None,
        },
        "only_in_draft": sorted(_label(k) for k in set(ta) - set(tb) if wanted(k)),
        "only_in_final": sorted(_label(k) for k in set(tb) - set(ta) if wanted(k)),
    }


def resolve_chart_file(p: Path) -> Path:
    """A chart file, or a song folder (``notes.mid`` first, else ``notes.chart``)."""
    p = Path(p)
    if p.is_dir():
        for name in ("notes.mid", "notes.chart"):
            if (p / name).is_file():
                return p / name
        raise FileNotFoundError(f"no notes.mid or notes.chart in {p}")
    if not p.is_file():
        raise FileNotFoundError(f"chart not found: {p}")
    return p


def diff_charts(
    a: Path, b: Path, instrument: str | None = None, difficulty: str | None = None
) -> dict:
    """Read two chart files (or song folders) and diff them. The result is JSON-ready."""
    fa, fb = resolve_chart_file(a), resolve_chart_file(b)
    res = diff_tracks(read_notes(fa), read_notes(fb), instrument, difficulty)
    return {"draft": str(fa), "final": str(fb), **res}


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.1%}"


def to_markdown(r: dict) -> str:
    """Human-readable report of a `diff_charts` result."""
    t = r["totals"]
    head = ["track", "draft notes", "final notes", "kept", *EDIT_TYPES, "edits", "edits / final"]
    lines = [
        "# Chart diff",
        "",
        f"- Draft: `{r['draft']}`",
        f"- Final: `{r['final']}`",
        f"- Edits: **{t['edits']}** over {t['notes_final']} final notes = **{_pct(t['hter'])}** (HTER-style)",
        "",
        "| " + " | ".join(head) + " |",
        "|" + "---|" * len(head),
    ]
    for tr in r["tracks"]:
        cells = " | ".join(str(tr["counts"][k]) for k in EDIT_TYPES)
        lines.append(
            f"| {tr['instrument']}/{DIFF_NAME[tr['difficulty']]} | {tr['notes_draft']} "
            f"| {tr['notes_final']} | {tr['kept']} | {cells} | {tr['edits']} | {_pct(tr['hter'])} |"
        )
    cells = " | ".join(str(t["counts"][k]) for k in EDIT_TYPES)
    lines.append(
        f"| **all** | | {t['notes_final']} | | {cells} | {t['edits']} | {_pct(t['hter'])} |"
    )
    for tr in r["tracks"]:
        if not tr["spans"]:
            continue
        lines += ["", f"## Edited spans: {tr['instrument']}/{DIFF_NAME[tr['difficulty']]}", ""]
        for sp in tr["spans"]:
            kinds = ", ".join(f"{n} {k}" for k, n in sp["counts"].items() if n)
            lines.append(
                f"- {sp['start_s']:.2f}s to {sp['end_s']:.2f}s: {sp['edits']} edits ({kinds})"
            )
    for key, title in (("only_in_draft", "Only in draft"), ("only_in_final", "Only in final")):
        if r[key]:
            lines += ["", f"{title} (not counted): " + ", ".join(r[key])]
    return "\n".join(lines) + "\n"


def register(sub: Any) -> None:
    """Add ``t2 chart diff A B`` to the CLI."""
    chart_p = sub.add_parser("chart", help="chart tools")
    cs = chart_p.add_subparsers(dest="chart_command", required=True)
    p = cs.add_parser("diff", help="count edits between a draft chart and a finished chart")
    p.add_argument("a", type=Path, help="draft: .chart, .mid or a song folder")
    p.add_argument("b", type=Path, help="finished: .chart, .mid or a song folder")
    p.add_argument("--instrument", default=None, help="only this instrument, e.g. drums or guitar")
    p.add_argument(
        "--difficulty", default=None, help="only this difficulty: easy, medium, hard, expert"
    )
    p.add_argument("--json", type=Path, default=None, dest="json_out", help="write the JSON report")
    p.add_argument("--md", type=Path, default=None, help="write the markdown report")
    p.set_defaults(func=_cmd)


def _cmd(args: Namespace) -> int:
    from t2.emit import emit

    try:
        r = diff_charts(args.a, args.b, args.instrument, args.difficulty)
    except (OSError, ValueError) as e:
        emit(type="error", message=f"{type(e).__name__}: {str(e)[:400]}")
        return 1
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(r, indent=2), encoding="utf-8", newline="\n")
    if args.md:
        args.md.parent.mkdir(parents=True, exist_ok=True)
        args.md.write_text(to_markdown(r), encoding="utf-8", newline="\n")
    emit(type="result", command="chart diff", **r)
    emit(type="done", command="chart diff")
    return 0
