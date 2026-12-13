# Copied from piano-transcriber v1 (C:/Users/aaron/Projects/piano-transcriber @ 53bfcc8, src/piano_transcriber/notation/lint.py).
# Changes: import paths (piano_transcriber -> t2).
"""Deck 3: structural lint over the emitted MusicXML (T52, AC7, AC17, AC20).

Answers "is this *readable*", which neither of the other decks can see. A
transcription can score well on every signal metric and still be unplayable:
note F1 is blind to a 32nd-note tremolo where a held chord belongs, to a
spurious tuplet on every beat, and to eleven simultaneous notes in one hand.
Those are the complaints this project actually has.

Two properties make this a deck rather than a set of assertions:

* **Every check reports a measured number, not a verdict.** That is what
  AC20 asks for and what makes the difference between "the output is dense"
  and "9.6 notes per second, against 4.2 on the piece we consider readable".
  A pass/fail lint cannot show a trend, and a trend is what tells you whether
  a change helped.
* **It needs nothing installed.** Deck 1 needs `mir_eval` and deck 2 needs a
  JVM; this reads the file the pipeline just wrote. So it is the deck that
  always runs, including in CI, and the one a regression is most likely to be
  caught by first.

It runs in two places on purpose: as a unit test over golden fixtures, and as
a pipeline step over real output, so `REPORT.md` can cite a measured density
rather than comparing against a fixed constant.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from pathlib import Path

#: Notes per bar above which a piano score reads as cluttered. A starting
#: point for the measurement, deliberately not a threshold anything fails on:
#: T61 sets the real budget once the harness can say what typical looks like.
BUSY_NOTES_PER_BAR = 24.0

#: The same budget in beat space, which is what T61 tunes against.
#: Stated as BUSY_NOTES_PER_BAR over four beats so the two agree on 4/4
#: and diverge exactly where meter inference is wrong. Provisional and
#: deliberately not tuned here: it only decides whether a lint finding
#: reads as ok, never what gets engraved.
BUSY_NOTES_PER_BEAT = BUSY_NOTES_PER_BAR / 4

#: Simultaneous notes in one hand beyond which the bar is unplayable as
#: written. Five is a hand's worth; six or more means the split is wrong or
#: the texture needs reducing.
MAX_PLAYABLE_SIMULTANEITY = 5

#: Tuplet ratios a piano score legitimately contains. Anything else -- the
#: 12- and 24-tuplets seen on real material -- is a notation artifact rather
#: than a rhythm anyone played (AC7).
LEGITIMATE_TUPLETS = frozenset({3, 5, 6, 7})


@dataclass(frozen=True)
class LintFinding:
    """One measured property of an engraved score.

    `value` is the point. `ok` is a convenience for callers that want a gate,
    but a finding with `ok=True` and a value trending the wrong way is the
    thing this deck exists to surface.
    """

    name: str
    value: float
    #: What the value is counted in, so a report can render it without
    #: knowing what each check measures.
    unit: str
    ok: bool
    detail: str = ""

    def __str__(self) -> str:
        mark = "ok" if self.ok else "FAIL"
        return f"[{mark}] {self.name}: {self.value:g} {self.unit}  {self.detail}".rstrip()


@dataclass(frozen=True)
class LintReport:
    """Every measurement deck 3 makes for one score."""

    findings: list[LintFinding] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(f.ok for f in self.findings)

    def value(self, name: str) -> float | None:
        """The measured value for `name`, or None if it was not measured."""
        for finding in self.findings:
            if finding.name == name:
                return finding.value
        return None

    def failures(self) -> list[LintFinding]:
        return [f for f in self.findings if not f.ok]

    def as_dict(self) -> dict[str, float]:
        """Flat name-to-value mapping, for `analysis.json` and baselines."""
        return {f.name: f.value for f in self.findings}


def lint_score(path: str | Path, *, min_duration: float | None = None) -> LintReport:
    """Measure the readability properties of an engraved MusicXML file.

    Args:
        path: Path to a `score.musicxml`.
        min_duration: The `--simplify` grid's shortest admissible value in
            quarter lengths, when the caller knows it. Supplying it turns the
            shortest-note check into an AC7 gate; without it the value is
            still measured and reported, just not failed on.

    Returns:
        A `LintReport`. Every check contributes a measured number even when
        it passes.

    Raises:
        StageError: If the file cannot be parsed as a score.
    """
    from music21 import converter

    from t2.util.errors import StageError

    path = Path(path)
    try:
        score = converter.parse(str(path))
    except Exception as exc:
        raise StageError(
            "lint",
            f"Could not parse {path.name} as a score: {exc}",
            remedy="Check the score tier actually produced valid MusicXML",
        ) from exc

    return lint_stream(score, min_duration=min_duration, source=path.name)


def lint_stream(score, *, min_duration: float | None = None, source: str = "") -> LintReport:
    """`lint_score` for an in-memory music21 score.

    Split out so the pipeline can lint what it just built without a
    round trip through the filesystem, and so tests can construct awkward
    cases directly.
    """
    findings = [
        _shortest_note(score, min_duration),
        _spurious_tuplets(score),
        _notes_per_bar(score),
        _notes_per_beat(score),
        _max_simultaneity(score),
        _grand_staff(score),
        *_accidentals(score),
    ]
    if source:
        findings = [
            LintFinding(f.name, f.value, f.unit, f.ok, (f.detail + f" ({source})").strip())
            for f in findings
        ]
    return LintReport(findings)


def _notes(score):
    return list(score.recurse().notes)


def _sounding_durations(score) -> tuple[list[float], int]:
    """Sounding durations, with each tie chain collapsed to its total.

    AC7 is about what a player has to read and play, and a note tied across
    a barline or a beat boundary is engraved as several components while
    being *one* note. Measuring the components instead reports a violation
    for ordinary notation -- on real material music21 split a triplet
    eighth into two tied sixteenth-triplets, and every component read as
    1/6 under a 1/3 grid when the note itself was 1/3.

    Excluding only `continue` and `stop` is not enough: the `start`
    component is a fragment too, and it is the one that gets measured.
    `stripTies` is the obvious tool and is not used here -- it cost 20x the
    parse on a 1458-note score and still failed to merge the chains that
    motivated this, leaving a dangling `start` behind.

    Returns:
        `(durations, chain_count)` -- sounding durations in quarter
        lengths, and how many of them came from collapsing a tie chain.
    """
    durations: list[float] = []
    chains = 0
    # Keyed by the note's pitch set, because a tie binds specific pitches
    # and two chains can be open at once in different registers.
    open_chains: dict[frozenset, float] = {}

    for note in _notes(score):
        length = float(note.duration.quarterLength)
        if length <= 0:
            continue
        tie = getattr(note, "tie", None)
        if tie is None:
            durations.append(length)
            continue

        key = frozenset(pitch.nameWithOctave for pitch in note.pitches)
        if tie.type == "start":
            # A second start on the same pitches means the previous chain
            # never stopped; bank it rather than silently discarding it.
            if key in open_chains:
                durations.append(open_chains[key])
                chains += 1
            open_chains[key] = length
        else:
            open_chains[key] = open_chains.get(key, 0.0) + length
            if tie.type == "stop":
                durations.append(open_chains.pop(key))
                chains += 1

    # Chains music21 left unterminated still describe a real sounding note.
    for total in open_chains.values():
        durations.append(total)
        chains += 1
    return durations, chains


def _accidentals(score) -> list[LintFinding]:
    """Redundant and missing accidentals, audited bar by bar per staff (T80).

    The state in force is the key signature at each barline, updated by every
    accidental printed within that bar, per step *and* octave, across all
    voices of the one staff.

    * **missing** -- a note sounds differently from the state in force and
      prints nothing, so the player reads the wrong pitch.
    * **redundant** -- a note prints an accidental that restates it.

    Two alterations of one step and octave struck together each need their
    sign, as does the next note there.

    Two further cases are not redundant. A **cancellation**: the first note on a step
    and octave that the previous bar altered away from the key signature may
    restate the key. A **tie across a barline**: the continuation may restate
    its own accidental. It does not have to, and either way it does not
    change the state for later notes of the new bar. A continuation inside
    the same bar as its start gets neither allowance.
    """
    from music21 import key, stream

    redundant = missing = courtesy = 0
    for part in score.parts:
        signature: dict[str, float] = {}
        altered_before: set = set()
        for measure in part.getElementsByClass(stream.Measure):
            for found in measure.getElementsByClass(key.KeySignature):
                signature = {p.step: p.alter for p in found.alteredPitches}

            onsets: dict[float, list] = {}
            for element in measure.recurse().notes:
                offset = round(float(element.getOffsetInHierarchy(measure)), 6)
                # A chord's ties live on its member notes, not on the chord.
                members = element.notes if element.isChord else (element,)
                onsets.setdefault(offset, []).extend(members)

            state: dict[tuple, float | None] = {}
            started: set = set()
            for offset in sorted(onsets):
                before = dict(state)
                fresh = []
                struck: dict[tuple, set] = {}
                for member in onsets[offset]:
                    at = (member.pitch.step, member.pitch.implicitOctave)
                    struck.setdefault(at, set()).add(member.pitch.alter)
                for member in onsets[offset]:
                    pitch = member.pitch
                    where = (pitch.step, pitch.implicitOctave)
                    accidental = pitch.accidental
                    printed = accidental is not None and accidental.displayStatus is not False
                    in_key = signature.get(pitch.step, 0.0)
                    continued = member.tie is not None and member.tie.type != "start"
                    if printed:
                        clash = len(struck[where]) > 1
                        restates = not clash and pitch.alter == before.get(where, in_key)
                        if continued and where not in started:
                            # Carried over the barline: allowed, and inert.
                            courtesy += 1
                            continue
                        if restates:
                            cancels = (
                                where not in before
                                and where in altered_before
                                and pitch.alter == in_key
                            )
                            if cancels:
                                courtesy += 1
                            else:
                                redundant += 1
                        state[where] = None if clash else pitch.alter
                    elif not continued:
                        fresh.append((where, pitch.alter, in_key))
                    started.add(where)
                # Judged after the whole onset: two voices in unison need the
                # sign only once.
                missing += sum(alter != state.get(where, in_key) for where, alter, in_key in fresh)

            altered_before = {
                where for where, alter in state.items() if alter != signature.get(where[0], 0.0)
            }

    return [
        LintFinding(
            "redundant_accidentals",
            float(redundant),
            "accidentals",
            redundant == 0,
            f"{courtesy} courtesy not counted",
        ),
        LintFinding("missing_accidentals", float(missing), "accidentals", missing == 0),
    ]


def _shortest_note(score, min_duration: float | None) -> LintFinding:
    """AC7's first half: nothing shorter than the grid survives.

    Measured over *sounding* durations -- see `_sounding_durations` for why
    measuring engraved components instead reports violations on notation
    that is perfectly ordinary.
    """
    durations, chains = _sounding_durations(score)

    shortest = min(durations) if durations else 0.0
    # Without a declared grid the number is still worth reporting; it just
    # cannot be judged, and claiming a pass would be a false assurance.
    ok = True if min_duration is None else shortest >= min_duration - 1e-9
    detail = "" if min_duration is None else f"grid is {min_duration:g}"
    if chains:
        detail = (detail + f", {chains} tie chain(s) collapsed").lstrip(", ")
    return LintFinding("shortest_note", shortest, "quarter lengths", ok, detail)


def _spurious_tuplets(score) -> LintFinding:
    """AC7's second half, counting the ratios that should not exist.

    Not "are there tuplets" -- triplets are correct and T39 exists to admit
    them. This counts tuplets whose ratio nobody plays, which on real
    material meant 12- and 24-tuplets appearing where the durations
    underneath were perfectly ordinary.
    """
    ratios: list[int] = []
    for note in _notes(score):
        for tuplet in note.duration.tuplets or ():
            ratios.append(int(tuplet.numberNotesActual))
    spurious = [r for r in ratios if r not in LEGITIMATE_TUPLETS]
    unexpected = sorted(set(spurious))
    return LintFinding(
        "spurious_tuplets",
        float(len(spurious)),
        "notes",
        not spurious,
        f"ratios {unexpected}" if unexpected else f"{len(ratios)} legitimate",
    )


def _notes_per_bar(score) -> LintFinding:
    """Density, as the median bar rather than the mean.

    Median because one cadenza bar should not make an otherwise sparse piece
    read as dense, and because the mean is what a note-count-per-second
    figure already approximates.
    """
    from music21 import stream

    counts = [
        len(list(measure.recurse().notes))
        for part in score.parts
        for measure in part.getElementsByClass(stream.Measure)
    ]
    median = float(statistics.median(counts)) if counts else 0.0
    busiest = float(max(counts)) if counts else 0.0
    return LintFinding(
        "notes_per_bar",
        median,
        "notes/bar (median)",
        median <= BUSY_NOTES_PER_BAR,
        f"busiest bar {busiest:g}",
    )


def _notes_per_beat(score) -> LintFinding:
    """Density again, in beat space, where meter cannot distort it.

    `notes_per_bar` is the figure AC20 names and the one a reader recognises,
    but it divides by a bar length the tool infers, and `meter.exact` is
    correct on 45.9% of the reference corpus (T76, T79). A 2/4 reading of 4/4
    halves every bar and halves this metric with it, so a density budget
    tuned per bar is fitted to a denominator that is wrong more often than
    right.

    A beat is inferred too, but the quantization grid is *already* in beat
    space -- every notated duration in the score derives from it -- so
    dividing by beats introduces no error that the durations do not already
    carry. This is what T61 budgets against; `notes_per_bar` stays the
    reported number.

    Counted as total notes over total quarter-length rather than as a median,
    because there is no natural per-beat grouping to take a median of.
    """
    total_notes = 0
    duration = 0.0
    for part in score.parts:
        total_notes += len(list(part.recurse().notes))
        duration = max(duration, float(part.duration.quarterLength or 0.0))

    density = (total_notes / duration) if duration > 0 else 0.0
    return LintFinding(
        "notes_per_beat",
        density,
        "notes/beat (both hands)",
        density <= BUSY_NOTES_PER_BEAT,
        f"{total_notes} notes over {duration:g} beats",
    )


def _max_simultaneity(score) -> LintFinding:
    """Most notes sounding at once in a single hand.

    Counted per part, since the question is whether one hand can play it. A
    ten-note chord split across two staves is a chord; ten notes in one staff
    is a bug in the hand split.
    """
    worst = 0
    for part in score.parts:
        for element in part.recurse().notes:
            worst = max(worst, len(getattr(element, "pitches", (element,))))
    return LintFinding(
        "max_simultaneity",
        float(worst),
        "notes in one hand",
        worst <= MAX_PLAYABLE_SIMULTANEITY,
        f"playable limit {MAX_PLAYABLE_SIMULTANEITY}",
    )


def _grand_staff(score) -> LintFinding:
    """AC17, promoted out of T37 into a reusable measurement.

    T37 asserts this at build time and raises; here it is a number, so the
    harness can report the count rather than only failing.

    Counting `score.parts` directly gives the wrong answer, and did on the
    first run: a correct grand staff is one `<score-part>` carrying
    `<staves>2</staves>`, and music21 re-parses that into *two* `PartStaff`
    objects. So all three real scores were reported as a failed join when the
    files were right. A lint that false-positives is worse than none, so
    sibling `PartStaff` objects are counted as the single part they came
    from.
    """
    from music21 import stream

    parts = list(score.parts)
    staff_parts = [p for p in parts if isinstance(p, stream.PartStaff)]
    # Any run of PartStaff siblings is one braced part; anything else counts
    # for itself.
    logical = len(parts) - len(staff_parts) + (1 if staff_parts else 0)
    return LintFinding(
        "staff_parts",
        float(logical),
        "parts",
        logical == 1,
        f"{len(staff_parts)} staves in one braced part"
        if staff_parts
        else "one part is a grand staff; more means the join failed",
    )
