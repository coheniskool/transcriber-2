# Copied from piano-transcriber v1 (C:/Users/aaron/Projects/piano-transcriber @ 53bfcc8, src/piano_transcriber/notation/musicxml.py).
# Changes: import paths (piano_transcriber -> t2).
"""Native MusicXML grand-staff assembly (T37, ADR-006, D7, AC17).

The v2 path handed MuseScore a two-track MIDI and let its importer act as
the quantizer. That costs roughly 4x on onset error (MUSTER: eps_onset
47.90 for the importer against 12.30 for a dedicated model), throws away
enharmonic spelling entirely — MIDI cannot encode F# versus G- — and
returns two independent single-staff pianos that then have to be re-housed
as a grand staff anyway. This module removes the MIDI hop: notes go
straight into `music21` as one `stream.PartStaff` per hand, wrapped in a
braced `layout.StaffGroup`, and MuseScore is only ever asked to render an
already-correct MusicXML file to PDF.

**The assertion is half the deliverable.** `joinPartStaffs()` is what turns
two `PartStaff` objects into one `<part>` with `<staff>1</staff>` /
`<staff>2</staff>` children, and `partStaffExporter.joinableGroups()`
declines the join by `continue`-ing past four conditions, never raising.
Each was exercised directly against music21 10.5 rather than taken on
trust, and they do not all behave the same way:

1. a plain `stream.Part` where a `stream.PartStaff` was needed — **silent**:
   exports as two separate piano parts,
2. no `layout.StaffGroup` in the score, or two overlapping ones — **silent**:
   two separate piano parts (overlapping groups warn, then merge nothing),
3. a `PartStaff` holding no `stream.Measure` objects — **not silent by this
   route**: `Score.write()` runs `makeNotation()` on its working copy and
   rescues it, and `makeNotation=False` raises outright. The check below is
   pre-emptive, keeping the mode closed if the export route changes,
4. a `PartStaff` in the group but never inserted into the `Score`, so no
   `PartExporter` exists — **silent**: that staff is dropped from the output
   entirely, leaving a one-staff part with no `<staff>` tags at all.

The silent ones emit a *valid* MusicXML file that is simply the wrong
score, visible only by opening the PDF. So this module checks all four
before exporting (`assert_joinable`) and re-checks the emitted file
afterwards (`assert_grand_staff`, AC17), which converts a visual defect
into a caught `StageError`.
"""

import copy
import logging
import xml.etree.ElementTree as ET
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

from t2.notation.spelling import _as_music21_key, spell_pitches
from t2.util.errors import StageError

logger = logging.getLogger(__name__)

#: Time signature used when rhythm detection didn't supply one.
DEFAULT_TIME_SIGNATURE = (4, 4)

#: The two staves, top first. The label is internal — both staves collapse
#: into one physical `<part>` named "Piano" on export.
RIGHT_HAND = "Right hand"
LEFT_HAND = "Left hand"

#: Offsets and durations are held as exact fractions of a beat with this
#: denominator, matching T39's twelve-sub-beat grid: a twelfth of a beat
#: represents straight and triplet values alike without rounding drift.
#: Floats would leave 1/3 as 0.333... and music21 would engrave a
#: 0.3333333-quarter note rather than a triplet.
BEAT_DENOMINATOR = 12


def _as_beat_fraction(value: float) -> Fraction:
    """Snap a beat position to the nearest exact twelfth of a beat."""
    return Fraction(round(float(value) * BEAT_DENOMINATOR), BEAT_DENOMINATOR)


def _notatable_families() -> tuple[frozenset[Fraction], frozenset[Fraction]]:
    """`(straight, triplet)` durations, kept as sets so family is membership.

    Deciding family arithmetically does not work: 4/3 is a triplet half and
    2 is a plain half, yet both are integers when multiplied by three.
    """
    plain = [Fraction(2) ** k for k in range(-3, 3)]  # 1/8 .. 4
    straight = {*plain, *(value * Fraction(3, 2) for value in plain)}
    triplet = {value * Fraction(2, 3) for value in plain}
    return frozenset(straight), frozenset(triplet - straight)


STRAIGHT_DURATIONS, TRIPLET_DURATIONS = _notatable_families()


def _notatable_set() -> tuple[Fraction, ...]:
    """Durations a reader takes in as one notehead, longest first.

    Three families, and no others: plain powers of two, their dotted forms,
    and the triplet division of each. Double dots and nested tuplets are
    deliberately absent -- they are readable in principle and a transcription
    that reaches for them is guessing.
    """
    return tuple(sorted(STRAIGHT_DURATIONS | TRIPLET_DURATIONS, reverse=True))


#: Every duration, in quarters, that can be written as a single notehead.
NOTATABLE_DURATIONS = _notatable_set()


def is_notatable(duration: Fraction) -> bool:
    """True if `duration` is one notehead rather than a tied group."""
    return Fraction(duration) in NOTATABLE_DURATIONS


def notatable_components(
    duration: Fraction, *, max_components: int = 3, minimum: Fraction | None = None
) -> list[Fraction]:
    """Split a grid duration into tied noteheads, longest first (T81).

    The quantizer works on twelfths of a beat, so it can produce values no
    notehead expresses -- 5/6, 7/6, 11/6, 5/3, 7/3. Handed one of those,
    music21 does not tie: it keeps a single notehead and invents a tuplet
    ratio to make the arithmetic work, which is where the 11-, 12- and
    24-tuplets in the 2026-09-16 baseline came from. Measured on ASAP Bach
    BWV 846: 57.3% of engraved durations were non-dyadic and 130 of them had
    no single-notehead form.

    Args:
        duration: A positive duration in quarters.
        max_components: Most noteheads to tie together. Every value the
            twelfth-of-a-beat grid produces up to four quarters needs at most
            three; longer held notes can need a fourth, which is why the
            caller raises this rather than the default carrying the cost.
        minimum: Shortest component allowed. Without it the search happily
            writes a 1/12 sliver, which is how the first version of this fix
            dropped `lint.shortest_note` from 0.333 to 0.180 across Tier A and
            tripped the accuracy gate: exotic ratios had been traded for notes
            below the `--simplify` grid, which AC7 exists to forbid.

    Returns:
        Components summing exactly to `duration`, each individually
        notatable, longest first. A notatable duration returns itself.

    Raises:
        ValueError: If `duration` is not positive, or cannot be written in
            `max_components` noteheads. Callers engraving real music should
            treat that as "leave this note alone", not as a failure: a very
            long tied value is rarer than the tuplet defect it guards.
    """
    duration = Fraction(duration)
    if duration <= 0:
        raise ValueError(f"duration must be positive, got {duration}")

    allowed = NOTATABLE_DURATIONS
    if minimum is not None:
        allowed = tuple(value for value in allowed if value >= minimum)
        if not allowed:
            raise ValueError(f"no notehead is at least {minimum}")
    for limit in range(1, max_components + 1):
        candidates = _decompositions(duration, limit, allowed)
        if candidates:
            return min(candidates, key=_readability)
    raise ValueError(f"{duration} needs more than {max_components} noteheads")


def _is_triplet(duration: Fraction) -> bool:
    """True for the triplet family."""
    return duration in TRIPLET_DURATIONS


def _readability(components: list[Fraction]) -> tuple:
    """Sort key: one family beats two, and long components beat slivers.

    Both halves are about the reader. A dotted quarter tied to a triplet
    sixteenth and a triplet half tied to a triplet eighth last the same time;
    the second keeps one division on the page. And 3/4 + 1/12 is arithmetic,
    not notation -- the sliver is the tell.
    """
    families = {_is_triplet(c) for c in components}
    return (len(families), -min(components))


#: Noteheads one grid duration may be tied from while engraving. Four rather
#: than the default three because a long held note needs the extra one, and a
#: note that still will not decompose is left as it was.
_MAX_TIED_NOTEHEADS = 4


def _bar_length(time_signature) -> Fraction:
    """One bar, in the quarter-note units note offsets are written in."""
    numerator, denominator = (int(v) for v in time_signature)
    return Fraction(4 * numerator, denominator)


def _tied_lengths_across_bars(
    start: Fraction, end: Fraction, bar: Fraction, floor: Fraction | None = None
) -> list[Fraction]:
    """Noteheads for one note, split at every barline it crosses (T81).

    Splitting here rather than leaving it to `makeTies` is the point.
    `makeTies` divides a note at the barline **inside whatever tuplet context
    is in force**, and expresses the remainder against that tuplet — which is
    where nested ratios like "12 in the time of 11" over "11 in the time of 8"
    came from. A note that already stops at the barline gives it nothing to
    divide.
    """
    if bar <= 0:
        return _tied_lengths(end - start, floor)
    lengths: list[Fraction] = []
    position = start
    while position < end:
        next_barline = (position // bar + 1) * bar
        segment_end = min(end, next_barline)
        lengths.extend(_tied_lengths(segment_end - position, floor))
        position = segment_end
    return lengths


def _tied_lengths(duration: Fraction, floor: Fraction | None = None) -> list[Fraction]:
    """The noteheads to write for one grid duration (T81).

    `floor` is the `--simplify` grid's own clamp, so a tie can never introduce
    a note the quantizer would have refused to emit (AC7). Falls back to the
    undecomposed value rather than failing the engraving: an invented tuplet
    ratio on a rare long note is a worse outcome than a stage error, and
    `lint.spurious_tuplets` counts what is left.
    """
    try:
        return notatable_components(duration, max_components=_MAX_TIED_NOTEHEADS, minimum=floor)
    except ValueError:
        logger.debug("No tied form for %s above %s; left as one notehead", duration, floor)
        return [duration]


def _decompositions(
    remaining: Fraction, depth: int, allowed: tuple[Fraction, ...]
) -> list[list[Fraction]]:
    """Every longest-first split of `remaining` into exactly `depth` noteheads."""
    if remaining == 0:
        return [[]] if depth == 0 else []
    if depth == 0:
        return []
    found = []
    for value in allowed:
        if value > remaining:
            continue
        for rest in _decompositions(remaining - value, depth - 1, allowed):
            # Longest-first keeps the tie reading naturally and stops the
            # same multiset being enumerated in every order.
            if not rest or rest[0] <= value:
                found.append([value, *rest])
    return found


def _spelling_table(notes, key) -> dict[int, str]:
    """MIDI number to `name+octave`, spelled once for the whole piece.

    Spelling is a property of the music, not of one note in isolation, so
    the table is built from every pitch in both hands at once (D6) and then
    applied uniformly. That also guarantees the two staves never disagree
    about how the same pitch is written.
    """
    pitches = sorted({int(n.pitch) for n in notes})
    if not pitches:
        return {}
    return {s.midi: s.name_with_octave for s in spell_pitches(pitches, key)}


def _m21_pitch(midi: int, names: dict[int, str]):
    """A deliberately-spelled `music21.pitch.Pitch` for a MIDI number.

    `spellingIsInferred = False` is the contract D6 asks for: music21
    documents the `True` default (which is what building a pitch from a
    MIDI number gives you) as licence for other code to "substitute an
    enharmonically equivalent pitch". Every pitch this project spells on
    purpose has to opt out of that, or the exporter is free to undo it.
    """
    from music21 import pitch as m21pitch

    name = names.get(int(midi))
    result = m21pitch.Pitch(name) if name else m21pitch.Pitch(midi=int(midi))
    if result.midi != int(midi):  # pragma: no cover - defensive
        raise StageError("score", f"Spelling {name!r} does not land on MIDI {midi}")
    result.spellingIsInferred = False
    return result


#: Voices MuseScore will render on one staff. A fifth is accepted by the
#: format and then silently ignored by the renderer, so notes placed there
#: vanish from the page while remaining in the file.
MAX_VOICES_PER_STAFF = 4


def _renumber_voices(part) -> None:
    """Make voice numbers 1-based and bounded, in place.

    `makeNotation()` numbers voices from **0** and creates as many as the
    overlaps demand -- on a real piano cover that reached voice 7. Both ends
    of that are wrong once exported:

    * MusicXML voice numbers are 1-based. `<voice>0</voice>` is invalid, and
      MuseScore drops every note carrying it.
    * MuseScore renders at most `MAX_VOICES_PER_STAFF` voices per staff.

    Together those two turned a 1143-note score into a blank page: over half
    the notes were in voice 0 and the rest spread up to voice 7. Nothing
    errored -- the file parsed, the measures were there, the notes simply
    were not drawn.

    Overflow voices are folded into the last renderable one rather than
    dropped. That can leave two notes sharing a voice where an engraver would
    have used a fifth, which is a readability cost; losing them silently is
    the failure T41 was about, and is worse.
    """
    from music21 import stream

    for measure in part.getElementsByClass(stream.Measure):
        voices = list(measure.getElementsByClass(stream.Voice))
        if not voices:
            continue
        for index, voice in enumerate(voices):
            voice.id = min(index + 1, MAX_VOICES_PER_STAFF)


def _settle_accidentals(part) -> None:
    """Decide every printed accidental from the whole staff's bar, in place (T80).

    `makeNotation()` settles accidentals before the voices of a bar are read
    together, so a sharp in one voice was neither remembered nor cancelled by
    the others: restatements, and, worse, naturals that never got printed.

    A sign is printed when the note differs from what is in force at that
    onset (key signature, then earlier signs in the bar, per step and octave),
    and as a courtesy on the first return to the key after a bar that left it.
    A tied continuation prints nothing and leaves the bar's state alone. Two
    alterations of one step and octave struck together both print, and so does
    the next note there, since neither can be assumed to carry on.
    """
    from music21 import key as m21key
    from music21 import pitch as m21pitch
    from music21 import stream

    signature: dict[str, float] = {}
    altered_before: set = set()
    for measure in part.getElementsByClass(stream.Measure):
        for found in measure.getElementsByClass(m21key.KeySignature):
            signature = {p.step: p.alter for p in found.alteredPitches}

        onsets: dict[Fraction, list] = defaultdict(list)
        for element in measure.recurse().notes:
            offset = Fraction(element.getOffsetInHierarchy(measure))
            onsets[offset].extend(element.notes if element.isChord else (element,))

        state: dict[tuple, float | None] = {}
        for offset in sorted(onsets):
            before = dict(state)
            struck: dict[tuple, set] = defaultdict(set)
            for member in onsets[offset]:
                struck[member.pitch.step, member.pitch.implicitOctave].add(member.pitch.alter)
            for member in onsets[offset]:
                # Tied noteheads share one `Pitch`, and the sign differs
                # between them, so each needs its own.
                pitch = copy.deepcopy(member.pitch)
                where = (pitch.step, pitch.implicitOctave)
                in_key = signature.get(pitch.step, 0.0)
                continued = member.tie is not None and member.tie.type != "start"
                cancels = where not in before and where in altered_before and pitch.alter == in_key
                clash = len(struck[where]) > 1
                printed = not continued and (
                    clash or cancels or pitch.alter != before.get(where, in_key)
                )
                if printed and pitch.accidental is None:
                    pitch.accidental = m21pitch.Accidental("natural")
                if pitch.accidental is not None:
                    pitch.accidental.displayStatus = printed
                member.pitch = pitch
                if not continued:
                    state[where] = None if clash else pitch.alter

        altered_before = {
            where for where, alter in state.items() if alter != signature.get(where[0], 0.0)
        }


def _duration_floor(min_duration) -> Fraction:
    """The shortest note this staff may contain, as an exact beat fraction.

    Defaults to one grid step when the caller does not say. Callers that know
    their `--simplify` level should pass its floor -- `quantize` computes the
    same value from `ALLOWED_SUBDIVISIONS`, and the two must agree or AC7 is
    enforced in one place and undone in the other.
    """
    if min_duration is None:
        return Fraction(1, BEAT_DENOMINATOR)
    floor = _as_beat_fraction(min_duration)
    return floor if floor > 0 else Fraction(1, BEAT_DENOMINATOR)


def _build_staff(
    notes,
    *,
    clef_obj,
    time_signature,
    key_sharps,
    names,
    total_beats,
    min_duration=None,
):
    """One hand as a `PartStaff` of `Measure`s, rhythm reconstructed.

    Notes that begin and end together become one `Chord`; anything else
    overlapping inside the hand is left for `makeNotation()` to split into
    voices, which is what music21's own exporter expects and what
    `joinPartStaffs()` renumbers against.
    """
    from music21 import chord, meter, stream
    from music21 import clef as m21clef
    from music21 import key as m21key
    from music21 import note as m21note
    from music21 import tie as m21tie

    staff = stream.PartStaff(id=None)
    staff.partName = "Piano"
    staff.insert(0.0, clef_obj)
    staff.insert(0.0, meter.TimeSignature(f"{time_signature[0]}/{time_signature[1]}"))
    staff.insert(0.0, m21key.KeySignature(key_sharps))

    floor = _duration_floor(min_duration)

    grouped: dict[tuple[Fraction, Fraction], list[int]] = defaultdict(list)
    for item in notes:
        start = _as_beat_fraction(item.start)
        # Snap the *duration*, not the endpoint. Snapping start and end
        # independently silently shortens notes: a 0.330-beat note starting
        # at 0.960 became 1 -> 5/4, a quarter of a beat, under a grid whose
        # floor is a third. That is how notes below the `--simplify` grid
        # reached real engraved output despite T39's clamp (AC7) -- the clamp
        # holds in beat space, and this is where the value was re-snapped
        # after round-tripping through seconds.
        duration = _as_beat_fraction(item.end - item.start)
        end = start + max(duration, floor)
        grouped[(start, end)].append(int(item.pitch))

    bar = _bar_length(time_signature)
    for (start, end), pitches in sorted(grouped.items()):
        m21_pitches = [_m21_pitch(p, names) for p in sorted(set(pitches))]
        offset = start
        for index, length in enumerate(_tied_lengths_across_bars(start, end, bar, floor)):
            element = (
                m21note.Note(m21_pitches[0]) if len(m21_pitches) == 1 else chord.Chord(m21_pitches)
            )
            element.quarterLength = length
            if index:
                element.tie = m21tie.Tie("stop" if offset + length == end else "continue")
            elif offset + length != end:
                element.tie = m21tie.Tie("start")
            staff.insert(offset, element)
            offset += length

    # An empty (or short) hand still needs measures, or `joinPartStaffs()`
    # skips the whole group in silence and the export comes back as two
    # separate parts. A closing rest guarantees both staves span the piece.
    if staff.highestTime < total_beats:
        rest = m21note.Rest()
        rest.quarterLength = max(total_beats - staff.highestTime, Fraction(1, 1))
        staff.insert(_as_beat_fraction(staff.highestTime), rest)

    notated = staff.makeNotation()
    _renumber_voices(notated)
    _settle_accidentals(notated)
    notated.partName = "Piano"
    # `makeNotation` may hand back a fresh clef guess; the hand's own clef
    # is the one that matters.
    if not notated.recurse().getElementsByClass(m21clef.Clef):  # pragma: no cover - defensive
        notated.insert(0.0, clef_obj)
    return notated


def build_grand_staff(
    right,
    left,
    *,
    key,
    time_signature: tuple[int, int] = DEFAULT_TIME_SIGNATURE,
    min_duration=None,
):
    """Assemble both hands into one braced, two-staff `music21` Score.

    Args:
        right: Right-hand notes with `.pitch`, `.start`, `.end`, where
            `start`/`end` are positions in **beats** (a beat is engraved as
            a quarter note), not seconds.
        left: Left-hand notes, same shape.
        key: A `KeyResult`, a music21 `Key`, or a music21 key name. Used
            *only* to choose the key signature drawn on the staff — note
            spellings come from the pitch content (D6, AC16).
        time_signature: `(beats, beat_type)` from rhythm detection.

    Returns:
        A `music21.stream.Score` whose two `PartStaff`s are joinable into
        one MusicXML `<part>`.

    Raises:
        StageError: If both hands are empty, or the assembled score would
            not survive `joinPartStaffs()` (see `assert_joinable`).
    """
    from music21 import clef, layout, stream

    right = list(right)
    left = list(left)
    if not right and not left:
        raise StageError("score", "No notes to engrave")

    resolved_key = _as_music21_key(key)
    names = _spelling_table(right + left, resolved_key)
    total_beats = _as_beat_fraction(max((n.end for n in right + left), default=0.0))

    staves = [
        _build_staff(
            hand,
            clef_obj=clef_obj,
            time_signature=time_signature,
            key_sharps=resolved_key.sharps or 0,
            names=names,
            total_beats=total_beats,
            min_duration=min_duration,
        )
        for hand, clef_obj in ((right, clef.TrebleClef()), (left, clef.BassClef()))
    ]

    score = stream.Score()
    for staff in staves:
        score.insert(0.0, staff)
    score.insert(0.0, layout.StaffGroup(staves, symbol="brace", barTogether=True))

    assert_joinable(score)
    return score


def assert_joinable(score) -> None:
    """Fail loudly on anything `joinPartStaffs()` would skip in silence.

    Mirrors music21 10.5's `PartStaffExporterMixin.joinableGroups()` — each
    check below is a branch that method `continue`s past, leaving a valid
    file with two separate piano parts and nothing raised.

    Raises:
        StageError: Naming the specific condition that would have failed.
    """
    from music21 import layout, stream

    groups = list(score.getElementsByClass(layout.StaffGroup))
    if not groups:
        raise StageError(
            "score",
            "No StaffGroup in the score, so joinPartStaffs() would emit two separate parts",
            remedy="Insert a layout.StaffGroup over both staves before exporting",
        )
    if len(groups) != 1:
        raise StageError(
            "score",
            f"Expected exactly 1 StaffGroup, found {len(groups)}; music21 refuses to merge "
            "overlapping groups and would emit separate parts",
        )

    [group] = groups
    members = list(group)
    if len(members) < 2:
        raise StageError(
            "score",
            f"StaffGroup holds {len(members)} staff/staves; a grand staff needs 2",
        )

    for index, member in enumerate(members):
        if not isinstance(member, stream.PartStaff):
            raise StageError(
                "score",
                f"Staff {index} is a {type(member).__name__}, not a PartStaff; "
                "joinPartStaffs() only merges PartStaff objects",
            )
        if not member.getElementsByClass(stream.Measure):
            raise StageError(
                "score",
                f"Staff {index} has no measures, so joinPartStaffs() would skip the group",
                remedy="Run makeNotation() on each staff before assembling the score",
            )
        if member not in score:
            raise StageError(
                "score",
                f"Staff {index} is in the StaffGroup but not in the Score, so no "
                "PartExporter exists for it and the join is skipped",
            )


def assert_grand_staff(path: Path) -> None:
    """AC17: the emitted file really is one braced grand staff.

    The pre-export check reads the object graph; this one reads what
    actually landed on disk, which is the only thing MuseScore will see.

    Raises:
        StageError: If the file isn't one piano `<part>` carrying `<staff>`
            elements for both staves.
    """
    path = Path(path)
    try:
        root = ET.parse(str(path)).getroot()
    except ET.ParseError as e:
        raise StageError("score", f"{path.name} is not parseable MusicXML: {e}") from e

    parts = root.findall("part")
    if len(parts) != 1:
        raise StageError(
            "score",
            f"AC17: {path.name} has {len(parts)} <part> elements, expected exactly 1 "
            "(a grand staff is one part with two staves, not two parts)",
            remedy="joinPartStaffs() silently declined to merge; see assert_joinable",
        )

    staff_numbers = {element.text for element in root.findall(".//staff")}
    if not staff_numbers:
        raise StageError(
            "score",
            f"AC17: {path.name} has no <staff> elements, so both hands share one staff",
        )
    if staff_numbers != {"1", "2"}:
        raise StageError(
            "score",
            f"AC17: {path.name} carries staff numbers {sorted(staff_numbers)}, expected "
            "exactly staves 1 and 2",
        )


def write_grand_staff(score, path: Path) -> Path:
    """Export `score` to MusicXML and prove the grand staff survived (AC17).

    Args:
        score: A score from `build_grand_staff`.
        path: Destination `.musicxml` path.

    Returns:
        `path`.

    Raises:
        StageError: If music21 can't export, or the emitted file isn't one
            piano part with two staves.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        score.write("musicxml", fp=str(path))
    except Exception as e:
        raise StageError("score", f"music21 could not export MusicXML: {e}") from e

    if not path.exists():
        raise StageError("score", f"music21 reported success but wrote no {path.name}")

    assert_grand_staff(path)
    return path
