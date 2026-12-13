# Copied from piano-transcriber v1 (C:/Users/aaron/Projects/piano-transcriber @ 53bfcc8, src/piano_transcriber/notation/spelling.py).
# Changes: import paths (piano_transcriber -> t2).
"""Key-aware enharmonic spelling (T16, AC11).

A MIDI pitch is a number; notation needs a *name*. Pitch 63 is equally
"D#" and "E-", but only one of them is right in a given key — writing D#
in E-flat major is the kind of thing that makes a score look machine-made
and slows a reader down at sight.

Two rules, in order:

1. If the pitch belongs to the key's scale, spell it the way the scale
   does. This is what settles AC11: E-flat major contains E-, so pitch 63
   spells E-, never D#.
Spelling is decided by the **notes themselves**, never by the detected key
(D6, AC16). That inversion is the point of this module: on the same data, a
published model scores 80.6% / 50.5% on key against 96.3% / 93.5% on spelling.
Spelling survives key errors, so deriving spelling *from* key throws away the
more reliable quantity to protect the less reliable one. The global key's only
remaining job is choosing the signature drawn on the staff.

The rule is **compactness on the line of fifths**. Every pitch class has two
or three possible names sitting at different points on the chain of fifths
(... A- E- B- F C G D A E B F# C# ...). Real tonal music occupies a short
stretch of that chain, so the correct spelling of a collection is the one that
keeps the whole set narrow. E-flat major's content lands on A-, E-, B-, F, C,
G, D -- a run of seven adjacent positions -- while spelling that same pitch 63
as D# would fling one note twelve positions away. That is what settles AC11,
and it does so without asking what key we are in.

Where the content genuinely carries no signal -- a lone pitch, or an exact tie
-- `DEFAULT_NAMES` breaks it by convention.
"""

import logging
from dataclasses import dataclass

from t2.util.errors import StageError

logger = logging.getLogger(__name__)

#: Conventional spelling for each pitch class, used only to break ties when
#: the content itself carries no preference (a single note, or an exact draw).
#: Sharps for 1 and 6, flats for 3, 8 and 10 -- what a musician writes absent
#: any other information. music21 writes flats as "-".
DEFAULT_NAMES = ["C", "C#", "D", "E-", "E", "F", "F#", "G", "A-", "A", "B-", "B"]

#: Every spelling this module will consider, as pitch class -> candidate
#: names. Double accidentals are excluded deliberately: they are correct in
#: narrow situations this module cannot detect, and wrong-looking everywhere
#: else, so admitting them would trade a rare gain for a common loss.
_CANDIDATES: dict[int, tuple[str, ...]] = {
    0: ("C", "B#", "D--"),
    1: ("C#", "D-"),
    2: ("D", "C##", "E--"),
    3: ("E-", "D#"),
    4: ("E", "F-", "D##"),
    5: ("F", "E#", "G--"),
    6: ("F#", "G-"),
    7: ("G", "F##", "A--"),
    8: ("A-", "G#"),
    9: ("A", "G##", "B--"),
    10: ("B-", "A#"),
    11: ("B", "C-", "A##"),
}

#: Position of each natural on the line of fifths, F=-1 ... B=5.
_NATURAL_FIFTHS = {"F": -1, "C": 0, "G": 1, "D": 2, "A": 3, "E": 4, "B": 5}


def line_of_fifths(name: str) -> int:
    """Where `name` sits on the chain of fifths, with C at 0.

    Each sharp moves a name seven steps sharpward, each flat seven flatward,
    so F# is -1 + 7 = 6 and E- is 4 - 7 = -3.

    Args:
        name: A music21 pitch name such as "C", "F#" or "E-".

    Returns:
        Signed position on the line of fifths.
    """
    step = _NATURAL_FIFTHS[name[0]]
    return step + 7 * (name.count("#") - name.count("-"))


@dataclass(frozen=True)
class SpelledPitch:
    """A MIDI pitch with a note name chosen to suit the key."""

    midi: int
    name: str  # music21 style, e.g. "E-", "F#", "C"
    octave: int

    @property
    def name_with_octave(self) -> str:
        return f"{self.name}{self.octave}"


def _normalize_key(key):
    """Swap a theoretical key for the enharmonic musicians actually write.

    Key detection names a tonic by pitch class, and a sharp-biased namer
    happily returns "A#" — a real key signature with *ten* sharps
    (A#, B#, C##, D#, E#, F##, G##) that no one has ever engraved. Spelling
    against it produces a page of double sharps that is technically correct
    and unreadable.

    Any signature beyond seven accidentals therefore switches to its
    enharmonic twin: A# major (10 sharps) becomes B-flat major (2 flats).
    Keys inside seven accidentals are left exactly as detected.
    """
    from music21 import key as m21key

    if abs(key.sharps or 0) <= 7:
        return key

    # `Key` has no enharmonic of its own; the tonic *pitch* does, and a key
    # rebuilt from it keeps the mode. Failures are logged rather than
    # swallowed — a silent except here previously turned this whole function
    # into a no-op without anything to show for it.
    try:
        twin = m21key.Key(key.tonic.getEnharmonic().name, key.mode)
    except Exception as e:  # noqa: BLE001  # pragma: no cover - music21 edge cases
        logger.warning("Could not respell theoretical key %s: %s", key.name, e)
        return key

    if abs(twin.sharps or 0) < abs(key.sharps or 0):
        logger.info(
            "Respelling %s (%d sharps) as %s (%d sharps)",
            key.name,
            key.sharps,
            twin.name,
            twin.sharps,
        )
        return twin
    return key


def _as_music21_key(key):
    """Coerce a `KeyResult`, a music21 `Key`, or a string into a music21 Key."""
    from music21 import key as m21key

    if isinstance(key, m21key.Key):
        return _normalize_key(key)
    # Our own KeyResult exposes a music21-style `.name`.
    name = getattr(key, "name", key)
    try:
        return _normalize_key(m21key.Key(name))
    except StageError:
        raise
    except Exception as e:
        raise StageError(
            "spelling",
            f"Unusable key {name!r}",
            remedy="Expected a music21 key name like 'E-' (E-flat major) or 'c' (C minor)",
        ) from e


def choose_spellings(pitch_classes) -> dict[int, str]:
    """Pick one name per pitch class, keeping the whole set compact (D6).

    Scores every plausible window of the line of fifths and keeps the one
    with the least weighted spread. Weighting is by how often each pitch
    class actually occurs, so a passing chromatic note cannot drag the
    spelling of the material around it.

    Args:
        pitch_classes: Iterable of pitch classes (0-11), with repeats -- the
            repeats are the weights.

    Returns:
        Pitch class to spelled name, covering every class supplied.
    """
    from collections import Counter

    counts = Counter(int(pc) % 12 for pc in pitch_classes)
    if not counts:
        return {}

    present = sorted(counts)
    # Any sensible window is centred on some candidate; testing each
    # candidate position as a centre is exhaustive over what can win.
    centres = {line_of_fifths(name) for pc in present for name in _CANDIDATES[pc]}

    best_rank: tuple[float, int, int] | None = None
    best: dict[int, str] = {}
    for centre in sorted(centres):
        cost = 0.0
        picked: dict[int, str] = {}
        for pc in present:
            name, distance = min(
                ((n, abs(line_of_fifths(n) - centre)) for n in _CANDIDATES[pc]),
                key=lambda pair: (
                    pair[1],
                    # Draws inside one pitch class go to the conventional
                    # name, so a lone note is spelled the way a musician
                    # would write it rather than by table order.
                    pair[0] != DEFAULT_NAMES[pc],
                ),
            )
            picked[pc] = name
            cost += counts[pc] * distance * distance
        # Two windows can be exactly as compact as each other -- a lone F#
        # and a lone G- are both a set of one. Convention settles it first,
        # and only then proximity to C, which prefers the simpler signature
        # of two equally conventional readings.
        conventional = sum(picked[pc] == DEFAULT_NAMES[pc] for pc in present)
        rank = (cost, -conventional, abs(centre))
        if best_rank is None or rank < best_rank:
            best_rank, best = rank, picked
    return best


def _octave_for(name: str, midi: int) -> int:
    """The octave that makes `name` land on `midi`.

    Needed because spelling can cross an octave boundary: B#3 and C4 are the
    same key, but naming it B# means the octave number drops by one. Trying
    the candidates and checking against MIDI avoids hand-rolling that rule.
    """
    from music21 import pitch as m21pitch

    nominal = midi // 12 - 1
    for octave in (nominal, nominal - 1, nominal + 1):
        try:
            candidate = m21pitch.Pitch(f"{name}{octave}")
        except Exception:  # noqa: BLE001, S112
            continue
        if candidate.midi == midi:
            return octave
    # Should be unreachable for the spellings in the tables above.
    raise StageError("spelling", f"Cannot place {name!r} at MIDI {midi}")


def spell_pitches(midi_pitches, key=None) -> list[SpelledPitch]:
    """Spell MIDI pitches from their own content (D6, AC16).

    All the pitches supplied are spelled together, as one collection: the
    choice is made across the whole set, so passing a phrase gives better
    answers than spelling note by note.

    Args:
        midi_pitches: Iterable of MIDI pitch numbers.
        key: **Ignored for spelling, and retained only so callers can keep
            passing the key they already hold for the staff signature.** It
            is still validated when given, because a malformed key is worth
            catching early and the same object chooses the signature
            downstream. Passing a deliberately wrong key must not change a
            single spelling -- that is AC16, and there is a test that forces
            it.

    Returns:
        One `SpelledPitch` per input, in the same order.

    Raises:
        StageError: If `key` is given and isn't a usable key.
    """
    if key is not None:
        _as_music21_key(key)  # validate only; deliberately unused

    midis = [int(raw) for raw in midi_pitches]
    names = choose_spellings(m % 12 for m in midis)
    return [
        SpelledPitch(midi=m, name=names[m % 12], octave=_octave_for(names[m % 12], m))
        for m in midis
    ]


def spell_notes(notes, key=None) -> list[tuple]:
    """Pair each note with its spelling.

    Args:
        notes: Objects exposing `.pitch`.
        key: Ignored for spelling; see `spell_pitches`.

    Returns:
        `(note, SpelledPitch)` tuples in input order.
    """
    notes = list(notes)
    spelled = spell_pitches([n.pitch for n in notes], key)
    return list(zip(notes, spelled, strict=True))
