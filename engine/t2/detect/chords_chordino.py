# Copied from piano-transcriber v1 (C:/Users/aaron/Projects/piano-transcriber @ bc9f954, src/piano_transcriber/analysis/chords_chordino.py).
# Changes: import paths (piano_transcriber.analysis -> t2.detect, util.errors -> t2.util.errors).
"""Chord recognition via Chordino (NNLS-Chroma), driven through the vamp host."""

import re
from dataclasses import dataclass

import numpy as np

from t2.util.errors import StageError

NO_CHORD_LABEL = "N"

_ROOT_RE = re.compile(r"^[A-G][#b]?")

# Maps both the installed build's compact suffixes ("m", "7", "m7b5", ...)
# and colon-style Harte suffixes to our internal quality vocabulary.
_QUALITY_ALIASES = {
    "": "maj",
    "m": "min",
    "min": "min",
    "dim": "dim",
    "aug": "aug",
    "maj7": "maj7",
    "m7": "min7",
    "min7": "min7",
    "7": "dom7",
    "dom7": "dom7",
    "dim7": "dim7",
    "hdim7": "hdim7",
    "m7b5": "hdim7",
    "6": "maj6",
    "maj6": "maj6",
    "m6": "min6",
    "min6": "min6",
    "sus2": "sus2",
    "sus4": "sus4",
    "9": "dom9",
    "maj9": "maj9",
    "m9": "min9",
    "min9": "min9",
    "5": "5",
    "1": "1",
}

# Semitone offsets from the root for every quality in the vocabulary above.
# This is the *harmonic content* of a label, and it is what lets two chord
# readings be compared by how much they overlap rather than by string
# equality -- "C" and "Cmaj7" share three of four notes and should score as
# such (D5, ADR-007). `chords_chroma._TEMPLATE_INTERVALS` is the subset the
# chroma recognizer keeps templates for; this table has to cover everything
# Chordino can emit, which is strictly more.
QUALITY_INTERVALS = {
    "maj": (0, 4, 7),
    "min": (0, 3, 7),
    "dim": (0, 3, 6),
    "aug": (0, 4, 8),
    "maj7": (0, 4, 7, 11),
    "min7": (0, 3, 7, 10),
    "dom7": (0, 4, 7, 10),
    "dim7": (0, 3, 6, 9),
    "hdim7": (0, 3, 6, 10),
    "maj6": (0, 4, 7, 9),
    "min6": (0, 3, 7, 9),
    "sus2": (0, 2, 7),
    "sus4": (0, 5, 7),
    "dom9": (0, 2, 4, 7, 10),
    "maj9": (0, 2, 4, 7, 11),
    "min9": (0, 2, 3, 7, 10),
    "5": (0, 7),
    "1": (0,),
}

# Chord-symbol suffixes for ChordSegment.symbol, keyed by internal quality.
_QUALITY_SUFFIX = {
    "maj": "",
    "min": "m",
    "dim": "dim",
    "aug": "aug",
    "maj7": "maj7",
    "min7": "m7",
    "dom7": "7",
    "dim7": "dim7",
    "hdim7": "m7b5",
    "maj6": "6",
    "min6": "m6",
    "sus2": "sus2",
    "sus4": "sus4",
    "dom9": "9",
    "maj9": "maj9",
    "min9": "m9",
    "5": "5",
    "1": "",
}


@dataclass(frozen=True)
class ChordSegment:
    """A single detected chord, spanning one or more beats."""

    start: float
    end: float
    root: str
    quality: str
    confidence: float
    source: str

    @property
    def symbol(self) -> str:
        return f"{self.root}{_QUALITY_SUFFIX.get(self.quality, self.quality)}"


#: The Vamp plugin, and the output we want from it. Chordino registers four
#: outputs -- simplechord, chordnotes, harmonicchange, loglikelihood -- and
#: `simplechord` happens to be ordinal 0 today. Binding by name means a plugin
#: version that reorders or inserts an output cannot silently change what this
#: module reads (D26).
CHORDINO_PLUGIN = "nnls-chroma:chordino"
CHORDINO_OUTPUT = "simplechord"


@dataclass(frozen=True)
class ChordinoParameters:
    """Chordino's tunable parameters, with their provenance recorded.

    These were previously not set at all, so the plugin ran on its own
    defaults and nothing said which values were in force or why (D26). They
    are configuration now, not constants buried in a call: T50 sweeps them on
    the dev set and records what it chose.

    Every default below is the plugin's own, read off the loaded plugin's
    parameter descriptors rather than copied from documentation. `as_dict`
    output goes straight to `vamp.collect(parameters=...)`.

    Attributes:
        use_nnls: Approximate transcription via NNLS. Chordino's whole point;
            turning it off falls back to plain chroma.
        rollon: Bass noise threshold, 0-5. Discards low-frequency energy
            below the given percentile of the frame.
        tuning_mode: 0 = global tuning, 1 = local. Chordino estimates tuning
            internally either way; D25/T68 is about *reporting* that estimate
            rather than letting a detuned source pass silently.
        whitening: Spectral whitening, 0-1.
        spectral_shape: Harmonic-decay exponent of the note dictionary,
            0.5-0.9. Instrument-dependent -- piano partial decay differs from
            guitar -- so this is a real lever for this repertoire and a
            candidate for the T50 sweep.
        boost_n: No-chord likelihood boost, 0-1. Governs how readily `N` is
            emitted, which matters most in the sparse intro and outro regions
            this repertoire has plenty of.
        use_harte_syntax: Harte chord-label syntax. Left off: `parse_chord_label`
            accepts both forms, and the default syntax is what its tests pin.
    """

    use_nnls: bool = True
    rollon: float = 0.0
    tuning_mode: int = 0
    whitening: float = 1.0
    spectral_shape: float = 0.7
    boost_n: float = 0.1
    use_harte_syntax: bool = False

    def as_dict(self) -> dict[str, float]:
        """The plugin's own parameter identifiers, ready for `vamp.collect`."""
        return {
            "useNNLS": float(self.use_nnls),
            "rollon": float(self.rollon),
            "tuningmode": float(self.tuning_mode),
            "whitening": float(self.whitening),
            "s": float(self.spectral_shape),
            "boostn": float(self.boost_n),
            "usehartesyntax": float(self.use_harte_syntax),
        }


#: Chordino's own defaults, used when a caller supplies nothing. Kept as a
#: named constant so a sweep result can replace it in one place.
DEFAULT_CHORDINO_PARAMETERS = ChordinoParameters()


def parse_chord_label(label: str) -> tuple[str, str] | None:
    """Parse a Chordino chord label into (root, quality).

    Handles both the compact symbols the installed Chordino build actually
    emits (e.g. "Cm", "F#7", "Bbmaj7") and colon-separated Harte-style labels
    (e.g. "C:min", "Bb:maj7"), in case a different vamp host or output
    supplies the latter.

    Args:
        label: A Chordino "simplechord" output label.

    Returns:
        (root, quality), or None for the no-chord label ("N").

    Raises:
        ValueError: If the label doesn't start with a recognizable root.
    """
    if label == NO_CHORD_LABEL:
        return None

    if ":" in label:
        root, raw_quality = label.split(":", 1)
    else:
        match = _ROOT_RE.match(label)
        if not match:
            raise ValueError(f"Unrecognized chord label: {label!r}")
        root = match.group(0)
        raw_quality = label[match.end() :]

    quality = _QUALITY_ALIASES.get(raw_quality, raw_quality)
    return root, quality


def detect_chords_chordino(
    audio: np.ndarray,
    sr: int,
    *,
    parameters: ChordinoParameters | None = None,
) -> list[ChordSegment]:
    """Detect chords with Chordino (`nnls-chroma:chordino`) via the vamp host.

    Args:
        audio: Mono float32 audio.
        sr: Sample rate of `audio`.
        parameters: Chordino settings. Defaults to the plugin's own values,
            named explicitly rather than left implicit (D26).

    Returns:
        Chronological ChordSegments. The plugin's "N" (no-chord) label is
        dropped rather than emitted as a bogus chord.

    Raises:
        StageError: If the vamp module or Chordino plugin isn't available,
            or the plugin produces no output.
    """
    try:
        import vamp
    except ImportError as e:
        raise StageError(
            "chords_chordino",
            "vamp module not importable",
            remedy="Build the patched vamp wheel: uv run python scripts/build_vamp_wheel.py",
        ) from e

    settings = parameters or DEFAULT_CHORDINO_PARAMETERS
    try:
        # Output bound by name and parameters passed explicitly: relying on
        # ordinal 0 to be `simplechord`, and on whatever defaults the
        # installed plugin happens to carry, is what D26 is about.
        raw_events = list(
            vamp.process_audio(
                audio,
                sr,
                CHORDINO_PLUGIN,
                output=CHORDINO_OUTPUT,
                parameters=settings.as_dict(),
            )
        )
    except Exception as e:
        raise StageError(
            "chords_chordino",
            "Chordino plugin failed or is not installed",
            remedy="Install the Vamp Plugin Pack 2.0: "
            "https://github.com/vamp-plugins/vamp-plugin-pack/releases",
        ) from e

    if not raw_events:
        raise StageError("chords_chordino", "Chordino produced no output")

    duration = len(audio) / sr
    segments = []
    for i, event in enumerate(raw_events):
        parsed = parse_chord_label(event["label"])
        if parsed is None:
            continue
        root, quality = parsed
        start = float(event["timestamp"])
        end = float(raw_events[i + 1]["timestamp"]) if i + 1 < len(raw_events) else duration
        segments.append(
            ChordSegment(
                start=start,
                end=end,
                root=root,
                quality=quality,
                # Chordino's Vamp output carries labels only -- no per-chord
                # score -- so this is the identity for the cross-check that
                # normally follows, not a claim of certainty. `detect_chords`
                # is responsible for not letting it reach the output
                # unchallenged; see UNCHECKED_CONFIDENCE there.
                confidence=1.0,
                source="chordino",
            )
        )

    return segments
