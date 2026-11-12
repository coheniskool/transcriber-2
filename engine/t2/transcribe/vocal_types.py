"""Result type of the STRUM vocals adapter (T12).

Kept apart from the adapter so the stage can be imported and tested without loading STRUM, Whisper or
torch (same reason as `note_types`).
"""

from dataclasses import dataclass, field

from t2.schema.events import Lyric, Note, Span


@dataclass
class VocalResult:
    """What `strum_vocals.transcribe_vocals` returns. Times are audio seconds from the start of the stem."""

    notes: list[Note] = field(default_factory=list)  # lead vocal
    lyrics: list[Lyric] = field(default_factory=list)  # one per sung syllable, verbatim CH markers
    #: The words STRUM placed notes on (Whisper times, text corrected by LRCLIB when found): `song.lyrics`.
    words: list[Lyric] = field(default_factory=list)
    phrases: list[Span] = field(default_factory=list)  # SpanKind.PHRASE
    harmony_notes: list[Note] = field(default_factory=list)  # STRUM's single harmony line
    harmony_lyrics: list[Lyric] = field(default_factory=list)
    harmony_phrases: list[Span] = field(default_factory=list)
    #: "lrclib" when the text came from LRCLIB (timing still from Whisper), else "whisper".
    lyrics_source: str = "whisper"
    whisper_words: int = 0
    device_used: str = "cpu"
    #: Growth of global used GPU memory during the call (free-memory sampling, so it includes other
    #: processes' growth). ctranslate2 does not report to torch's allocator, so torch's peak is blind.
    peak_vram_mb: float | None = None
    seconds: float = 0.0
    fallback: str | None = None
    warnings: list[str] = field(default_factory=list)
    dropped: dict[str, int] = field(default_factory=dict)
    settings: dict[str, object] = field(default_factory=dict)
