"""STRUM vocals adapter (T12): a vocals stem -> lead notes, lyric syllables and phrases in audio time.

Runs the vendored `VocalsCharter.transcribe` (Whisper word times + librosa pYIN pitch, lyrics-driven
notes, phrases, a harmony line) unmodified, apart from two seams, both made at run time without touching
`vendor/`:

- **Lyrics text.** STRUM fetches lyrics itself (LRCLIB, then lyrics.ovh) from artist/title. We do the
  lookup ourselves (`t2.online.lrclib`, injectable; only artist/title/duration leave the PC) and hand
  STRUM the text by swapping `vocals_charter.fetch_lyrics` for a function that returns it (or None) for
  the duration of the call, so STRUM can never reach the network. With text, STRUM corrects Whisper's
  words against it (`_align_lyrics_to_whisper`); timing always comes from Whisper.
- **Whisper.** STRUM uses `openai-whisper` medium in fp16 (about 5 GB of VRAM: over what is free next to
  other jobs on this 6 GB card, and not installed). The charter subclass here replaces only
  `transcribe_lyrics` with `faster-whisper` (CTranslate2, MIT; the same Whisper weights, int8_float16 on
  CUDA), keeping STRUM's word dicts, timing offset and duplicate filter. `T2_WHISPER_MODEL` picks the
  size (default `medium`), `T2_WHISPER_LANGUAGE` the language (default `en`, as STRUM; `auto` detects).

Mapping (STRUM `VocalNote` -> `t2.schema.events`):

    start_time/end_time    Note.onset/offset
    midi_pitch 36..84      Note.pitch (clamped); a pitchless (talky) note keeps STRUM's placeholder pitch
                           (60) and gets NoteFlag.PITCHLESS
    lyric '+'              NoteFlag.SLIDE on the note
    lyric                  Lyric(time=onset, end=offset, text=lyric verbatim: 'hel-', 'lo', '+')
    aligned words          VocalResult.words: the word list handed to STRUM's `_lyrics_to_notes`
                           (Whisper times, LRCLIB-corrected text). This is `song.lyrics`: STRUM's own
                           syllable split drops the tail of a word that has more syllables than pitch
                           segments ('admission' -> 'ad-' 'mis-'), so the syllables cannot rebuild it.
                           The characters lost that way are counted in `dropped.syllable_chars_lost`.
    VocalPhrase            Span(PHRASE, start, end)
    connects_to_next       dropped (implied by '+' and shared pitches), counted
    harmony phrases        the same mapping into `harmony_*`

No confidence: STRUM discards it.
"""

import contextlib
import importlib
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from t2.schema.events import Lyric, Note, NoteFlag, Span, SpanKind
from t2.transcribe import strum_loader
from t2.transcribe.strum_guitar import NoteTranscriptionError, _captured_warnings, _gpu_lock
from t2.transcribe.vocal_types import VocalResult

#: Bumped whenever the mapping or the call changes what the notes mean (cache key input).
ADAPTER_VERSION = "2"  # 2: `words` (the aligned words) added; 1 had syllables only
DEFAULT_MODEL = "medium"
DEFAULT_LANGUAGE = "en"
VOCAL_MIN, VOCAL_MAX = 36, 84

_CHARTERS: dict[tuple[str, str], Any] = {}  # (model, device) -> charter (holds the Whisper model)


def whisper_model_name() -> str:
    return os.environ.get("T2_WHISPER_MODEL", DEFAULT_MODEL)


def whisper_language() -> str | None:
    lang = os.environ.get("T2_WHISPER_LANGUAGE", DEFAULT_LANGUAGE)
    return None if lang.lower() in ("auto", "") else lang


# -- mapping ---------------------------------------------------------------------------------------


def _bump(d: dict[str, int], key: str, n: int = 1) -> None:
    d[key] = d.get(key, 0) + n


def map_phrases(phrases, dropped: dict[str, int]) -> tuple[list[Note], list[Lyric], list[Span]]:
    """STRUM `VocalPhrase`s -> schema notes, lyric syllables and PHRASE spans (sorted)."""
    notes: list[Note] = []
    lyrics: list[Lyric] = []
    spans: list[Span] = []
    for ph in phrases:
        if not ph.notes:
            continue
        spans.append(
            Span(SpanKind.PHRASE, round(float(ph.start_time), 4), round(float(ph.end_time), 4))
        )
        for vn in ph.notes:
            onset = round(max(0.0, float(vn.start_time)), 4)
            offset = round(max(onset, float(vn.end_time)), 4)
            flags: list[NoteFlag] = []
            pitch = int(min(max(round(vn.midi_pitch), VOCAL_MIN), VOCAL_MAX))
            if vn.is_pitchless:  # STRUM's placeholder pitch stays (ADR-008: kept, not judged)
                flags.append(NoteFlag.PITCHLESS)
            text = (vn.lyric or "").strip()
            if text == "+":
                flags.append(NoteFlag.SLIDE)
            notes.append(Note(onset=onset, offset=offset, pitch=pitch, flags=tuple(flags)))
            if text:
                lyrics.append(Lyric(time=onset, text=text, end=offset))
            if vn.connects_to_next:
                _bump(dropped, "connects_to_next")
    notes.sort(key=lambda n: n.onset)
    lyrics.sort(key=lambda lyr: lyr.time)
    return notes, lyrics, spans


def _letters(text: str) -> int:
    return sum(c.isalnum() for c in text)


def syllable_chars_lost(words: list[Lyric], syllables: list[Lyric]) -> int:
    """Letters in the aligned words that no syllable carries (STRUM's split drops them)."""
    return max(0, sum(_letters(w.text) for w in words) - sum(_letters(s.text) for s in syllables))


# -- Whisper seam ----------------------------------------------------------------------------------


def _cuda_dll_dirs() -> None:
    """ctranslate2's CUDA build looks for cuBLAS/cuDNN on PATH; torch's wheel ships them in torch/lib."""
    import torch

    lib = Path(torch.__file__).parent / "lib"
    if os.name == "nt" and lib.is_dir():
        os.add_dll_directory(str(lib))
        os.environ["PATH"] = str(lib) + os.pathsep + os.environ.get("PATH", "")


def _charter_class():
    """`VocalsCharter` with `transcribe_lyrics` on faster-whisper."""
    strum_loader.load_batch_pipeline()
    vc = importlib.import_module("vocals_charter")

    class Charter(vc.VocalsCharter):
        compute_type = "int8_float16"
        language: str | None = DEFAULT_LANGUAGE
        last_word_count = 0
        last_words: tuple = ()

        def _lyrics_to_notes(self, words, *args, **kwargs):
            self.last_words = [
                dict(w) for w in words
            ]  # the aligned words, before the syllable split
            return super()._lyrics_to_notes(words, *args, **kwargs)

        def _load_whisper(self):
            if self._whisper_model is None:
                if self.device == "cuda":
                    _cuda_dll_dirs()
                from faster_whisper import WhisperModel

                ct = self.compute_type if self.device == "cuda" else "int8"
                self._whisper_model = WhisperModel(
                    self.whisper_model_name, device=self.device, compute_type=ct
                )
            return self._whisper_model

        def transcribe_lyrics(self, audio_path: str) -> list[dict]:
            import librosa

            model = self._load_whisper()
            # decoded here: faster-whisper's own decoder (PyAV) clashes with the installed `av`
            audio, _ = librosa.load(audio_path, sr=16000, mono=True)
            segments, _info = model.transcribe(audio, word_timestamps=True, language=self.language)
            words = []
            for seg in segments:  # a generator: the work happens here
                for w in seg.words or []:
                    start = max(0.0, float(w.start) + self.timing_offset)
                    end = max(start + 0.01, float(w.end) + self.timing_offset)
                    words.append({"word": w.word.strip(), "start": start, "end": end})
            self.last_word_count = len(words)
            return self._filter_harmony_duplicates(words)

    return Charter


def _charter(model: str, device: str):
    key = (model, device)
    if key not in _CHARTERS:
        _CHARTERS[key] = _charter_class()(whisper_model=model, device=device)
    ch = _CHARTERS[key]
    ch.language = whisper_language()
    return ch


def release_models() -> None:
    """Free the cached Whisper model (and its GPU memory)."""
    _CHARTERS.clear()
    with contextlib.suppress(Exception):
        import gc

        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


@contextlib.contextmanager
def _patched_fetch(text: str | None):
    """Replace `vocals_charter.fetch_lyrics` (a network call) with our text, or None."""
    vc = importlib.import_module("vocals_charter")
    saved = vc.fetch_lyrics
    result = SimpleNamespace(text=text, synced=None, source="lrclib") if text else None
    vc.fetch_lyrics = lambda *a, **k: result
    try:
        yield
    finally:
        vc.fetch_lyrics = saved


class VramSampler:
    """Peak growth of global used GPU memory over a block (MB), sampled every 0.2 s."""

    def __init__(self) -> None:
        self.peak = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._base = 0.0

    @staticmethod
    def _used_mb() -> float:
        import torch

        free, total = torch.cuda.mem_get_info()
        return (total - free) / 2**20

    def __enter__(self):
        self._base = self._used_mb()
        self.peak = 0.0

        def loop() -> None:
            while not self._stop.wait(0.2):
                self.peak = max(self.peak, self._used_mb() - self._base)

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join()
        self.peak = max(self.peak, self._used_mb() - self._base)


# -- entry point -----------------------------------------------------------------------------------


def _run_once(stem: Path, lyrics_text: str | None, model: str, device: str):
    exc: BaseException | None = None
    out = None
    peak = None
    words = 0
    aligned: list[dict] = []
    with _gpu_lock(), strum_loader.strum_workdir(), _captured_warnings() as lines:
        sampler = (
            VramSampler() if device == "cuda" else contextlib.nullcontext(SimpleNamespace(peak=0))
        )
        try:
            with sampler:
                ch = _charter(model, device)
                with _patched_fetch(lyrics_text):
                    out = ch.transcribe(str(stem.resolve()), artist="t2", title="t2")
                words = ch.last_word_count
                aligned = list(ch.last_words)
        except Exception as e:  # noqa: BLE001 - STRUM and Whisper can raise anything
            exc = e
        if device == "cuda":
            peak = round(sampler.peak, 1)
    return out, list(lines), exc, peak, words, aligned


def transcribe_vocals(
    stem: Path,
    *,
    lyrics_text: str | None = None,
    model: str | None = None,
    device: str = "auto",
) -> VocalResult:
    """Transcribe a vocals stem. `lyrics_text` (LRCLIB plain text) corrects Whisper's words when given.

    A CUDA failure (out of memory, missing CUDA libraries) re-runs once on CPU, recorded in `fallback`.
    Raises `NoteTranscriptionError` when nothing comes out.
    """
    import torch

    stem = Path(stem)
    if not stem.is_file():
        raise NoteTranscriptionError(f"vocals stem not found: {stem}", remedy="re-run separation")
    model = model or whisper_model_name()
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    started = time.perf_counter()
    fallback = None
    out, warnings, exc, peak, words, aligned = _run_once(stem, lyrics_text, model, device)
    if out is None and device == "cuda":
        why = (str(exc) if exc else "") + " ".join(warnings)
        fallback = f"cuda failed ({why.strip()[:120] or 'no output'}); re-ran on cpu"
        release_models()
        out, more, exc, _, words, aligned = _run_once(stem, lyrics_text, model, "cpu")
        warnings += more
        device = "cpu"
    seconds = round(time.perf_counter() - started, 2)
    if out is None:
        detail = (str(exc) if exc else "") or "; ".join(warnings[-3:]) or "no output"
        raise NoteTranscriptionError(
            f"STRUM vocals transcription failed: {detail[:300]}",
            remedy="check the vocals stem plays; run `t2 doctor`, then re-run with --force detect.vocals",
        )
    lead, harm = out
    dropped: dict[str, int] = {}
    notes, lyrics, phrases = map_phrases(lead, dropped)
    h_notes, h_lyrics, h_phrases = map_phrases(harm or [], dropped)
    word_list = [
        Lyric(time=round(w["start"], 4), text=w["word"], end=round(w["end"], 4))
        for w in aligned
        if w.get("word")
    ]
    lost = syllable_chars_lost(word_list, lyrics)
    if lost:
        dropped["syllable_chars_lost"] = lost
    if not notes:
        warnings.append("STRUM returned no vocal notes (silent or instrumental stem)")
    return VocalResult(
        notes=notes,
        lyrics=lyrics,
        words=word_list,
        phrases=phrases,
        harmony_notes=h_notes,
        harmony_lyrics=h_lyrics,
        harmony_phrases=h_phrases,
        lyrics_source="lrclib" if lyrics_text else "whisper",
        whisper_words=words,
        device_used=device,
        peak_vram_mb=peak,
        seconds=seconds,
        fallback=fallback,
        warnings=warnings,
        dropped=dropped,
        settings={
            "whisper_model": model,
            "whisper_engine": "faster-whisper",
            "compute_type": "int8_float16" if device == "cuda" else "int8",
            "language": whisper_language() or "auto",
            "adapter_version": ADAPTER_VERSION,
        },
    )
