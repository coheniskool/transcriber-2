# Copied from piano-transcriber v1 (C:/Users/aaron/Projects/piano-transcriber @ bc9f954, src/piano_transcriber/analysis/piano.py).
# Changes: import path of StageError; optional checkpoint_path for ByteDance, with the model kept per (device, checkpoint) only when a path is given (T6).
"""Piano transcription to MIDI, from either of two models (ADR-010).

AC6: `piano.mid` must survive whenever transcription succeeds, regardless of
what happens downstream in notation — so this stage only ever writes the
MIDI file and raises `StageError` on failure; it never touches notation.

`--transcriber` selects between them. ByteDance's high-resolution model is
the default and the only one installed by default; Transkun is a **trial**
behind the harness (ADR-010), installed with `uv sync --extra transkun`.
Its published advantage is +11.01 note-with-offset F1, which is precisely
the quantity notated durations depend on — but that figure is MAESTRO, and
MAESTRO says nothing about a YouTube pop mix, so the swap is decided on this
project's own engraved output rather than on the paper.

The two models want different sample rates (16 kHz against 44.1 kHz) and
this stage resamples to whichever is asked for. `pipeline.py` loads audio at
its native rate (`sr=None`), so Transkun is not handed an upsampled 22 kHz
signal and handicapped in its own trial.
"""

from pathlib import Path

import numpy as np

from t2.util.errors import StageError

MODEL_SAMPLE_RATE = 16000
SUSTAIN_PEDAL_CC = 64

#: Selectable transcription backends. The first is the default and ships
#: with the base install; the second is an extra.
TRANSCRIBERS = ("bytedance", "transkun")

#: Transkun's model, kept per device across calls. Building it reads a
#: 56 MB checkpoint and constructs the network, which is worth doing once
#: rather than 347 times when the harness sweeps the corpus.
_TRANSKUN_MODELS: dict[str, object] = {}

#: T6 addition: ByteDance models kept per (device, checkpoint) when the caller names a
#: checkpoint. Loading costs seconds per call, which a benchmark sweeping hundreds of inputs
#: should pay once. Without a checkpoint path the v1 behaviour (a fresh model per call, the
#: library's default path under the home folder) is unchanged.
_BYTEDANCE_MODELS: dict[tuple[str, str], object] = {}


def _strip_pedal(midi_path: Path) -> None:
    """Remove sustain-pedal (CC64) control changes from a written MIDI file.

    This affects `piano.mid` playback only, not notation (D17, R1):
    `hands.split_into_tracks` builds a fresh `PrettyMIDI` and copies only
    `notes` into the file that reaches MuseScore, so CC64 never survives to
    be engraved regardless of this flag. `--no-pedal` (via
    `keep_pedal=False`) exists for someone who wants a cleaner-sounding
    `piano.mid` on its own, not to change the score.
    """
    import pretty_midi

    midi = pretty_midi.PrettyMIDI(str(midi_path))
    for instrument in midi.instruments:
        instrument.control_changes = [
            cc for cc in instrument.control_changes if cc.number != SUSTAIN_PEDAL_CC
        ]
    midi.write(str(midi_path))


def transcribe_piano(
    audio: np.ndarray,
    sr: int,
    midi_path: Path,
    *,
    device: str = "cpu",
    keep_pedal: bool = True,
    transcriber: str = "bytedance",
    checkpoint_path: Path | None = None,
) -> Path:
    """Transcribe solo-piano audio to a MIDI file.

    Args:
        audio: Mono float32 audio.
        sr: Sample rate of `audio`. Resampled internally to whatever the
            chosen model wants — 16 kHz for ByteDance, 44.1 kHz for Transkun.
        midi_path: Destination MIDI path. Parent directories are created.
        device: torch device — "cpu" or "cuda".
        keep_pedal: When False, strips sustain-pedal events after
            transcription. Note events are unaffected either way. Both
            backends emit CC64, so this applies to either.
        transcriber: `"bytedance"` (default) or `"transkun"` — ADR-010's
            trial, which needs `uv sync --extra transkun`.
        checkpoint_path: (T6) ByteDance checkpoint to load instead of the
            library default; the loaded model is then kept for later calls.

    Returns:
        `midi_path`.

    Raises:
        StageError: If `transcriber` is not one of `TRANSCRIBERS`, if the
            model (or a dependency) can't be imported, or if transcription
            itself fails — e.g. the checkpoint couldn't be downloaded or
            loaded.
    """
    if transcriber not in TRANSCRIBERS:
        raise StageError(
            "piano",
            f"Unknown transcriber {transcriber!r}",
            remedy=f"Choose one of: {', '.join(TRANSCRIBERS)}",
        )

    midi_path = Path(midi_path)
    midi_path.parent.mkdir(parents=True, exist_ok=True)
    audio = np.asarray(audio, dtype=np.float32)

    if transcriber == "transkun":
        _transcribe_transkun(audio, sr, midi_path, device=device)
    else:
        _transcribe_bytedance(audio, sr, midi_path, device=device, checkpoint_path=checkpoint_path)

    if not keep_pedal:
        _strip_pedal(midi_path)

    return midi_path


def _transcribe_bytedance(
    audio: np.ndarray,
    sr: int,
    midi_path: Path,
    *,
    device: str,
    checkpoint_path: Path | None = None,
) -> None:
    """The default backend: ByteDance's high-resolution piano transcription."""
    try:
        import librosa
        import torch
        from piano_transcription_inference import PianoTranscription
    except ImportError as e:
        raise StageError(
            "piano",
            "piano_transcription_inference (or a dependency) not importable",
            remedy="uv sync",
        ) from e

    if sr != MODEL_SAMPLE_RATE:
        audio = librosa.resample(y=audio, orig_sr=sr, target_sr=MODEL_SAMPLE_RATE).astype(
            np.float32
        )

    try:
        if checkpoint_path is None:
            model = PianoTranscription(device=torch.device(device))
        else:
            key = (device, str(checkpoint_path))
            if key not in _BYTEDANCE_MODELS:
                if not Path(checkpoint_path).is_file():
                    raise FileNotFoundError(checkpoint_path)  # never let the library wget it
                _BYTEDANCE_MODELS[key] = PianoTranscription(
                    checkpoint_path=str(checkpoint_path), device=torch.device(device)
                )
            model = _BYTEDANCE_MODELS[key]
        model.transcribe(audio, str(midi_path))
    except Exception as e:
        raise StageError(
            "piano",
            "Piano transcription failed",
            remedy="Check the model checkpoint under "
            "~/piano_transcription_inference_data and that the audio decoded correctly",
        ) from e


def _load_transkun(device: str):
    """Build Transkun's model once per device and keep it.

    The weights ship *inside* the wheel (`transkun/pretrained/2.0.pt`,
    56 MB), so unlike every other model here there is nothing to fetch and no
    preflight probe worth writing: if the extra is installed, the checkpoint
    is present. Resolved through `importlib.resources` rather than upstream's
    `pkg_resources`, which is deprecated and warns on import.

    Cached because the harness sweeps 347 fixtures, and reading 56 MB and
    rebuilding the network for each one is pure overhead.
    """
    if device in _TRANSKUN_MODELS:
        return _TRANSKUN_MODELS[device]

    from importlib import resources

    import moduleconf
    import torch

    pretrained = resources.files("transkun") / "pretrained"
    manager = moduleconf.parseFromFile(str(pretrained / "2.0.conf"))
    checkpoint = torch.load(str(pretrained / "2.0.pt"), map_location=device)

    model = manager["Model"].module.TransKun(conf=manager["Model"].config).to(device)
    # Upstream tries `best_state_dict` first and falls back; the published
    # 2.0 checkpoint carries only `state_dict`.
    key = "best_state_dict" if "best_state_dict" in checkpoint else "state_dict"
    model.load_state_dict(checkpoint[key], strict=False)
    model.train(False)  # inference mode

    _TRANSKUN_MODELS[device] = model
    return model


def _transcribe_transkun(audio: np.ndarray, sr: int, midi_path: Path, *, device: str) -> None:
    """The trial backend (ADR-010): Transkun's CRF transcriber.

    Deliberately not a call into upstream's `transcribe.main()`, which is an
    argparse CLI that reads its own audio through `pydub` and writes its own
    file. Reproducing what it does *around* the model keeps this stage taking
    an array and a path like the other backend, and guarantees both backends
    are fed byte-identical audio — which is the whole point of a trial.
    """
    try:
        import librosa
        import torch
        from transkun.Data import writeMidi
    except ImportError as e:
        raise StageError(
            "piano",
            "transkun (or a dependency) not importable",
            remedy="uv sync --extra transkun",
        ) from e

    try:
        model = _load_transkun(device)
        if sr != model.fs:
            audio = librosa.resample(y=audio, orig_sr=sr, target_sr=model.fs).astype(np.float32)

        # The model reads (frames, channels); this stage is handed mono.
        tensor = torch.from_numpy(audio.reshape(-1, 1)).to(device)
        with torch.no_grad():
            notes = model.transcribe(
                tensor, stepInSecond=None, segmentSizeInSecond=None, discardSecondHalf=False
            )
        writeMidi(notes).write(str(midi_path))
    except Exception as e:
        raise StageError(
            "piano",
            "Piano transcription failed (transkun)",
            remedy="Check that the audio decoded correctly and that the GPU has "
            "roughly 1 GiB free — measured at 890 MiB peak on an RTX 3060",
        ) from e
