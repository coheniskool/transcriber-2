"""D6: a tempo map taken from a supplied reference (R21d; R20 section 3.4).

    t2 run song.flac --out out --reference-tempo "M:\\...\\Song Folder" [--reference-part drums]
    t2 tempo-reference out "M:\\...\\Song Folder" [--reference-part drums]

The reference is a Clone Hero folder / `.chart` / `notes.mid`, a General MIDI file, or a Guitar Pro file.
Its own tempo map and time signatures are kept (ticks and resolution exactly) and shifted into audio
time by the T15 aligner's offset of one reference part against the matching stem. The shift is stored as
`TempoMap.origin_s`, so `seconds_at(tick)` and `tick_at(seconds)` stay consistent with the audio.

The reference is refused, not stretched, unless the alignment is tight (`aligned_within(res, 0.020)`)
and does not drift (`window_spread_s <= 0.020`): a constant-BPM tab against a drifting take is refused.

song.ini `delay` is not applied to the reference times (as in `chart_ref`): the alignment absorbs it, so
`origin_s` already includes it. It is recorded in `settings` for comparison.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from t2.emit import emit
from t2.overrides import align as align_mod
from t2.overrides.apply import _audio_for
from t2.overrides.chart_ref import UnsupportedPart, read_chart_part
from t2.overrides.tab import UnsupportedTab, read_tab
from t2.schema.analysis import AnalysisFile, Detected, Provenance
from t2.schema.events import Beat, TempoChange, TempoMap, TimeSignature

MAX_SPREAD_S = 0.020
DETECTORS = {"chart": "reference.chart", "mid": "reference.midi", "gp": "reference.gp"}
PARTS = ("drums", "guitar", "bass", "rhythm", "keys")
GP_TICKS_PER_QUARTER = 960  # PyGuitarPro `Duration.quarterTime`
Fmt = Literal["chart", "mid", "gp"]
Estimator = Callable[..., align_mod.AlignResult]


class ReferenceRefused(Exception):
    """The reference cannot supply a tempo map for this recording; `reason` is shown to the user."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass(slots=True)
class ReferenceTempo:
    tempo_map: TempoMap  # ticks and resolution of the reference; times in audio seconds
    origin_s: (
        float  # audio time of reference tick 0 (the aligner offset; includes any song.ini delay)
    )
    align: dict[str, Any]  # AlignResult as a dict
    part: str  # reference part used for alignment ("all" when every part was merged)
    path: str
    fmt: Fmt
    audio: str = ""  # "stems.drums" or "source"
    delay_ms: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)


# -- reading -------------------------------------------------------------------------------------


def _fmt_of(path: Path) -> Fmt:
    ext = path.suffix.lower()
    if path.is_dir() or ext == ".chart":
        return "chart"
    if ext in (".gp3", ".gp4", ".gp5"):
        return "gp"
    if ext in (".mid", ".midi", ".kar"):
        import mido

        names = {
            next((m.name for m in tr if m.type == "track_name"), "").strip().upper()
            for tr in mido.MidiFile(str(path), clip=True).tracks
        }
        return "chart" if names & {"PART DRUMS", "PART GUITAR", "PART BASS", "PART KEYS"} else "mid"
    raise ReferenceRefused(f"{path.name}: not a chart folder, .chart, .mid or Guitar Pro file")


def _chart_file(path: Path) -> Path:
    if path.is_file():
        return path
    for name in ("notes.mid", "notes.chart"):
        if (path / name).is_file():
            return path / name
    raise ReferenceRefused(f"no notes.mid or notes.chart in {path}")


def _read_tempo(path: Path, fmt: Fmt) -> TempoMap:
    """The reference's own map: ticks, resolution, tempo changes, time signatures (chart seconds)."""
    if fmt == "chart":
        chart_file = _chart_file(path)
        if chart_file.suffix.lower() in (".mid", ".midi"):
            from t2.charts.midi_meta import read_midi_meta

            return read_midi_meta(chart_file).tempo
        from t2.charts.chart_reader import read_chart_file

        return read_chart_file(chart_file).tempo
    if fmt == "mid":
        from t2.charts.midi_meta import read_midi_meta

        return read_midi_meta(path).tempo
    return _gp_tempo(path)


def _gp_tempo(path: Path) -> TempoMap:
    """Tempo changes and time signatures of a Guitar Pro file on a 960-ticks-per-quarter grid."""
    import guitarpro as gp

    try:
        song = gp.parse(str(path))
    except Exception as e:
        raise ReferenceRefused(f"{path.name}: cannot parse ({type(e).__name__}: {e})") from e
    tm = TempoMap(resolution=GP_TICKS_PER_QUARTER)
    bpm: float | None = None
    sig: tuple[int, int] | None = None
    for h in song.measureHeaders:
        cur = float(h.tempo.value)  # the bpm in force at the measure start; keep only real changes
        if cur != bpm:
            tm.tempos.append(TempoChange(time=0.0, bpm=cur, tick=int(h.start)))
            bpm = cur
        s = (int(h.timeSignature.numerator), int(h.timeSignature.denominator.value))
        if s != sig:
            tm.time_signatures.append(TimeSignature(0.0, s[0], s[1], tick=int(h.start)))
            sig = s
    for c in tm.tempos:
        c.time = tm.seconds_at(c.tick)
    for t in tm.time_signatures:
        t.time = tm.seconds_at(t.tick)
    return tm


def _part_times(path: Path, fmt: Fmt, part: str) -> list[float]:
    """Onset times (reference seconds) of `part`, or [] if the reference has none."""
    try:
        if fmt == "chart":
            return read_chart_part(path, part).times  # type: ignore[arg-type]
        return read_tab(path, part).times  # type: ignore[arg-type]
    except (UnsupportedPart, UnsupportedTab, FileNotFoundError, ValueError):
        return []


def _delay_ms(path: Path, fmt: Fmt) -> float | None:
    if fmt != "chart":
        return None
    ini = (path if path.is_dir() else path.parent) / "song.ini"
    if not ini.is_file():
        return None
    from t2.data.chartio import parse_song_ini

    try:
        return float(parse_song_ini(ini)["delay"])
    except (KeyError, ValueError):
        return None


# -- choosing the alignment part -----------------------------------------------------------------


def _choose(
    af: AnalysisFile, run_dir: Path, times: dict[str, list[float]], part: str | None
) -> tuple[str, list[float], Path, str]:
    """(part, times, audio path, audio name) by R20 section 3.4 step 2."""
    if part is not None:
        if part not in PARTS:
            raise ReferenceRefused(
                f"--reference-part must be one of {', '.join(PARTS)}, got {part!r}"
            )
        if not times.get(part):
            raise ReferenceRefused(f"reference has no notes to align for part {part!r}")
        audio, name = _audio_for(af, run_dir, part)
        if audio is None:
            raise ReferenceRefused("no audio to align to (no stem and no source file)")
        return part, times[part], audio, name
    have = {p: t for p, t in times.items() if t}
    if not have:
        raise ReferenceRefused("reference has no notes to align")
    stemmed: dict[str, tuple[Path, str]] = {}
    for p in have:
        audio, name = _audio_for(af, run_dir, p)
        if audio is not None and name != "source":
            stemmed[p] = (audio, name)
    if "drums" in stemmed:
        return "drums", have["drums"], *stemmed["drums"]
    if stemmed:
        best = max(stemmed, key=lambda p: len(have[p]))
        return best, have[best], *stemmed[best]
    audio, name = _audio_for(
        af, run_dir, "guitar"
    )  # no matching stem: all parts against the source
    if audio is None:
        raise ReferenceRefused("no audio to align to (no stem and no source file)")
    return "all", sorted(t for ts in have.values() for t in ts), audio, name


# -- shift and beats -----------------------------------------------------------------------------


def shift_tempo_map(tm: TempoMap, origin_s: float, end_s: float) -> TempoMap:
    """`tm` moved to audio time: every time + `origin_s`, ticks and resolution kept, beats rebuilt.

    `end_s` bounds the beats (audio seconds). Beats are the quarter-note ticks that fall in
    [0, end_s]; a beat is a downbeat when it starts a bar of the time signature in force (a bar that
    starts between quarter ticks, as in 7/8, has no beat to carry the mark).
    """
    if not tm.resolution:
        raise ValueError("a reference tempo map needs a resolution")
    res = tm.resolution
    tempos = sorted(tm.tempos, key=lambda c: c.tick if c.tick is not None else 0)
    if not tempos or tempos[0].tick != 0:
        tempos.insert(0, TempoChange(time=0.0, bpm=120.0, tick=0))  # the .chart / .mid default
    sigs = sorted(tm.time_signatures, key=lambda s: s.tick if s.tick is not None else 0)
    if not sigs or sigs[0].tick != 0:
        sigs.insert(0, TimeSignature(0.0, 4, 4, tick=0))
    out = TempoMap(
        tempos=[TempoChange(time=c.time + origin_s, bpm=c.bpm, tick=c.tick) for c in tempos],
        time_signatures=[
            TimeSignature(
                time=s.time + origin_s,
                numerator=s.numerator,
                denominator=s.denominator,
                tick=s.tick,
            )
            for s in sigs
        ],
        resolution=res,
        origin_s=origin_s,
    )
    last_tick = out.tick_at(max(end_s, 0.0))
    bars: set[int] = set()
    for i, s in enumerate(sigs):
        stop = sigs[i + 1].tick if i + 1 < len(sigs) else last_tick + 1
        bar = max(s.numerator * res * 4 // s.denominator, 1)
        bars.update(range(s.tick, max(stop, s.tick + 1), bar))
    beats: list[Beat] = []
    for k in range(last_tick // res + 1):
        t = out.seconds_at(k * res)
        if 0.0 <= t <= end_s:
            beats.append(Beat(time=round(t, 6), downbeat=(k * res) in bars))
    out.beats = beats
    return out


# -- entry point ---------------------------------------------------------------------------------


def reference_tempo(
    path: Path,
    run_dir: Path,
    *,
    part: str | None = None,
    af: AnalysisFile | None = None,
    estimate: Estimator | None = None,
) -> ReferenceTempo:
    """The reference's tempo map in audio time, or `ReferenceRefused`.

    `af` defaults to `<run_dir>/analysis.json`; `estimate` defaults to `align.estimate_offset`.
    """
    path, run_dir = Path(path), Path(run_dir)
    if af is None:
        from t2.schema import io

        af = io.load(run_dir / "analysis.json")
    fmt = _fmt_of(path)
    tm = _read_tempo(path, fmt)
    if not tm.tempos and fmt != "chart":
        raise ReferenceRefused("reference has no tempo events")
    parts = (part,) if part else PARTS
    times = {p: _part_times(path, fmt, p) for p in parts}
    chosen, ref_times, audio, audio_name = _choose(af, run_dir, times, part)
    res = (estimate or align_mod.estimate_offset)(ref_times, audio=audio)
    if res.ok and res.window_spread_s is not None and res.window_spread_s > MAX_SPREAD_S:
        raise ReferenceRefused(  # the drift test: refused, never stretched
            "reference tempo does not follow this recording: offset drifts by "
            f"{res.window_spread_s * 1000:.1f} ms across the song (limit 20 ms)"
        )
    if not align_mod.aligned_within(res, 0.020):
        raise ReferenceRefused(
            f"reference {chosen} does not align to {audio_name}: "
            f"{res.reason or 'not within 20 ms'} (median residual "
            f"{res.residual_median_s * 1000:.1f} ms, method gap {res.method_gap_s * 1000:.1f} ms)"
        )
    shifted = shift_tempo_map(tm, res.offset_s, af.source.duration)
    return ReferenceTempo(
        tempo_map=shifted,
        origin_s=res.offset_s,
        align=res.to_dict(),
        part=chosen,
        path=str(path),
        fmt=fmt,
        audio=audio_name,
        delay_ms=_delay_ms(path, fmt),
    )


def apply_reference_tempo(af: AnalysisFile, ref: ReferenceTempo, version: str) -> None:
    """Replace `song.tempo` with the reference map. Review spans from the detectors are kept."""
    prior = af.song.tempo
    keep = (
        "xcorr_offset_s",
        "method_gap_s",
        "ncc",
        "peak_ratio",
        "match_rate",
        "residual_median_s",
        "residual_p90_s",
        "window_spread_s",
    )
    settings: dict[str, Any] = {
        "method": "reference",
        "path": ref.path,
        "part": ref.part,
        "audio": ref.audio,
        "origin_s": round(ref.origin_s, 5),
        "align": {k: ref.align[k] for k in keep},
        "octave": "reference convention taken as is",
        **({"delay_ms": ref.delay_ms} if ref.delay_ms is not None else {}),
        **({"replaces": prior.by.detector} if prior.status == "ok" else {}),
    }
    af.song.tempo = Detected(
        by=Provenance(
            detector=DETECTORS[ref.fmt],
            version=version,
            source="reference",
            settings=settings,
            inputs=(ref.audio,) if ref.audio else (),
        ),
        status="ok",
        value=ref.tempo_map,
        confidence=None,
    )


# -- CLI -----------------------------------------------------------------------------------------


def add_run_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--reference-tempo",
        type=Path,
        default=None,
        help="chart folder, .chart/.mid or Guitar Pro file whose tempo map replaces the detected one",
    )
    p.add_argument("--reference-part", choices=PARTS, default=None)


def apply_to_run(
    af: AnalysisFile, run_dir: Path, path: Path, part: str | None, version: str
) -> bool:
    """Compute and apply; emit one info line. Returns False (map unchanged) when refused."""
    try:
        ref = reference_tempo(path, run_dir, part=part, af=af)
    except ReferenceRefused as e:
        emit(type="info", check="tempo_reference", applied=False, reason=e.reason)
        return False
    apply_reference_tempo(af, ref, version)
    emit(
        type="info",
        check="tempo_reference",
        applied=True,
        fmt=ref.fmt,
        part=ref.part,
        origin_s=round(ref.origin_s, 5),
        tempo_events=len(ref.tempo_map.tempos),
    )
    return True


def _cmd(args: argparse.Namespace) -> int:
    from t2.pipeline import engine_version, write_analysis
    from t2.schema import io

    target = args.run_dir / "analysis.json"
    af = io.load(target)
    if not apply_to_run(af, args.run_dir, args.path, args.reference_part, engine_version()):
        return 1
    if not args.dry_run:
        write_analysis(af, args.out or target)
        emit(type="done", command="tempo-reference", analysis=str(args.out or target))
    return 0


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("tempo-reference", help="replace song.tempo with a reference's tempo map")
    p.add_argument("run_dir", type=Path)
    p.add_argument("path", type=Path)
    p.add_argument("--reference-part", choices=PARTS, default=None)
    p.add_argument("--out", type=Path, default=None, help="default: overwrite analysis.json")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=_cmd)
