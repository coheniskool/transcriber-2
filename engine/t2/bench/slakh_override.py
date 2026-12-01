"""R16: Slakh stems as known-answer inputs for the tab/MIDI override aligner.

Slakh gives, per song, one MIDI file and one rendered WAV per instrument (`MIDI/S03.mid`, `stems/S03.wav`),
so the right answer is known: the MIDI as rendered has offset 0 and the original tempo. Cases per part:

- `base`: the stem's own MIDI against its own stem. The MIDI clock is the truth (offset 0), but a slow-attack
  sample (bass, some guitars) peaks 20-45 ms after note-on, so the base offset is the instrument's render
  latency, not an error. `biased` marks that: tight, but off the MIDI clock by more than the tolerance.
- `shift`: the score starts `delta` seconds late (+) or the audio does (-). Expect the base offset minus
  `delta`, i.e. the injected shift recovered exactly, whatever the latency.
- `stretch`: all tempo events scaled, so the score runs `f` times too long. A constant offset cannot fix
  that; expect a clear refusal or an "aligned but not within 20 ms" note, never a silent pass.

Each case is classified (`classify`) as `aligned` (tight and the offset is the injected one), `flagged`
(aligned but the 20 ms test failed, with the reason), `refused` (`ok` false, with the reason) or `WRONG`
(reported tight but not the injected offset: the failure this task looks for), or `biased` (base case only).
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import mido
import numpy as np

from t2.overrides import align as A
from t2.overrides.tab import read_tab

TOL_S = 0.020
#: Slakh `inst_class` -> override part.
CLASS_PART = {"Drums": "drums", "Bass": "bass", "Guitar": "guitar", "Piano": "keys"}


def shift_midi(src: Path, dst: Path, delta_s: float) -> None:
    """Start the score `delta_s` later without touching its tempo map: every track starts `ticks` later, and
    the tempo that was in force at tick 0 is repeated in front so the leading gap plays at that tempo."""
    mf = mido.MidiFile(str(src), clip=True)
    first = min(
        ((sum(x.time for x in tr[: i + 1]), m.tempo) for tr in mf.tracks for i, m in enumerate(tr)
         if m.type == "set_tempo"),
        default=(0, 500_000),
    )  # fmt: skip
    tempo = first[1] if first[0] == 0 else 500_000
    ticks = round(delta_s * 1e6 / tempo * mf.ticks_per_beat)
    lead = mido.MetaMessage("set_tempo", tempo=tempo, time=0)
    mf.tracks[0].insert(0, lead)
    for tr in mf.tracks:
        tr[1 if tr is mf.tracks[0] else 0].time += ticks
    mf.save(str(dst))


def stretch_midi(src: Path, dst: Path, factor: float) -> None:
    """Scale every tempo so the score lasts `factor` times as long (1.05 = 5% slower)."""
    mf = mido.MidiFile(str(src), clip=True)
    has = False
    for tr in mf.tracks:
        for m in tr:
            if m.type == "set_tempo":
                m.tempo = round(m.tempo * factor)
                has = True
    if not has:  # no tempo event means 120 bpm
        mf.tracks[0].insert(0, mido.MetaMessage("set_tempo", tempo=round(500_000 * factor), time=0))
    mf.save(str(dst))


@dataclass
class CaseResult:
    track: str
    stem: str
    part: str
    case: str
    expected_offset_s: float | None
    n_ref: int
    offset_s: float | None
    error_ms: float | None
    method_gap_ms: float | None
    residual_median_ms: float | None
    window_spread_ms: float | None
    match_rate: float | None
    ok: bool
    within_20ms: bool
    outcome: str
    message: str


def classify(
    res: A.AlignResult, expected: float | None, tol: float = TOL_S, base: bool = False
) -> tuple[str, str]:
    """(outcome, message). `expected` None means no constant offset is right (a stretch)."""
    if not res.ok:
        return "refused", f"alignment failed: {res.reason}"
    if not A.aligned_within(res, tol):
        bits = []
        if res.method_gap_s > tol:
            bits.append(f"estimators differ by {res.method_gap_s * 1000:.0f} ms")
        if res.residual_median_s > tol:
            bits.append(f"median residual {res.residual_median_s * 1000:.0f} ms")
        if res.window_spread_s is not None and res.window_spread_s > A._spread_tol(res, tol):
            bits.append(f"offset drifts {res.window_spread_s * 1000:.0f} ms across the song")
        if res.drift_note:
            bits.append(res.drift_note)
        return "flagged", "aligned but not within 20 ms: " + ", ".join(bits)
    if expected is None:
        return "WRONG", "reported tight although no constant offset fits"
    if abs(res.offset_s - expected) > tol:
        if base:
            return (
                "biased",
                f"tight, constant offset {res.offset_s * 1000:+.0f} ms from the MIDI clock",
            )
        return "WRONG", f"reported tight at {res.offset_s:+.3f} s, truth {expected:+.3f} s"
    return "aligned", ""


def run_case(
    ref_midi: Path, y: np.ndarray, part: str, *, track: str, stem: str, case: str,
    expected: float | None, max_lag_s: float = 1.5,
) -> tuple[CaseResult, A.AlignResult]:  # fmt: skip
    times = read_tab(ref_midi, part).times
    res = A.estimate_offset(times, y=y, max_lag_s=max_lag_s)
    outcome, msg = classify(res, expected, base=case == "base")

    def ms(v):
        return None if v is None else round(v * 1000, 1)

    return CaseResult(
        track, stem, part, case, expected, len(times), round(res.offset_s, 4),
        None if expected is None else ms(res.offset_s - expected),
        ms(res.method_gap_s), ms(res.residual_median_s), ms(res.window_spread_s),
        round(res.match_rate, 3), res.ok, A.aligned_within(res, TOL_S), outcome, msg,
    ), res  # fmt: skip


def pick_stems(track_dir: Path) -> dict[str, str]:
    """part -> stem id: of the stems of that class, the one with most notes (a count, not a guess)."""
    import yaml

    meta = yaml.safe_load((track_dir / "metadata.yaml").read_text())
    out: dict[str, tuple[int, str]] = {}
    for sid, s in meta["stems"].items():
        part = CLASS_PART.get(s["inst_class"])
        mid, wav = track_dir / "MIDI" / f"{sid}.mid", track_dir / "stems" / f"{sid}.wav"
        if part is None or not mid.is_file() or not wav.is_file():
            continue
        n = sum(1 for tr in mido.MidiFile(str(mid)).tracks for m in tr if m.type == "note_on")
        if part not in out or n > out[part][0]:
            out[part] = (n, sid)
    return {p: sid for p, (_n, sid) in out.items()}


def run_dataset(
    root: Path,
    work: Path,
    shifts=(0.35, -0.2),
    stretches=(1.002, 1.005, 1.01, 1.02, 1.05, 1.10),
    tracks=None,
) -> list[CaseResult]:
    work.mkdir(parents=True, exist_ok=True)
    rows: list[CaseResult] = []
    for td in sorted(root.glob("Track*")):
        if tracks and td.name not in tracks:
            continue
        for part, sid in pick_stems(td).items():
            mid, wav = td / "MIDI" / f"{sid}.mid", td / "stems" / f"{sid}.wav"
            y = A.load_mono(wav)
            kw = {"track": td.name, "stem": sid, "part": part}
            base, bres = run_case(mid, y, case="base", expected=0.0, **kw)
            rows.append(base)
            b0 = (
                bres.offset_s if bres.ok else 0.0
            )  # the stem's own latency: shifts are judged against it
            for d in shifts:
                if d > 0:  # score starts d late: audio = ref + offset, so offset = -(actual shift)
                    p = work / f"{td.name}_{sid}_shift{d}.mid"
                    shift_midi(mid, p, d)
                    got = read_tab(p, part).times[0] - read_tab(mid, part).times[0]  # whole ticks
                    rows.append(run_case(p, y, case=f"shift{d:+.2f}", expected=b0 - got, **kw)[0])
                else:  # audio starts |d| late: offset = +|d|
                    z = np.concatenate([np.zeros(round(-d * A.SR), dtype=y.dtype), y])
                    rows.append(run_case(mid, z, case=f"shift{d:+.2f}", expected=b0 - d, **kw)[0])
            for f in stretches:
                p = work / f"{td.name}_{sid}_stretch{f}.mid"
                stretch_midi(mid, p, f)
                rows.append(run_case(p, y, case=f"stretch{f:.3f}", expected=None, **kw)[0])
    return rows


def main(argv: list[str] | None = None) -> int:
    import argparse
    import os

    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    data = Path(os.environ.get("T2_DATA", "F:/transcriber-2"))
    ap.add_argument("--root", type=Path, default=data / "datasets/slakh/babyslakh_16k")
    ap.add_argument("--out", type=Path, default=data / "out/r16")
    ap.add_argument("--tracks", nargs="*")
    ap.add_argument("--name", default="results", help="output file stem")
    a = ap.parse_args(argv)
    rows = run_dataset(a.root, a.out / "work", tracks=a.tracks)
    a.out.mkdir(parents=True, exist_ok=True)
    dst = a.out / f"{a.name}.json"
    dst.write_text(json.dumps([asdict(r) for r in rows], indent=1))
    print(f"{len(rows)} cases -> {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
