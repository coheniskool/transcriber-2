"""R18b-run: the real end-to-end path (`apply_overrides`, kind="tab") on real MIDIs, with cached detector output.

Dev data only, CPU only. Slow (minutes per case); not a unit test. One case per call so a later pass can
re-score without redoing others (each case writes its own JSON under OUT).

    PYTHONPATH=. python scripts/r18b_run.py OUT_DIR CASE [CASE ...]
    cases: bd-joint gp-joint            right song, 3 parts, joint, detector in the loop, guitar=auto-follow
           bd-bass-alone gp-bass-alone  one part alone (single-part follow)
           neg:SONG:OTHER               SONG's MIDI (3 parts) against OTHER's stems (OTHER = library song or
                                        white|pink noise)
           decoy:SONG:INDEX:PART        a decoy track as PART alone against PART's own stem

Detector output: `F:\\transcriber-2\\out\\r18b-run\\detect\\{Black_Dog,Gallows_Pole}.json` (vendored strum
detectors on the library stems, CPU, produced by the earlier R18b-run attempt; read here, not regenerated).
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SONGS = Path(r"M:\_Organized\Songs")
MIDI_DIR = Path(r"F:\transcriber-2\inputs\r18-tabs")
DETECT = Path(r"F:\transcriber-2\out\r18b-run\detect")
NOISE = Path(r"F:\transcriber-2\out\r18b-run\noise")
PARTS = ("drums", "bass", "guitar")
DETECT_FILE = {"Black Dog": "Black_Dog.json", "Gallows Pole": "Gallows_Pole.json"}
OTHERS = {
    "stairway": "Led Zeppelin - Stairway To Heaven",
    "wll": "Led Zeppelin - Whole Lotta Love (4EverfreeBrony)",
    "viva": "Coldplay - Viva la Vida",
    "bd": "Led Zeppelin - Black Dog",
    "gp": "Led Zeppelin - Gallows Pole",
}


def midi_path(song: str) -> Path:
    return MIDI_DIR / f"Led Zeppelin - {song}.mid"


def make_af(song_folder: Path, stems_from: dict[str, Path], detect_json: Path | None):
    """An AnalysisFile whose stems point at library stems (absolute paths) and, when `detect_json` is
    given, whose drums/bass/guitar parts are the cached detector output."""
    from t2.schema import io
    from t2.schema.analysis import (
        AnalysisFile,
        Detected,
        Provenance,
        RunInfo,
        SongAnalysis,
        Source,
        StemAudio,
    )
    from t2.schema.events import DrumHit, Note, Track

    pend = lambda name: Detected(by=Provenance(detector=name))
    af = AnalysisFile(
        source=Source("file", "x.wav", "0" * 64, 300.0, 44100, 2, None),
        song=SongAnalysis(*(pend(n) for n in ("t", "k", "c", "s", "tm", "l"))),
        run=RunInfo("r18b-run", "2026-12-06T00:00:00+00:00", "cpu", 1.0),
    )
    import soundfile as sf

    for part, path in stems_from.items():
        dur = float(sf.info(str(path)).duration)
        af.source.duration = max(af.source.duration, dur)
        af.stems[part] = Detected(
            by=Provenance(detector="library.stem"),
            status="ok",
            value=StemAudio(str(path), "library", part, 44100, 2, dur),
        )
    if detect_json is not None:
        d = json.loads(detect_json.read_text(encoding="utf-8"))
        for part in PARTS:
            if part == "drums":
                hits = [
                    io.from_dict(DrumHit, {k: v for k, v in h.items() if k != "strum_time"})
                    for h in d["drums"]
                ]
                tr = Track(part="drums", hits=hits)
            else:
                tr = Track(part=part, notes=[io.from_dict(Note, n) for n in d[part]])  # type: ignore[arg-type]
            af.parts[part] = Detected(
                by=Provenance(detector=f"strum.{part}", inputs=(f"stems.{part}",)),
                status="ok",
                value=tr,
            )
    return af


def _events(track) -> list[float]:
    return sorted([h.time for h in track.hits] + [n.onset for n in track.notes])


def _gaps(times: list[float], min_gap: float = 8.0) -> list[list[float]]:
    return [[round(a, 1), round(b, 1)] for a, b in itertools.pairwise(times) if b - a >= min_gap]


def run(case: str, out: Path) -> dict:
    from t2.overrides import cli as override_cli
    from t2.overrides.apply import apply_overrides
    from t2.overrides.follow import api as follow_api

    kind, *rest = case.split(":") if ":" in case else [case]
    tracks: dict[str, str | int | None]  # part -> track arg
    if case in ("bd-joint", "gp-joint", "bd-bass-alone", "gp-bass-alone"):
        song = "Black Dog" if case.startswith("bd") else "Gallows Pole"
        parts = ("bass",) if "alone" in case else PARTS
        tracks = {p: ("auto-follow" if p == "guitar" else None) for p in parts}
        stem_song = song
        detect = DETECT / DETECT_FILE[song]
        tab_song = song
    elif kind == "neg":
        tab_song, other = rest[0], rest[1]
        parts = PARTS
        tracks = {"drums": None, "bass": None, "guitar": None}
        # explicit guitar track so the negative is not refused for a track tie
        tracks["guitar"] = 4 if tab_song == "Black Dog" else 7
        detect = None
        stem_song = other
    elif kind == "decoy":
        tab_song, idx, part = rest[0], int(rest[1]), rest[2]
        parts = (part,)
        tracks = {part: idx}
        stem_song = tab_song
        detect = DETECT / DETECT_FILE[tab_song]
    else:
        raise SystemExit(f"unknown case {case}")

    # audio per part
    stems: dict[str, Path] = {}
    for p in parts:
        if stem_song in ("white", "pink"):
            stems[p] = NOISE / f"{stem_song}_{p}.wav"
        else:
            folder = SONGS / OTHERS.get(stem_song, f"Led Zeppelin - {stem_song}")
            stems[p] = folder / f"{p}.opus"
    af = make_af(Path("."), stems, detect)
    prior = {p: (af.parts[p].value if p in af.parts else None) for p in parts}
    prior_times = {p: _events(prior[p]) for p in parts if prior[p] is not None}

    ns = SimpleNamespace(
        reference_chart=None,
        override_parts=["drums"],
        tab=[[p, str(midi_path(tab_song))] for p in parts],
        track=[f"{p}={t}" for p, t in tracks.items() if t is not None],
        override_mode="replace",
        follow_audio_only="drop",
        follow_tab_only="drop",
    )
    specs = override_cli.specs_from_run_args(ns)

    seen: list = []
    real = follow_api.follow_tab

    def spy(*a, **k):
        r = real(*a, **k)
        seen.append(r)
        return r

    follow_api.follow_tab = spy
    t0 = time.time()
    try:
        reps = apply_overrides(af, Path("."), specs, version="r18b-run")
    finally:
        follow_api.follow_tab = real
    dt = time.time() - t0
    res = seen[-1] if seen else None

    row: dict = {
        "case": case,
        "seconds": round(dt, 1),
        "follow_calls": len(seen),
        "song_accepted": None if res is None else res.accepted,
        "song_kappa": None if res is None else round(res.song_kappa, 3),
        "song_reason": None if res is None else res.reason,
        "song_null": None
        if res is None or res.song_null is None
        else {
            k: round(v, 3)
            for k, v in dataclasses.asdict(res.song_null).items()
            if isinstance(v, float)
        },
        "parts": {},
    }
    if res is not None and res.warp is not None:
        w = res.warp
        row["warp"] = {
            "tab_range_s": [round(float(w.tab_s[0]), 1), round(float(w.tab_s[-1]), 1)],
            "audio_range_s": [round(float(w.audio_s[0]), 1), round(float(w.audio_s[-1]), 1)],
            "local_ratio": [
                round(float(x), 3) for x in np.percentile(w.local_ratio(), [0, 50, 100])
            ],
        }
    for rep in reps:
        p = rep.part
        line = override_cli.report_line(rep)
        a = rep.align
        d: dict = {
            "applied": rep.applied,
            "reason": rep.reason,
            "audio": rep.audio,
            "kappa": line.get("kappa"),
            "null_z": line.get("null_z"),
            "null": line.get("null"),
            "placement": line.get("placement"),
            "agreement": line.get("agreement"),
            "sequence_agreement": line.get("sequence_agreement"),
            "interval_exact": a.get("interval_exact"),
            "interval_mod12": a.get("interval_mod12"),
            "interval_pairs": a.get("interval_pairs"),
            "rhythm_ratio": line.get("rhythm_ratio"),
            "section_coverage": line.get("section_coverage"),
            "uncovered_sections": line.get("uncovered_sections"),
            "audio_only_spans": line.get("audio_only_spans"),
            "transposition": line.get("transposition"),
            "diagnostics": a.get("diagnostics"),
            "track": None,
        }
        field = af.parts.get(p)
        if field is not None and field.by.settings:
            d["counts"] = field.by.settings.get("counts")
            d["track"] = field.by.settings.get("tab_track")
        pf = res.parts.get(p) if res is not None else None
        if pf is not None and pf.metrics is not None and res.warp is not None:
            secs = []
            for s in pf.metrics.sections:
                if s.events < 4:
                    continue
                a0, a1 = (float(x) for x in res.warp(np.array([s.score_start_s, s.score_end_s])))
                secs.append(
                    {
                        "label": s.label,
                        "audio_s": [round(a0, 1), round(a1, 1)],
                        "events": s.events,
                        "placement": round(s.placement, 2),
                        "agreement": round(s.agreement, 2),
                        "covered": s.covered,
                    }
                )
            d["sections"] = secs
        if rep.applied and field is not None and field.value is not None:
            em = _events(field.value)
            d["emitted_events"] = len(em)
            d["emitted_range_s"] = [round(em[0], 1), round(em[-1], 1)] if em else None
            d["emitted_gaps_ge8s"] = _gaps(em)
            if p in prior_times:
                pt = prior_times[p]
                d["detector_events"] = len(pt)
                d["detector_gaps_ge8s"] = _gaps(pt)
                d["detector_tail_227_306"] = sum(1 for t in pt if t >= 227.0)
                d["emitted_tail_227_306"] = sum(1 for t in em if t >= 227.0)
        row["parts"][p] = d
    row["review_spans"] = [
        {
            "target": r.target,
            "start": round(r.start, 1),
            "end": round(r.end, 1),
            "flags": list(r.flags),
            "message": r.message[:160],
        }
        for r in af.review
    ]
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{case.replace(':', '_').replace(' ', '_')}.json").write_text(
        json.dumps(row, indent=1, default=str), encoding="utf-8"
    )
    return row


def main() -> None:
    out = Path(sys.argv[1])
    for c in sys.argv[2:]:
        row = run(c, out)
        brief = {p: (d["kappa"], d["null_z"], d["applied"]) for p, d in row["parts"].items()}
        print(c, row["song_accepted"], row["song_kappa"], brief, f"{row['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
