"""Guitar and bass onset F1 against a Clone Hero chart (T11).

The guitar/bass counterpart of `drum_score`: reads the Expert guitar or bass of a T4b audio-matched chart
folder with lanes (`chartio` keeps onsets only, no lanes), converts ticks to seconds with the chart's
tempo map, and scores predicted `Note`s with the generic `t2.bench.onset_f1` (+-100 ms, one-to-one,
global offset search). Two scores per song and part:

- lane F1: a note is `(onset, lane)`, lane 0..4 = green..orange;
- onset-only F1: lane ignored (label `None`), which is what STRUM's own guitar benchmark reports.

Reading rules (they change what the number means):
- Expert only, gems only. `.mid` notes 96..100 on `PART GUITAR` / `T1 GEMS` / `PART BASS`; `.chart` N 0..4 in
  `[ExpertSingle]` (guitar) / `[ExpertDoubleBass]` (bass). Open notes (`.chart` N 7) are dropped and counted
  (`.mid` encodes open notes with sysex, which this reader does not see); STRUM never predicts them.
- Two gems on one tick and lane collapse to one. A chord is several notes sharing an onset, as in `Note`.
- Chart time is seconds from tick 0; song.ini `delay` is not applied, the offset search absorbs it.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mido

from t2.bench.onset_f1 import OnsetResult, score_onsets
from t2.data.chartio import _EVENT_RE, _SECTION_RE, _TempoMap, read_text
from t2.schema.events import Note

_MID_TRACKS = {"guitar": ("PART GUITAR", "T1 GEMS"), "bass": ("PART BASS",)}
_MID_BASE = 96  # Expert green; 96..100 = lanes 0..4
_CHART_SECTION = {"guitar": "ExpertSingle", "bass": "ExpertDoubleBass"}
_CHART_OPEN = 7


@dataclass
class FretReference:
    """Expert notes of one part as `(seconds, lane)` plus what was left out."""

    notes: list[tuple[float, int]]
    fmt: str
    dropped_open: int
    end_s: float


def _dedupe(notes: list[tuple[float, int, int]]) -> list[tuple[float, int]]:
    seen: set[tuple[int, int]] = set()
    out: list[tuple[float, int]] = []
    for t, tick, lane in sorted(notes):
        if (tick, lane) not in seen:
            seen.add((tick, lane))
            out.append((t, lane))
    return out


def _read_mid(path: Path, part: str) -> FretReference:
    mf = mido.MidiFile(str(path), clip=True)
    ppq = mf.ticks_per_beat or 480
    tempos: list[tuple[int, float]] = []
    gems: list[tuple[int, int]] = []
    end_tick = 0
    for tr in mf.tracks:
        tick, name = 0, ""
        local: list[tuple[int, int]] = []
        for msg in tr:
            tick += msg.time
            if msg.type == "set_tempo":
                tempos.append((tick, msg.tempo / 1e6))
            elif msg.type == "track_name" and not name:
                name = msg.name.strip().upper()
            elif (
                msg.type == "note_on" and msg.velocity > 0 and _MID_BASE <= msg.note < _MID_BASE + 5
            ):
                local.append((tick, msg.note - _MID_BASE))
        if name in _MID_TRACKS[part] and not gems:
            gems, end_tick = local, tick
    tm = _TempoMap(ppq, tempos)
    return FretReference(
        _dedupe([(tm.at(t), t, lane) for t, lane in gems]), "mid", 0, tm.at(end_tick)
    )


def _read_chart(path: Path, part: str) -> FretReference:
    resolution = 192
    bpms: list[tuple[int, float]] = []
    section = ""
    gems: list[tuple[int, int]] = []
    opens = 0
    last = 0
    for line in read_text(path).splitlines():
        m = _SECTION_RE.match(line.strip())
        if m:
            section = m.group(1)
            continue
        if section == "Song":
            k, _, v = line.partition("=")
            if k.strip().lower() == "resolution" and v.strip().isdigit():
                resolution = int(v.strip())
            continue
        em = _EVENT_RE.match(line)
        if not em:
            continue
        tick, kind, rest = int(em.group(1)), em.group(2), em.group(3).split()
        if section == "SyncTrack":
            if kind == "B" and rest and rest[0].isdigit() and int(rest[0]) > 0:
                bpms.append((tick, int(rest[0]) / 1000.0))
        elif section == _CHART_SECTION[part]:
            last = max(last, tick)
            if kind == "N" and rest and rest[0].isdigit():
                n = int(rest[0])
                if 0 <= n <= 4:
                    gems.append((tick, n))
                elif n == _CHART_OPEN:
                    opens += 1
    tm = _TempoMap(resolution, [(t, 60.0 / b) for t, b in bpms] or [(0, 0.5)])
    return FretReference(_dedupe([(tm.at(t), t, n) for t, n in gems]), "chart", opens, tm.at(last))


def read_chart_frets(chart: Path, part: str) -> FretReference:
    """Expert `part` ("guitar" or "bass") of a chart folder (or notes.mid / notes.chart file)."""
    if part not in _MID_TRACKS:
        raise ValueError(f"part must be guitar or bass, not {part!r}")
    chart = Path(chart)
    if chart.is_dir():
        mid, txt = chart / "notes.mid", chart / "notes.chart"
        chart = mid if mid.is_file() else txt
    if not chart.is_file():
        raise FileNotFoundError(f"no notes.mid or notes.chart in {chart}")
    return _read_mid(chart, part) if chart.suffix.lower() == ".mid" else _read_chart(chart, part)


def notes_from_analysis(path: Path, part: str) -> list[Note]:
    """The `part` notes of an `analysis.json`; raises if that detector did not finish."""
    from t2.schema.io import load

    det = load(path).parts.get(part)
    if det is None or det.value is None:
        why = det.error if det is not None and det.error else f"no {part} part"
        raise ValueError(f"{path}: no {part} notes ({why})")
    return list(det.value.notes)


def score_frets(
    predicted: list[Note], reference: list[tuple[float, int]], *, lane: bool = True, **kw: Any
) -> OnsetResult:
    """Onset F1 of `predicted` against `reference`; per lane when `lane`, else lane-agnostic."""
    ref = [(t, ln if lane else None) for t, ln in reference]
    pred = [(n.onset, n.lane if lane else None) for n in predicted if n.lane is not None]
    return score_onsets(ref, pred, **kw)


def score_song(predicted: list[Note], chart: Path, part: str, **kw: Any) -> dict[str, Any]:
    """Both scores for one song and part, as a plain dict (for logging / the findings table)."""
    ref = read_chart_frets(chart, part)
    lane = score_frets(predicted, ref.notes, lane=True, **kw)
    onset = score_frets(predicted, ref.notes, lane=False, **kw)
    return {
        "part": part,
        "n_ref": len(ref.notes),
        "n_pred": len(predicted),
        "dropped_open": ref.dropped_open,
        "lane_f1": round(lane.micro.f1, 4),
        "lane_precision": round(lane.micro.precision, 4),
        "lane_recall": round(lane.micro.recall, 4),
        "lane_offset_s": round(lane.best_offset_s, 3),
        "per_lane_f1": {str(k): round(v.f1, 3) for k, v in sorted(lane.per_label.items())},
        "onset_f1": round(onset.micro.f1, 4),
        "onset_precision": round(onset.micro.precision, 4),
        "onset_recall": round(onset.micro.recall, 4),
        "onset_offset_s": round(onset.best_offset_s, 3),
    }


def select_songs(
    index: Path, *, n: int = 5, tier: int = 1, split: str = "test", seed: int = 11
) -> list[dict]:
    """The T11 F1 set: audio-matched, complete-audio songs with Expert guitar (>= 300 notes) and bass
    (>= 150), one per song and per artist, seeded shuffle.

    Stems are allowed: only 2 Tier 1 test songs ship a single mix file, so the T11 run summed each
    folder's `stem_files` into one mix (ffmpeg `amix`, no normalisation, limiter at 0.95) and
    separated that. "2x Bass Pedal" chart variants are skipped. With the 2026-11-11 index this returns
    the five songs in `F:/transcriber-2/out/t11/f1_pairs.json`.
    """
    import random

    import pandas as pd

    df = pd.read_parquet(index)
    has = lambda col: df[col].fillna("").str.contains("X")
    ok = (
        (df["tier"] == tier)
        & (df["match_pass"] == True)
        & (df["split"] == split)
        & (df["audio_partial"] == False)
        & has("diffs_guitar")
        & has("diffs_bass")
        & (df["notes_guitar"] >= 300)
        & (df["notes_bass"] >= 150)
    )
    d = df[ok].drop_duplicates("song_key").sort_values("id").drop_duplicates("artist_key")
    rows = d.to_dict("records")
    random.Random(seed).shuffle(rows)
    return [r for r in rows if "2x Bass Pedal" not in r["id"]][:n]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Guitar/bass onset F1 of analysis.json files vs chart folders"
    )
    ap.add_argument("--pairs", required=True, help="JSON file: [{id, analysis, chart}, ...]")
    ap.add_argument("--out", help="write the results JSON here")
    args = ap.parse_args(argv)
    rows = []
    for p in json.loads(Path(args.pairs).read_text(encoding="utf-8")):
        for part in ("guitar", "bass"):
            try:
                notes = notes_from_analysis(Path(p["analysis"]), part)
                rows.append({"id": p["id"], **score_song(notes, Path(p["chart"]), part)})
            except (ValueError, FileNotFoundError) as e:
                rows.append({"id": p["id"], "part": part, "error": str(e)})
    text = json.dumps(rows, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
