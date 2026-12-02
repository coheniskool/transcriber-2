"""S2d: cross-check our chart readers against scan-chart's parser, event count by event count.

Our readers (`read_midi_chart`, `read_chart_file`) and scan-chart (MIT, the parser Clone Hero tools use,
wrapped by `tools/scan/counts.mjs`) are two separate implementations of the same format rules. For each
song this module counts events per part x difficulty and type with both, and lists every difference.

Vocals are not in scan-chart's parsed output, so they are checked with a third, deliberately plain
count made straight from the raw MIDI (`raw_vocal_counts`): a weaker check, since it shares mido.

Everything here is read-only on the library. Pure pieces (`ours_counts`, `compare`, `pick_sample`) are
unit-tested; `run` drives Node and the real library.

Re-run: `python -m t2.charts.crosscheck --out <dir>` from `engine/` (CPU only).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import subprocess
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mido

from t2.charts.chart_reader import read_chart_file
from t2.charts.midi_notes import read_midi_chart, sustain_ticks
from t2.charts.scan import TOOLS_DIR
from t2.schema import Chart, NoteFlag, SpanKind, Track
from t2.schema.events import OPEN

#: Our part name -> scan-chart instrument name.
PART_TO_SCAN = {
    "guitar": "guitar",
    "bass": "bass",
    "rhythm": "rhythm",
    "guitar_coop": "guitarcoop",
    "drums": "drums",
    "keys": "keys",
}
#: Counted per track. `onsets` is distinct ticks, `gems` is individual notes.
TRACK_METRICS = [
    "gems",
    "onsets",
    "sustained",
    "open",
    "kick",
    "strum",
    "hopo",
    "tap",
    "doubleKick",
    "tom",
    "cymbal",
    "flam",
    "ghost",
    "accent",
    "disco",
    "discoNoflip",
    "starPower",
    "solo",
    "flexSingle",
    "flexDouble",
    "freestyle",
    "coda",
]
META_METRICS = ("tempos", "time_signatures", "sections")
#: Metrics that only exist on `.mid` or only mean something on drums / frets; used to word explanations.
DRUM_ONLY = {
    "kick",
    "doubleKick",
    "tom",
    "cymbal",
    "flam",
    "ghost",
    "accent",
    "disco",
    "discoNoflip",
}

#: song.ini keys scan-chart reads while parsing, and how to type them.
_INI_BOOL = {"pro_drums", "five_lane_drums", "eighthnote_hopo", "end_events"}
_INI_INT = {"hopo_frequency", "multiplier_note", "sustain_cutoff_threshold", "chord_snap_threshold"}


@dataclass(frozen=True, slots=True)
class Mismatch:
    """One count that differs: where (`track`: "meta" or "<part>/<difficulty>"), which, and both values."""

    track: str
    metric: str
    ours: int
    theirs: int

    @property
    def delta(self) -> int:
        return self.ours - self.theirs


# ── Counting ours ───────────────────────────────────────────────────────────────


def _span_count(track: Track, *kinds: SpanKind) -> int:
    return sum(1 for s in track.spans if s.kind in kinds)


def track_counts(track: Track) -> dict[str, int]:
    """Our counts for one track, in `TRACK_METRICS` terms (all keys present)."""
    c = dict.fromkeys(TRACK_METRICS, 0)
    notes, hits = track.notes, track.hits
    c["gems"] = len(notes) + len(hits)
    c["onsets"] = len({n.tick for n in notes} | {h.tick for h in hits})
    for n in notes:
        c["open"] += n.lane == OPEN
        c["sustained"] += sustain_ticks(n, track) > 0 if n.tick is not None else 0
        if n.kind in ("strum", "hopo", "tap"):
            c[n.kind] += 1
    for h in hits:
        c["kick"] += h.lane == 0
        # Ours sets cymbal=False on the kick too ("not a cymbal"); scan-chart never flags the kick, and
        # flags the snare as a tom, so count every lane but the kick.
        c["tom"] += h.cymbal is False and h.lane != 0
        c["cymbal"] += h.cymbal is True
        c["doubleKick"] += NoteFlag.DOUBLE_KICK in h.flags
        c["flam"] += NoteFlag.FLAM in h.flags
        c["ghost"] += NoteFlag.GHOST in h.flags
        c["accent"] += NoteFlag.ACCENT in h.flags
        c["disco"] += NoteFlag.DISCO in h.flags
        c["discoNoflip"] += NoteFlag.DISCO_NOFLIP in h.flags
    c["starPower"] = _span_count(track, SpanKind.STAR_POWER)
    c["solo"] = _span_count(track, SpanKind.SOLO)
    c["flexSingle"] = _span_count(track, SpanKind.ROLL, SpanKind.TREMOLO)
    c["flexDouble"] = _span_count(track, SpanKind.SWELL, SpanKind.TRILL)
    c["freestyle"] = _span_count(track, SpanKind.FILL)
    c["coda"] = _span_count(track, SpanKind.BIG_ROCK_ENDING)
    return c


def ours_counts(chart: Chart) -> dict[str, dict[str, int]]:
    """`{"meta": {...}, "<part>/<difficulty>": {...}}` for the parts scan-chart also parses."""
    out: dict[str, dict[str, int]] = {
        "meta": {
            "tempos": len(chart.tempo.tempos),
            "time_signatures": len(chart.tempo.time_signatures),
            "sections": len(chart.sections),
        }
    }
    for t in chart.tracks:
        if t.part in PART_TO_SCAN and t.difficulty:
            out[f"{PART_TO_SCAN[t.part]}/{t.difficulty}"] = track_counts(t)
    return out


# ── Counting theirs ─────────────────────────────────────────────────────────────


def ini_modifiers(ini: dict[str, str]) -> dict[str, Any]:
    """The song.ini values scan-chart's parser takes, typed (unparseable values are left out)."""
    out: dict[str, Any] = {}
    for k, v in ini.items():
        v = v.strip()
        if k in _INI_BOOL and v.lower() in ("true", "false", "1", "0"):
            out[k] = v.lower() in ("true", "1")
        elif k in _INI_INT:
            try:
                out[k] = int(float(v))
            except ValueError:
                pass
    return out


def scan_counts(chart_file: Path, fmt: str, ini: dict[str, str] | None = None) -> dict[str, Any]:
    """Run scan-chart's parser on one chart file; returns `{"meta": ..., "<instr>/<diff>": ...}` plus
    `_drum_type`. Raises RuntimeError with a plain message when Node or scan-chart is missing or fails."""
    node = shutil.which("node")
    if node is None:
        raise RuntimeError("Node.js is not on PATH (needed for scan-chart)")
    if not (TOOLS_DIR / "node_modules" / "scan-chart").is_dir():
        raise RuntimeError(f"scan-chart is not installed: run `npm ci` in {TOOLS_DIR}")
    with tempfile.TemporaryDirectory() as tmp:
        ini_path = Path(tmp) / "ini.json"
        ini_path.write_text(json.dumps(ini_modifiers(ini or {})), encoding="utf-8")
        proc = subprocess.run(
            [node, str(TOOLS_DIR / "counts.mjs"), str(chart_file), fmt, str(ini_path)],
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"scan-chart failed: {proc.stderr.strip()[:300]}")
    raw = json.loads(proc.stdout)
    out: dict[str, Any] = {
        "meta": {k: raw[k] for k in META_METRICS},
        "_drum_type": raw["drum_type"],
        "_has_vocals": raw["has_vocals"],
    }
    for t in raw["tracks"]:
        out[f"{t['instrument']}/{t['difficulty']}"] = {m: t[m] for m in TRACK_METRICS}
    return out


# ── Comparing ───────────────────────────────────────────────────────────────────


def compare(ours: dict[str, Any], theirs: dict[str, Any]) -> list[Mismatch]:
    """Every count that differs. A track only one side has is one mismatch per non-zero metric, so a
    missing track is visible; an all-zero track on one side and none on the other is not a difference."""
    out: list[Mismatch] = []
    keys = sorted({k for k in (*ours, *theirs) if not k.startswith("_")})
    for key in keys:
        a, b = ours.get(key, {}), theirs.get(key, {})
        for metric in sorted({*a, *b}):
            x, y = a.get(metric, 0), b.get(metric, 0)
            if x != y:
                out.append(Mismatch(key, metric, x, y))
    return out


#: scan-chart instruments our readers do not decode, by design (S2a "Not decoded").
_OUT_OF_SCOPE = ("guitarghl", "bassghl", "rhythmghl", "guitarcoopghl")


def explain(m: Mismatch) -> str | None:
    """Why a mismatch is expected, or None when it is not (those are the ones to chase)."""
    part = m.track.split("/")[0]
    if part in _OUT_OF_SCOPE and m.ours == 0:
        return "GHL 6-fret track: not decoded by design (S2a)"
    return None


# ── Vocals: a plain raw-MIDI count ──────────────────────────────────────────────

_VOCAL_TRACKS = {
    "PART VOCALS": "vocals",
    "PART HARM1": "harm1",
    "PART HARM2": "harm2",
    "PART HARM3": "harm3",
    "HARM1": "harm1",
    "HARM2": "harm2",
    "HARM3": "harm3",
}


def raw_vocal_counts(path: Path | str) -> dict[str, dict[str, int]]:
    """Per vocal part, straight from the MIDI events: pitched notes (36-84), percussion (96, 97), phrase
    markers (105, 106) and lyric events (meta `lyrics`, or unbracketed `text`)."""
    mid = mido.MidiFile(str(path), clip=True)
    out: dict[str, dict[str, int]] = {}
    for track in mid.tracks:
        name = (track.name or "").strip().upper()
        part = _VOCAL_TRACKS.get(name)
        if part is None or part in out:
            continue
        c = Counter()
        for msg in track:
            if msg.type == "note_on" and msg.velocity > 0:
                if 36 <= msg.note <= 84:
                    c["pitched"] += 1
                elif msg.note in (96, 97):
                    c["percussion"] += 1
                elif msg.note in (105, 106):
                    c["phrases"] += 1
            elif msg.type == "lyrics" or (msg.type == "text" and not msg.text.startswith("[")):
                c["lyrics"] += (
                    1  # S2c's rule: a lyric is a `lyrics` meta event or an unbracketed text event
                )
        out[part] = {k: c[k] for k in ("pitched", "percussion", "phrases", "lyrics")}
    return out


def our_vocal_counts(chart: Chart) -> dict[str, dict[str, int]]:
    """Our vocal counts in `raw_vocal_counts` terms."""
    out: dict[str, dict[str, int]] = {}
    for t in chart.tracks:
        if t.part not in ("vocals", "harm1", "harm2", "harm3"):
            continue
        out[t.part] = {
            "pitched": sum(n.pitch is not None for n in t.notes),
            "percussion": sum(n.pitch is None for n in t.notes),
            "phrases": _span_count(t, SpanKind.PHRASE),
            "lyrics": len(t.lyrics),
        }
    return out


def compare_vocals(
    ours: dict[str, dict[str, int]], theirs: dict[str, dict[str, int]]
) -> list[Mismatch]:
    """Same shape as `compare`, with `track` = "vocal:<part>"."""
    return compare(
        {f"vocal:{k}": v for k, v in ours.items()}, {f"vocal:{k}": v for k, v in theirs.items()}
    )


# ── Sampling ────────────────────────────────────────────────────────────────────


def song_alias(song_id: str) -> str:
    """Short stable id for reports, so committed files do not need titles."""
    return "S" + hashlib.sha1(song_id.encode("utf-8")).hexdigest()[:8]


def pick_sample(
    songs: list[dict], *, n: int, seed: int, require: dict[str, int] | None = None
) -> list[dict]:
    """Seeded sample of `n` songs. `require` maps a part ("keys", "rhythm", ...) to the minimum number of
    sampled songs charted for it (a song is charted for a part when `diffs_<part>` is non-empty), filled
    first; the rest is random. Order of `songs` does not matter (sorted by id before shuffling)."""
    rng = random.Random(seed)
    pool = sorted(songs, key=lambda s: s["id"])
    rng.shuffle(pool)
    chosen: list[dict] = []
    for part, minimum in (require or {}).items():
        have = sum(bool(s.get(f"diffs_{part}")) for s in chosen)
        for s in pool:
            if have >= minimum or len(chosen) >= n:
                break
            if s not in chosen and s.get(f"diffs_{part}"):
                chosen.append(s)
                have += 1
    for s in pool:
        if len(chosen) >= n:
            break
        if s not in chosen:
            chosen.append(s)
    return sorted(chosen, key=lambda s: s["id"])


# ── Driver ──────────────────────────────────────────────────────────────────────


def check_song(folder: Path, chart_format: str) -> dict[str, Any]:
    """Parse one song folder with both parsers; returns the mismatch lists and the totals compared."""
    from t2.data.chartio import parse_song_ini

    ini = parse_song_ini(folder / "song.ini")
    chart_file = folder / ("notes.mid" if chart_format == "mid" else "notes.chart")
    chart = (
        read_midi_chart(chart_file, ini)
        if chart_format == "mid"
        else read_chart_file(chart_file, ini)
    )
    mine = ours_counts(chart)
    theirs = scan_counts(chart_file, chart_format, ini)
    res: dict[str, Any] = {
        "format": chart_format,
        "tracks": sorted(k for k in mine if k != "meta"),
        "events_compared": sum(sum(v.values()) for v in mine.values()),
        "totals": {
            m: sum(v.get(m, 0) for k, v in mine.items() if k != "meta") for m in TRACK_METRICS
        },
        "meta": mine["meta"],
        "mismatches": [asdict(m) | {"explained": explain(m)} for m in compare(mine, theirs)],
        "drum_type_scan": theirs["_drum_type"],
    }
    if chart_format == "mid":
        vm = compare_vocals(our_vocal_counts(chart), raw_vocal_counts(chart_file))
        res["vocal_mismatches"] = [asdict(m) | {"explained": explain(m)} for m in vm]
        res["vocal_parts"] = sorted(our_vocal_counts(chart))
    return res


def run(
    gold_path: Path,
    index_path: Path,
    out_dir: Path,
    *,
    seed: int = 20260201,
    n: int = 20,
    extra_chart: int = 5,
    tier: int = 1,
) -> dict[str, Any]:
    """Sample `n` songs of `tier` from the gold set (plus `extra_chart` `.chart` songs from tier 2, since
    tier 1 has almost none), check each, write `s2d-crosscheck.json` to `out_dir`."""
    import pandas as pd

    index = pd.read_parquet(index_path).set_index("id")
    gold = json.loads(gold_path.read_text(encoding="utf-8"))

    def usable(s: dict) -> bool:
        return s["id"] in index.index and (Path(index.loc[s["id"], "path"]) / "song.ini").exists()

    def fmt(s: dict) -> str:
        return str(index.loc[s["id"], "chart_format"])

    t1 = [s for s in gold if s["tier"] == tier and usable(s)]
    charts = [s for s in t1 if fmt(s) == "chart"]
    mids = [s for s in t1 if fmt(s) == "mid"]
    sample = charts + pick_sample(
        mids, n=n - len(charts), seed=seed, require={"keys": 6, "rhythm": 1, "vocals": 10}
    )
    extra = pick_sample(
        [s for s in gold if s["tier"] == 2 and usable(s) and fmt(s) == "chart"],
        n=extra_chart,
        seed=seed,
    )
    report: dict[str, Any] = {"seed": seed, "songs": {}}
    for group, songs in (("tier1", sample), ("tier2_chart_extra", extra)):
        for s in songs:
            folder = Path(index.loc[s["id"], "path"])
            alias = song_alias(s["id"])
            try:
                r = check_song(folder, fmt(s))
            except Exception as e:  # noqa: BLE001 - one bad song must not stop the run; the report carries the error
                r = {"format": fmt(s), "error": f"{type(e).__name__}: {e}"[:300]}
            r["group"] = group
            r["tier"] = int(s["tier"])
            report["songs"][alias] = r
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "s2d-crosscheck.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    # id -> alias map stays out of the repo, next to the report
    (out_dir / "s2d-aliases.json").write_text(
        json.dumps({song_alias(s["id"]): s["id"] for s in [*sample, *extra]}, indent=1),
        encoding="utf-8",
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gold", type=Path, default=Path(r"F:\transcriber-2\style\gold-set.json"))
    ap.add_argument(
        "--index", type=Path, default=Path(r"F:\transcriber-2\datasets\ch-index.parquet")
    )
    ap.add_argument("--out", type=Path, default=Path(r"F:\transcriber-2\style"))
    ap.add_argument("--seed", type=int, default=20260201)
    ap.add_argument("-n", type=int, default=20)
    a = ap.parse_args()
    rep = run(a.gold, a.index, a.out, seed=a.seed, n=a.n)
    for alias, r in rep["songs"].items():
        bad = len(r.get("mismatches", [])) + len(r.get("vocal_mismatches", []))
        print(
            alias,
            r["group"],
            r["format"],
            "ERROR " + r["error"] if "error" in r else f"{bad} mismatches",
        )


if __name__ == "__main__":
    main()
