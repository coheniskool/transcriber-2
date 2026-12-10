"""Read-only parsing of Clone Hero song folders: song.ini, notes.chart, notes.mid.

Why: T4b needs per-song facts (instruments, difficulties, note onset times,
stem files) from ~8,000 library folders without ever writing to them.
Section and note-number conventions follow the GuitarGame_ChartFormats docs as
used in backstagehero-library-hygiene/library_chart_parser.py (own code, MIT
context); the MIDI track names are the standard Rock Band / Clone Hero ones.
"""

from __future__ import annotations

import bisect
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import mido

DIFFS = ("E", "M", "H", "X")  # Easy, Medium, Hard, Expert
_DIFF_NAME = {"Easy": "E", "Medium": "M", "Hard": "H", "Expert": "X"}

# .chart section suffix -> instrument name
_CHART_SUFFIX = {
    "Single": "guitar",
    "DoubleGuitar": "guitar_coop",
    "DoubleBass": "bass",
    "DoubleRhythm": "rhythm",
    "Drums": "drums",
    "Keyboard": "keys",
    "GHLGuitar": "ghl_guitar",
    "GHLBass": "ghl_bass",
}

# MIDI track name -> instrument name
_MIDI_TRACK = {
    "PART GUITAR": "guitar",
    "T1 GEMS": "guitar",
    "PART GUITAR COOP": "guitar_coop",
    "PART BASS": "bass",
    "PART RHYTHM": "rhythm",
    "PART DRUMS": "drums",
    "PART KEYS": "keys",
    "PART VOCALS": "vocals",
    "PART GUITARGHL": "ghl_guitar",
    "PART BASSGHL": "ghl_bass",
    "PART REAL_GUITAR": "pro_guitar",
    "PART REAL_BASS": "pro_bass",
    "PART REAL_KEYS_X": "pro_keys",
    "PART REAL_KEYS_H": "pro_keys",
    "PART REAL_KEYS_M": "pro_keys",
    "PART REAL_KEYS_E": "pro_keys",
}
# base note of each difficulty on the 5-lane / drum MIDI tracks
_MIDI_DIFF_BASE = {60: "E", 72: "M", 84: "H", 96: "X"}
# note-number ranges (inclusive) that are gem lanes: base..base+4 (+ base-1 open on ghl/drums kick)
_GEM_RANGE = 5

STEM_NAMES = ("drums", "guitar", "bass", "vocals", "keys", "rhythm")
AUDIO_EXT = (".ogg", ".opus", ".mp3", ".wav", ".flac")
# stem file stem -> canonical stem key (longest prefix handled in stem_key())
_STEM_PREFIX = ("drums", "guitar", "bass", "vocals", "keys", "rhythm", "song", "crowd", "preview")

_TAG_RE = re.compile(r"<[^>]*>")


def strip_tags(s: str) -> str:
    """Remove ``<color=...>`` style tags and surrounding whitespace."""
    return _TAG_RE.sub("", s).strip()


def clean_credit(s: str) -> str:
    """Lowercase, tag-free, whitespace-collapsed charter/icon value."""
    return re.sub(r"\s+", " ", strip_tags(s)).lower().strip()


def read_text(path: Path) -> str:
    """Read a text file as utf-8 (BOM tolerant), falling back to cp1252."""
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else ("utf-8-sig",):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("cp1252", errors="replace")


def parse_song_ini(path: Path) -> dict[str, str]:
    """Return lowercase-key -> raw value for the ``[song]`` section (first wins)."""
    out: dict[str, str] = {}
    try:
        text = read_text(path)
    except OSError:
        return out
    in_song = False
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith((";", "#")):
            continue
        if s.startswith("["):
            in_song = s.lower().startswith("[song]")
            continue
        if in_song and "=" in s:
            k, _, v = s.partition("=")
            out.setdefault(k.strip().lower(), v.strip())
    return out


def stem_key(filename: str) -> str | None:
    """Map ``drums_1.ogg`` -> ``drums``; None when the file is not audio or unknown."""
    p = Path(filename)
    if p.suffix.lower() not in AUDIO_EXT:
        return None
    base = p.stem.lower()
    for name in _STEM_PREFIX:
        if base == name or re.fullmatch(name + r"[_\-]?\d+", base):
            return name
    return None


def find_stems(folder: Path) -> dict[str, list[str]]:
    """Return canonical stem key -> sorted audio filenames present in the folder."""
    stems: dict[str, list[str]] = {}
    try:
        names = sorted(e.name for e in folder.iterdir() if e.is_file())
    except OSError:
        return stems
    for n in names:
        k = stem_key(n)
        if k:
            stems.setdefault(k, []).append(n)
    return stems


@dataclass
class ParsedChart:
    """Result of parsing a notes.mid / notes.chart."""

    fmt: str  # "mid" or "chart"
    song_name: str = ""  # name embedded in the chart file (may be empty)
    # instrument -> difficulty letters present ("EMHX" order)
    diffs: dict[str, str] = field(default_factory=dict)
    # instrument -> sorted unique onset times (s) at the highest present difficulty
    onsets: dict[str, list[float]] = field(default_factory=dict)
    # instrument -> note count at the highest present difficulty
    counts: dict[str, int] = field(default_factory=dict)
    end_s: float = 0.0
    error: str = ""


def _diff_str(present: set[str]) -> str:
    return "".join(d for d in DIFFS if d in present)


class _TempoMap:
    """Tick -> seconds with piecewise constant tempo."""

    def __init__(self, ppq: int, tempos: list[tuple[int, float]]):
        # tempos: (tick, seconds_per_quarter); ensure a tick-0 entry
        tempos = sorted(tempos)
        if not tempos or tempos[0][0] != 0:
            tempos.insert(0, (0, 0.5))
        self.ticks = [t for t, _ in tempos]
        self.secs = []
        self.spq = [s for _, s in tempos]
        acc = 0.0
        for i, (t, s) in enumerate(tempos):
            if i:
                pt, ps = tempos[i - 1]
                acc += (t - pt) / ppq * ps
            self.secs.append(acc)
        self.ppq = ppq

    def at(self, tick: int) -> float:
        i = bisect.bisect_right(self.ticks, tick) - 1
        return self.secs[i] + (tick - self.ticks[i]) / self.ppq * self.spq[i]


def parse_midi(path: Path) -> ParsedChart:
    """Parse a Rock Band / Clone Hero ``notes.mid`` (note-on onsets per difficulty)."""
    pc = ParsedChart(fmt="mid")
    try:
        mf = mido.MidiFile(str(path), clip=True)
    except Exception as e:  # noqa: BLE001 - corrupt files are data, not crashes
        pc.error = f"midi: {type(e).__name__}: {e}"[:200]
        return pc
    ppq = mf.ticks_per_beat or 480
    tempos, tracks_info = _midi_tracks(mf)
    tm = _TempoMap(ppq, tempos)
    if tracks_info:
        pc.song_name = tracks_info[0][0]
    end_tick = 0
    for name, notes, last in tracks_info:
        end_tick = max(end_tick, last)
        inst = _MIDI_TRACK.get(name.upper())
        if inst is None or not notes:
            continue
        if inst == "vocals":
            ticks = sorted({t for t, n in notes if 36 <= n <= 84})
            if ticks:
                pc.diffs[inst] = "X"
                _set_onsets(pc, inst, ticks, tm)
            continue
        if inst.startswith("pro_"):
            pc.diffs[inst] = pc.diffs.get(inst, "") or "X"
            continue
        by_diff = _ticks_by_diff(inst, notes)
        if not by_diff:
            continue
        pc.diffs[inst] = _diff_str(set(by_diff))
        top = [d for d in DIFFS if d in by_diff][-1]
        _set_onsets(pc, inst, sorted(by_diff[top]), tm)
    pc.end_s = round(tm.at(end_tick), 3)
    # a generic first-track name is not a song name
    if pc.song_name.upper() in _MIDI_TRACK or pc.song_name.lower() in _GENERIC_NAMES:
        pc.song_name = ""
    return pc


def _midi_tracks(mf: mido.MidiFile) -> tuple[list[tuple[int, float]], list[tuple]]:
    """Tempo changes, and (name, note-on (tick, note) list, last tick) per track."""
    tempos: list[tuple[int, float]] = []
    tracks_info = []
    for tr in mf.tracks:
        tick = 0
        name = ""
        notes: list[tuple[int, int]] = []
        for msg in tr:
            tick += msg.time
            if msg.type == "set_tempo":
                tempos.append((tick, msg.tempo / 1e6))
            elif msg.type == "track_name" and not name:
                name = msg.name.strip()
            elif msg.type == "note_on" and msg.velocity > 0:
                notes.append((tick, msg.note))
        tracks_info.append((name, notes, tick))
    return tempos, tracks_info


def _ticks_by_diff(inst: str, notes: list[tuple[int, int]]) -> dict[str, set[int]]:
    low_extra = 1 if inst in ("drums", "ghl_guitar", "ghl_bass") else 0
    high_extra = 1 if inst.startswith("ghl") else 0
    by_diff: dict[str, set[int]] = {}
    for t, n in notes:
        for base, d in _MIDI_DIFF_BASE.items():
            if base - low_extra <= n < base + _GEM_RANGE + high_extra:
                by_diff.setdefault(d, set()).add(t)
                break
    return by_diff


def _set_onsets(pc: ParsedChart, inst: str, ticks: list[int], tm: _TempoMap) -> None:
    pc.onsets[inst] = [round(tm.at(t), 4) for t in ticks]
    pc.counts[inst] = len(ticks)


_GENERIC_NAMES = {"", "notes", "tempo", "tempo map", "midi", "untitled", "track 0", "conductor"}

_SECTION_RE = re.compile(r"^\[(.+?)\]\s*$")
_EVENT_RE = re.compile(r"^\s*(\d+)\s*=\s*(\w+)\s*(.*?)\s*$")


def parse_chart(path: Path) -> ParsedChart:
    """Parse a ``notes.chart`` (text format)."""
    pc = ParsedChart(fmt="chart")
    try:
        text = read_text(path)
    except OSError as e:
        pc.error = f"chart: {e}"[:200]
        return pc
    resolution, bpms, note_ticks, last_tick = _scan_chart_text(text, pc)
    tempos = [(t, 60.0 / b) for t, b in bpms if b > 0] or [(0, 0.5)]
    tm = _TempoMap(resolution, tempos)
    insts = {i for i, _ in note_ticks}
    for inst in sorted(insts):
        present = {d for i, d in note_ticks if i == inst}
        pc.diffs[inst] = _diff_str(present)
        top = [d for d in DIFFS if d in present][-1]
        _set_onsets(pc, inst, sorted(note_ticks[(inst, top)]), tm)
    pc.end_s = round(tm.at(last_tick), 3)
    return pc


def _scan_chart_text(text: str, pc: ParsedChart) -> tuple[int, list, dict, int]:
    """(resolution, (tick, bpm) changes, note ticks per (instrument, difficulty), last tick);
    the song name goes onto `pc`."""
    resolution = 192
    bpms: list[tuple[int, float]] = []
    section = ""
    note_ticks: dict[tuple[str, str], set[int]] = {}
    last_tick = 0
    for line in text.splitlines():
        m = _SECTION_RE.match(line.strip())
        if m:
            section = m.group(1)
            continue
        if section in ("{", "}") or line.strip() in ("{", "}"):
            continue
        if section == "Song":
            resolution = _song_line(line, pc, resolution)
            continue
        em = _EVENT_RE.match(line)
        if not em:
            continue
        tick = int(em.group(1))
        kind = em.group(2)
        rest = em.group(3).split()
        last_tick = max(last_tick, tick)
        if section == "SyncTrack":
            if kind == "B" and rest and rest[0].isdigit():
                bpms.append((tick, int(rest[0]) / 1000.0))
            continue
        if kind != "N" or not rest:
            continue
        key = _gem_key(section, rest[0])
        if key is not None:
            note_ticks.setdefault(key, set()).add(tick)
    return resolution, bpms, note_ticks, last_tick


def _song_line(line: str, pc: ParsedChart, resolution: int) -> int:
    """One `[Song]` line; returns the (possibly updated) resolution."""
    k, _, v = line.partition("=")
    k = k.strip().lower()
    v = v.strip().strip('"')
    if k == "resolution" and v.isdigit():
        return int(v)
    if k == "name" and not pc.song_name:
        pc.song_name = strip_tags(v)
    return resolution


def _gem_key(section: str, lane_text: str) -> tuple[str, str] | None:
    """(instrument, difficulty) when `lane_text` is a gem lane of that section's instrument."""
    name = next((n for n in _DIFF_NAME if section.startswith(n)), None)
    if name is None:
        return None
    inst = _CHART_SUFFIX.get(section[len(name) :])
    if inst is None:
        return None
    try:
        lane = int(lane_text)
    except ValueError:
        return None
    if inst == "drums":
        lanes = (0, 1, 2, 3, 4, 5, 32)
    elif inst.startswith("ghl"):
        lanes = (0, 1, 2, 3, 4, 8)
    else:
        lanes = (0, 1, 2, 3, 4, 7)
    return (inst, _DIFF_NAME[name]) if lane in lanes else None


def parse_chart_file(folder: Path) -> ParsedChart | None:
    """Parse the folder's notes.mid (preferred) or notes.chart; None if neither exists."""
    mid = folder / "notes.mid"
    chart = folder / "notes.chart"
    if mid.is_file():
        return parse_midi(mid)
    if chart.is_file():
        return parse_chart(chart)
    return None


def norm_text(s: str) -> str:
    """Fold to ascii lowercase alphanumerics (accents, curly quotes and tags removed)."""
    s = re.sub("['‘’`´]", "", strip_tags(s))  # apostrophes vanish, not split
    s = unicodedata.normalize("NFKD", s)
    s = s.encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


_PAREN_RE = re.compile(r"[\(\[\{][^\)\]\}]*[\)\]\}]")
_FEAT_RE = re.compile(r"\b(feat|ft|featuring)\b.*$")


def norm_title(title: str) -> str:
    """Normalised title for grouping versions: drop (parentheticals), [dupN], feat. credits."""
    t = _PAREN_RE.sub(" ", strip_tags(title))
    t = norm_text(t)
    t = _FEAT_RE.sub("", t).strip()
    return t


_ARTIST_SPLIT = re.compile(
    r"\s*(?:,|;|/|&|\+|\bfeat\.?\b|\bft\.?\b|\bfeaturing\b|\band\b|\bwith\b|\bvs\.?\b|\bx\b)\s*"
)
_NO_SPLIT = {"various artists", "various", "unknown", "unknown artist", "soundtrack", "va"}


def norm_artist(artist: str) -> str:
    """Normalised full artist string ("the" prefix dropped)."""
    a = norm_text(_PAREN_RE.sub(" ", strip_tags(artist)))
    return re.sub(r"^the ", "", a)


def artist_parts(artist: str) -> list[str]:
    """Individual artist names in a credit string, used to link collaborations."""
    full = norm_artist(artist)
    if not full or full in _NO_SPLIT:
        return [full] if full else []
    raw = _PAREN_RE.sub(" ", strip_tags(artist)).lower()
    raw = unicodedata.normalize("NFKD", raw).encode("ascii", "ignore").decode()
    parts = [
        re.sub(r"^the ", "", re.sub(r"[^a-z0-9]+", " ", p).strip())
        for p in _ARTIST_SPLIT.split(raw)
    ]
    parts = [p for p in parts if p]
    return sorted({full, *parts}) if len(parts) > 1 else [full]


_PLACEHOLDER_NAMES = {
    "tempo track", "tempo map", "tempomap", "notes", "midi export", "midiexport", "untitled",
    "conductor", "song", "track 0", "midi", "asdf", "test", "new song", "temp", "tempo",
}  # fmt: skip


def names_disagree(ini_title: str, embedded: str) -> bool:
    """True when a chart's embedded song name clearly differs from song.ini's name.

    Placeholder names ("TEMPO TRACK", "notes", ...) and very short ones carry no
    information and never count as a disagreement. Spaces are ignored so
    "cheeseburgerinparadise" matches "Cheeseburger in Paradise".
    """
    import difflib

    a, b = norm_title(ini_title), norm_title(embedded)
    if not a or not b or b in _PLACEHOLDER_NAMES or len(b.replace(" ", "")) < 5:
        return False
    a2, b2 = a.replace(" ", ""), b.replace(" ", "")
    if a2 in b2 or b2 in a2:
        return False
    ta, tb = set(a.split()), set(b.split())
    if len(ta & tb) / max(1, len(ta | tb)) >= 0.5:
        return False
    return difflib.SequenceMatcher(None, a2, b2).ratio() < 0.6


# Rock Band 3 pro keys: playable pitches are MIDI 48 (C3) to 72 (C5). Lower notes are range-shift
# markers and higher ones are overdrive/solo/trill/glissando phrases, so they are not notes.
PRO_KEYS_PITCHES = range(48, 73)


def pro_keys_notes(path: Path, difficulty: str = "X") -> list[tuple[float, float, int]]:
    """(start s, end s, MIDI pitch) of a ``notes.mid`` pro keys part (``PART REAL_KEYS_<d>``).

    Why: the CH library's pro keys charts are the only real-recording piano/keys note truth (T6).
    Each note-on is paired with the next note-off (or velocity-0 note-on) of the same pitch; a
    note left open at the end of the track ends at the track's last tick. Times use the file's
    tempo map; the song.ini delay is not applied (T6 searches a global offset instead).
    """
    mf = mido.MidiFile(str(path), clip=True)
    ppq = mf.ticks_per_beat or 480
    tempos: list[tuple[int, float]] = []
    wanted = f"PART REAL_KEYS_{difficulty}"
    raw: list[tuple[int, int, int]] = []  # (start tick, end tick, pitch)
    for tr in mf.tracks:
        tick = 0
        name = ""
        open_: dict[int, int] = {}
        notes: list[tuple[int, int, int]] = []
        for msg in tr:
            tick += msg.time
            if msg.type == "set_tempo":
                tempos.append((tick, msg.tempo / 1e6))
            elif msg.type == "track_name" and not name:
                name = msg.name.strip().upper()
            elif msg.type in ("note_on", "note_off") and msg.note in PRO_KEYS_PITCHES:
                if msg.type == "note_on" and msg.velocity > 0:
                    if msg.note in open_:  # re-struck without a release: close the old one
                        notes.append((open_.pop(msg.note), tick, msg.note))
                    open_[msg.note] = tick
                elif msg.note in open_:
                    notes.append((open_.pop(msg.note), tick, msg.note))
        if name == wanted:
            notes += [(t0, tick, p) for p, t0 in open_.items()]
            raw = notes
    tm = _TempoMap(ppq, tempos)
    out = [(tm.at(a), tm.at(b), p) for a, b, p in raw]
    return sorted(out)
