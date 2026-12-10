"""Pins what the chart readers and a few core functions return, so splitting them cannot change it.

The inputs touch every note number and marker branch of both chart formats. The golden file records
current behaviour, not correct behaviour: after an intended change, regenerate it with
`T2_UPDATE_GOLDEN=1 pytest tests/unit/test_characterization.py` and read the diff.
"""

import dataclasses
import json
import os
from pathlib import Path

import mido
import numpy as np
import pytest

from t2.charts.chart_reader import read_chart_file
from t2.charts.midi_meta import read_midi_meta
from t2.charts.midi_notes import read_midi_chart
from t2.charts.notes import read_notes
from t2.data.chartio import parse_chart, parse_midi
from t2.gate.events import read_events
from t2.gate.hygiene import check_hygiene
from t2.overrides.follow.dtw import Warp
from t2.overrides.follow.events import AudioEvent, TabEvent
from t2.overrides.follow.match import Match
from t2.overrides.follow.metrics import part_metrics
from t2.overrides.follow.settings import FollowSettings
from t2.schema.events import DrumHit, Note, Track
from t2.tempo.scale import ScaleRange, ScaleReport, regrid_chart

GOLDEN = Path(__file__).parents[1] / "fixtures" / "characterization.json"


def plain(v):
    """Any result as stable JSON types (floats rounded, sets sorted, tuple keys joined)."""
    if dataclasses.is_dataclass(v):
        return {f.name: plain(getattr(v, f.name)) for f in dataclasses.fields(v)}
    if isinstance(v, dict):
        return {"/".join(k) if isinstance(k, tuple) else str(k): plain(x) for k, x in v.items()}
    if isinstance(v, list | tuple):
        return [plain(x) for x in v]
    if isinstance(v, set | frozenset):
        return sorted(plain(x) for x in v)
    if isinstance(v, np.ndarray):
        return plain(v.tolist())
    if isinstance(v, float):
        return round(float(v), 9)
    if isinstance(v, np.generic):
        return plain(v.item())
    return v


def chart_text() -> str:
    def block(name, lines):
        return f"[{name}]\n{{\n" + "\n".join(f"  {ln}" for ln in lines) + "\n}\n"

    frets = [
        "0 = N 0 0", "96 = N 1 0", "96 = N 5 0", "192 = N 1 0", "240 = N 2 10",
        "240 = N 6 0", "384 = N 0 0", "384 = N 2 0", "480 = N 7 96", "576 = N 8 0",
        "600 = N 5 0", "672 = N 9 4", "700 = N x y", "768 = S 2 192", "768 = S 0 10",
        "768 = S 1 10", "800 = S 64 10", "810 = S 99 3", "820 = S bad", "830 = E solo",
        "900 = E soloend", "910 = E soloend", "920 = E solo", "930 = E lighting",
        "garbage line",
    ]  # fmt: skip
    drums = [
        "0 = N 0 0", "0 = N 32 0", "0 = N 2 0", "0 = N 66 0", "96 = N 1 0", "96 = N 34 0",
        "96 = N 40 0", "192 = N 3 0", "192 = N 67 0", "192 = N 68 0", "288 = N 4 0",
        "288 = N 38 0", "384 = N 5 0", "384 = N 99 2", "480 = E [mix 3 drums0d]",
        "480 = N 1 0", "480 = N 2 0", "500 = E mix_3_drums0dnoflip", "576 = N 1 0",
        "600 = E [mix 3 drums0]", "672 = N 2 0", "768 = S 64 96", "900 = S 65 48",
        "960 = S 66 48", "1100 = S 64 96", "1200 = N 1 0", "1200 = N 2 0", "1200 = N 3 0",
    ]  # fmt: skip
    return (
        block("Song", ['Name = "<b>Pin</b>"', "Resolution = 192", "Offset = 0.5", 'Genre = "x"'])
        + block("SyncTrack", ["0 = TS 4", "0 = B 120000", "384 = B 90000", "768 = TS 6 3"])
        + block(
            "Events",
            ['0 = E "section Intro"', '384 = E "[prc_a]"', '1000 = E "coda"', "1 = H 2"],
        )
        + block("ExpertSingle", frets)
        + block("EasyDoubleBass", ["0 = N 0 0", "96 = N 1 0"])
        + block("ExpertGHLGuitar", ["0 = N 8 0"])
        + block("ExpertDrums", drums)
        + block("EasyDrums", ["0 = N 0 0"])
        + block("HardKeyboard", ["bad"])
    )


def midi_file(path: Path, *, sp_116: bool, ini_markers: bool) -> None:
    mid = mido.MidiFile(ticks_per_beat=480)

    def track(name, events):
        tr = mid.add_track()
        msgs = [(0, mido.MetaMessage("track_name", name=name))] if name else []
        msgs += events
        last = 0
        for tick, msg in sorted(msgs, key=lambda m: m[0]):
            tr.append(msg.copy(time=tick - last))
            last = tick

    def note(n, start, end, vel=100):
        return [
            (start, mido.Message("note_on", note=n, velocity=vel)),
            (end, mido.Message("note_off", note=n, velocity=0)),
        ]

    def text(tick, t, kind="text"):
        return (tick, mido.MetaMessage(kind, text=t))

    def sysex(tick, diff, kind, on):
        return (tick, mido.Message("sysex", data=(0x50, 0x53, 0, 0, diff, kind, on)))

    track(
        "Pin Song",
        [
            (0, mido.MetaMessage("set_tempo", tempo=500000)),
            (960, mido.MetaMessage("set_tempo", tempo=666666)),
            (0, mido.MetaMessage("time_signature", numerator=4, denominator=4)),
            text(10, "tempo text"),
        ],
    )
    track(
        "EVENTS",
        [text(0, "[section Intro]"), text(960, "[prc_b]"), text(4000, "[coda]"), text(5, "[x]")],
    )
    guitar = [text(0, "[ENHANCED_OPENS]"), text(0, "PART GUITAR"), text(50, "[play]")]
    for base in (60, 72, 84, 96):
        guitar += note(base, 0, 100) + note(base + 1, 120, 130) + note(base - 1, 240, 600)
    guitar += note(97, 600, 610) + note(98, 600, 900) + note(97, 700, 710)
    guitar += note(101, 700, 710) + note(97, 800, 810) + note(102, 800, 810)
    guitar += note(104, 960, 1000) + note(97, 960, 970) + note(98, 1100, 1110)
    guitar += note(45, 0, 10) + note(103, 0, 500) + note(103, 600, 900) + note(105, 0, 100)
    guitar += note(106, 100, 200) + note(120, 4000, 4100) + note(126, 0, 100, 25)
    guitar += note(127, 100, 200, 45) + note(110, 0, 10)
    guitar += [sysex(1200, 127 if sp_116 else 3, 1, 1), sysex(1300, 127 if sp_116 else 3, 1, 0)]
    guitar += note(98, 1200, 1250) + note(99, 1200, 1290)
    guitar += [sysex(1400, 3, 4, 1), sysex(1500, 3, 4, 0), sysex(1600, 3, 4, 1)]
    guitar += note(100, 1400, 1450) + [(1700, mido.Message("sysex", data=(1, 2, 3)))]
    guitar += [(1800, mido.Message("note_on", note=96, velocity=90))]
    if sp_116:
        guitar += note(116, 0, 400)
    track("PART GUITAR", guitar)
    track("PART GUITAR", note(96, 0, 10))
    track("PART BASS", [text(0, "[idle]")])
    track("PART KEYS", note(40, 0, 10))
    drums = [text(0, "[ENABLE_CHART_DYNAMICS]"), text(0, "[mix 3 drums0d]"), text(0, "[idle]")]
    drums += [text(500, "[mix 3 drums0dnoflip]"), text(900, "[mix 3 drums0]")]
    drums += [text(10, "[mix 0 drums0d]"), text(10, "[mix 1 drums0d]")]
    for base in (60, 72, 96):
        drums += note(base - 1, 0, 10) + note(base, 0, 10) + note(base + 1, 240, 250, 127)
    for n, tick, vel in ((98, 480, 1), (97, 600, 100), (99, 960, 127), (100, 1200, 90),
                         (101, 1300, 90), (98, 1440, 90), (97, 1440, 90), (99, 1440, 90),
                         (102, 1500, 90)):  # fmt: skip
        drums += note(n, tick, tick + 10, vel)
    drums += note(109, 600, 700) + note(116, 0, 500) + note(103, 0, 500) + note(40, 0, 10)
    drums += note(120, 960, 1100) + note(120, 4100, 4200) + note(126, 0, 100, 25)
    drums += note(127, 100, 200, 45) + note(105, 0, 100) + note(124, 0, 10)
    if ini_markers:
        drums += note(110, 950, 1000) + note(111, 950, 1000) + note(112, 1200, 1200)
    track("PART DRUMS", drums)
    vocals = [text(0, "la+", "lyrics"), text(240, "hey#"), text(480, "yo^"), text(0, "[lighting]")]
    vocals += [(5, mido.MetaMessage("marker", text="mk")), text(2000, "orphan", "lyrics")]
    vocals += note(60, 0, 200) + note(62, 240, 400) + note(96, 480, 490) + note(105, 0, 900)
    vocals += note(106, 900, 950) + note(116, 0, 900) + note(20, 0, 10) + note(60, 100, 300)
    vocals += [(1000, mido.Message("note_on", note=64, velocity=80))]
    vocals += [(1100, mido.Message("note_on", note=65, velocity=80))]
    vocals += [(1200, mido.Message("note_on", note=65, velocity=0))]
    track("PART VOCALS", vocals)
    track("HARM2", note(50, 0, 10))
    track("PART GUITARGHL", note(96, 0, 10))
    track("PART REAL_KEYS_X", note(60, 0, 10))
    mid.save(path)


INIS = [
    {},
    {"hopo_frequency": "100", "sustain_cutoff_threshold": "20", "multiplier_note": "103"},
    {"eighthnote_hopo": "1", "sustain_cutoff_threshold": "-1", "pro_drums": "True"},
    {"five_lane_drums": "1", "star_power_note": "116"},
]


def reader_results(tmp: Path) -> dict:
    out = {}
    chart = tmp / "chart" / "notes.chart"
    chart.parent.mkdir()
    chart.write_text(chart_text(), encoding="utf-8")
    mids = {}
    for name, sp, markers in (("mid", True, True), ("mid_legacy", False, False)):
        mids[name] = tmp / name / "notes.mid"
        mids[name].parent.mkdir()
        midi_file(mids[name], sp_116=sp, ini_markers=markers)
    for i, ini in enumerate(INIS):
        out[f"chart.full.{i}"] = read_chart_file(chart, ini)
        for name, path in mids.items():
            out[f"{name}.full.{i}"] = read_midi_chart(path, ini)
    out["chart.notes"] = read_notes(chart)
    out["chart.index"] = parse_chart(chart)
    for name, path in mids.items():
        out[f"{name}.meta"] = read_midi_meta(path)
        out[f"{name}.notes"] = read_notes(path)
        out[f"{name}.index"] = parse_midi(path)
    thresholds = {"three_hand_max": 0, "autogen_grid_share": 0.5, "autogen_pattern": 0.0}
    for name, path in (("chart", chart), *mids.items()):
        for inst in ("drums", "guitar"):
            ev, info = read_events(path.parent, inst)
            out[f"{name}.hygiene.{inst}"] = check_hygiene(
                ev, info, None, thresholds, charters={""}
            )
    base = read_midi_chart(mids["mid"], {})
    for name, kw in (
        ("x2", {"factor": 2.0}),
        ("half", {"factor": 0.5}),
        ("ranges", {"ranges": [ScaleRange(0.5, 1.5, 2.0), ScaleRange(2.0, None, 0.5)]}),
    ):
        report = ScaleReport()
        out[f"regrid.{name}"] = [regrid_chart(base, report=report, **kw), report]
    return out


def metric_results() -> dict:
    settings = FollowSettings()
    out = {}
    for k, part in enumerate(("drums", "guitar", "bass", "guitar")):
        rng = np.random.default_rng(k)
        times = np.sort(rng.uniform(0, 60, 40))
        tab = [
            TabEvent(i, float(t), float(t) + 0.2, lanes=(int(rng.integers(0, 3)),), cymbal=(None,),
                     pitches=(int(rng.integers(40, 43)),), section=int(t // 20))
            for i, t in enumerate(times)
        ]  # fmt: skip
        audio = [AudioEvent(i, float(t) * 1.01 + 0.5, "onset") for i, t in enumerate(times)]
        matches = [
            Match(i, None, a.time_s, None, 0.0)
            if i % 7 == 3
            else Match(i, i, a.time_s + 0.01, a.time_s, 1.0)
            for i, a in enumerate(audio)
        ]
        source = Track(part=part)
        for i, a in enumerate(audio):
            if part == "drums":
                source.hits.append(DrumHit(time=a.time_s, lane=tab[i].lanes[0]))
            else:
                pitch = tab[i].pitches[0] if i % 3 else 41
                source.notes.append(Note(onset=a.time_s, offset=a.time_s + 0.1, pitch=pitch))
        warp = Warp(np.linspace(0, 60, 30), np.linspace(0.5, 61.1, 30), 0)
        out[f"metrics.{k}"] = part_metrics(
            tab, audio, matches, rng.random((12, 4000)), part, settings,
            detector=source if k != 3 else None, reference=source if k >= 2 else None,
            sections=[(0.0, 30.0, "a"), (30.0, 60.0, "b")] if k % 2 else None,
            warp=warp if k != 2 else None,
        )  # fmt: skip
    return out


@pytest.fixture(scope="module")
def results(tmp_path_factory) -> dict:
    got = {**reader_results(tmp_path_factory.mktemp("pin")), **metric_results()}
    got = json.loads(json.dumps({k: plain(v) for k, v in got.items()}))
    for key, value in got.items():  # tmp paths differ per run
        if ".hygiene." in key:
            value["values"].pop("scan_error", None)
    if os.environ.get("T2_UPDATE_GOLDEN"):
        lines = ",\n".join(
            f"{json.dumps(k)}: {json.dumps(got[k], separators=(',', ':'))}" for k in sorted(got)
        )
        GOLDEN.write_text("{\n" + lines + "\n}\n", encoding="utf-8", newline="\n")
    return got


def test_same_cases(results):
    assert sorted(results) == sorted(json.loads(GOLDEN.read_text(encoding="utf-8")))


_KEYS = sorted(json.loads(GOLDEN.read_text(encoding="utf-8"))) if GOLDEN.is_file() else []


@pytest.mark.parametrize("key", _KEYS)
def test_unchanged(results, key):
    assert results[key] == json.loads(GOLDEN.read_text(encoding="utf-8"))[key]
