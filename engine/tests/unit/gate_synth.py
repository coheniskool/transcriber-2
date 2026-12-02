"""Synthetic chart folders for the gate tests: a drum chart with a matching drum stem.

The groove is irregular on purpose (a seeded ghost-kick pattern per bar), so the aligner sees no beat alias.
Kick = 60 Hz thump, snare = mid noise, hi-hat = short high noise, crash = long high noise, tom = 140 Hz tone.
Bars 11 to 16 are empty in the chart and silent in the audio (a 12 s stretch, for the silent-block mutation).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

SR = 22050
BPM = 120.0
BEAT = 60.0 / BPM
RES = 192
BARS = 50
EMPTY_BARS = range(10, 16)  # zero-based: bars 11 to 16


def _env(n, tau):
    return np.exp(-np.arange(n) / SR / tau)


def _hit(kind: str, rng) -> np.ndarray:
    n = int(0.35 * SR)
    t = np.arange(n) / SR
    if kind == "kick":
        return 1.2 * np.sin(2 * np.pi * 60 * t) * _env(n, 0.08)
    if kind == "snare":
        x = rng.standard_normal(n)
        from scipy.signal import butter, lfilter

        b, a = butter(2, [900 / (SR / 2), 5000 / (SR / 2)], "band")
        return 0.9 * lfilter(b, a, x) * _env(n, 0.06)
    if kind == "hat":
        from scipy.signal import butter, lfilter

        b, a = butter(2, 7000 / (SR / 2), "high")
        return 1.0 * lfilter(b, a, rng.standard_normal(n)) * _env(n, 0.10)
    if kind == "crash":
        from scipy.signal import butter, lfilter

        b, a = butter(2, 6000 / (SR / 2), "high")
        return 0.7 * lfilter(b, a, rng.standard_normal(n)) * _env(n, 0.5)[:n]
    if kind == "tom":
        return 0.9 * np.sin(2 * np.pi * 140 * t) * _env(n, 0.12)
    raise ValueError(kind)


def make_song(folder: Path, seed: int = 3, *, pro: bool = True, resolution: int = RES) -> dict:
    """Write notes.chart, song.ini and drums.wav into `folder`; return the beat positions of each hit kind."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    events: list[tuple[float, int, bool]] = []  # (beat, lane, cymbal)
    for bar in range(BARS):
        if bar in EMPTY_BARS:
            continue
        b0 = bar * 4
        fill = bar % 4 == 3
        for i in range(6 if fill else 8):
            events.append((b0 + i * 0.5, 2, True))  # hi-hat, yellow cymbal
        events.append((b0, 0, False))
        events.append((b0 + 2, 0, False))
        for q in rng.choice([0.5, 1.5, 2.5, 3.5, 1.25, 3.25, 2.75], size=2, replace=False):
            events.append((b0 + float(q), 0, False))
        events.append((b0 + 1, 1, False))
        events.append((b0 + 3, 1, False))
        if not fill:  # a different ghost pattern in every bar, so no window is a beat alias
            used = {round(e[0] - b0, 3) for e in events if e[0] >= b0}
            for q in rng.choice(np.arange(0.25, 4.0, 0.25), size=5, replace=False):
                if round(float(q), 3) not in used:
                    events.append((b0 + float(q), int(rng.choice([0, 1])), False))
                    used.add(round(float(q), 3))
        if bar % 4 == 0:
            events.append((b0, 4, True))  # crash
        if fill:
            for q in (3.25, 3.5, 3.625, 3.75):  # tom fill on blue (a tom: no cymbal marker)
                events.append((b0 + q, 3, False))
    events.sort()
    lines = ["[Song]", "{", f"  Resolution = {resolution}", "}", "[SyncTrack]", "{",
             "  0 = TS 4", f"  0 = B {int(BPM * 1000)}", "}", "[Events]", "{",
             '  0 = E "section Intro"', f'  {40 * resolution} = E "section Verse"',
             f'  {80 * resolution} = E "section Verse 2"', "}", "[ExpertDrums]", "{"]  # fmt: skip
    for beat, lane, cym in events:
        tick = round(beat * resolution)
        lines.append(f"  {tick} = N {lane} 0")
        if pro and cym:
            lines.append(f"  {tick} = N {66 + lane - 2} 0")
    lines.append("}")
    (folder / "notes.chart").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (folder / "song.ini").write_text(
        f"[song]\nname = Synth {seed}\nartist = Test\ncharter = test\npro_drums = {pro}\n", encoding="utf-8"
    )
    y = np.zeros(int((BARS * 4 * BEAT + 1.0) * SR), np.float32)
    for beat, lane, cym in events:
        kind = {0: "kick", 1: "snare"}.get(lane) or (
            ("crash" if lane == 4 else "hat") if cym else "tom"
        )
        h = _hit(kind, rng).astype(np.float32)
        i = round(beat * BEAT * SR)
        y[i : i + len(h)] += h[: len(y) - i]
    sf.write(str(folder / "drums.wav"), np.clip(y, -1, 1), SR)
    return {"n_events": len(events), "events": events}
