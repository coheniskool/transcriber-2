"""`t2 bench piano-stem`: piano note F1 of v1's transcriber on the mix vs separated stems (M1 F1.2).

Why: T5 found `htdemucs_6s`'s piano stem nearly silent on real keys songs, so SDR alone cannot pick
the piano/keys input. This bench runs v1's piano transcriber (ByteDance high-resolution, v1's
default per ADR-010) on several candidate inputs per song and scores the notes:

- `mix`: the unseparated mix (v1's path);
- `6s piano`: `htdemucs_6s` piano stem;
- `6s piano+other`: `htdemucs_6s` piano + other stems summed (CH keys often land in 6s `other`);
- `htdemucs other`, `htdemucs_ft other`: a 4-stem model's `other` stem;
- `oracle`: the true piano/keys stem alone (Slakh piano stems; CH `keys` stem). This is the
  transcriber's ceiling on that song and the AC3 known-answer case.

Truth:
- Slakh (synthetic): the Piano-class stems' MIDI, sustain-extended as v1's harness does.
- CH (real): the pro keys Expert chart (`PART REAL_KEYS_X`). A chart is an arrangement for a
  25-key controller: often octave-shifted and thinned. So exact-pitch F1 is reported next to a
  pitch-class F1 (octave folded), and every input is also scored against the oracle input's own
  transcription ("agreement with oracle"), which needs no chart at all. The chart's time offset is
  found once per song from the oracle input and applied to every input, so the search cannot
  favour one input.

Mixes are the same files T5 used (`out/bench/separation/mixes`, sum of the song's own stems for
CH), so separation hits T5's stem cache. Every CUDA call holds `T2_DATA/gpu.lock`. Transcriptions
(MIDI) and per-song scores are cached under the output folder; a re-run resumes, and `--rescore`
recomputes scores from cached MIDI without touching the GPU.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import random
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np

from t2 import config
from t2.bench import separation as sep
from t2.emit import emit
from t2.separate import cache

SR = sep.SR
SCORE_VERSION = 2  # 2: octave-aligned exact-pitch score (per-song octave from oracle)
TRANSCRIBER = "bytedance"  # v1's default backend (ADR-010)
CHECKPOINT = "note_F1=0.9677_pedal_F1=0.9186.pth"
DATASETS = ("slakh", "ch")

ORACLE = "oracle"
MIX = "mix"
# input name -> (model, stems summed); MIX and ORACLE need no model
INPUT_SPEC: dict[str, tuple[str | None, tuple[str, ...]]] = {
    MIX: (None, ()),
    "6s piano": ("htdemucs_6s", ("piano",)),
    "6s piano+other": ("htdemucs_6s", ("piano", "other")),
    "htdemucs other": ("htdemucs", ("other",)),
    "htdemucs_ft other": ("htdemucs_ft", ("other",)),
    ORACLE: (None, ()),
}
INPUTS = tuple(INPUT_SPEC)

ONSET_TOL = 0.05  # v1 mir.ONSET_TOLERANCE (mir_eval default)
PC_MERGE_S = 0.05  # pitch-class folding: same class within this many seconds is one note
LAG_RANGE_S = 0.5
LAG_STEP_S = 0.01
CEILING_MIN_ONSET_F1 = 0.5  # Slakh oracle median must reach this or the bench refuses to report


class Note(NamedTuple):
    pitch: int
    start: float
    end: float


# ---------------------------------------------------------------- notes and metrics


def shift(notes: list[Note], lag: float) -> list[Note]:
    return [Note(n.pitch, n.start + lag, n.end + lag) for n in notes]


def fold_pitch_class(notes: list[Note], merge_s: float = PC_MERGE_S) -> list[Note]:
    """Octave-fold to pitch class (as MIDI 60..71); same class within `merge_s` becomes one note.

    Without the merge an octave doubling would count as two notes of one class, and the bipartite
    matching would score the second as a false positive.
    """
    out: list[Note] = []
    last: dict[int, int] = {}
    for n in sorted(notes, key=lambda n: (n.start, n.pitch)):
        pc = 60 + n.pitch % 12
        i = last.get(pc)
        if i is not None and n.start - out[i].start <= merge_s:
            out[i] = Note(pc, out[i].start, max(out[i].end, n.end))
            continue
        last[pc] = len(out)
        out.append(Note(pc, n.start, n.end))
    return out


def note_scores(ref: list[Note], est: list[Note]) -> dict:
    """v1's `mir.score_notes` (mir_eval, onset 50 ms; full = onset + offset ratio 0.2)."""
    from t2.eval import mir

    # mir_eval rejects negative times, which a lag can create; a common shift changes no score
    low = min([n.start for n in ref] + [n.start for n in est] + [0.0])
    if low < 0:
        ref, est = shift(ref, -low), shift(est, -low)
    s = mir.score_notes(ref, est)
    return {
        "onset_f1": round(s.onset_f1, 4),
        "onset_p": round(s.onset_precision, 4),
        "onset_r": round(s.onset_recall, 4),
        "full_f1": round(s.full_f1, 4),
        "n_ref": s.reference_count,
        "n_est": s.estimated_count,
    }


def match_onsets(ref: list[Note], est: list[Note], tol: float = ONSET_TOL) -> list[tuple[int, int]]:
    """Maximum bipartite matching of (ref, est) index pairs: same MIDI pitch, |onset diff| <= tol.

    The second implementation (scipy) of the rule mir_eval uses, kept for cross-checks.
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching

    if not ref or not est:
        return []
    r_on = np.array([n.start for n in ref])
    e_on = np.array([n.start for n in est])
    r_p = np.array([n.pitch for n in ref])
    e_p = np.array([n.pitch for n in est])
    hit = (np.abs(r_on[:, None] - e_on[None, :]) <= tol + 1e-9) & (r_p[:, None] == e_p[None, :])
    match = maximum_bipartite_matching(csr_matrix(hit.astype(np.int8)), perm_type="column")
    return [(i, int(j)) for i, j in enumerate(match) if j >= 0]


def onset_f1_independent(ref: list[Note], est: list[Note], tol: float = ONSET_TOL) -> float:
    """Onset F1 from `match_onsets` (zero-length notes dropped, as v1's metric does)."""
    ref = [n for n in ref if n.end > n.start]
    est = [n for n in est if n.end > n.start]
    k = len(match_onsets(ref, est, tol))
    if k == 0:
        return 0.0
    p, r = k / len(est), k / len(ref)
    return 2 * p * r / (p + r)


def best_lag(ref: list[Note], est: list[Note], *, fold: bool = True) -> tuple[float, float]:
    """Global time shift of `est` (seconds) that best puts it on `ref`'s clock; returns (lag, F1).

    F1 is flat across a whole tolerance window, so its argmax alone is biased to the window's
    edge. Coarse step: the middle of the best-scoring run of a 10 ms grid over +-0.5 s. Then two
    refinements by the median onset residual of the matched pairs. With `fold`, both sides are
    pitch-class folded first (CH charts are often octave-shifted).
    """
    r = fold_pitch_class(ref) if fold else ref
    e = fold_pitch_class(est) if fold else est
    if not r or not e:
        return 0.0, 0.0
    grid = np.arange(-LAG_RANGE_S, LAG_RANGE_S + 1e-9, LAG_STEP_S)
    scores = np.array([onset_f1_independent(r, shift(e, float(g))) for g in grid])
    top = np.flatnonzero(scores >= scores.max() - 1e-9)
    # the contiguous run containing the first maximum, then its middle
    run_end = top[0]
    while run_end + 1 in top:
        run_end += 1
    lag = (
        float(grid[(top[0] + run_end) // 2])
        if (top[0] + run_end) % 2 == 0
        else float((grid[(top[0] + run_end) // 2] + grid[(top[0] + run_end) // 2 + 1]) / 2)
    )
    for _ in range(2):
        es = shift(e, lag)
        pairs = match_onsets(r, es)
        if not pairs:
            break
        lag += float(np.median([r[i].start - es[j].start for i, j in pairs]))
    return round(lag, 3), round(onset_f1_independent(r, shift(e, lag)), 4)


def transpose(notes: list[Note], semitones: int) -> list[Note]:
    return [Note(n.pitch + semitones, n.start, n.end) for n in notes]


def best_octave(ref: list[Note], est: list[Note]) -> int:
    """Whole-octave shift (-3..+1) of `est` that maximises exact onset F1 against `ref`.

    CH pro keys charts are transposed into the controller's C3-C5 range, typically one or two
    octaves below what the keys play; one shift per song keeps the part's internal octaves.
    """
    if not ref or not est:
        return 0
    f = {k: onset_f1_independent(ref, transpose(est, 12 * k)) for k in (-3, -2, -1, 0, 1)}
    return max(f, key=lambda k: (f[k], -abs(k)))


def score_input(
    ref: list[Note],
    est: list[Note],
    oracle_est: list[Note] | None,
    lag: float,
    octave: int = 0,
) -> dict:
    """All scores for one input; `lag` and `octave` move the estimate onto the truth's clock/range."""
    est_t = shift(est, lag)
    out = {
        "exact": note_scores(ref, est_t),
        "octave": note_scores(ref, transpose(est_t, 12 * octave)),
        "pc": note_scores(fold_pitch_class(ref), fold_pitch_class(est_t)),
        "count_ratio": round(len(est) / len(ref), 3) if ref else None,
        "onset_f1_check": round(onset_f1_independent(ref, est_t), 4),
    }
    if oracle_est is not None:
        out["vs_oracle"] = note_scores(oracle_est, est)  # same clock: both are transcriptions
    return out


def metric_sanity(truth: list[Note]) -> list[dict]:
    """Known-answer checks on the metric itself. The bench refuses to report if any fails."""
    grid = [Note(60 + (i % 5) * 2, 0.5 * i, 0.5 * i + 0.4) for i in range(40)]
    checks = []

    def add(name: str, got: float, lo: float, hi: float) -> None:
        checks.append({"check": name, "value": round(got, 4), "expect": [lo, hi],
                       "ok": lo <= got <= hi})  # fmt: skip

    for label, ref in (("synthetic", grid), ("real truth", truth)):
        if not ref:
            continue
        add(f"{label}: self onset F1", note_scores(ref, ref)["onset_f1"], 1.0, 1.0)
        add(f"{label}: self onset+offset F1", note_scores(ref, ref)["full_f1"], 1.0, 1.0)
        add(f"{label}: empty estimate", note_scores(ref, [])["onset_f1"], 0.0, 0.0)
        add(f"{label}: self, second implementation", onset_f1_independent(ref, ref), 1.0, 1.0)
        lag, _ = best_lag(ref, shift(ref, 0.137))
        add(f"{label}: lag search recovers -0.137 s", lag, -0.139, -0.135)
    add("synthetic: 20 ms late, onset F1", note_scores(grid, shift(grid, 0.02))["onset_f1"], 1, 1)
    add("synthetic: 80 ms late, onset F1", note_scores(grid, shift(grid, 0.08))["onset_f1"], 0, 0)
    up = [Note(n.pitch + 1, n.start, n.end) for n in grid]
    add("synthetic: +1 semitone, exact F1", note_scores(grid, up)["onset_f1"], 0, 0)
    octave = [Note(n.pitch + 12, n.start, n.end) for n in grid]
    add("synthetic: +1 octave, exact F1", note_scores(grid, octave)["onset_f1"], 0, 0)
    pc = note_scores(fold_pitch_class(grid), fold_pitch_class(octave))["onset_f1"]
    add("synthetic: +1 octave, pitch-class F1", pc, 1, 1)
    add("synthetic: chart 2 octaves low, best octave shift", best_octave(grid, transpose(grid, 24)),
        -2, -2)  # fmt: skip
    half = grid[::2]
    add("synthetic: half the notes, onset F1 = 2/3", note_scores(grid, half)["onset_f1"],
        0.666, 0.667)  # fmt: skip
    return checks


# ---------------------------------------------------------------- truth


def midi_notes(path: Path, *, extend_with_sustain: bool) -> list[Note]:
    """Non-drum notes of a MIDI file, sustain-extended like v1's harness for references."""
    import pretty_midi

    from t2.transcribe.piano_v1 import SUSTAIN_PEDAL_CC

    midi = pretty_midi.PrettyMIDI(str(path))
    notes = [n for i in midi.instruments if not i.is_drum for n in i.notes]
    if extend_with_sustain:
        ccs = [c for i in midi.instruments for c in i.control_changes
               if c.number == SUSTAIN_PEDAL_CC]  # fmt: skip
        notes = extend_with_sustain_v1(notes, ccs)
    return [Note(int(n.pitch), float(n.start), float(n.end)) for n in notes]


def extend_with_sustain_v1(notes: list, control_changes: list) -> list:
    """v1 `eval/harness.py::_extend_with_sustain` @ bc9f954, copied: key-press -> sounding ends."""
    import pretty_midi

    down_threshold, min_s = 64, 1e-4  # v1 SUSTAIN_DOWN_THRESHOLD, MINIMUM_SOUNDING_SECONDS
    if not notes or not control_changes:
        return notes
    down: list[tuple[float, float]] = []
    opened = None
    for cc in sorted(control_changes, key=lambda c: c.time):
        if cc.value >= down_threshold and opened is None:
            opened = cc.time
        elif cc.value < down_threshold and opened is not None:
            down.append((opened, cc.time))
            opened = None
    if opened is not None:
        down.append((opened, max(n.end for n in notes)))
    by_pitch: dict[int, list] = {}
    for n in notes:
        by_pitch.setdefault(n.pitch, []).append(n)
    out = []
    for pitch, group in by_pitch.items():
        group.sort(key=lambda n: n.start)
        for i, n in enumerate(group):
            end = n.end
            for a, b in down:
                if a <= end <= b:
                    end = b
                    break
            if i + 1 < len(group):
                end = min(end, group[i + 1].start)
            out.append(pretty_midi.Note(velocity=n.velocity, pitch=pitch, start=n.start,
                                        end=max(end, n.start + min_s)))  # fmt: skip
    out.sort(key=lambda n: (n.start, n.pitch))
    return out


def truth_notes(song: sep.BenchSong) -> list[Note]:
    if song.dataset == "slakh":
        return sorted(
            (
                n
                for p in song.meta["piano_midi"]
                for n in midi_notes(Path(p), extend_with_sustain=True)
            ),
            key=lambda n: (n.start, n.pitch),
        )
    from t2.data.chartio import pro_keys_notes

    notes = pro_keys_notes(Path(song.meta["path"]) / "notes.mid")
    return [Note(p, a, b) for a, b, p in notes]


# ---------------------------------------------------------------- song selection


def slakh_songs(root: Path, limit: int | None) -> list[sep.BenchSong]:
    """T5's Slakh songs, plus the MIDI files of their Piano-class stems."""
    from t2.data.slakh import iter_tracks

    midis = {t.track_id: [str(s.midi) for s in t.stems
                          if s.inst_class == "Piano" and not s.is_drum and s.midi is not None]
             for t in iter_tracks(root, piano_in_band=True, sample_rate=SR)}  # fmt: skip
    songs = sep.slakh_songs(root, limit)
    for s in songs:
        s.meta["piano_midi"] = midis[s.song_id]
    return songs


def ch_candidates(index: Path) -> list[dict]:
    """Frozen-test CH songs with a pro keys chart, an own keys stem and at least one other stem."""
    import pandas as pd

    df = pd.read_parquet(index)
    keep = []
    for r in df.itertuples():
        files = json.loads(r.stem_files or "{}")
        if not (r.test_frozen and r.match_pass and "pro_keys" in list(r.instruments)
                and "keys" in files and len(set(files) - {"keys", "crowd", "preview"}) >= 1
                and r.chart_format == "mid"):  # fmt: skip
            continue
        keep.append({"id": r.id, "path": r.path, "tier": int(r.tier), "artist": r.artist,
                     "title": r.title, "duration_s": float(r.duration_s or 0),
                     "stems": sorted(files)})  # fmt: skip
    return sorted(keep, key=lambda s: s["id"])


def stratified_order(songs: list[dict], seed: int) -> list[dict]:
    """Seeded order that interleaves tiers in proportion, so any prefix is a stratified sample."""
    rng = random.Random(seed)
    tiers: dict[int, list[dict]] = {}
    for s in songs:
        tiers.setdefault(s["tier"], []).append(s)
    for v in tiers.values():
        rng.shuffle(v)
    total = len(songs)
    taken = {t: 0 for t in tiers}
    out = []
    for k in range(1, total + 1):
        # the tier most behind its proportional share goes next (largest deficit, then tier id)
        t = max(tiers, key=lambda t: (k * len(tiers[t]) / total - taken[t], -t)
                if taken[t] < len(tiers[t]) else (-1e9, 0))  # fmt: skip
        out.append(tiers[t][taken[t]])
        taken[t] += 1
    return out


def ch_songs(index: Path, n: int | None, seed: int) -> list[sep.BenchSong]:
    chosen = stratified_order(ch_candidates(index), seed)
    if n:
        chosen = chosen[:n]
    return [sep.BenchSong("ch", s["id"], s["duration_s"],
                          {k: s[k] for k in ("path", "tier", "stems", "artist", "title")})
            for s in chosen]  # fmt: skip


# ---------------------------------------------------------------- transcription


def checkpoint_path() -> Path:
    return config.models_dir() / "bytedance" / CHECKPOINT


def mono(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(a.mean(axis=0) if a.ndim == 2 else a, dtype=np.float32)


@dataclass
class Paths:
    out: Path

    def midi(self, song: sep.BenchSong, inp: str) -> Path:
        return self.out / "transcriptions" / song.dataset / song.slug / f"{_safe(inp)}.mid"

    def record(self, song: sep.BenchSong) -> Path:
        return self.out / "scores" / song.dataset / f"{song.slug}.json"


def _safe(name: str) -> str:
    return name.replace(" ", "_").replace("+", "-")


def transcribe(audio: np.ndarray, midi_path: Path, device: str) -> dict:
    """v1's piano transcriber on mono audio at SR, under the GPU lock; writes `midi_path`."""
    import filelock
    import torch

    from t2.separate.runner import gpu_lock_path
    from t2.transcribe.piano_v1 import transcribe_piano

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    tmp = midi_path.with_suffix(".tmp.mid")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    lock = filelock.FileLock(str(gpu_lock_path())) if device == "cuda" else contextlib.nullcontext()
    with lock:
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        # the library prints progress on stdout, which is reserved for JSON lines
        with contextlib.redirect_stdout(sys.stderr):
            transcribe_piano(audio, SR, tmp, device=device, transcriber=TRANSCRIBER,
                             checkpoint_path=checkpoint_path())  # fmt: skip
        runtime = time.time() - t0
        peak = round(torch.cuda.max_memory_allocated() / 2**20, 1) if device == "cuda" else None
    meta = {"runtime_s": round(runtime, 2), "peak_vram_mb": peak, "device": device,
            "audio_seconds": round(len(audio) / SR, 2), "transcriber": TRANSCRIBER,
            "checkpoint": CHECKPOINT}  # fmt: skip
    tmp.replace(midi_path)
    midi_path.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")
    return meta


def input_audio(name: str, mix: np.ndarray, cats: dict, stems: dict[str, dict]) -> np.ndarray:
    """Mono audio of one input. `stems`: model -> {stem: (ch, n)}."""
    if name == MIX:
        return mono(mix)
    if name == ORACLE:
        return mono(cats["piano"])
    model, parts = INPUT_SPEC[name]
    return mono(sep.sum_padded([stems[model][p] for p in parts]))


# ---------------------------------------------------------------- per song


def run_song(song: sep.BenchSong, inputs: list[str], paths: Paths, mix_out: Path, device: str,
             rescore: bool) -> dict | None:  # fmt: skip
    """Transcribe (cached) every input of one song and score it; returns the record."""
    rec_path = paths.record(song)
    if not rescore and rec_path.is_file():
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        if rec.get("score_version") == SCORE_VERSION and set(inputs) <= set(rec["inputs"]):
            emit(type="progress", stage="bench", message=f"{song.song_id}: cached")
            return rec
    missing = [i for i in inputs if not paths.midi(song, i).is_file()]
    seps: dict = {}
    if missing:
        from t2.separate.runner import separate_file

        t0 = time.time()
        mix_path, mix, cats = sep.load_song(song, mix_out)
        if "piano" not in cats:
            emit(type="error", message=f"{song.song_id}: no piano/keys reference audio")
            return None
        load_s = round(time.time() - t0, 1)
        stems: dict[str, dict] = {}
        for model in sorted({INPUT_SPEC[i][0] for i in missing if INPUT_SPEC[i][0]}):
            res = separate_file(mix_path, model, None, None, device)
            folder = Path(res["folder"])
            stems[model] = {s: sep._read(cache.stem_file(folder, s)) for s in res["stems"]}
            seps[model] = {k: res.get(k) for k in ("runtime_s", "peak_vram_mb", "audio_seconds",
                                                    "device", "cache_hit", "folder")}  # fmt: skip
        for name in missing:
            meta = transcribe(input_audio(name, mix, cats, stems), paths.midi(song, name), device)
            emit(type="info", check="transcribe", song=song.song_id, input=name, **meta)
        emit(type="info", check="bench-load", song=song.song_id, load_s=load_s)
        del stems, mix, cats
    truth = truth_notes(song)
    est = {i: midi_notes(paths.midi(song, i), extend_with_sustain=False) for i in inputs}
    oracle_est = est.get(ORACLE)
    if song.dataset == "ch" and oracle_est is not None:
        lag, lag_f1 = best_lag(truth, oracle_est)
    else:
        lag, lag_f1 = 0.0, None
    oracle_lag = best_lag(truth, oracle_est)[0] if oracle_est is not None else None
    octave = 0
    if song.dataset == "ch" and oracle_est is not None:
        octave = best_octave(truth, shift(oracle_est, lag))
    rec = {
        "score_version": SCORE_VERSION,
        "dataset": song.dataset,
        "song_id": song.song_id,
        "slug": song.slug,
        "meta": {k: v for k, v in song.meta.items() if k in ("tier", "artist", "title")},
        "n_truth": len(truth),
        "lag_s": lag,
        "lag_pc_onset_f1": lag_f1,
        "octave": octave,
        "oracle_best_lag_s": oracle_lag,
        "inputs": {},
        "separation": seps,
    }
    for name in inputs:
        tmeta_p = paths.midi(song, name).with_suffix(".json")
        tmeta = json.loads(tmeta_p.read_text(encoding="utf-8")) if tmeta_p.is_file() else {}
        rec["inputs"][name] = {
            **score_input(truth, est[name], oracle_est if name != ORACLE else None, lag, octave),
            "transcribe": tmeta,
        }
    sep._write_json(rec_path, rec)
    emit(type="info", check="bench-score", song=song.song_id, lag_s=lag, n_truth=len(truth),
         onset_f1={i: v["exact"]["onset_f1"] for i, v in rec["inputs"].items()},
         pc_f1={i: v["pc"]["onset_f1"] for i, v in rec["inputs"].items()})  # fmt: skip
    return rec


# ---------------------------------------------------------------- aggregation and report

METRICS = (
    ("exact", "onset_f1", "onset F1 (exact pitch)"),
    ("exact", "onset_p", "onset precision"),
    ("exact", "onset_r", "onset recall"),
    ("exact", "full_f1", "onset+offset F1"),
    ("octave", "onset_f1", "onset F1 (exact, song octave-aligned)"),
    ("pc", "onset_f1", "onset F1 (pitch class)"),
    ("vs_oracle", "onset_f1", "onset F1 vs oracle transcription"),
)


def _get(v: dict, group: str, key: str) -> float | None:
    g = v.get(group)
    return None if g is None else g.get(key)


def _stats(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0}
    return {"n": len(vals), "median": round(statistics.median(vals), 3),
            "mean": round(statistics.fmean(vals), 3), "min": round(min(vals), 3),
            "max": round(max(vals), 3)}  # fmt: skip


def aggregate(records: list[dict], inputs: list[str]) -> dict:
    """{dataset: {input: {metric: stats, "delta_vs_mix": {...}}}, runtime}."""
    out: dict = {}
    for ds in DATASETS:
        recs = [r for r in records if r["dataset"] == ds]
        if not recs:
            continue
        d: dict = {"n_songs": len(recs), "inputs": {}}
        for inp in inputs:
            rows = [r["inputs"][inp] for r in recs if inp in r["inputs"]]
            m = {}
            for group, key, _ in METRICS:
                m[f"{group}.{key}"] = _stats([x for x in (_get(v, group, key) for v in rows)
                                              if x is not None])  # fmt: skip
            m["count_ratio"] = _stats([v["count_ratio"] for v in rows if v["count_ratio"]])
            # paired against the mix: median delta, songs better/worse, Wilcoxon p
            for group, key in (("exact", "onset_f1"), ("octave", "onset_f1"), ("pc", "onset_f1")):
                pairs = [(r["inputs"][inp][group][key], r["inputs"][MIX][group][key])
                         for r in recs if inp in r["inputs"] and MIX in r["inputs"]]  # fmt: skip
                if inp == MIX or not pairs:
                    continue
                diffs = [a - b for a, b in pairs]
                m[f"delta_vs_mix.{group}.{key}"] = {
                    **_stats(diffs),
                    "better": sum(x > 0 for x in diffs),
                    "worse": sum(x < 0 for x in diffs),
                    "wilcoxon_p": _wilcoxon(diffs),
                }
            tr = [v["transcribe"] for v in rows if v.get("transcribe")]
            m["transcribe"] = {
                "s_per_audio_min": round(60 * sum(t["runtime_s"] for t in tr)
                                         / max(1e-9, sum(t["audio_seconds"] for t in tr)), 2)
                if tr else None,
                "peak_vram_mb_max": max((t["peak_vram_mb"] or 0 for t in tr), default=None),
            }  # fmt: skip
            d["inputs"][inp] = m
        d["lag_s"] = _stats([r["lag_s"] for r in recs])
        d["oracle_best_lag_s"] = _stats([r["oracle_best_lag_s"] for r in recs
                                         if r["oracle_best_lag_s"] is not None])  # fmt: skip
        cross = [abs(v["onset_f1_check"] - v["exact"]["onset_f1"])
                 for r in recs for v in r["inputs"].values()]  # fmt: skip
        d["second_implementation_max_abs_diff"] = round(max(cross), 5) if cross else None
        out[ds] = d
    return out


def _wilcoxon(diffs: list[float]) -> float | None:
    nz = [x for x in diffs if x != 0]
    if len(nz) < 5:
        return None
    from scipy.stats import wilcoxon

    return round(float(wilcoxon(nz).pvalue), 4)


def render_markdown(summary: dict, records: list[dict], inputs: list[str], meta: dict) -> str:
    names = {"slakh": "Slakh (synthetic; truth = piano MIDI)",
             "ch": "CH library (real; truth = pro keys Expert chart)"}  # fmt: skip
    lines = ["# T6 piano-stem bench", "",
             (f"Generated {meta['generated']} by `t2 bench piano-stem` (score version "
             f"{SCORE_VERSION}). Transcriber: v1 ByteDance (`{CHECKPOINT}`). Cells: median over "
             "songs (n). Onset tolerance 50 ms; offset ratio 0.2."), ""]  # fmt: skip
    for ds in DATASETS:
        if ds not in summary:
            continue
        s = summary[ds]
        cols = [i for i in inputs if i in s["inputs"]]
        lines += [f"## {names[ds]}: {s['n_songs']} songs", "",
                  "| metric | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]  # fmt: skip
        for group, key, label in METRICS:
            cells = []
            for i in cols:
                st = s["inputs"][i].get(f"{group}.{key}", {})
                cells.append("n/a" if not st.get("n") else f"{st['median']:.3f} ({st['n']})")
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        cells = []
        for i in cols:
            st = s["inputs"][i]["count_ratio"]
            cells.append("n/a" if not st.get("n") else f"{st['median']:.2f}")
        lines.append("| notes out / notes in truth | " + " | ".join(cells) + " |")
        for group in ("exact", "octave", "pc"):
            cells = []
            for i in cols:
                st = s["inputs"][i].get(f"delta_vs_mix.{group}.onset_f1")
                cells.append("" if not st else
                             f"{st['median']:+.3f} ({st['better']}/{st['worse']}, "
                             f"p={st['wilcoxon_p']})")  # fmt: skip
            lines.append(f"| delta onset F1 vs mix, {group} (better/worse, Wilcoxon p) | "
                         + " | ".join(cells) + " |")  # fmt: skip
        cells = [str(s["inputs"][i]["transcribe"]["s_per_audio_min"]) for i in cols]
        lines.append("| transcribe s per audio min | " + " | ".join(cells) + " |")
        lines += ["", (f"Lag applied (CH: from oracle, pitch class): {s['lag_s']}. Oracle best lag: "
                  f"{s['oracle_best_lag_s']}. Second F1 implementation, max abs difference: "
                  f"{s['second_implementation_max_abs_diff']}."), ""]  # fmt: skip
        lines += [f"### Per song, {ds}: onset F1 exact / pitch class", "",
                  "| song | tier | truth notes | lag (s) | " + " | ".join(cols) + " |",
                  "|---|---|---|---|" + "---|" * len(cols)]  # fmt: skip
        for r in sorted((r for r in records if r["dataset"] == ds), key=lambda r: r["song_id"]):
            cells = []
            for i in cols:
                v = r["inputs"].get(i)
                cells.append("n/a" if v is None else
                             f"{v['exact']['onset_f1']:.2f} / {v['pc']['onset_f1']:.2f}")  # fmt: skip
            name = r["song_id"].split("/")[-1][:50]
            lines.append(f"| {name} | {r['meta'].get('tier', '')} | {r['n_truth']} | "
                         f"{r['lag_s']} | " + " | ".join(cells) + " |")  # fmt: skip
        lines.append("")
    lines += ["## Sanity checks", ""]
    for c in meta["sanity"]["checks"]:
        lines.append(f"- {'ok' if c['ok'] else 'FAIL'}: {c['check']} = {c['value']} "
                     f"(expect {c['expect']})")  # fmt: skip
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- command


def run_bench(args: argparse.Namespace) -> int:
    out: Path = args.out or (config.out_dir() / "bench" / "piano-stem")
    mix_out: Path = args.mix_dir or (config.out_dir() / "bench" / "separation")
    inputs = list(args.inputs)
    if MIX not in inputs:
        inputs.insert(0, MIX)
    if ORACLE not in inputs:
        inputs.append(ORACLE)
    if not checkpoint_path().is_file():
        emit(type="error", message=f"transcriber checkpoint missing: {checkpoint_path()}")
        return 1
    songs: list[sep.BenchSong] = []
    if "slakh" in args.datasets:
        root = args.slakh_root or (config.datasets_dir() / "slakh" / "slakh_flac")
        songs += slakh_songs(root, args.slakh_limit)
    if "ch" in args.datasets:
        index = args.ch_index or (config.datasets_dir() / "ch-index.parquet")
        songs += ch_songs(index, args.ch_n, args.seed)
    if not songs:
        emit(type="error", message="no benchmark songs found")
        return 1
    out.mkdir(parents=True, exist_ok=True)
    sep._write_json(out / f"selection-{args.tag}.json",
                    {"datasets": args.datasets, "inputs": inputs, "ch_n": args.ch_n,
                     "seed": args.seed, "songs": [{"dataset": s.dataset, "id": s.song_id,
                                                   "slug": s.slug, "tier": s.meta.get("tier")}
                                                  for s in songs]})  # fmt: skip
    paths = Paths(out)
    records: list[dict] = []
    started = time.time()
    for i, song in enumerate(songs, 1):
        emit(type="progress", stage="bench", pct=int(100 * (i - 1) / len(songs)),
             message=f"{i}/{len(songs)} {song.dataset}/{song.song_id}")  # fmt: skip
        try:
            if args.report_only:
                p = paths.record(song)
                rec = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None
            else:
                rec = run_song(song, inputs, paths, mix_out, args.device, args.rescore)
        except Exception as e:  # noqa: BLE001 - one bad song must not end a long run
            emit(type="error", message=f"{song.song_id}: {type(e).__name__}: {str(e)[:300]}")
            rec = None
        if rec is not None:
            records.append(rec)
    emit(type="info", check="bench-wall", seconds=round(time.time() - started, 1))
    if not records:
        emit(type="error", message="no song was scored")
        return 1
    first_truth = truth_notes(next(s for s in songs if paths.record(s).is_file()))
    checks = metric_sanity(first_truth)
    slakh = [r for r in records if r["dataset"] == "slakh" and ORACLE in r["inputs"]]
    if slakh:
        med = statistics.median(r["inputs"][ORACLE]["exact"]["onset_f1"] for r in slakh)
        checks.append({"check": "Slakh: true piano stem alone (oracle), median onset F1",
                       "value": round(med, 4), "expect": [CEILING_MIN_ONSET_F1, 1.0],
                       "ok": med >= CEILING_MIN_ONSET_F1})  # fmt: skip
        lags = [abs(r["oracle_best_lag_s"]) for r in slakh if r["oracle_best_lag_s"] is not None]
        checks.append({"check": "Slakh: oracle best lag is ~0 (max abs, s)",
                       "value": max(lags), "expect": [0, 0.03], "ok": max(lags) <= 0.03})  # fmt: skip
    sanity = {"checks": checks, "ok": all(c["ok"] for c in checks)}
    sep._write_json(out / f"sanity-{args.tag}.json", sanity)
    if not sanity["ok"]:
        emit(type="error", message="refusing to report: sanity checks failed",
             failed=[c["check"] for c in checks if not c["ok"]])  # fmt: skip
        return 1
    summary = aggregate(records, inputs)
    meta = {"generated": time.strftime("%Y-%m-%d %H:%M"), "sanity": sanity, "tag": args.tag,
            "transcriber": TRANSCRIBER, "checkpoint": CHECKPOINT}  # fmt: skip
    sep._write_json(out / f"results-{args.tag}.json",
                    {"meta": meta, "summary": summary, "records": records})  # fmt: skip
    (out / f"results-{args.tag}.md").write_text(render_markdown(summary, records, inputs, meta),
                                                encoding="utf-8")  # fmt: skip
    emit(type="done", command="bench piano-stem", out=str(out), tag=args.tag, songs=len(songs),
         records=len(records))  # fmt: skip
    return 0


def register(sub: argparse._SubParsersAction) -> None:
    """Add `t2 bench piano-stem`."""
    bench = sub.choices.get("bench") or sub.add_parser("bench", help="benchmarks")
    bs = getattr(bench, "_t2_sub", None)
    if bs is None:
        bs = bench.add_subparsers(dest="bench_command", required=True)
        bench._t2_sub = bs
    p = bs.add_parser("piano-stem", help="piano note F1: mix vs separated stems vs true stem")
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    p.add_argument("--inputs", nargs="+", choices=INPUTS, default=list(INPUTS),
                   help="mix and oracle are always included")  # fmt: skip
    p.add_argument("--slakh-root", type=Path, default=None)
    p.add_argument("--slakh-limit", type=int, default=None)
    p.add_argument("--ch-index", type=Path, default=None)
    p.add_argument("--ch-n", type=int, default=None,
                   help="first N of the tier-stratified order (default: all candidates)")  # fmt: skip
    p.add_argument("--seed", type=int, default=20261109)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--out", type=Path, default=None, help="default T2_DATA/out/bench/piano-stem")
    p.add_argument("--mix-dir", type=Path, default=None,
                   help="folder whose mixes/ holds the bench mixes (default: T5's)")  # fmt: skip
    p.add_argument("--tag", default="full")
    p.add_argument("--rescore", action="store_true", help="recompute scores from cached MIDI")
    p.add_argument("--report-only", action="store_true", help="aggregate cached records only")
    p.set_defaults(func=run_bench)
