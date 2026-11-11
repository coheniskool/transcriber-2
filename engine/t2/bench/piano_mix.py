"""`t2 bench piano-mix`: do separated stems help ByteDance on real piano mixed into a real band? (T7b)

Spec: SPEC-piano-testset.md. Real MAESTRO test-split piano (true MIDI) is mixed with CH backing
(own stems, no keys) at three piano levels. Seven inputs are transcribed and scored with
`piano_stem`'s scorer: mix, three 'other'/piano stem inputs, the 6s piano+other sum, the clean piano
(oracle, level independent) and the backing alone (negative control, one per piece).

Resumable: the manifest, mixes (FLAC), transcriptions (MIDI) and per-(piece, level) scores are
cached; a rerun makes no GPU call for finished work. `--rescore` recomputes scores from cached MIDI;
`--report-only` aggregates cached scores.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import statistics
import time
from collections import Counter
from pathlib import Path

import numpy as np

from t2 import config
from t2.bench import piano_stem as ps
from t2.bench import separation as sep
from t2.data import backing as bk
from t2.data import maestro as mz
from t2.emit import emit
from t2.separate import cache

SCORE_VERSION = 1
MANIFEST_VERSION = 1
LEVELS_DB = (0.0, -6.0, -12.0)
PEAK_DBFS = -1.0
LEVEL_TOL_DB = 0.1
MIX, ORACLE, BACKING = ps.MIX, ps.ORACLE, "backing only"
PRIMARY = "htdemucs other"
INPUT_SPEC = {**ps.INPUT_SPEC, BACKING: (None, ())}
INPUTS = tuple(INPUT_SPEC)
# per-level inputs (depend on the mix) vs per-piece inputs (level independent)
PIECE_INPUTS = (ORACLE, BACKING)
LEVEL_INPUTS = tuple(i for i in INPUTS if i not in PIECE_INPUTS)
STEM_BENEFIT_DELTA = 0.02
STEM_BENEFIT_P = 0.01
ORACLE_F1_RANGE = (0.85, 1.0)
BACKING_RATE_FRACTION = 0.10  # backing-only notes/s must stay below this share of the oracle's
CONTAMINATION_MAX_SHARE = 0.05
# A backing transcription with this many notes per second is "piano-like" (MAESTRO's median is ~5).
# Fixed before the full run, from the smoke run; see tasks/findings/T7b.md.
PIANO_LIKE_NOTES_PER_S = 3.0
REDRAW_TRIES = 8
MIN_FREE_GB = 25.0  # the run stops cleanly below this much free space on the data drive
SHIFT_CHECK_S = 0.137


# ---------------------------------------------------------------- mixing


def mean_power(audio: np.ndarray) -> float:
    return float(np.mean(np.square(audio, dtype=np.float64)))


def level_db(piano: np.ndarray, backing: np.ndarray) -> float:
    """Achieved mean-power ratio piano : backing in dB."""
    return 10 * float(np.log10(mean_power(piano) / mean_power(backing)))


def mix_at_level(piano: np.ndarray, backing: np.ndarray, level: float) -> dict:
    """`mix = piano + g * backing` with g set so the piano sits `level` dB over the backing, then
    the whole mix is scaled to a -1 dBFS peak. Returns mix, scaled piano, and the measurements."""
    n = max(piano.shape[1], backing.shape[1])
    piano = np.pad(piano, ((0, 0), (0, n - piano.shape[1])))
    backing = np.pad(backing, ((0, 0), (0, n - backing.shape[1])))
    g = float(np.sqrt(mean_power(piano) / (mean_power(backing) * 10 ** (level / 10))))
    mix = piano + g * backing
    peak = float(np.max(np.abs(mix)))
    scale = 10 ** (PEAK_DBFS / 20) / peak
    return {
        "mix": (mix * scale).astype(np.float32),
        "piano": (piano * scale).astype(np.float32),
        "backing": (g * backing * scale).astype(np.float32),
        "gain": g,
        "scale": scale,
        "achieved_db": level_db(piano, g * backing),
        "peak_dbfs": PEAK_DBFS,
    }


def write_flac(path: Path, audio: np.ndarray) -> None:
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.flac")
    sf.write(str(tmp), audio.T, mz.SR, subtype="PCM_24", format="FLAC")
    tmp.replace(path)


# ---------------------------------------------------------------- manifest


def _slug(text: str) -> str:
    import re

    base = re.sub(r"[^A-Za-z0-9]+", "_", text.split("/")[-1]).strip("_")[:40]
    return f"{base}-{hashlib.sha1(text.encode()).hexdigest()[:8]}"


def entry_key(e: dict, seed: int) -> str:
    """Content key of one excerpt: changing any part changes every cache path built from it."""
    raw = json.dumps([seed, e["piece_id"], e["start"], e["backing_song"], e["backing_start"]])
    return f"{_slug(e['piece_id'])}-{hashlib.sha1(raw.encode()).hexdigest()[:8]}"


def build_entry(
    piece: mz.Piece, notes, songs, rng, uses: Counter, transcribe_backing
) -> dict | None:
    """One manifest entry: excerpt + a backing that is audible and not piano-like. None = skip."""
    chosen = mz.choose_excerpt(piece, notes, rng)
    if chosen is None:
        return None
    start, _ = chosen
    banned: set[str] = set()
    for _ in range(REDRAW_TRIES):
        song, bstart = bk.draw_backing(songs, rng, uses, banned)
        audio = bk.load_backing(song, bstart)
        if not bk.is_audible(audio):
            banned.add(song.song_id)
            continue
        rate = transcribe_backing(audio)
        if rate >= PIANO_LIKE_NOTES_PER_S:
            banned.add(song.song_id)
            emit(type="info", check="backing-redraw", piece=piece.piece_id, song=song.song_id,
                 notes_per_s=round(rate, 2))  # fmt: skip
            continue
        uses[song.song_id] += 1
        return {"piece_id": piece.piece_id, "composer": piece.composer, "title": piece.title,
                "start": start, "backing_song": song.song_id, "backing_start": bstart,
                "backing_notes_per_s": round(rate, 3), "redraws": len(banned)}  # fmt: skip
    return None


# ---------------------------------------------------------------- paths


class Paths:
    def __init__(self, out: Path):
        self.out = out

    def manifest(self, tag: str) -> Path:
        return self.out / f"manifest-{tag}.json"

    def mix(self, key: str, level: float) -> Path:
        return self.out / "mixes" / f"{key}__L{int(level)}.flac"

    def midi(self, key: str, level: float | None, inp: str) -> Path:
        sub = "piece" if level is None else f"L{int(level)}"
        return self.out / "transcriptions" / key / sub / f"{ps._safe(inp)}.mid"

    def record(self, key: str, level: float) -> Path:
        return self.out / "scores" / f"{key}__L{int(level)}.json"


# ---------------------------------------------------------------- run one excerpt


def _truth(piece_midi: Path, start: float):
    notes = ps.midi_notes(piece_midi, extend_with_sustain=True)
    return mz.clip_notes(notes, start, mz.EXCERPT_S)


def _transcribe(audio: np.ndarray, midi_path: Path, device: str) -> None:
    if midi_path.is_file():
        return
    meta = ps.transcribe(ps.mono(audio), midi_path, device)
    emit(type="info", check="transcribe", midi=midi_path.name, **meta)


def _meta_path(mix_path: Path) -> Path:
    return mix_path.with_suffix(".json")


def run_entry(e: dict, piece: mz.Piece, song: bk.BackingSong, key: str, paths: Paths, device: str,
              levels, rescore: bool) -> list[dict]:  # fmt: skip
    """Mix, separate, transcribe (all cached) and score one excerpt at every level."""
    from t2.separate.runner import separate_file

    truth = _truth(piece.midi, e["start"])
    sources: dict = {}

    def load():
        if not sources:
            sources["piano"] = mz.decode_excerpt(piece.audio, e["start"])
            sources["backing"] = bk.load_backing(song, e["backing_start"])
        return sources["piano"], sources["backing"]

    def level_mix(level: float) -> dict:
        mixed = mix_at_level(*load(), level)
        if abs(mixed["achieved_db"] - level) > LEVEL_TOL_DB:
            raise RuntimeError(f"{key}: level {mixed['achieved_db']:.3f} dB, wanted {level}")
        return mixed

    if not rescore:
        # level-independent inputs, at the scale of the first level's mix
        piece_midis = [paths.midi(key, None, i) for i in PIECE_INPUTS]
        if not all(p.is_file() for p in piece_midis):
            m0 = level_mix(levels[0])
            _transcribe(m0["piano"], piece_midis[0], device)
            _transcribe(m0["backing"], piece_midis[1], device)
    records = []
    for level in levels:
        rec_path = paths.record(key, level)
        if rec_path.is_file() and not rescore:
            rec = json.loads(rec_path.read_text(encoding="utf-8"))
            if rec.get("score_version") == SCORE_VERSION:
                records.append(rec)
                continue
        mix_path = paths.mix(key, level)
        midis = {i: paths.midi(key, level, i) for i in LEVEL_INPUTS}
        if not rescore and not all(p.is_file() for p in midis.values()):
            mixed = level_mix(level)
            if not mix_path.is_file():
                write_flac(mix_path, mixed["mix"])
                _meta_path(mix_path).write_text(
                    json.dumps(
                        {k: mixed[k] for k in ("gain", "scale", "achieved_db", "peak_dbfs")}
                    ),
                    encoding="utf-8",
                )
            stems: dict[str, dict] = {}
            for model in sorted({INPUT_SPEC[i][0] for i in LEVEL_INPUTS if INPUT_SPEC[i][0]}):
                res = separate_file(mix_path, model, None, None, device)
                folder = Path(res["folder"])
                stems[model] = {s: sep._read(cache.stem_file(folder, s)) for s in res["stems"]}
            for i in LEVEL_INPUTS:
                _transcribe(ps.input_audio(i, mixed["mix"], {}, stems), midis[i], device)
            del stems
        records.append(score_entry(e, key, truth, level, paths))
    return records


def _est(paths: Paths, key: str, level: float, inp: str):
    lv = None if inp in PIECE_INPUTS else level
    return ps.midi_notes(paths.midi(key, lv, inp), extend_with_sustain=False)


def _mix_meta(paths: Paths, key: str, level: float) -> dict:
    p = _meta_path(paths.mix(key, level))
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def score_entry(e: dict, key: str, truth, level: float, paths: Paths) -> dict:
    est = {i: _est(paths, key, level, i) for i in INPUTS}
    rec = {
        "score_version": SCORE_VERSION,
        "key": key,
        "piece_id": e["piece_id"],
        "level_db": level,
        "backing_song": e["backing_song"],
        "n_truth": len(truth),
        "achieved_db": _mix_meta(paths, key, level).get("achieved_db"),
        "oracle_best_lag_s": ps.best_lag(truth, est[ORACLE], fold=False)[0],
        "inputs": {},
    }
    for name in INPUTS:
        meta_p = paths.midi(key, None if name in PIECE_INPUTS else level, name).with_suffix(".json")
        tmeta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
        rec["inputs"][name] = {
            **ps.score_input(truth, est[name], est[ORACLE] if name != ORACLE else None, 0.0, 0),
            "notes_out": len(est[name]),
            "notes_per_s": round(len(est[name]) / mz.EXCERPT_S, 3),
            "transcribe": tmeta,
        }
    sep._write_json(paths.record(key, level), rec)
    emit(type="info", check="bench-score", key=key, level=level, n_truth=len(truth),
         onset_f1={i: v["exact"]["onset_f1"] for i, v in rec["inputs"].items()})  # fmt: skip
    return rec


# ---------------------------------------------------------------- aggregation, decision, report


def _wilcoxon_exact(diffs: list[float]) -> float | None:
    """Paired Wilcoxon p, unrounded (the 4-decimal rounding in piano_stem turns 1e-20 into 0.0)."""
    nz = [x for x in diffs if x != 0]
    if len(nz) < 5:
        return None
    from scipy.stats import wilcoxon

    return float(wilcoxon(nz).pvalue)


def fmt_p(p: float | None) -> str:
    return "n/a" if p is None else ("<1e-4" if p < 1e-4 else f"{p:.4f}")


def paired(recs: list[dict], inp: str, base: str = MIX, group: str = "exact") -> dict | None:
    diffs = [r["inputs"][inp][group]["onset_f1"] - r["inputs"][base][group]["onset_f1"]
             for r in recs if inp in r["inputs"] and base in r["inputs"]]  # fmt: skip
    if not diffs:
        return None
    return {**ps._stats(diffs), "better": sum(x > 0 for x in diffs), "worse": sum(x < 0 for x in diffs),
            "wilcoxon_p": _wilcoxon_exact(diffs)}  # fmt: skip


def aggregate(records: list[dict]) -> dict:
    out: dict = {"n_excerpts": len({r["key"] for r in records}), "levels": {}}
    for level in sorted({r["level_db"] for r in records}, reverse=True):
        recs = [r for r in records if r["level_db"] == level]
        d: dict = {"n": len(recs), "inputs": {}}
        for inp in INPUTS:
            rows = [r["inputs"][inp] for r in recs if inp in r["inputs"]]
            m = {f"{g}.{k}": ps._stats([v[g][k] for v in rows]) for g, k, _ in ps.METRICS[:4]}
            m["pc.onset_f1"] = ps._stats([v["pc"]["onset_f1"] for v in rows])
            m["count_ratio"] = ps._stats([v["count_ratio"] for v in rows if v["count_ratio"]])
            m["notes_per_s"] = ps._stats([v["notes_per_s"] for v in rows])
            if inp != MIX and inp not in PIECE_INPUTS:
                m["delta_vs_mix"] = paired(recs, inp)
                m["delta_vs_mix_pc"] = paired(recs, inp, group="pc")
            tr = [v["transcribe"] for v in rows if v.get("transcribe")]
            m["transcribe_s_per_audio_min"] = (
                round(60 * sum(t["runtime_s"] for t in tr) / max(1e-9, sum(t["audio_seconds"] for t in tr)), 2)
                if tr else None)  # fmt: skip
            d["inputs"][inp] = m
        base = d["inputs"][ORACLE]["exact.onset_f1"].get("median")
        for inp, m in d["inputs"].items():
            med = m["exact.onset_f1"].get("median")
            m["share_of_oracle"] = round(med / base, 3) if base and med is not None else None
        cross = [
            abs(v["onset_f1_check"] - v["exact"]["onset_f1"])
            for r in recs
            for v in r["inputs"].values()
        ]
        d["second_implementation_max_abs_diff"] = round(max(cross), 5) if cross else None
        out["levels"][str(level)] = d
    return out


def decide(summary: dict) -> dict:
    """The fixed rule of SPEC section 7, applied to `htdemucs other` against the mix."""
    levels = summary["levels"]
    rows = {lv: (d["inputs"][PRIMARY].get("delta_vs_mix") or {}) for lv, d in levels.items()}
    helps = [lv for lv, r in rows.items()
             if r.get("median", 0) >= STEM_BENEFIT_DELTA and (1.0 if r.get("wilcoxon_p") is None else r["wilcoxon_p"]) < STEM_BENEFIT_P
             and r["better"] > r["worse"]]  # fmt: skip
    negative = [lv for lv, r in rows.items() if r.get("median", 0) < 0]
    need = 2 if len(levels) >= 3 else len(levels)
    if len(helps) >= need:
        verdict = "stems help"
    elif not helps or len(negative) >= 2:
        verdict = "stems do not help"
    else:
        verdict = "mixed"
    return {"verdict": verdict, "levels_where_it_helps": helps, "levels_negative": negative,
            "primary": {lv: {k: r.get(k) for k in ("median", "better", "worse", "wilcoxon_p", "n")}
                        for lv, r in rows.items()}}  # fmt: skip


def sanity_checks(records: list[dict], entries: list[dict], paths: Paths, seed: int) -> list[dict]:
    checks: list[dict] = []

    def add(name, value, lo, hi):
        checks.append({"check": name, "value": round(float(value), 4), "expect": [lo, hi],
                       "ok": lo <= value <= hi})  # fmt: skip

    if not records:
        return checks
    first = records[0]
    e0 = next(e for e in entries if entry_key(e, seed) == first["key"])
    piece = next(p for p in mz.load_index() if p.piece_id == e0["piece_id"])
    checks += ps.metric_sanity(_truth(piece.midi, e0["start"]))
    oracle = [
        r["inputs"][ORACLE]["exact"]["onset_f1"]
        for r in records
        if r["level_db"] == records[0]["level_db"]
    ]
    add(
        "oracle: median onset F1 on clean MAESTRO excerpts",
        statistics.median(oracle),
        *ORACLE_F1_RANGE,
    )
    o_rate = statistics.median(r["inputs"][ORACLE]["notes_per_s"] for r in records)
    b_rate = statistics.median(r["inputs"][BACKING]["notes_per_s"] for r in records)
    add("backing-only: median notes/s as a share of the oracle's", b_rate / max(o_rate, 1e-9), 0.0,
        BACKING_RATE_FRACTION)  # fmt: skip
    lags = [abs(r["oracle_best_lag_s"]) for r in records]
    add("oracle best lag ~0 (max abs, s)", max(lags), 0, 0.03)
    truth = _truth(piece.midi, e0["start"])
    est = _est(paths, first["key"], first["level_db"], ORACLE)
    lag, _ = ps.best_lag(truth, ps.shift(est, SHIFT_CHECK_S), fold=False)
    add(
        "known shift: oracle +137 ms recovered (lag + 0.137, s)", lag + SHIFT_CHECK_S, -0.002, 0.002
    )
    cross = [
        abs(v["onset_f1_check"] - v["exact"]["onset_f1"])
        for r in records
        for v in r["inputs"].values()
    ]
    add("second F1 implementation agrees (max abs diff)", max(cross), 0, 1e-3)
    contaminated = sum(e["backing_notes_per_s"] >= PIANO_LIKE_NOTES_PER_S for e in entries)
    add("contamination: share of kept backings that are piano-like", contaminated / len(entries), 0,
        CONTAMINATION_MAX_SHARE)  # fmt: skip
    ach = [
        abs(r["achieved_db"] - r["level_db"]) for r in records if r.get("achieved_db") is not None
    ]
    add("mix level error (max abs dB)", max(ach, default=0.0), 0, LEVEL_TOL_DB)
    return checks


def render_markdown(summary: dict, decision: dict, meta: dict, checks: list[dict],
                    cross: str | None) -> str:  # fmt: skip
    L = []
    L += ["# T7b real-piano stems test", "",
          (f"Generated {meta['generated']} by `t2 bench piano-mix` (tag `{meta['tag']}`, seed "
           f"{meta['seed']}). {summary['n_excerpts']} MAESTRO test-split excerpts x "
           f"{len(summary['levels'])} levels. Transcriber: ByteDance `{ps.CHECKPOINT}`, batch size 1."), ""]  # fmt: skip
    L += ["## Decision (SPEC section 7, applied as written)", "",
          (f"**{decision['verdict'].upper()}.** Primary comparison: `{PRIMARY}` vs `mix`, median paired "
           "change in exact-pitch onset F1."), "",
          "| level (dB) | n | median change | better / worse | Wilcoxon p |", "|---|---|---|---|---|"]  # fmt: skip
    for lv, r in decision["primary"].items():
        L.append(
            f"| {lv} | {r.get('n')} | {r.get('median'):+.3f} | {r.get('better')} / {r.get('worse')} | {fmt_p(r.get('wilcoxon_p'))} |"
        )
    L += ["", (f"Rule: helps at >= 2 levels with median >= +{STEM_BENEFIT_DELTA} and p < {STEM_BENEFIT_P}; "
          "does not help if no level reaches that or if the change is negative at 2+ levels; mixed otherwise."), ""]  # fmt: skip
    for lv, d in summary["levels"].items():
        cols = [i for i in INPUTS if i in d["inputs"]]
        L += [f"## Piano level {lv} dB over the backing (n={d['n']})", "",
              "| metric | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]  # fmt: skip
        for g, k, label in ps.METRICS[:4]:
            L.append(f"| {label} | " + " | ".join(
                f"{d['inputs'][i][f'{g}.{k}']['median']:.3f}" if d["inputs"][i][f"{g}.{k}"].get("n") else "n/a"
                for i in cols) + " |")  # fmt: skip
        L.append("| notes out / notes in truth | " + " | ".join(
            f"{d['inputs'][i]['count_ratio']['median']:.2f}" if d["inputs"][i]["count_ratio"].get("n") else "n/a"
            for i in cols) + " |")  # fmt: skip
        L.append("| share of oracle onset F1 | " + " | ".join(
            "n/a" if d["inputs"][i]["share_of_oracle"] is None else f"{d['inputs'][i]['share_of_oracle']:.2f}"
            for i in cols) + " |")  # fmt: skip
        for key, label in (("delta_vs_mix", "exact"), ("delta_vs_mix_pc", "pitch class")):
            cells = []
            for i in cols:
                st = d["inputs"][i].get(key)
                cells.append(
                    ""
                    if not st
                    else f"{st['median']:+.3f} ({st['better']}/{st['worse']}, p={fmt_p(st['wilcoxon_p'])})"
                )
            L.append(
                f"| change in onset F1 vs mix, {label} (better/worse, p) | "
                + " | ".join(cells)
                + " |"
            )
        L += [""]
    if cross:
        L += ["## Real-mix cross-check (SPEC 4a)", "", cross, ""]
    L += ["## Sanity checks", ""]
    L += [
        f"- {'ok' if c['ok'] else 'FAIL'}: {c['check']} = {c['value']} (expect {c['expect']})"
        for c in checks
    ]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- command


def _free_gb(path: Path) -> float:
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return shutil.disk_usage(probe).free / 1024**3


def build_manifest(args, paths: Paths, device: str, songs: list[bk.BackingSong]) -> list[dict]:
    """Load or extend the manifest. Resumable; entries are fixed once written."""
    mpath = paths.manifest(args.tag)
    manifest = (json.loads(mpath.read_text(encoding="utf-8")) if mpath.is_file()
                else {"version": MANIFEST_VERSION, "seed": args.seed, "pieces_wanted": args.pieces,
                      "levels": list(args.levels), "entries": [], "skipped": []})  # fmt: skip
    if manifest["seed"] != args.seed or manifest["levels"] != list(args.levels):
        raise SystemExit(f"manifest {mpath} was built with another seed/levels; use a new --tag")
    done = {e["piece_id"] for e in manifest["entries"]} | set(manifest["skipped"])
    if len(manifest["entries"]) >= args.pieces:
        return manifest["entries"][: args.pieces]
    index = mz.load_index(Path(args.maestro_root))
    rng0 = random.Random(args.seed)
    order = index[:]
    rng0.shuffle(order)
    uses = Counter(e["backing_song"] for e in manifest["entries"])

    def transcribe_backing(audio: np.ndarray) -> float:
        tmp = paths.out / "tmp" / "backing-probe.mid"
        tmp.unlink(missing_ok=True)
        ps.transcribe(ps.mono(audio), tmp, device)
        n = len(ps.midi_notes(tmp, extend_with_sustain=False))
        return n / mz.EXCERPT_S

    for piece in order:
        if len(manifest["entries"]) >= args.pieces:
            break
        if piece.piece_id in done:
            continue
        rng = random.Random(f"{args.seed}:{piece.piece_id}")
        notes = ps.midi_notes(piece.midi, extend_with_sustain=True)
        entry = build_entry(piece, notes, songs, rng, uses, transcribe_backing)
        if entry is None:
            manifest["skipped"].append(piece.piece_id)
        else:
            manifest["entries"].append(entry)
        sep._write_json(mpath, manifest)
        emit(type="progress", stage="manifest",
             pct=int(100 * len(manifest["entries"]) / args.pieces),
             message=f"{len(manifest['entries'])}/{args.pieces}")  # fmt: skip
    return manifest["entries"]


def run_bench(args: argparse.Namespace) -> int:
    out: Path = args.out or (config.out_dir() / "bench" / "piano-mix")
    paths = Paths(out)
    out.mkdir(parents=True, exist_ok=True)
    if not ps.checkpoint_path().is_file():
        emit(type="error", message=f"transcriber checkpoint missing: {ps.checkpoint_path()}")
        return 1
    device = args.device
    ch_index = args.ch_index or config.datasets_dir() / "ch-index.parquet"
    songs = bk.eligible_songs(ch_index)
    emit(type="info", check="backing-songs", eligible=len(songs))
    if args.report_only:
        entries = json.loads(paths.manifest(args.tag).read_text(encoding="utf-8"))["entries"]
    else:
        entries = build_manifest(args, paths, device, songs)
    if args.limit:
        entries = entries[: args.limit]
    index = {p.piece_id: p for p in mz.load_index(Path(args.maestro_root))}
    songs_by_id = {s.song_id: s for s in songs}
    records: list[dict] = []
    started = time.time()
    for i, e in enumerate(entries, 1):
        key = entry_key(e, args.seed)
        emit(type="progress", stage="bench", pct=int(100 * (i - 1) / len(entries)),
             message=f"{i}/{len(entries)} {e['piece_id'].split('/')[-1][:40]}")  # fmt: skip
        if not args.report_only and _free_gb(out) < MIN_FREE_GB:
            emit(type="error", message=f"stopping: under {MIN_FREE_GB} GB free on the data drive")
            return 1
        try:
            if args.report_only:
                for lv in args.levels:
                    p = paths.record(key, lv)
                    if p.is_file():
                        records.append(json.loads(p.read_text(encoding="utf-8")))
            else:
                records += run_entry(e, index[e["piece_id"]], songs_by_id[e["backing_song"]], key, paths,
                                     device, args.levels, args.rescore)  # fmt: skip
        except Exception as ex:  # noqa: BLE001 - one bad excerpt must not end a long run
            emit(type="error", message=f"{key}: {type(ex).__name__}: {str(ex)[:300]}")
    emit(type="info", check="bench-wall", seconds=round(time.time() - started, 1))
    if not records:
        emit(type="error", message="no excerpt was scored")
        return 1
    checks = sanity_checks(records, entries, paths, args.seed)
    sanity = {"checks": checks, "ok": all(c["ok"] for c in checks)}
    sep._write_json(out / f"sanity-{args.tag}.json", sanity)
    if not sanity["ok"]:
        emit(type="error", message="refusing to report: sanity checks failed",
             failed=[c["check"] for c in checks if not c["ok"]])  # fmt: skip
        return 1
    summary = aggregate(records)
    decision = decide(summary)
    meta = {"generated": time.strftime("%Y-%m-%d %H:%M"), "tag": args.tag, "seed": args.seed}
    cross_p = out / "cross-check.md"
    cross = cross_p.read_text(encoding="utf-8") if cross_p.is_file() else None
    sep._write_json(out / f"results-{args.tag}.json",
                    {"meta": meta, "decision": decision, "summary": summary, "records": records})  # fmt: skip
    (out / f"results-{args.tag}.md").write_text(
        render_markdown(summary, decision, meta, checks, cross), encoding="utf-8")  # fmt: skip
    emit(type="done", command="bench piano-mix", out=str(out), tag=args.tag, records=len(records),
         verdict=decision["verdict"])  # fmt: skip
    return 0


def register(sub: argparse._SubParsersAction) -> None:
    """Add `t2 bench piano-mix`."""
    bench = sub.choices.get("bench") or sub.add_parser("bench", help="benchmarks")
    bs = getattr(bench, "_t2_sub", None)
    if bs is None:
        bs = bench.add_subparsers(dest="bench_command", required=True)
        bench._t2_sub = bs
    p = bs.add_parser("piano-mix", help="real MAESTRO piano mixed into a CH band: mix vs stems")
    p.add_argument("--pieces", type=int, default=150)
    p.add_argument("--levels", type=float, nargs="+", default=list(LEVELS_DB))
    p.add_argument("--seed", type=int, default=20261110)
    p.add_argument(
        "--limit", type=int, default=None, help="only the first N manifest entries (smoke)"
    )
    p.add_argument("--maestro-root", type=Path, default=mz.DEFAULT_ROOT)
    p.add_argument("--ch-index", type=Path, default=None)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--out", type=Path, default=None, help="default T2_DATA/out/bench/piano-mix")
    p.add_argument("--tag", default="m1b")
    p.add_argument("--rescore", action="store_true", help="recompute scores from cached MIDI")
    p.add_argument("--report-only", action="store_true", help="aggregate cached scores only")
    p.set_defaults(func=run_bench)
