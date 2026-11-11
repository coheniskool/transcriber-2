"""`t2 bench separation`: SDR per stem per model on Slakh (synthetic) and CH own stems (real).

Why: M1 asks whether stems help piano transcription. This bench measures the stems themselves:
for piano/keys, SDR (with T6's note F1) picks the model; for STRUM's instruments (drums, bass,
guitar) SDR is informational only, because STRUM keeps its own separation unless a downstream
F1 test beats it (plan fix f1).

Sources:
- Slakh (`datasets/slakh/slakh_flac`): the input is `mix.flac`, which equals the sum of the
  rendered stems (checked: residual about -61 dB, FLAC quantisation). References are the stems
  grouped by Slakh `inst_class`. Slakh has no vocals, so vocals (and the vocal-only model) are n/a.
- CH (`datasets/ch-separation-subset.json`, from T4b): the input is the sum of the song's own
  stems (crowd and preview excluded), written once as a float WAV under the bench output folder.
  References are the stems themselves (keys -> piano, rhythm -> guitar, song -> rest).

Every model output goes through `t2.separate.runner.separate_file`, so stems are cached under
`T2_DATA/songs/<sha256>/stems/<model>` and CUDA work holds `T2_DATA/gpu.lock`. Scores are cached
per (dataset, song, model) under the output folder, so an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import statistics
import subprocess
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from t2 import config
from t2.bench import metrics
from t2.emit import emit
from t2.separate import cache

SR = 44100
METRIC_VERSION = 2  # 2: per-target reference level relative to the mix
MODELS = ("htdemucs", "htdemucs_ft", "htdemucs_6s", "melband_roformer")
BASELINE = "mix"  # pseudo-model: the unseparated mix as the estimate of every stem
DATASETS = ("slakh", "ch")

# Reference categories a song's stems are grouped into. "rest" = everything no model targets.
CATEGORIES = ("drums", "bass", "guitar", "piano", "vocals", "rest")
SLAKH_CLASS = {"Drums": "drums", "Bass": "bass", "Guitar": "guitar", "Piano": "piano"}
CH_STEM = {
    "drums": "drums",
    "bass": "bass",
    "guitar": "guitar",
    "rhythm": "guitar",
    "keys": "piano",
    "vocals": "vocals",
    "song": "rest",
}  # crowd and preview are not part of the music and are left out of mix and references
PIANO_FROM_OTHER = "piano (other stem)"
TARGET_ORDER = ("drums", "bass", "guitar", "piano", PIANO_FROM_OTHER, "vocals", "other")
ROLE = {
    "piano": "picks the piano/keys model (with T6 F1)",
    PIANO_FROM_OTHER: "piano/keys candidate for 4-stem models",
    "drums": "STRUM instrument: informational (f1)",
    "bass": "STRUM instrument: informational (f1)",
    "guitar": "STRUM instrument: informational (f1)",
    "vocals": "informational",
    "other": "not comparable across models (contents differ)",
}


def model_stems(model: str) -> tuple[str, ...]:
    """Stems a model emits (the baseline 'emits' every named category)."""
    if model == BASELINE:
        return ("drums", "bass", "guitar", "piano", "vocals")
    from t2.separate.registry import get_spec

    return get_spec(model).stems


def target_groups(stems: Iterable[str]) -> dict[str, tuple[str, tuple[str, ...]]]:
    """Map each scored target to (model stem used as estimate, reference categories summed).

    'other' is scored against every category the model has no stem for, so its reference differs
    between 4- and 6-stem models. A model with 'other' but no 'piano' also gets 'piano (other
    stem)': its 'other' output judged against the piano reference alone.
    """
    stems = tuple(stems)
    out: dict[str, tuple[str, tuple[str, ...]]] = {}
    for s in stems:
        if s == "other":
            out["other"] = ("other", tuple(c for c in CATEGORIES if c not in stems))
        elif s in CATEGORIES:
            out[s] = (s, (s,))
    if "other" in stems and "piano" not in stems:
        out[PIANO_FROM_OTHER] = ("other", ("piano",))
    return out


@dataclass
class BenchSong:
    """One benchmark song; `load()` returns (mix path, mix audio, category audio)."""

    dataset: str
    song_id: str
    duration_s: float | None
    meta: dict = field(default_factory=dict)

    @property
    def slug(self) -> str:
        base = re.sub(r"[^A-Za-z0-9]+", "_", self.song_id.split("/")[-1]).strip("_")[:60]
        return f"{base}-{hashlib.sha1(self.song_id.encode()).hexdigest()[:8]}"


# ---------------------------------------------------------------- song selection


def slakh_songs(root: Path, limit: int | None = None) -> list[BenchSong]:
    """Piano-in-band 44.1 kHz Slakh tracks (T4's flac set)."""
    from t2.data.slakh import iter_tracks

    songs = []
    for t in iter_tracks(root, piano_in_band=True, sample_rate=SR):
        cats = {}
        for s in t.stems:
            if s.audio is not None:
                cat = "drums" if s.is_drum else SLAKH_CLASS.get(s.inst_class, "rest")
                cats.setdefault(cat, []).append(str(s.audio))
        songs.append(BenchSong("slakh", t.track_id, None, {"mix": str(t.mix), "categories": cats}))
    return songs[:limit] if limit else songs


def stratified_sample(songs: list[dict], n: int, keys_share: float, seed: int) -> list[dict]:
    """Deterministic sample of `n` CH songs, stratified by (has keys stem, tier).

    Songs with a keys stem get `keys_share` of the slots (capped by how many exist) because the
    piano/keys decision rests on them; inside each half, slots go to tiers in proportion to their
    size (largest remainder), and songs inside a stratum are taken in a seeded random order.
    """
    if n >= len(songs):
        return list(songs)
    rng = random.Random(seed)
    halves = {True: [], False: []}
    for s in songs:
        halves["keys" in s["stems"]].append(s)
    n_keys = min(len(halves[True]), round(n * keys_share))
    n_keys = max(n_keys, n - len(halves[False]))
    picked: list[dict] = []
    for has_keys, quota in ((True, n_keys), (False, n - n_keys)):
        pool = halves[has_keys]
        tiers: dict[int, list[dict]] = {}
        for s in sorted(pool, key=lambda s: s["id"]):
            tiers.setdefault(s["tier"], []).append(s)
        exact = {t: quota * len(v) / len(pool) for t, v in tiers.items()} if pool else {}
        alloc = {t: int(x) for t, x in exact.items()}
        for t in sorted(exact, key=lambda t: (exact[t] - alloc[t], -t), reverse=True):
            if sum(alloc.values()) >= quota:
                break
            alloc[t] += 1
        for t in sorted(tiers):
            members = tiers[t][:]
            rng.shuffle(members)
            picked.extend(members[: alloc[t]])
    return sorted(picked, key=lambda s: s["id"])


def ch_songs(subset_path: Path, n: int | None, keys_share: float, seed: int) -> list[BenchSong]:
    """CH songs from T4b's separation subset; all of them when n is None."""
    subset = json.loads(subset_path.read_text(encoding="utf-8"))
    chosen = stratified_sample(subset, n, keys_share, seed) if n else subset
    return [
        BenchSong(
            "ch",
            s["id"],
            s.get("duration_s"),
            {
                "path": s["path"],
                "tier": s["tier"],
                "stems": s["stems"],
                "artist": s.get("artist"),
                "title": s.get("title"),
            },
        )
        for s in chosen
    ]


# ---------------------------------------------------------------- audio


def _read(path: Path) -> np.ndarray:
    """(channels, n) float32 at SR from a wav/flac (soundfile)."""
    import soundfile as sf

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if sr != SR:
        raise ValueError(f"{path}: {sr} Hz, expected {SR}")
    return np.ascontiguousarray(data.T)


def ffmpeg_decode(path: Path) -> np.ndarray:
    """(2, n) float32 at SR via ffmpeg (libsndfile misreads many of the library's Opus files)."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg not found on PATH")
    cmd = [ffmpeg, "-v", "error", "-nostdin", "-i", str(path), "-vn", "-ac", "2",
           "-ar", str(SR), "-f", "f32le", "-"]  # fmt: skip
    r = subprocess.run(cmd, capture_output=True, check=False, timeout=600)
    if r.returncode != 0 or not r.stdout:
        raise RuntimeError(f"ffmpeg failed on {path.name} ({r.returncode}): {r.stderr[:200]!r}")
    return np.frombuffer(r.stdout, np.float32).reshape(-1, 2).T.copy()


def sum_padded(arrays: list[np.ndarray]) -> np.ndarray:
    """Sum (channels, n) arrays of possibly different lengths/channel counts, zero-padding."""
    ch = max(a.shape[0] for a in arrays)
    n = max(a.shape[1] for a in arrays)
    out = np.zeros((ch, n), np.float32)
    for a in arrays:
        out[:, : a.shape[1]] += a if a.shape[0] == ch else np.repeat(a, ch, axis=0)
    return out


def load_song(song: BenchSong, out: Path) -> tuple[Path, np.ndarray, dict[str, np.ndarray]]:
    """Mix path for the separator, mix audio, and category -> reference audio."""
    if song.dataset == "slakh":
        cats = {c: sum_padded([_read(Path(p)) for p in ps])
                for c, ps in song.meta["categories"].items()}  # fmt: skip
        mix_path = Path(song.meta["mix"])
        return mix_path, _read(mix_path), cats

    from t2.data.chartio import find_stems

    folder = Path(song.meta["path"])
    files = find_stems(folder)
    grouped: dict[str, list[np.ndarray]] = {}
    for key, names in files.items():
        cat = CH_STEM.get(key)
        if cat is None:
            continue
        grouped.setdefault(cat, []).extend(ffmpeg_decode(folder / n) for n in names)
    cats = {c: sum_padded(v) for c, v in grouped.items()}
    n = max(a.shape[1] for a in cats.values())
    cats = {c: np.pad(a, ((0, 0), (0, n - a.shape[1]))) for c, a in cats.items()}
    mix = sum_padded(list(cats.values()))
    mix_path = out / "mixes" / f"{song.slug}.wav"
    if not mix_path.is_file():
        import soundfile as sf

        mix_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = mix_path.with_suffix(".tmp.wav")
        sf.write(str(tmp), mix.T, SR, subtype="FLOAT", format="WAV")
        tmp.replace(mix_path)
    return mix_path, mix, cats


def reference(cats: dict[str, np.ndarray], groups: tuple[str, ...], like: np.ndarray) -> np.ndarray:
    """Sum of the given categories; silence of `like`'s length if none exist."""
    present = [cats[c] for c in groups if c in cats]
    if not present:
        return np.zeros((1, like.shape[-1]), np.float32)
    return sum_padded(present)


# ---------------------------------------------------------------- scoring


def score_path(out: Path, song: BenchSong, model: str) -> Path:
    return out / "scores" / song.dataset / song.slug / f"{model}.json"


def cached_score(out: Path, song: BenchSong, model: str) -> dict | None:
    try:
        d = json.loads(score_path(out, song, model).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return d if d.get("metric_version") == METRIC_VERSION else None


def score_model(model: str, mix: np.ndarray, cats: dict, estimates: dict) -> dict:
    """Score every target of `model` given its estimates {stem: (ch, n)}."""
    targets = {}
    mix_power = float(np.mean(mix.astype(np.float64) ** 2)) + 1e-20
    for target, (stem, groups) in target_groups(model_stems(model)).items():
        ref = reference(cats, groups, mix)
        level = float(np.mean(ref.astype(np.float64) ** 2)) + 1e-20
        targets[target] = {"stem": stem, "reference": list(groups),
                           "ref_db_rel_mix": round(10 * np.log10(level / mix_power), 1),
                           **metrics.score(ref, estimates[stem], SR)}  # fmt: skip
    return targets


def applicable(song: BenchSong, model: str) -> bool:
    """False when no reference the model targets exists in the song (vocal model on Slakh)."""
    if song.dataset != "slakh":
        return True
    have = set(song.meta["categories"])
    return any(have & set(g) for _, g in target_groups(model_stems(model)).values())


def run_song(song: BenchSong, models: list[str], out: Path, device: str, sanity: dict) -> None:
    """Separate (cached) and score one song with every model not yet scored."""
    from t2.separate.runner import separate_file

    todo = [m for m in [BASELINE, *models]
            if applicable(song, m) and cached_score(out, song, m) is None]  # fmt: skip
    need_sanity = song.dataset not in sanity
    if not todo and not need_sanity:
        emit(type="progress", stage="bench", message=f"{song.dataset}/{song.song_id}: cached")
        return
    t0 = time.time()
    mix_path, mix, cats = load_song(song, out)
    emit(type="info", check="bench-load", song=song.song_id, seconds=round(time.time() - t0, 1),
         categories=sorted(cats), audio_seconds=round(mix.shape[1] / SR, 1))  # fmt: skip
    if need_sanity:
        checks = metrics.sanity_checks(cats, SR)
        sanity[song.dataset] = {"song": song.song_id, "checks": checks,
                                "ok": bool(checks) and all(c["ok"] for c in checks)}  # fmt: skip
        _write_json(out / f"sanity-{song.dataset}.json", sanity[song.dataset])
        if not sanity[song.dataset]["ok"]:
            return
    for model in todo:
        sep: dict = {}
        if model == BASELINE:
            estimates = {s: mix for s in model_stems(model)}
        else:
            res = separate_file(mix_path, model, None, None, device)
            folder = Path(res["folder"])
            estimates = {s: _read(cache.stem_file(folder, s)) for s in res["stems"]}
            sep = {k: res.get(k) for k in ("runtime_s", "peak_vram_mb", "audio_seconds",
                                            "device", "fallback", "cache_hit", "settings")}  # fmt: skip
            sep["stems_folder"] = res["folder"]
        record = {
            "metric_version": METRIC_VERSION,
            "dataset": song.dataset,
            "song_id": song.song_id,
            "model": model,
            "mix_file": str(mix_path),
            "audio_seconds": round(mix.shape[1] / SR, 2),
            "targets": score_model(model, mix, cats, estimates),
            "separation": sep,
        }
        _write_json(score_path(out, song, model), record)
        emit(type="info", check="bench-score", song=song.song_id, model=model,
             sdr={t: v["sdr"] for t, v in record["targets"].items()})  # fmt: skip
        del estimates


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------- aggregation and report


def _stats(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0, "median": None, "mean": None, "min": None, "max": None}
    return {"n": len(vals), "median": round(statistics.median(vals), 2),
            "mean": round(statistics.fmean(vals), 2), "min": round(min(vals), 2),
            "max": round(max(vals), 2)}  # fmt: skip


def aggregate(records: list[dict]) -> dict:
    """{dataset: {"metrics": {model: {target: {metric: stats}}}, "runtime": {model: ...}}}."""
    by: dict = {}
    for r in records:
        d = by.setdefault(r["dataset"], {"songs": set(), "per_song": {}, "sep": {}})
        d["songs"].add(r["song_id"])
        for t, v in r["targets"].items():
            for metric in ("sdr", "sdr_frames_median"):
                if v.get(metric) is not None:
                    key = (r["model"], t, metric)
                    d["per_song"].setdefault(key, []).append(v[metric])
        if r["separation"]:
            d["sep"].setdefault(r["model"], []).append(r["separation"])
    # SDR improvement over the do-nothing baseline, paired per song (the mix scored against the
    # same reference; 'piano (other stem)' pairs with the mix's piano score).
    base = {(r["dataset"], r["song_id"]): r["targets"] for r in records if r["model"] == BASELINE}
    for r in records:
        if r["model"] == BASELINE:
            continue
        mix_t = base.get((r["dataset"], r["song_id"]), {})
        for t, v in r["targets"].items():
            b = mix_t.get("piano" if t == PIANO_FROM_OTHER else t, {}).get("sdr")
            if v.get("sdr") is not None and b is not None:
                key = (r["model"], t, "sdri")
                by[r["dataset"]]["per_song"].setdefault(key, []).append(v["sdr"] - b)
    result = {}
    for ds, d in by.items():
        m: dict = {}
        for (model, t, metric), vals in sorted(d["per_song"].items()):
            m.setdefault(model, {}).setdefault(t, {})[metric] = _stats(vals)
        rt = {}
        for model, seps in d["sep"].items():
            run = sum(s["runtime_s"] or 0 for s in seps)
            aud = sum(s["audio_seconds"] or 0 for s in seps)
            vram = [s["peak_vram_mb"] for s in seps if s.get("peak_vram_mb") is not None]
            rt[model] = {
                "songs": len(seps),
                "runtime_s_total": round(run, 1),
                "audio_s_total": round(aud, 1),
                "seconds_per_audio_minute": round(60 * run / aud, 2) if aud else None,
                "peak_vram_mb_max": max(vram) if vram else None,
                "peak_vram_mb_median": round(statistics.median(vram), 1) if vram else None,
                "devices": sorted({s.get("device") or "?" for s in seps}),
                "cpu_fallbacks": sum(1 for s in seps if s.get("fallback")),
            }
        result[ds] = {"n_songs": len(d["songs"]), "metrics": m, "runtime": rt}
    return result


def _cell(stats: dict | None) -> str:
    if not stats or not stats["n"]:
        return "n/a"
    return f"{stats['median']:.2f} ({stats['n']})"


def render_markdown(summary: dict, meta: dict) -> str:
    lines = ["# T5 separation bench", "",
             (f"Generated {meta['generated']} by `t2 bench separation`. Metric version "
              f"{METRIC_VERSION}. Cells: median over songs in dB (n songs). Higher is better."),
             "SDR = global SDR (MDX definition); frame SDR = median of 1 s frame SDRs.",
             "`mix` = the unseparated mix used as the estimate (the do-nothing baseline).", ""]  # fmt: skip
    names = {"slakh": "Slakh (synthetic, true stems)", "ch": "CH library (real, own stems)"}
    for ds in DATASETS:
        if ds not in summary:
            continue
        s = summary[ds]
        models = [m for m in [BASELINE, *MODELS] if m in s["metrics"]]
        lines += [f"## {names[ds]}: {s['n_songs']} songs", ""]
        for metric, label in (("sdr", "SDR"), ("sdri", "SDR improvement over the mix (SDRi)"),
                              ("sdr_frames_median", "frame SDR")):  # fmt: skip
            lines += [f"### {label}", "",
                      "| target | role | " + " | ".join(models) + " |",
                      "|---|---|" + "---|" * len(models)]  # fmt: skip
            for t in TARGET_ORDER:
                cells = [s["metrics"].get(m, {}).get(t, {}).get(metric) for m in models]
                if all(c is None for c in cells):
                    continue
                best = max((c["median"] for m, c in zip(models, cells)
                            if c and c["n"] and m != BASELINE), default=None)  # fmt: skip
                txt = []
                for m, c in zip(models, cells):
                    v = _cell(c)
                    if c and c["n"] and m != BASELINE and c["median"] == best and t != "other":
                        v = f"**{v}**"
                    txt.append(v)
                lines.append(f"| {t} | {ROLE[t]} | " + " | ".join(txt) + " |")
            lines.append("")
        lines += ["### Runtime and VRAM", "",
                  ("| model | songs | runtime total (s) | s per audio minute | peak VRAM max (MB) "
                   "| peak VRAM median (MB) | device | CPU fallbacks |"),
                  "|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for m, r in s["runtime"].items():
            lines.append(f"| {m} | {r['songs']} | {r['runtime_s_total']} | "
                         f"{r['seconds_per_audio_minute']} | {r['peak_vram_mb_max']} | "
                         f"{r['peak_vram_mb_median']} | {','.join(r['devices'])} | "
                         f"{r['cpu_fallbacks']} |")  # fmt: skip
        lines.append("")
    lines += _piano_per_song(meta.get("records", []))
    lines += ["## Sanity checks", ""]
    for ds, chk in meta["sanity"].items():
        n_ok = sum(c["ok"] for c in chk["checks"])
        lines.append(f"- {ds}: {n_ok}/{len(chk['checks'])} passed on `{chk['song']}` "
                     "(self = ceiling >= 60 dB, silent estimate = 0 dB, noise at -20 dB = 20 dB).")  # fmt: skip
    return "\n".join(lines) + "\n"


def _piano_per_song(records: list[dict]) -> list[str]:
    """Per-song piano/keys rows: the decision row should not rest on medians alone."""
    rows: dict = {}
    for r in records:
        for t in ("piano", PIANO_FROM_OTHER):
            v = r["targets"].get(t)
            if v and v.get("sdr") is not None:
                row = rows.setdefault((r["dataset"], r["song_id"]), {})
                row["level"] = v.get("ref_db_rel_mix")
                row[(r["model"], t)] = v["sdr"]
    if not rows:
        return []
    cols = [(BASELINE, "piano"), ("htdemucs_6s", "piano"), ("htdemucs", PIANO_FROM_OTHER),
            ("htdemucs_ft", PIANO_FROM_OTHER)]  # fmt: skip
    out = ["## Piano/keys per song (global SDR, dB)", "",
           ("| dataset | song | piano level vs mix (dB) | mix | htdemucs_6s piano "
           "| htdemucs other | htdemucs_ft other |"), "|---|---|---|---|---|---|---|"]  # fmt: skip
    for (ds, song), row in sorted(rows.items()):
        vals = [row.get(c) for c in cols]
        cells = " | ".join("n/a" if v is None else f"{v:.2f}" for v in vals)
        out.append(f"| {ds} | {song} | {row.get('level')} | {cells} |")
    return [*out, ""]


def load_records(out: Path, songs: list[BenchSong], models: list[str]) -> list[dict]:
    recs = []
    for song in songs:
        for m in [BASELINE, *models]:
            r = cached_score(out, song, m)
            if r is not None:
                recs.append(r)
    return recs


def load_sanity(out: Path, datasets: Iterable[str]) -> dict:
    sanity = {}
    for ds in datasets:
        p = out / f"sanity-{ds}.json"
        if p.is_file():
            sanity[ds] = json.loads(p.read_text(encoding="utf-8"))
    return sanity


def run_bench(args: argparse.Namespace) -> int:
    out: Path = args.out or (config.out_dir() / "bench" / "separation")
    datasets = args.datasets
    models = args.models
    songs: list[BenchSong] = []
    if "slakh" in datasets:
        root = args.slakh_root or (config.datasets_dir() / "slakh" / "slakh_flac")
        songs += slakh_songs(root, args.slakh_limit)
    if "ch" in datasets:
        subset = args.ch_subset or (config.datasets_dir() / "ch-separation-subset.json")
        songs += ch_songs(subset, args.ch_n, args.keys_share, args.seed)
    if not songs:
        emit(type="error", message="no benchmark songs found")
        return 1
    out.mkdir(parents=True, exist_ok=True)
    _write_json(out / f"selection-{args.tag}.json",
                {"datasets": datasets, "models": models, "seed": args.seed, "ch_n": args.ch_n,
                 "keys_share": args.keys_share, "slakh_limit": args.slakh_limit,
                 "songs": [{"dataset": s.dataset, "id": s.song_id, "slug": s.slug,
                            **{k: v for k, v in s.meta.items() if k in ("tier", "stems")}}
                           for s in songs]})  # fmt: skip
    sanity = load_sanity(out, datasets)
    if not args.report_only:
        started = time.time()
        for i, song in enumerate(songs, 1):
            emit(type="progress", stage="bench", pct=int(100 * (i - 1) / len(songs)),
                 message=f"{i}/{len(songs)} {song.dataset}/{song.song_id}")  # fmt: skip
            try:
                run_song(song, models, out, args.device, sanity)
            except Exception as e:  # noqa: BLE001 - one bad song must not end a long run
                emit(type="error", message=f"{song.song_id}: {type(e).__name__}: {str(e)[:300]}")
            if song.dataset in sanity and not sanity[song.dataset]["ok"]:
                break
        emit(type="info", check="bench-wall", seconds=round(time.time() - started, 1))
    failed = [ds for ds in datasets if ds in sanity and not sanity[ds]["ok"]]
    missing = [ds for ds in datasets if ds not in sanity]
    if failed or missing:
        emit(type="error", message=f"refusing to report: sanity checks failed {failed} "
                                   f"or never ran {missing}")  # fmt: skip
        return 1
    records = load_records(out, songs, models)
    summary = aggregate(records)
    meta = {"generated": time.strftime("%Y-%m-%d %H:%M"), "sanity": sanity, "tag": args.tag}
    md = render_markdown(summary, {**meta, "records": records})
    _write_json(out / f"results-{args.tag}.json",
                {"meta": meta, "summary": summary, "records": records})  # fmt: skip
    (out / f"results-{args.tag}.md").write_text(md, encoding="utf-8")
    emit(type="done", command="bench separation", out=str(out), tag=args.tag,
         songs=len(songs), records=len(records))  # fmt: skip
    return 0


def register(sub: argparse._SubParsersAction) -> None:
    """Add `t2 bench separation`."""
    bench = sub.choices.get("bench") or sub.add_parser("bench", help="benchmarks")
    bs = getattr(bench, "_t2_sub", None)
    if bs is None:
        bs = bench.add_subparsers(dest="bench_command", required=True)
        bench._t2_sub = bs
    p = bs.add_parser("separation", help="SDR per stem per model on Slakh and CH own stems")
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    p.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    p.add_argument("--slakh-root", type=Path, default=None)
    p.add_argument("--slakh-limit", type=int, default=None, help="first N Slakh tracks only")
    p.add_argument("--ch-subset", type=Path, default=None)
    p.add_argument("--ch-n", type=int, default=None,
                   help="stratified sample of N CH songs (default: all)")  # fmt: skip
    p.add_argument("--keys-share", type=float, default=0.4,
                   help="share of CH slots for songs with a keys stem")  # fmt: skip
    p.add_argument("--seed", type=int, default=20261109)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--out", type=Path, default=None,
                   help="default T2_DATA/out/bench/separation")  # fmt: skip
    p.add_argument("--tag", default="full", help="name for selection/results files")
    p.add_argument("--report-only", action="store_true", help="aggregate cached scores only")
    p.set_defaults(func=run_bench)
