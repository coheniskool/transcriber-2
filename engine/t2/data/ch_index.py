"""Index the local Clone Hero library (read-only) and check chart/audio agreement.

Why: the library on M:\\_Organized holds ~8,000 songs, many with real multitrack
stems and human-authored charts. T5 (separation benchmark), S1 (style rules),
T15 and T20 all need one table of "what is in there, and can the chart be
trusted". Some folders hold a chart for a different song (plan f4), so every
checkable folder gets an audio-match score: the best normalised correlation
between the chart's note-onset train and the audio's onset-strength envelope
over offsets within +-2 s. The pass threshold is calibrated on known answers
(real Tier 1 pairs vs a chart paired with another song's audio).

Nothing here writes to the library. Caches, the parquet and split.json go
under the T2 data root (``datasets/``).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import subprocess
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from t2 import config
from t2.data import chartio
from t2.emit import emit

CACHE_VERSION = 2
ENV_VERSION = 3  # bump when the audio decode/envelope method changes
SR = 22050
HOP = 256
LAG_S = 2.0
LAG = round(LAG_S * SR / HOP)
WIN_S = 120.0
PAD_S = LAG_S + 0.5
FRAME_S = HOP / SR
N_WIN = int(WIN_S / FRAME_S)

ONSET_INSTS = ("guitar", "guitar_coop", "bass", "rhythm", "drums", "keys")
TRACKS = ("drums", "guitar", "bass", "rhythm", "keys", "vocals")
RB_OFFICIAL_ICONS = {
    "rb1", "rb2", "rb3", "rb4", "rb1dlc", "rb2dlc", "rb3dlc", "rb4dlc",
    "rbacdc", "rbbeatles", "rbgreenday", "rbtp", "rbtbr", "rblego", "rbdlc",
}  # fmt: skip
TIER2_ICONS = {"rbn", "ccc", "csc"}
OFFICIAL_CHARTERS = {"harmonix", "neversoft"}
EXCLUDE_WORDS = ("fortnite", "festival")


# ---------------------------------------------------------------- scanning


def scan_library(root: Path) -> list[Path]:
    """Return every folder under root that holds a song.ini or notes.mid/notes.chart."""
    out: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        low = {f.lower() for f in filenames}
        if "song.ini" in low or "notes.mid" in low or "notes.chart" in low:
            out.append(Path(dirpath))
    out.sort()
    return out


def folder_flags(rel: str, root_name: str) -> dict[str, bool]:
    """Flags derived from the folder path: ``[dupN]`` suffix, needs-review ancestry."""
    parts = [*rel.split("/"), root_name]
    import re

    return {
        "dup": any(re.search(r"\[dup\d*\]\s*$", p, re.IGNORECASE) for p in rel.split("/")),
        "needs_review": any("needs_review" in p.lower() for p in parts),
    }


def _sig(folder: Path) -> str:
    """Hash of names/sizes/mtimes of the files that feed the index."""
    items = []
    try:
        for e in sorted(os.scandir(folder), key=lambda e: e.name):
            n = e.name.lower()
            if n in ("song.ini", "notes.mid", "notes.chart") or chartio.stem_key(n):
                st = e.stat()
                items.append((n, st.st_size, st.st_mtime_ns))
    except OSError:
        pass
    return hashlib.sha1(repr((CACHE_VERSION, items)).encode()).hexdigest()


def _cache_paths(cache: Path, rel: str) -> tuple[Path, Path]:
    h = hashlib.sha1(rel.encode()).hexdigest()
    d = cache / h[:2]
    return d / f"{h}.json", d / f"{h}.npz"


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


# ---------------------------------------------------------------- metadata


def ogg_duration(path: Path) -> float | None:
    """Duration of an Ogg Vorbis/Opus file from its first and last page (two small reads).

    sf.info scans whole Opus files, which costs seconds per folder on the USB drive.
    """
    import struct

    with path.open("rb") as f:
        head = f.read(512)
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(max(0, size - 65536))
        tail = f.read()
    if not head.startswith(b"OggS"):
        return None
    nseg = head[26]
    payload = head[27 + nseg :]
    i = tail.rfind(b"OggS")
    if i < 0 or len(tail) < i + 14:
        return None
    granule = struct.unpack_from("<q", tail, i + 6)[0]
    if granule <= 0:
        return None
    if payload.startswith(b"OpusHead"):
        pre_skip = struct.unpack_from("<H", payload, 10)[0]
        return max(0.0, (granule - pre_skip) / 48000.0)
    if payload.startswith(b"vorbis"):
        rate = struct.unpack_from("<I", payload, 12)[0]
        return granule / rate if rate else None
    return None


def audio_duration(folder: Path, stems: dict[str, list[str]]) -> float | None:
    """Longest duration among the folder's audio files (Ogg read cheaply, others via soundfile)."""
    import soundfile as sf

    best = None
    for names in stems.values():
        for n in names:
            try:
                p = folder / n
                d = ogg_duration(p) if p.suffix.lower() in (".ogg", ".opus") else None
                if d is None:
                    info = sf.info(str(p))
                    d = info.frames / info.samplerate
            except Exception:  # noqa: BLE001, S112 - unreadable audio is reported elsewhere
                continue
            best = d if best is None else max(best, d)
    return best


def tier_of(charter: str, icon: str) -> tuple[int, bool, str]:
    """Return (tier, edited_official, excluded_reason); tier 3 is everything else."""
    edited = (not charter in OFFICIAL_CHARTERS) and any(o in charter for o in OFFICIAL_CHARTERS)
    reason = ""
    if any(w in charter or w in icon for w in EXCLUDE_WORDS):
        reason = "fortnite"
    elif icon.startswith("ghl") or icon == "ghtv" or "freestyle" in charter:
        reason = "ghl"
    if charter in OFFICIAL_CHARTERS or icon in RB_OFFICIAL_ICONS:
        tier = 1
    elif icon in TIER2_ICONS or edited:
        tier = 2
    else:
        tier = 3
    return tier, edited, reason


def index_meta(folder: Path, root: Path) -> tuple[dict[str, Any], dict[str, list[float]]]:
    """Build one index record (and chart onset trains) for a song folder. Never raises."""
    rel = folder.relative_to(root).as_posix() if folder != root else "."
    ini = chartio.parse_song_ini(folder / "song.ini") if (folder / "song.ini").is_file() else {}
    charter = chartio.clean_credit(ini.get("charter", "") or ini.get("frets", ""))
    icon = chartio.clean_credit(ini.get("icon", ""))
    artist = chartio.strip_tags(ini.get("artist", ""))
    title = chartio.strip_tags(ini.get("name", ""))
    if not artist and not title:
        # fall back to "Artist - Title" folder naming
        base = folder.name
        if " - " in base:
            artist, _, title = base.partition(" - ")
    stems = chartio.find_stems(folder)
    parsed = chartio.parse_chart_file(folder)
    flags = folder_flags(rel, root.name)
    tier, edited, excl = tier_of(charter, icon)
    adur = audio_duration(folder, stems)
    ini_len = None
    try:
        ini_len = float(ini["song_length"]) / 1000.0 if ini.get("song_length") else None
    except ValueError:
        pass
    rec: dict[str, Any] = {
        "id": rel,
        "path": str(folder),
        "chart_format": parsed.fmt if parsed else "",
        "chart_error": parsed.error if parsed else "",
        "artist": artist,
        "title": title,
        "album": chartio.strip_tags(ini.get("album", "")),
        "genre": chartio.strip_tags(ini.get("genre", "")),
        "year": chartio.strip_tags(ini.get("year", "")),
        "charter": charter,
        "icon": icon,
        "tier": tier,
        "edited_official": edited,
        "excluded_reason": excl,
        "dup": flags["dup"],
        "needs_review": flags["needs_review"],
        "audio_duration_s": round(adur, 2) if adur else None,
        "ini_length_s": ini_len,
        "chart_end_s": parsed.end_s if parsed else None,
        "duration_s": round(adur, 2) if adur else (ini_len or (parsed.end_s if parsed else None)),
        "stems": sorted(stems),
        "stem_files": {k: v for k, v in stems.items()},
        "has_separate_stems": any(k in stems for k in chartio.STEM_NAMES),
        "instruments": sorted(parsed.diffs) if parsed else [],
        "diffs": dict(parsed.diffs) if parsed else {},
        "note_counts": dict(parsed.counts) if parsed else {},
        "embedded_name": parsed.song_name if parsed else "",
        "name_mismatch": bool(parsed and chartio.names_disagree(title, parsed.song_name)),
    }
    return rec, (parsed.onsets if parsed else {})


def add_keys(rec: dict[str, Any]) -> dict[str, Any]:
    """Add normalised grouping keys (kept out of the cache so rules can change freely)."""
    rec["artist_key"] = chartio.norm_artist(rec["artist"])
    rec["artist_parts"] = chartio.artist_parts(rec["artist"])
    rec["song_key"] = f"{rec['artist_key']}|{chartio.norm_title(rec['title'])}"
    inst_stems = [k for k in chartio.STEM_NAMES if k in rec["stems"]]
    # a lone "guitar.ogg" is usually the whole mix, so it needs a backing track or a second stem
    rec["has_separate_stems"] = bool(inst_stems) and (
        "song" in rec["stems"] or len(inst_stems) >= 2
    )
    rec["name_mismatch"] = bool(
        rec["embedded_name"] and chartio.names_disagree(rec["title"], rec["embedded_name"])
    )
    return rec


def _meta_task(args: tuple[str, str, str]) -> tuple[str, dict[str, Any] | None, str]:
    """Worker: load or compute the metadata record for one folder (cached by file signature)."""
    folder_s, root_s, cache_s = args
    folder, root, cache = Path(folder_s), Path(root_s), Path(cache_s)
    rel = folder.relative_to(root).as_posix() if folder != root else "."
    jpath, _ = _cache_paths(cache, rel)
    sig = _sig(folder)
    if jpath.is_file():
        try:
            blob = json.loads(jpath.read_text(encoding="utf-8"))
            if blob.get("sig") == sig:
                return rel, blob["rec"], "cached"
        except (OSError, ValueError):
            pass
    try:
        rec, onsets = index_meta(folder, root)
    except Exception as e:  # noqa: BLE001 - one bad folder must not stop the run
        return rel, None, f"{type(e).__name__}: {e}"[:200]
    _atomic_write(jpath, json.dumps({"sig": sig, "rec": rec, "onsets": onsets}).encode("utf-8"))
    return rel, rec, "new"


# ---------------------------------------------------------------- audio match


def _read_window(path: Path, start_s: float, dur_s: float) -> np.ndarray:
    """Decode [start, start+dur] of a file to mono float32 at SR (zero padded in front if start < 0).

    Uses ffmpeg: libsndfile cannot seek (or sometimes even decode) a large share of the
    library's Opus stems ("file is malformed"), which silently produced empty audio.
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg not found on PATH")
    lead = 0
    if start_s < 0:
        lead = round(-start_s * SR)
        dur_s += start_s
        start_s = 0.0
    cmd = [ffmpeg, "-v", "error", "-nostdin", "-ss", f"{start_s:.3f}", "-t", f"{dur_s:.3f}",
           "-i", str(path), "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]  # fmt: skip
    r = subprocess.run(cmd, capture_output=True, check=False, timeout=120)
    if r.returncode != 0 or not r.stdout:
        raise RuntimeError(f"ffmpeg failed ({r.returncode}): {r.stderr[:120]!r}")
    y = np.frombuffer(r.stdout, np.float32)
    if lead:
        y = np.concatenate([np.zeros(lead, np.float32), y])
    return y


def _envelope(
    files: list[Path], start_s: float, dur_s: float
) -> tuple[np.ndarray | None, int, int]:
    """Onset-strength envelope of the summed files over a window, plus (files ok, files tried).

    Frame t corresponds to time start + t * FRAME_S.
    """
    import librosa

    n = round(dur_s * SR)
    mix = np.zeros(n, np.float32)
    n_ok = 0
    for p in files:
        try:
            y = _read_window(p, start_s, dur_s)
        except Exception:  # noqa: BLE001, S112 - an unreadable stem is counted, not fatal
            continue
        m = min(n, y.size)
        if m:
            mix[:m] += y[:m]
            n_ok += 1
    if not n_ok or not np.any(mix):
        return None, n_ok, len(files)
    env = librosa.onset.onset_strength(y=mix, sr=SR, hop_length=HOP)
    n_fr = int(dur_s / FRAME_S)
    out = np.zeros(n_fr, np.float32)
    out[: min(n_fr, env.size)] = env[:n_fr]
    return out, n_ok, len(files)


def choose_window(duration_s: float | None) -> float:
    """Start time (s) of the analysed 120 s window: skip the intro when the song is long."""
    if not duration_s:
        return 15.0
    return float(max(0.0, min(15.0, duration_s - WIN_S)))


def _audio_task(args: tuple[str, str, str]) -> tuple[str, str]:
    """Worker: compute and cache the envelopes for one folder; failures are reported, not raised."""
    try:
        return _audio_task_inner(args)
    except Exception as e:  # noqa: BLE001 - one bad folder (or a memory spike) must not stop the run
        return args[0], f"error {type(e).__name__}"


def _audio_task_inner(args: tuple[str, str, str]) -> tuple[str, str]:
    rel, folder_s, cache_s = args
    folder, cache = Path(folder_s), Path(cache_s)
    jpath, npath = _cache_paths(cache, rel)
    sig = _sig(folder)
    try:
        blob = json.loads(jpath.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return rel, "no-meta"
    if blob.get("sig") != sig:
        return rel, "stale-meta"
    if npath.is_file():
        try:
            with np.load(npath) as z:
                if str(z["sig"]) == sig and int(z["ver"]) == ENV_VERSION:
                    return rel, "cached"
        except Exception:  # noqa: BLE001, S110
            pass
    rec = blob["rec"]
    stems: dict[str, list[str]] = rec["stem_files"]
    start = choose_window(rec["duration_s"])
    w0, wd = start - PAD_S, WIN_S + 2 * PAD_S
    mix_files = [
        folder / n for k, names in stems.items() if k not in ("crowd", "preview") for n in names
    ]
    drum_names = stems.get("drums", [])
    if len(drum_names) > 1 and "drums.ogg" in drum_names:
        drum_names = ["drums.ogg"]
    t0 = time.time()
    mix, mix_ok, mix_n = _envelope(mix_files, w0, wd) if mix_files else (None, 0, 0)
    drums, dr_ok, dr_n = (
        _envelope([folder / n for n in drum_names], w0, wd) if drum_names else (None, 0, 0)
    )
    arrays: dict[str, Any] = {
        "sig": np.array(sig), "ver": np.array(ENV_VERSION), "start": np.array(start),
        "files": np.array([mix_ok, mix_n, dr_ok, dr_n]),
    }  # fmt: skip
    if mix is not None:
        arrays["mix"] = mix.astype(np.float16)
    if drums is not None:
        arrays["drums"] = drums.astype(np.float16)
    npath.parent.mkdir(parents=True, exist_ok=True)
    tmp = npath.with_name(npath.name + f".{os.getpid()}.tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, npath)
    return rel, f"ok {time.time() - t0:.1f}s"


def onset_train(onsets: list[float], start_s: float) -> np.ndarray | None:
    """Smoothed, z-scored impulse train over the analysis window; None if too few onsets."""
    t = np.asarray(onsets, np.float64)
    t = t[(t >= start_s) & (t < start_s + WIN_S)]
    if t.size < 8:
        return None
    fr = np.round((t - start_s) / FRAME_S).astype(int)
    fr = fr[(fr >= 0) & (fr < N_WIN)]
    c = np.zeros(N_WIN, np.float64)
    np.add.at(c, fr, 1.0)
    k = np.exp(-0.5 * (np.arange(-6, 7) / 2.0) ** 2)
    c = np.convolve(c, k, mode="same")
    c -= c.mean()
    sd = c.std()
    return c / sd if sd > 0 else None


def match_score(chart_c: np.ndarray, env: np.ndarray) -> tuple[float, float]:
    """Return (best normalised cross-correlation, offset seconds) over +-LAG frames.

    ``env`` spans the window padded by LAG frames each side (it is 2*pad longer).
    A positive offset means the audio event comes later than the chart event.
    """
    from scipy.signal import fftconvolve

    e = env.astype(np.float64)
    pad = (e.size - N_WIN) // 2
    lag = min(LAG, pad)
    e = e[pad - lag : pad + N_WIN + lag]
    num = fftconvolve(e, chart_c[::-1], mode="valid")  # length 2*lag+1
    cs = np.concatenate([[0.0], np.cumsum(e)])
    cs2 = np.concatenate([[0.0], np.cumsum(e * e)])
    idx = np.arange(num.size)
    s1 = cs[idx + N_WIN] - cs[idx]
    s2 = cs2[idx + N_WIN] - cs2[idx]
    var = s2 / N_WIN - (s1 / N_WIN) ** 2
    sd = np.sqrt(np.maximum(var, 1e-12))
    ncc = num / (N_WIN * sd)
    k = int(np.argmax(ncc))
    return float(ncc[k]), float((k - lag) * FRAME_S)


def union_onsets(onsets: dict[str, list[float]]) -> list[float]:
    """Merge onset times of all note instruments (rounded to 10 ms) into one sorted list."""
    s: set[float] = set()
    for inst in ONSET_INSTS:
        for t in onsets.get(inst, []):
            s.add(round(t, 2))
    return sorted(s)


def load_pairs(cache: Path, recs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Load cached onset trains and envelopes for records that have them."""
    out: dict[str, dict[str, Any]] = {}
    for r in recs:
        jpath, npath = _cache_paths(cache, r["id"])
        if not (jpath.is_file() and npath.is_file()):
            continue
        try:
            blob = json.loads(jpath.read_text(encoding="utf-8"))
            with np.load(npath) as z:
                if str(z["sig"]) != blob["sig"] or int(z["ver"]) != ENV_VERSION:
                    continue
                start = float(z["start"])
                item: dict[str, Any] = {"start": start, "files": [int(v) for v in z["files"]]}
                on = blob["onsets"]
                if "mix" in z.files:
                    item["mix_env"] = z["mix"]
                    item["mix_c"] = onset_train(union_onsets(on), start)
                if "drums" in z.files and on.get("drums"):
                    item["drums_env"] = z["drums"]
                    item["drums_c"] = onset_train(on["drums"], start)
                out[r["id"]] = item
        except Exception:  # noqa: BLE001, S112
            continue
    return out


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Probability that a random positive outscores a random negative (rank statistic)."""
    if not len(pos) or not len(neg):
        return float("nan")
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort() + 1.0
    # average ties
    order = np.argsort(allv, kind="mergesort")
    sorted_v = allv[order]
    i = 0
    while i < len(sorted_v):
        j = i
        while j + 1 < len(sorted_v) and sorted_v[j + 1] == sorted_v[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    rp = ranks[: len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _complete(p: dict[str, Any], method: str) -> bool:
    """True when every audio file feeding this method's envelope decoded."""
    f = p.get("files") or [0, 0, 0, 0]
    ok, tot = (f[0], f[1]) if method == "mix" else (f[2], f[3])
    return tot > 0 and ok == tot


def calibrate(
    pairs: dict[str, dict[str, Any]],
    recs_by_id: dict[str, dict[str, Any]],
    seed: int = 0,
    n_neg: int = 5,
    fpr: float = 0.01,
) -> dict[str, Any]:
    """Pick score thresholds from known answers.

    Positives: Tier 1 songs whose charter is exactly harmonix/neversoft (chart and
    audio of the same song) with every audio file decoded. Negatives: the same chart
    scored against the audio of ``n_neg`` other such songs by other artists. Threshold =
    the (1 - fpr) quantile of negatives per method, so about ``fpr`` of wrong-song
    pairs would pass that method. The song-level rule is "either method passes", so
    its own rates are measured too (``either``).
    """
    rng = random.Random(seed)
    result: dict[str, Any] = {"fpr_target": fpr, "n_neg_per_pos": n_neg, "methods": {}}
    ids_by: dict[str, list[str]] = {}
    for method in ("mix", "drums"):
        ids_by[method] = [
            i
            for i, p in pairs.items()
            if recs_by_id[i]["charter"] in OFFICIAL_CHARTERS
            and f"{method}_env" in p
            and p.get(f"{method}_c") is not None
            and _complete(p, method)
        ]

    def draw(i: str, pool: list[str]) -> list[str]:
        cand = rng.sample(pool, min(len(pool), n_neg + 6))
        return [j for j in cand if recs_by_id[j]["artist_key"] != recs_by_id[i]["artist_key"]][
            :n_neg
        ]

    neg_pairs: dict[str, dict[str, list[str]]] = {}
    for method, ids in ids_by.items():
        pos, neg = [], []
        neg_pairs[method] = {}
        for i in ids:
            p = pairs[i]
            s, _ = match_score(p[f"{method}_c"], p[f"{method}_env"])
            pos.append(s)
            neg_pairs[method][i] = draw(i, ids)
            for j in neg_pairs[method][i]:
                ns, _ = match_score(p[f"{method}_c"], pairs[j][f"{method}_env"])
                neg.append(ns)
        pos_a, neg_a = np.array(pos), np.array(neg)
        if len(pos_a) < 20 or len(neg_a) < 20:
            result["methods"][method] = {
                "n_pos": len(pos_a),
                "n_neg": len(neg_a),
                "threshold": None,
            }
            continue
        thr = float(np.quantile(neg_a, 1 - fpr))
        q = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
        result["methods"][method] = {
            "n_pos": len(pos_a),
            "n_neg": len(neg_a),
            "auc": round(auc(pos_a, neg_a), 5),
            "threshold": round(thr, 4),
            "tpr_at_threshold": round(float((pos_a >= thr).mean()), 4),
            "pos_quantiles": {str(k): round(float(np.quantile(pos_a, k)), 4) for k in q},
            "neg_quantiles": {str(k): round(float(np.quantile(neg_a, k)), 4) for k in q},
        }
    thr_m = {m: v.get("threshold") for m, v in result["methods"].items()}
    both = [i for i in ids_by["mix"] if i in set(ids_by["drums"])]
    if all(thr_m.values()) and len(both) >= 20:
        pos_pass = neg_pass = n_neg_total = 0
        for i in both:
            p = pairs[i]
            pos_pass += any(
                match_score(p[f"{m}_c"], p[f"{m}_env"])[0] >= thr_m[m] for m in ("mix", "drums")
            )
            for j in draw(i, both):
                n_neg_total += 1
                neg_pass += any(
                    match_score(p[f"{m}_c"], pairs[j][f"{m}_env"])[0] >= thr_m[m]
                    for m in ("mix", "drums")
                )
        result["either"] = {
            "n_pos": len(both),
            "n_neg": n_neg_total,
            "tpr": round(pos_pass / len(both), 4),
            "fpr": round(neg_pass / max(1, n_neg_total), 4),
        }
    return result


def apply_scores(
    recs: list[dict[str, Any]], pairs: dict[str, dict[str, Any]], calib: dict[str, Any]
) -> None:
    """Fill the match_* fields of each record in place from cached envelopes and thresholds.

    A song passes when either method (drums stem vs drums chart, or full mix vs all
    charts) scores above its calibrated threshold.
    """
    thr = {m: v.get("threshold") for m, v in calib["methods"].items()}
    for r in recs:
        r.update(
            match_status="", match_method="", match_score=None, match_score_mix=None,
            match_score_drums=None, match_offset_s=None, match_pass=False,
            audio_partial=False,
        )  # fmt: skip
        if r["dup"] or r["needs_review"]:
            r["match_status"] = "skipped-flag"
            continue
        if not r["chart_format"]:
            r["match_status"] = "no-chart"
            continue
        p = pairs.get(r["id"])
        if p is None:
            r["match_status"] = "unchecked"
            continue
        f = p.get("files") or [0, 0, 0, 0]
        r["audio_partial"] = bool((f[1] and f[0] < f[1]) or (f[3] and f[2] < f[3]))
        res = {}
        for m in ("mix", "drums"):
            if f"{m}_env" in p and p.get(f"{m}_c") is not None:
                res[m] = match_score(p[f"{m}_c"], p[f"{m}_env"])
        if not res:
            has_env = "mix_env" in p or "drums_env" in p
            r["match_status"] = "no-onsets" if has_env else "no-audio"
            continue
        if "mix" in res:
            r["match_score_mix"] = round(res["mix"][0], 4)
        if "drums" in res:
            r["match_score_drums"] = round(res["drums"][0], 4)
        passed = [m for m in res if thr.get(m) is not None and res[m][0] >= thr[m]]
        m = passed[0] if passed else ("drums" if "drums" in res else "mix")
        if "mix" in passed and "drums" in passed:
            m = max(passed, key=lambda k: res[k][0] / thr[k])
        r["match_method"] = m
        r["match_score"] = round(res[m][0], 4)
        r["match_offset_s"] = round(res[m][1], 3)
        if any(thr.get(k) is None for k in res):
            r["match_status"] = "uncalibrated"
        else:
            r["match_pass"] = bool(passed)
            r["match_status"] = "pass" if passed else "fail"


# ---------------------------------------------------------------- splits


def _components(recs: list[dict[str, Any]]) -> dict[str, str]:
    """Union-find over artist names so every collaboration stays in one component."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in recs:
        parts = r["artist_parts"] or [""]
        for a in parts:
            find(a)
        for a in parts[1:]:
            parent[find(a)] = find(parts[0])
    return {a: find(a) for a in parent}


def eligible(r: dict[str, Any]) -> bool:
    """Frozen-test eligibility: separate stems, passes the match check, not flagged."""
    return bool(
        r.get("match_pass") and r["has_separate_stems"] and not r["dup"] and not r["needs_review"]
        and not r["excluded_reason"] and not r.get("audio_partial")
    )  # fmt: skip


def build_splits(
    recs: list[dict[str, Any]],
    prior: dict[str, Any] | None = None,
    seed: int = 20261108,
    frac: tuple[float, float] = (0.10, 0.10),
    min_test_eligible: int = 40,
) -> dict[str, Any]:
    """Artist-disjoint train/val/test split; all versions of a song share a split.

    Artists that appear together in a credit are one component and move together.
    ``prior`` (an earlier split.json) keeps old assignments stable and keeps the
    frozen test list; new artists are drawn fresh.
    """
    comp_of = _components(recs)
    comp_artists: dict[str, set[str]] = defaultdict(set)
    for a, c in comp_of.items():
        comp_artists[c].add(a)
    comp_songs: dict[str, set[str]] = defaultdict(set)
    comp_elig: dict[str, set[str]] = defaultdict(set)
    for r in recs:
        c = comp_of[(r["artist_parts"] or [""])[0]]
        comp_songs[c].add(r["song_key"])
        if eligible(r):
            comp_elig[c].add(r["song_key"])
    prior_art = (prior or {}).get("artist_split", {})
    assigned: dict[str, str] = {}
    order = {"test": 0, "val": 1, "train": 2}
    for c, arts in comp_artists.items():
        have = [prior_art[a] for a in arts if a in prior_art]
        if have:
            assigned[c] = min(have, key=lambda s: order[s])
    total_songs = len({r["song_key"] for r in recs})
    target = {"test": frac[0] * total_songs, "val": frac[1] * total_songs}
    load = {"test": 0, "val": 0}
    for c, s in assigned.items():
        if s in load:
            load[s] += len(comp_songs[c])
    rng = random.Random(seed)
    fresh = sorted(c for c in comp_artists if c not in assigned)
    rng.shuffle(fresh)
    unknown = comp_of.get("")
    for c in fresh:
        if c == unknown:  # songs with no artist never go to evaluation
            assigned[c] = "train"
            continue
        w = len(comp_songs[c])
        for s in ("test", "val"):
            if load[s] < target[s] and load[s] + w <= target[s] * 1.25 + 2:
                assigned[c] = s
                load[s] += w
                break
        else:
            assigned[c] = "train"

    # make sure the frozen test set has enough eligible songs
    def test_eligible() -> int:
        return sum(len(comp_elig[c]) for c, s in assigned.items() if s == "test")

    if not (prior or {}).get("test_frozen"):
        movable = sorted(
            (c for c, s in assigned.items() if s == "train" and comp_elig[c] and c != unknown),
            key=lambda c: (len(comp_songs[c]), c),
        )
        rng.shuffle(movable)
        while test_eligible() < min_test_eligible and movable:
            assigned[movable.pop()] = "test"
    artist_split = {a: assigned[comp_of[a]] for a in comp_of if a}
    folder_split, song_split = {}, {}
    for r in recs:
        s = assigned[comp_of[(r["artist_parts"] or [""])[0]]]
        folder_split[r["id"]] = s
        song_split[r["song_key"]] = s
    if (prior or {}).get("test_frozen"):
        frozen = prior["test_frozen"]
    else:
        best: dict[str, dict[str, Any]] = {}
        for r in recs:
            if folder_split[r["id"]] == "test" and eligible(r):
                cur = best.get(r["song_key"])
                rank = (r["tier"] != 1, -len(r["stems"]), r["id"])
                if cur is None or rank < cur["rank"]:
                    best[r["song_key"]] = {"rank": rank, "r": r}
        frozen = [
            {
                "id": b["r"]["id"],
                "song_key": k,
                "artist": b["r"]["artist"],
                "title": b["r"]["title"],
            }
            for k, b in sorted(best.items())
        ]
    cnt = Counter(song_split.values())
    return {
        "version": 1,
        "seed": seed,
        "created": time.strftime("%Y-%m-%d"),
        "fractions_of_songs": {"test": frac[0], "val": frac[1]},
        "counts_songs": dict(cnt),
        "counts_folders": dict(Counter(folder_split.values())),
        "artist_split": artist_split,
        "song_split": song_split,
        "folder_split": folder_split,
        "test_frozen": frozen,
    }


def check_splits(recs: list[dict[str, Any]], split: dict[str, Any]) -> list[str]:
    """Return a list of problems (empty when the split is sound)."""
    problems = []
    seen: dict[str, str] = {}
    for r in recs:
        s = split["folder_split"][r["id"]]
        for a in r["artist_parts"]:
            if a and seen.setdefault(a, s) != s:
                problems.append(f"artist {a!r} in {seen[a]} and {s}")
        if split["song_split"][r["song_key"]] != s:
            problems.append(f"song {r['song_key']!r} versions split")
    return problems


# ---------------------------------------------------------------- orchestration


def _par_map(fn, tasks: list, workers: int, label: str, every: int = 250):
    """Run ``fn`` over tasks in processes, emitting progress; yields results."""
    done = 0
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(fn, t) for t in tasks]
        for f in as_completed(futs):
            done += 1
            if done % every == 0 or done == len(tasks):
                el = time.time() - t0
                emit(type="progress", stage=label, done=done, total=len(tasks),
                     elapsed_s=round(el), eta_s=round(el / done * (len(tasks) - done)))  # fmt: skip
            yield f.result()


def priority_ids(recs: list[dict[str, Any]]) -> list[str]:
    """Folders worth auditing first: separate stems, or exact Tier 1 (not flagged)."""
    out = []
    for r in recs:
        if r["dup"] or r["needs_review"] or not r["chart_format"] or not r["stems"]:
            continue
        if r["has_separate_stems"] or r["charter"] in OFFICIAL_CHARTERS:
            out.append(r["id"])
    return out


def summarize(recs: list[dict[str, Any]], calib: dict[str, Any]) -> dict[str, Any]:
    """Counts the task asks for: tiers, match results, per-instrument counts with stems."""
    ok = [r for r in recs if eligible(r)]
    by_song: dict[str, dict[str, Any]] = {}
    for r in ok:
        by_song.setdefault(r["song_key"], r)
    per_inst = {}
    for inst in (*TRACKS, "guitar_coop", "ghl_guitar", "pro_guitar", "pro_keys"):
        has = [r for r in ok if inst in r["instruments"]]
        has_stem = [r for r in has if inst in r["stems"]]
        per_inst[inst] = {
            "folders_with_any_stems": len(has),
            "songs_with_any_stems": len({r["song_key"] for r in has}),
            "folders_with_own_stem": len(has_stem),
            "songs_with_own_stem": len({r["song_key"] for r in has_stem}),
        }
    return {
        "folders": len(recs),
        "songs_unique": len({r["song_key"] for r in recs}),
        "flags": {
            "dup": sum(r["dup"] for r in recs),
            "needs_review": sum(r["needs_review"] for r in recs),
        },
        "chart_format": dict(Counter(r["chart_format"] or "none" for r in recs)),
        "tiers": dict(Counter(f"tier{r['tier']}" for r in recs)),
        "edited_official": sum(r["edited_official"] for r in recs),
        "excluded_reason": dict(
            Counter(r["excluded_reason"] for r in recs if r["excluded_reason"])
        ),
        "has_separate_stems": sum(r["has_separate_stems"] for r in recs),
        "match_status": dict(Counter(r["match_status"] for r in recs)),
        "name_mismatch": sum(r["name_mismatch"] for r in recs),
        "eligible_folders": len(ok),
        "eligible_songs": len(by_song),
        "eligible_by_tier": dict(Counter(f"tier{r['tier']}" for r in ok)),
        "per_instrument_eligible": per_inst,
        "calibration": calib,
    }


def separation_subset(recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Songs with drums, bass, guitar and vocals stems that pass the match check (one folder each)."""
    need = {"drums", "bass", "guitar", "vocals"}
    best: dict[str, dict[str, Any]] = {}
    for r in recs:
        if eligible(r) and need <= set(r["stems"]):
            cur = best.get(r["song_key"])
            if cur is None or (r["tier"], r["id"]) < (cur["tier"], cur["id"]):
                best[r["song_key"]] = r
    return [
        {"id": r["id"], "path": r["path"], "artist": r["artist"], "title": r["title"],
         "tier": r["tier"], "stems": r["stems"], "duration_s": r["duration_s"]}
        for _, r in sorted(best.items())
    ]  # fmt: skip


def run_index(
    root: Path,
    audio: str = "priority",
    workers: int | None = None,
    max_audio: int | None = None,
    out_dir: Path | None = None,
    refreeze: bool = False,
) -> dict[str, Any]:
    """Full pipeline: scan, metadata, audio envelopes, calibration, scores, splits, outputs."""
    import pandas as pd

    root = Path(root)
    out = out_dir or config.datasets_dir()
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "ch-cache"
    workers = workers or max(1, (os.cpu_count() or 4) - 2)
    t0 = time.time()
    folders = scan_library(root)
    emit(type="info", stage="scan", folders=len(folders), seconds=round(time.time() - t0, 1))
    tasks = [(str(f), str(root), str(cache)) for f in folders]
    recs, errors = [], []
    for rel, rec, status in _par_map(_meta_task, tasks, workers, "metadata"):
        if rec is None:
            errors.append({"id": rel, "error": status})
        else:
            recs.append(rec)
    recs = [add_keys(r) for r in sorted(recs, key=lambda r: r["id"])]
    emit(type="info", stage="metadata", records=len(recs), errors=len(errors),
         seconds=round(time.time() - t0, 1))  # fmt: skip

    if audio != "none":
        ids = priority_ids(recs) if audio == "priority" else [
            r["id"] for r in recs
            if not r["dup"] and not r["needs_review"] and r["chart_format"] and r["stems"]
        ]  # fmt: skip
        if max_audio:
            ids = ids[:max_audio]
        by_id = {r["id"]: r for r in recs}
        atasks = [(i, by_id[i]["path"], str(cache)) for i in ids]
        ta = time.time()
        stat = Counter()
        for _rel, st in _par_map(_audio_task, atasks, workers, "audio", every=100):
            stat[st.split()[0]] += 1
        emit(type="info", stage="audio", checked=len(atasks), statuses=dict(stat),
             seconds=round(time.time() - ta, 1))  # fmt: skip

    by_id = {r["id"]: r for r in recs}
    pairs = load_pairs(cache, [r for r in recs if not r["dup"] and not r["needs_review"]])
    calib = calibrate(pairs, by_id)
    apply_scores(recs, pairs, calib)
    for r in recs:
        r["name_mismatch"] = bool(r["name_mismatch"])

    split_path = out / "split.json"
    prior = None
    if split_path.is_file() and not refreeze:
        try:
            prior = json.loads(split_path.read_text(encoding="utf-8"))
        except ValueError:
            prior = None
    split = build_splits(recs, prior)
    problems = check_splits(recs, split)
    if problems:
        raise RuntimeError(f"split invariant broken: {problems[:3]}")
    for r in recs:
        r["split"] = split["folder_split"][r["id"]]
    sep = separation_subset(recs)
    sep_ids = {s["id"] for s in sep}
    frozen_ids = {s["id"] for s in split["test_frozen"]}
    for r in recs:
        r["sep_subset"] = r["id"] in sep_ids
        r["test_frozen"] = r["id"] in frozen_ids

    write_parquet(recs, out / "ch-index.parquet")
    split_path.write_text(json.dumps(split, indent=1), encoding="utf-8")
    (out / "ch-separation-subset.json").write_text(json.dumps(sep, indent=1), encoding="utf-8")
    summ = summarize(recs, calib)
    summ.update(split_counts=split["counts_songs"], test_frozen=len(split["test_frozen"]),
                separation_subset=len(sep), errors=errors[:20], n_errors=len(errors),
                seconds=round(time.time() - t0, 1))  # fmt: skip
    (out / "ch-index-summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    (out / "ch-calibration.json").write_text(json.dumps(calib, indent=1), encoding="utf-8")
    emit(type="done", command="data index-ch", **{k: summ[k] for k in
         ("folders", "eligible_songs", "test_frozen", "separation_subset", "seconds")})  # fmt: skip
    _ = pd
    return summ


def write_parquet(recs: list[dict[str, Any]], path: Path) -> None:
    """Write records to parquet: list/dict fields flattened to columns."""
    import pandas as pd

    rows = []
    for r in recs:
        d = {
            k: v
            for k, v in r.items()
            if k not in ("stem_files", "diffs", "note_counts", "artist_parts")
        }
        d["artist_parts"] = list(r["artist_parts"])
        d["stem_files"] = json.dumps(r["stem_files"])
        for t in (*TRACKS, "guitar_coop"):
            d[f"diffs_{t}"] = r["diffs"].get(t, "")
            d[f"notes_{t}"] = r["note_counts"].get(t, 0)
        rows.append(d)
    pd.DataFrame(rows).to_parquet(path, index=False)


def register(sub: Any) -> None:
    """Add ``t2 data index-ch`` to the CLI (shares the ``data`` command with other indexers)."""
    data_p = sub.choices.get("data") or sub.add_parser("data", help="dataset indexing and prep")
    ds = getattr(data_p, "_t2_sub", None)
    if ds is None:
        ds = data_p.add_subparsers(dest="data_command", required=True)
        data_p._t2_sub = ds
    p = ds.add_parser(
        "index-ch", help="index a Clone Hero library (read-only) with audio-match check"
    )
    p.add_argument("library_root", type=Path)
    p.add_argument("--audio", choices=["none", "priority", "all"], default="priority",
                   help="which folders get the audio-match check (priority = separate stems + Tier 1)")  # fmt: skip
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--max-audio", type=int, default=None, help="cap folders audio-checked this run")
    p.add_argument(
        "--out", type=Path, default=None, help="output folder (default T2_DATA/datasets)"
    )
    p.add_argument("--refreeze", action="store_true", help="ignore the existing split.json")
    p.set_defaults(func=_cmd)


def _cmd(args: Any) -> int:
    run_index(args.library_root, audio=args.audio, workers=args.workers,
              max_audio=args.max_audio, out_dir=args.out, refreeze=args.refreeze)  # fmt: skip
    return 0
