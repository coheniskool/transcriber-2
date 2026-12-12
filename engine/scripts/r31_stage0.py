"""R31 Stage 0 (CPU): R15 lane re-score, inter-charter ceiling and pro-track oracle, with the Gate 0 verdict.

Writes `<out>/result.{md,json}` (default `T2_DATA/out/r31/stage0`); `result.md` starts with the verdict.

1. R31a re-score: the R15 guitar/bass predictions on R13's locked sets with the new lane metrics. Scoring only,
   aggregates only: no per-song value, song name or lane is written or printed.
2. Inter-charter agreement on train/val songs charted by two or more charters (never a test-split song). The two
   charts are aligned by one constant offset after each chart's own tempo map gives seconds; a pair whose onsets
   then match on less than `MIN_MATCH` of the smaller chart is taken as another recording or edit and left out;
   near-identical pairs are taken as copies and left out of the headline.
3. Pro-track oracle on train/val songs with RB3 pro guitar/bass: the exact pitch predicts the 5-fret lanes of the
   same charter's chart (STRUM's rule mapper, a windowed quantile mapper, a logistic baseline with 5 folds by
   artist). The same mappers on basic-pitch pitches from the chart's own stem, at the same onsets, give the share
   of the gap that is audio pitch error.

Resumable: basic-pitch output is cached per stem under `<out>/pitch-cache`; everything else is recomputed in
minutes. Exit 1 if any song failed (the result is still written and counts the failures).

Usage (cwd = engine/):  PYTHONPATH=. python scripts/r31_stage0.py [--limit N] [--skip-r15] [--skip-audio] [--out DIR]
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from t2 import config
from t2.bench import a2_metrics as a2
from t2.bench import eval_stats as st
from t2.data.chartio import clean_credit, parse_song_ini
from t2.overrides.chart_ref import read_chart_part
from t2.schema.events import OPEN, Note

PARTS = ("guitar", "bass")
R15_REPORT = Path(r"F:\transcriber-2\out\r15\report\report.json")
SETS = Path(r"F:\transcriber-2\sets\r13")

# Gate 0 (R31-design section 6), per part
MIN_CHARTER_ACC = 0.60
MIN_CHARTER_LIFT = 0.15
MIN_ORACLE_LIFT = 0.10

MIN_NOTES = 50  # a chart part with fewer notes is not compared
MIN_MATCH = 0.50  # inter-charter alignment: matched onsets / smaller chart
SENSITIVITY_MATCH = 0.70
COPY_LEVEL = 0.99  # onset F1 and lane accuracy at or above this: the same chart twice
WINDOW_S = 4.0  # quantile mapper: +-4 s (an 8 s window)
RANK_S = 8.0  # logistic feature: pitch rank in +-8 s
CHORD_S = 0.005
MIN_AUDIO_HIT = (
    0.30  # pro onsets with a basic-pitch note start within 50 ms, else the stem is not usable
)

# Pro track: Expert notes 96.. are strings low to high, velocity - 100 = fret, channel 1 = arpeggio ghost
PRO_TRACKS = {
    "guitar": ("PART REAL_GUITAR_22", "PART REAL_GUITAR"),
    "bass": ("PART REAL_BASS_22", "PART REAL_BASS"),
}
STRINGS = {"guitar": (40, 45, 50, 55, 59, 64), "bass": (28, 33, 38, 43)}
TUNING_KEY = {"guitar": "real_guitar_tuning", "bass": "real_bass_tuning"}
MAPPERS = ("rule", "quantile", "logistic")
ROW_KEYS = (*a2.LANE_STAT_KEYS, "direction", "direction_chance")


# ── index ───────────────────────────────────────────────────────────────────────


def load_index():
    import pandas as pd

    return pd.read_parquet(config.datasets_dir() / "ch-index.parquet")


def locked_ids() -> set[str]:
    files = sorted(SETS.glob("*-locked.json"))
    if not files:
        raise FileNotFoundError(f"no locked manifests in {SETS}: cannot prove they are excluded")
    return {i for f in files for i in json.loads(f.read_text(encoding="utf-8"))["ids"]}


def train_val(df):
    """Rows that are train or val in every way: no test row of the same song, no locked id."""
    locked = locked_ids()
    bad = set(df[(df.split == "test") | df.test_frozen | df.id.isin(locked)].song_key)
    d = df[df.split.isin(["train", "val"]) & ~df.song_key.isin(bad) & (df.chart_error == "")]
    assert not set(d.id) & locked
    return d.sort_values("id")


# ── shared scoring ──────────────────────────────────────────────────────────────


def metrics_row(ref: list[Note], pred: list[Note], offset_s: float = 0.0) -> dict:
    out = a2.lane_stats(ref, pred, offset_s)
    ff = a2.five_fret_metrics(ref, pred, offset_s, tols_s=())
    out["direction"], out["direction_chance"] = ff.direction_agreement, ff.direction_chance
    return out


def mean_row(rows: list[dict]) -> dict:
    """Unweighted mean over several rows (pairs or directions of one song); None values are skipped."""
    out = {}
    for k in ROW_KEYS:
        v = [r[k] for r in rows if r.get(k) is not None]
        out[k] = float(np.mean(v)) if v else None
    return out


def summarise(rows: list[dict]) -> dict:
    """Mean over songs with a bootstrap 95% interval, per metric."""
    return {
        "n_songs": len(rows),
        **{k: st.bootstrap_mean([r[k] for r in rows if r.get(k) is not None]) for k in ROW_KEYS},
    }


# ── 1. R15 re-score (locked, aggregate only) ────────────────────────────────────


def rescore_r15(report: Path, paths: dict[str, str]) -> dict:
    from t2.bench.canon import canonicalise
    from t2.bench.eval_run import load_pred_track

    rep = json.loads(report.read_text(encoding="utf-8"))
    groups: dict[tuple[str, str], list[dict]] = {}
    stored: dict[tuple[str, str], list[float]] = {}
    failed: Counter = Counter()
    for e in rep["T8"]:
        part, a = e["instrument"], e["offset"].get("a")
        if part not in PARTS or a is None or not e["score"].get("scored"):
            continue
        try:
            ref = canonicalise(
                read_chart_part(Path(paths[e["song"]]), part, raw_sustains=True).track
            )
            track = load_pred_track(Path(e["analysis"]), part)
            pred = canonicalise(track, side="prediction").notes if track else []
            key = (part, e["arm"])
            groups.setdefault(key, []).append(metrics_row(ref.notes, pred, a))
            old = (e["score"].get("lane_accuracy") or {}).get("value")
            if old is not None:
                stored.setdefault(key, []).append(old)
        except Exception as err:  # noqa: BLE001 - locked data: count by type, never name the song
            failed[type(err).__name__] += 1
    out = {
        f"{part}/{arm}": {
            **summarise(rows),
            "r15_stored_lane_accuracy": float(np.mean(stored[(part, arm)]))
            if stored.get((part, arm))
            else None,
        }
        for (part, arm), rows in sorted(groups.items())
    }
    return {"groups": out, "n_failed": sum(failed.values()), "failed_by_type": dict(failed)}


# ── 2. inter-charter agreement ──────────────────────────────────────────────────


def load_chart(path: str) -> dict:
    """part -> Note list (drums: onsets only), for the parts the chart has."""
    out = {}
    for part in (*PARTS, "drums"):
        try:
            t = read_chart_part(Path(path), part, raw_sustains=True).track
        except (FileNotFoundError, ValueError):
            continue
        if part == "drums":
            notes = [Note(h.time, h.time) for h in t.hits]
        else:
            notes = [n for n in t.notes if n.lane is not None]
        if notes:
            out[part] = sorted(notes, key=lambda n: n.onset)
    return out


def _onsets(notes: list[Note]) -> np.ndarray:
    return np.unique(np.round([n.onset for n in notes], 4))


def chart_offset(a: dict, b: dict, max_s: float = 20.0) -> float:
    """`off` with `t_b = t_a + off`, from all parts both charts have: histogram peaks, then refined by matches."""
    parts = [(_onsets(a[p]), _onsets(b[p])) for p in a if p in b]
    if not parts:
        return 0.0
    bins = np.arange(-max_s - 0.01, max_s + 0.03, 0.02)
    hist = np.zeros(len(bins) - 1)
    for ta, tb in parts:
        lo, hi = np.searchsorted(tb, ta - max_s), np.searchsorted(tb, ta + max_s)
        diffs = [tb[i:j] - t for t, i, j in zip(ta, lo, hi, strict=True)]
        if diffs:
            hist += np.histogram(np.concatenate(diffs), bins)[0]
    best, best_off = -1, 0.0
    for k in np.argsort(hist)[::-1][:8]:
        for off in bins[k] + 0.01 + np.arange(-0.02, 0.0201, 0.0025):
            n = sum(len(a2.sweep_pairs(ta, tb - off, a2.LANE_TOL_S)) for ta, tb in parts)
            if n > best or (n == best and abs(off) < abs(best_off)):
                best, best_off = n, float(off)
    return best_off


def compare_charts(a: list[Note], b: list[Note], off: float) -> dict | None:
    """Both directions of one part (b moved by `-off`), or None when either side is too small."""
    if min(len(a), len(b)) < MIN_NOTES:
        return None
    moved = [Note(n.onset - off, n.offset - off, lane=n.lane) for n in b]
    matched = len(a2.sweep_pairs([n.onset for n in a], [n.onset for n in moved], a2.LANE_TOL_S))
    rows = [metrics_row(a, moved), metrics_row(moved, a)]
    row = mean_row(rows)
    row["match"] = matched / min(len(a), len(b))
    row["onset_f1"] = 2 * matched / (len(a) + len(b))
    row["copy"] = bool(
        row["onset_f1"] >= COPY_LEVEL and (row["lane_accuracy"] or 0.0) >= COPY_LEVEL
    )
    return row


def charter_groups(df) -> list[list[dict]]:
    """Songs with two or more named charters: one row per charter."""
    groups: dict[str, dict[str, dict]] = {}
    for r in train_val(df).to_dict("records"):
        who = clean_credit(r["charter"] or "") or clean_credit(r["icon"] or "")
        if who and r["excluded_reason"] == "":
            groups.setdefault(r["song_key"], {}).setdefault(who, r)
    return [list(g.values()) for _, g in sorted(groups.items()) if len(g) >= 2]


def inter_charter(df, limit: int | None, errors: list[str]) -> dict:
    groups = charter_groups(df)
    pairs = []
    for n, g in enumerate(groups[:limit], 1):
        charts = {}
        for r in g:
            try:
                charts[r["id"]] = load_chart(r["path"])
            except Exception as e:  # noqa: BLE001 - one bad chart must not cost the run
                errors.append(f"interchart {r['id']}: {type(e).__name__}: {e}")
        ids = sorted(charts)
        for i, x in enumerate(ids):
            for y in ids[i + 1 :]:
                a, b = charts[x], charts[y]
                off = chart_offset(a, b)
                for part in PARTS:
                    if part in a and part in b:
                        row = compare_charts(a[part], b[part], off)
                        if row:
                            pairs.append(
                                {"song_key": g[0]["song_key"], "part": part, "a": x, "b": y,
                                 "offset_s": round(off, 4), **row}
                            )  # fmt: skip
        if n % 20 == 0:
            print(f"interchart {n}/{len(groups[:limit])}", flush=True)

    def per_song(sel):
        by: dict[str, list[dict]] = {}
        for p in sel:
            by.setdefault(p["song_key"], []).append(p)
        return [mean_row(v) for _, v in sorted(by.items())]

    out: dict = {"n_song_keys": len(groups), "parts": {}, "pairs": pairs}
    for part in PARTS:
        mine = [p for p in pairs if p["part"] == part]
        aligned = [p for p in mine if p["match"] >= MIN_MATCH]
        real = [p for p in aligned if not p["copy"]]
        out["parts"][part] = {
            "n_pairs": len(mine),
            "n_unaligned": len(mine) - len(aligned),
            "n_copies": len(aligned) - len(real),
            "headline": summarise(per_song(real)),
            "with_copies": summarise(per_song(aligned)),
            "match_ge_0.7": summarise(
                per_song([p for p in real if p["match"] >= SENSITIVITY_MATCH])
            ),
        }
    return out


# ── 3. pro-track oracle ─────────────────────────────────────────────────────────


def group_onsets(items: list[tuple[float, int]]) -> list[tuple[float, list[int]]]:
    """(time, value) -> (time of first, values) with onsets within 5 ms joined."""
    out: list[tuple[float, list[int]]] = []
    for t, v in sorted(items):
        if out and t - out[-1][0] <= CHORD_S + 1e-9:
            out[-1][1].append(v)
        else:
            out.append((t, [v]))
    return out


def read_pro(folder: Path, part: str) -> list[tuple[float, list[int]]]:
    """Expert pro guitar/bass as (chart seconds, exact MIDI pitches); empty when the track is absent."""
    import mido

    from t2.data.chartio import _TempoMap

    mf = mido.MidiFile(str(folder / "notes.mid"), clip=True)
    tempos: list[tuple[int, float]] = []
    tracks: dict[str, list[tuple[int, int, int]]] = {}  # name -> (tick, string, fret)
    for tr in mf.tracks:
        tick, name, notes = 0, "", []
        for msg in tr:
            tick += msg.time
            if msg.type == "set_tempo":
                tempos.append((tick, msg.tempo / 1e6))
            elif msg.type == "track_name" and not name:
                name = msg.name.strip().upper()
            elif (
                msg.type == "note_on"
                and msg.velocity >= 100
                and msg.channel != 1
                and 96 <= msg.note < 96 + len(STRINGS[part])
            ):
                notes.append((tick, msg.note - 96, msg.velocity - 100))
        tracks[name] = notes
    notes = next((tracks[n] for n in PRO_TRACKS[part] if tracks.get(n)), [])
    ini = parse_song_ini(folder / "song.ini") if (folder / "song.ini").is_file() else {}
    tune = [int(x) for x in ini.get(TUNING_KEY[part], "").split()]
    tune += [0] * (len(STRINGS[part]) - len(tune))
    tm = _TempoMap(mf.ticks_per_beat or 480, sorted(tempos))
    return group_onsets([(tm.at(t), STRINGS[part][s] + tune[s] + f) for t, s, f in notes])


def oracle_song(folder: Path, part: str) -> dict | None:
    """Matched onsets of the pro track and the 5-fret chart of the same folder."""
    pro = read_pro(folder, part)
    if not pro:
        return None
    five = group_onsets(
        [(n.onset, n.lane) for n in read_chart_part(folder, part).track.notes if n.lane is not None]
    )
    if len(five) < MIN_NOTES:
        return None
    pairs = a2.sweep_pairs([t for t, _ in five], [t for t, _ in pro], a2.LANE_TOL_S)
    if len(pairs) < MIN_NOTES:
        return None
    return {
        "events": [(five[i][0], sorted(set(five[i][1])), sorted(pro[j][1])) for i, j in pairs],
        "all_pitches": [p for _, ps in pro for p in ps],
        "match_five": len(pairs) / len(five),
        "match_pro": len(pairs) / len(pro),
    }


def collapse_octaves(pitches: list[int]) -> list[int]:
    """STRUM's bass rule: drop a pitch that is an octave above a lower one in the same onset."""
    roots: list[int] = []
    for p in sorted(set(pitches)):
        if not any((p - r) % 12 == 0 for r in roots):
            roots.append(p)
    return roots


def carry(frets: list[tuple[int, ...] | None]) -> list[tuple[int, ...]]:
    """An onset with no pitch keeps the previous lanes (STRUM's rule mapper does the same)."""
    out, last = [], (0,)
    for f in frets:
        last = f or last
        out.append(last)
    return out


def map_rule(times, buckets, all_pitches) -> list[tuple[int, ...]]:
    from t2.transcribe.strum_guitar import _import_hybrid

    mapper = _import_hybrid().PitchToFretMapper(list(all_pitches))
    out = []
    for t, b in zip(times, buckets, strict=True):
        mapper.note_time(t)
        out.append(tuple(mapper.map(b)[:3]) if b else None)
    return carry(out)


def with_shape(lane: int, n: int) -> tuple[int, ...]:
    """A chord keeps adjacent lanes."""
    if lane == OPEN or n < 2:
        return (lane,)
    return (lane, lane + 1) if lane < 4 else (3, 4)


def map_quantile(times, buckets, shares, *, fold: bool) -> list[tuple[int, ...]]:
    """Lane = rank of the root pitch in a sliding window, cut at the library's cumulative lane shares.

    `fold` (bass): every root is first moved by octaves to within 6 semitones of the window median."""
    cuts = np.cumsum(np.asarray(shares[:5], dtype=float))
    cuts = (cuts / cuts[-1])[:4]
    t = np.array(times)
    roots = np.array([min(b) if b else np.nan for b in buckets], dtype=float)
    out: list[tuple[int, ...] | None] = []
    for i, b in enumerate(buckets):
        if not b:
            out.append(None)
            continue
        lo, hi = np.searchsorted(t, t[i] - WINDOW_S), np.searchsorted(t, t[i] + WINDOW_S, "right")
        w = roots[lo:hi]
        w = w[~np.isnan(w)]
        x = roots[i]
        if fold:
            med = np.median(w)
            w = w - 12 * np.round((w - med) / 12)
            x = x - 12 * np.round((x - med) / 12)
        rank = (np.sum(w < x) + 0.5 * np.sum(w == x)) / len(w)
        out.append(with_shape(int(np.searchsorted(cuts, rank, "right")), len(b)))
    return carry(out)


def logistic_features(times, buckets) -> np.ndarray:
    """One row per onset (NaN rows where there is no pitch)."""
    t = np.array(times)
    roots = np.array([min(b) if b else np.nan for b in buckets], dtype=float)
    song = np.sort(roots[~np.isnan(roots)])
    idx = np.flatnonzero(~np.isnan(roots))
    prev = {j: roots[idx[max(k - 1, 0)]] for k, j in enumerate(idx)}
    nxt = {j: roots[idx[min(k + 1, len(idx) - 1)]] for k, j in enumerate(idx)}
    out = np.full((len(t), 9), np.nan)
    for i in idx:
        lo, hi = np.searchsorted(t, t[i] - RANK_S), np.searchsorted(t, t[i] + RANK_S, "right")
        w = roots[lo:hi]
        w = w[~np.isnan(w)]
        x = roots[i]
        out[i] = (
            x / 127,
            (np.sum(w < x) + 0.5 * np.sum(w == x)) / len(w),
            (x - np.median(w)) / 12,
            np.clip((x - prev[i]) / 12, -2, 2),
            np.clip((nxt[i] - x) / 12, -2, 2),
            (np.searchsorted(song, x) + np.searchsorted(song, x, "right")) / 2 / len(song),
            min(len(buckets[i]), 3),
            float(len(buckets[i]) > 1),
            t[i] / max(t[-1], 1.0),
        )
    return out


def map_logistic(songs: list[dict], source: str) -> list[list[tuple[int, ...]]] | None:
    """Predicts the lowest lane of each onset; each song is predicted by a fold without its artist."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    artists = [s["artist"] for s in songs]
    folds = min(5, len(set(artists)))
    if folds < 2:
        return None
    feats = [logistic_features(s["times"], s[source]) for s in songs]
    truth = [np.array([min(x) for x in s["truth"]]) for s in songs]
    out: list = [None] * len(songs)
    for train, test in GroupKFold(folds).split(songs, groups=artists):
        x = np.concatenate([feats[i] for i in train])
        y = np.concatenate([truth[i] for i in train])
        ok = ~np.isnan(x[:, 0])
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        model.fit(x[ok], y[ok])
        for i in test:
            has = ~np.isnan(feats[i][:, 0])
            lanes = np.zeros(len(has), dtype=int)
            if has.any():
                lanes[has] = model.predict(feats[i][has])
            out[i] = carry(
                [
                    with_shape(int(lane), len(b)) if h else None
                    for lane, b, h in zip(lanes, songs[i][source], has, strict=True)
                ]
            )
    return out


def lane_shares(part: str, train_ids: set[str]) -> list[float]:
    """Mean Expert lane shares (green..orange) of the library's train split (S3 features)."""
    import pandas as pd

    f = pd.read_parquet(config.data_root() / "style" / "features.parquet")
    f = f[(f.part == part) & (f.difficulty == "expert") & f.id.isin(train_ids)]
    s = f[[f"lane_share_{k}" for k in range(5)]].dropna()
    if not len(s):
        raise ValueError(f"no {part} lane shares in features.parquet")
    return [float(v) for v in s.mean()]


def stem_paths(row: dict, part: str) -> list[Path]:
    """The chart folder's own stem (bass: the `rhythm` stem when there is no `bass`, as RB rips ship it)."""
    files = json.loads(row["stem_files"] or "{}")
    for key in ("guitar",) if part == "guitar" else ("bass", "rhythm"):
        if files.get(key):
            return [Path(row["path"]) / f for f in files[key]]
    return []


@contextlib.contextmanager
def env(**values):
    old = {k: os.environ.get(k) for k in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def stem_pitches(paths: list[Path], part: str, cache: Path) -> list[tuple[float, int, float]]:
    """(start s, MIDI, amplitude) from STRUM's basic-pitch wrapper with its ranges, cached per stem."""
    from t2.transcribe.strum_guitar import _import_hybrid

    key = json.dumps([part, [[str(p), p.stat().st_size, p.stat().st_mtime_ns] for p in paths]])
    dst = cache / f"{hashlib.sha1(key.encode()).hexdigest()}.json"
    if dst.is_file():
        return [tuple(x) for x in json.loads(dst.read_text(encoding="utf-8"))]
    hv2 = _import_hybrid()
    rng = ("24", "67") if part == "bass" else ("36", "88")  # batch_pipeline / basic_pitch_predict
    with env(STRUM_BP_MIN_PITCH=rng[0], STRUM_BP_MAX_PITCH=rng[1]):
        notes = sorted(
            (n.t_start, n.midi, n.amplitude) for p in paths for n in hv2.basic_pitch_predict(p)
        )
    cache.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp")
    tmp.write_text(json.dumps(notes), encoding="utf-8")
    tmp.replace(dst)
    return notes


def audio_buckets(times: list[float], notes: list[tuple[float, int, float]]):
    """(pitches per onset, offset, hit share): STRUM's 75 ms snap after one constant offset (+-300 ms)."""
    from t2.transcribe.strum_guitar import _import_hybrid

    hv2 = _import_hybrid()
    t = np.array(times)
    starts = np.array([n[0] for n in notes])
    if not len(starts):
        return [[] for _ in times], 0.0, 0.0
    best, off = -1.0, 0.0
    for o in sorted(np.arange(-0.3, 0.3001, 0.005), key=abs):
        lo = np.searchsorted(starts, t + o - 0.05)
        hit = float(np.mean(lo < np.searchsorted(starts, t + o + 0.05, "right")))
        if hit > best:
            best, off = hit, float(o)
    pn = [hv2.PitchNote(s, s, int(m), a) for s, m, a in notes]
    return [[n.midi for n in b] for b in hv2.snap_pitches_to_onsets(t + off, pn)], off, best


def score_mapper(song: dict, lanes: list[tuple[int, ...]]) -> dict:
    ref = [
        Note(t, t, lane=x) for t, ls in zip(song["times"], song["truth"], strict=True) for x in ls
    ]
    pred = [Note(t, t, lane=x) for t, ls in zip(song["times"], lanes, strict=True) for x in ls]
    return metrics_row(ref, pred)


def run_mappers(songs: list[dict], source: str, part: str, shares) -> dict[str, list[dict]]:
    bass = part == "bass"
    buckets = [[collapse_octaves(b) if bass else sorted(set(b)) for b in s[source]] for s in songs]
    prepared = [{**s, source: b} for s, b in zip(songs, buckets, strict=True)]
    preds = {
        "rule": [map_rule(s["times"], s[source], s[f"{source}_all"]) for s in prepared],
        "quantile": [map_quantile(s["times"], s[source], shares, fold=bass) for s in prepared],
        "logistic": map_logistic(prepared, source),
    }
    return {
        m: [score_mapper(s, lanes) for s, lanes in zip(prepared, p, strict=True)]
        for m, p in preds.items()
        if p is not None
    }


def mapper_table(runs: dict[str, list[dict]]) -> dict:
    return {m: summarise(rows) for m, rows in runs.items()}


def oracle(df, part: str, limit: int | None, cache: Path | None, errors: list[str]) -> dict:
    d = train_val(df)
    share_ids = set(df[df.split == "train"].id)
    rows = d[d.instruments.apply(lambda a: f"pro_{part}" in a) & (d.excluded_reason == "")]
    rows = rows.drop_duplicates("song_key").to_dict("records")[:limit]
    songs: list[dict] = []
    for r in rows:
        try:
            s = oracle_song(Path(r["path"]), part)
        except Exception as e:  # noqa: BLE001
            errors.append(f"oracle {part} {r['id']}: {type(e).__name__}: {e}")
            continue
        if s is None:
            continue
        times = [t for t, _, _ in s["events"]]
        songs.append(
            {"id": r["id"], "row": r, "artist": r["artist_key"], "times": times,
             "truth": [ls for _, ls, _ in s["events"]], "exact": [ps for _, _, ps in s["events"]],
             "exact_all": s["all_pitches"], "match_five": s["match_five"], "match_pro": s["match_pro"]}
        )  # fmt: skip
    out: dict = {"n_candidates": len(rows), "n_songs": len(songs)}
    if not songs:
        errors.append(f"oracle {part}: no usable pro songs")
        return out
    shares = lane_shares(part, share_ids - {s["id"] for s in songs})
    out["lane_shares"] = [round(v, 3) for v in shares]
    out["match_five"] = float(np.mean([s["match_five"] for s in songs]))
    out["match_pro"] = float(np.mean([s["match_pro"] for s in songs]))
    print(f"oracle {part}: {len(songs)} songs, exact pitch", flush=True)
    exact = run_mappers(songs, "exact", part, shares)
    out["exact"] = mapper_table(exact)
    out["per_song"] = {s["id"]: {m: exact[m][i] for m in exact} for i, s in enumerate(songs)}
    if cache is None:
        return out

    audio: list[dict] = []
    keep: list[int] = []
    n_no_stem = n_low_hit = 0
    start = time.time()
    for i, s in enumerate(songs):
        paths = stem_paths(s["row"], part)
        if not paths:
            n_no_stem += 1
            continue
        try:
            notes = stem_pitches(paths, part, cache)
            buckets, off, hit = audio_buckets(s["times"], notes)
        except Exception as e:  # noqa: BLE001
            errors.append(f"pitch {part} {s['id']}: {type(e).__name__}: {e}")
            continue
        print(
            f"pitch {part} [{i + 1}/{len(songs)}] hit {hit:.2f} offset {off * 1000:.0f} ms "
            f"elapsed {(time.time() - start) / 60:.1f} min",
            flush=True,
        )
        if hit < MIN_AUDIO_HIT:
            n_low_hit += 1
            continue
        keep.append(i)
        audio.append(
            {**s, "audio": buckets, "audio_all": [m for _, m, _ in notes], "hit": hit,
             "empty": float(np.mean([not b for b in buckets]))}
        )  # fmt: skip
    out.update(n_audio=len(audio), n_no_stem=n_no_stem, n_low_hit=n_low_hit)
    if not audio:
        errors.append(f"oracle {part}: no usable stems")
        return out
    out["audio_hit"] = float(np.mean([s["hit"] for s in audio]))
    out["audio_empty_onsets"] = float(np.mean([s["empty"] for s in audio]))
    out["audio"] = mapper_table(run_mappers(audio, "audio", part, shares))
    # exact pitch on the same songs, so the difference is pitch error alone
    out["exact_on_audio_songs"] = mapper_table({m: [v[i] for i in keep] for m, v in exact.items()})
    return out


# ── verdict and report ──────────────────────────────────────────────────────────


def _mean(cell: dict | None) -> float | None:
    return None if not cell else cell.get("mean")


def best_mapper(table: dict) -> str | None:
    have = {m: _mean(t["lane_lift"]) for m, t in table.items() if _mean(t["lane_lift"]) is not None}
    return max(have, key=have.__getitem__) if have else None


def _near(cell: dict, limit: float) -> str:
    lo, hi = cell.get("lo"), cell.get("hi")
    if lo is not None and lo < limit <= hi:
        return f" (95% CI {lo:.3f}-{hi:.3f} straddles {limit:.2f})"
    return ""


def verdict(inter: dict | None, orc: dict) -> dict:
    """Gate 0 per part: STOP if either rule fires, INCOMPLETE if a number is missing, else PASS."""
    out = {}
    for part in PARTS:
        why, checks, missing = [], [], False
        head = ((inter or {}).get("parts", {}).get(part) or {}).get("headline") or {}
        for name, key, limit in (
            ("inter-charter two-stage lane accuracy", "lane_accuracy", MIN_CHARTER_ACC),
            ("inter-charter lift over null", "lane_lift", MIN_CHARTER_LIFT),
        ):
            v = _mean(head.get(key))
            if v is None:
                missing = True
                checks.append(f"{name}: no data")
                continue
            checks.append(
                f"{name}: {v:.3f} (needs >= {limit:.2f}, n={head['n_songs']}){_near(head[key], limit)}"
            )
            if v < limit:
                why.append(f"{name} {v:.3f} < {limit:.2f}")
        table = (orc.get(part) or {}).get("exact") or {}
        best = best_mapper(table)
        if best is None:
            missing = True
            checks.append("oracle best mapper lift: no data")
        else:
            cell = table[best]["lane_lift"]
            checks.append(
                f"oracle best mapper lift: {cell['mean']:.3f} ({best}, needs >= {MIN_ORACLE_LIFT:.2f}, "
                f"n={table[best]['n_songs']}){_near(cell, MIN_ORACLE_LIFT)}"
            )
            if cell["mean"] < MIN_ORACLE_LIFT:
                why.append(f"oracle lift {cell['mean']:.3f} < {MIN_ORACLE_LIFT:.2f}")
        state = "STOP" if why else ("INCOMPLETE" if missing else "PASS")
        out[part] = {"verdict": state, "reasons": why, "checks": checks, "oracle_best": best}
    return out


def gap_split(inter: dict | None, orc: dict) -> dict:
    """Ceiling (inter-charter) - audio accuracy = mapping gap (ceiling - exact) + pitch gap (exact - audio)."""
    out = {}
    for part in PARTS:
        o = orc.get(part) or {}
        head = ((inter or {}).get("parts", {}).get(part) or {}).get("headline") or {}
        c = _mean(head.get("lane_accuracy"))
        if c is None or not o.get("audio"):
            continue
        rows = {}
        for m in o["audio"]:
            e = _mean(o["exact_on_audio_songs"][m]["lane_accuracy"])
            a = _mean(o["audio"][m]["lane_accuracy"])
            total = c - a
            rows[m] = {
                "ceiling": c, "exact": e, "audio": a, "mapping_gap": c - e, "pitch_gap": e - a,
                "mapping_share": (c - e) / total if total > 0 else None,
                "pitch_share": (e - a) / total if total > 0 else None,
            }  # fmt: skip
        out[part] = rows
    return out


COLUMNS = (
    ("lane_accuracy", "Two-stage acc"),
    ("lane_null", "Null"),
    ("lane_lift", "Lift"),
    ("one_stage", "One-stage"),
    ("within_one", "Within 1"),
    ("best_shift_accuracy", "Best shift"),
    ("spearman", "Spearman"),
    ("direction", "Direction"),
    ("direction_chance", "Dir. chance"),
    ("lane_share_l1", "Share L1"),
    ("open_recall", "Open recall"),
)


def _cell(c: dict | None) -> str:
    if not c or c.get("mean") is None:
        return "-"
    if c["lo"] is None:
        return f"{c['mean']:.3f}"
    return f"{c['mean']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}]"


def _table(rows: list[tuple[str, dict]]) -> list[str]:
    out = ["| Set | n | " + " | ".join(h for _, h in COLUMNS) + " |"]
    out.append("|" + "---|" * (len(COLUMNS) + 2))
    for name, s in rows:
        out.append(
            f"| {name} | {s['n_songs']} | " + " | ".join(_cell(s.get(k)) for k, _ in COLUMNS) + " |"
        )
    return [*out, ""]


def render(res: dict) -> str:
    md = ["# R31 Stage 0 result", ""]
    if res["smoke"]:
        md += [f"**SMOKE RUN** ({res['smoke']}): these numbers are not a result.", ""]
    md += ["## Verdict (Gate 0, R31-design section 6)", ""]
    for part, v in res["verdict"].items():
        md.append(f"- **{part}: {v['verdict']}**" + "".join(f"; {w}" for w in v["reasons"]))
        md += [f"  - {c}" for c in v["checks"]]
    md += ["", f"Failures: {len(res['errors'])}", ""]
    r15 = res.get("r15")
    if r15:
        md += ["## R15 locked re-score (aggregate only, scoring only)", ""]
        md += _table(list(r15["groups"].items()))
        md.append(
            "R15 stored two-stage accuracy: "
            + ", ".join(
                f"{k} {v['r15_stored_lane_accuracy']:.3f}"
                for k, v in r15["groups"].items()
                if v["r15_stored_lane_accuracy"] is not None
            )
            + f". Rows failed: {r15['n_failed']}."
        )
        md.append("")
    inter = res.get("inter_charter")
    if inter:
        md += [f"## Inter-charter agreement ({inter['n_song_keys']} multi-charter song keys)", ""]
        for part, p in inter["parts"].items():
            md.append(
                f"{part}: {p['n_pairs']} chart pairs, {p['n_unaligned']} unaligned "
                f"(match < {MIN_MATCH}), {p['n_copies']} copies."
            )
        md.append("")
        md += _table(
            [
                (f"{part} {k}", p[k])
                for part, p in inter["parts"].items()
                for k in ("headline", "with_copies", "match_ge_0.7")
            ]
        )
    md += ["## Pro-track oracle (train/val)", ""]
    for part, o in res["oracle"].items():
        md += [
            f"### {part}",
            "",
            (
                f"{o['n_songs']} of {o['n_candidates']} songs; 5-fret onsets with a pro onset "
                f"{o.get('match_five', 0):.3f}; library lane shares {o.get('lane_shares')}."
            ),
        ]
        if "n_audio" in o:
            md.append(
                f"Audio arm: {o['n_audio']} songs ({o['n_no_stem']} without a stem, {o['n_low_hit']} with "
                f"hit share < {MIN_AUDIO_HIT}); hit share {o.get('audio_hit', 0):.3f}, onsets with no pitch "
                f"{o.get('audio_empty_onsets', 0):.3f}."
            )
        md.append("")
        rows = [(f"exact / {m}", s) for m, s in o.get("exact", {}).items()]
        rows += [
            (f"exact, audio songs / {m}", s) for m, s in o.get("exact_on_audio_songs", {}).items()
        ]
        rows += [(f"audio / {m}", s) for m, s in o.get("audio", {}).items()]
        md += _table(rows)
    if res["gap"]:
        md += [
            "## Gap split (two-stage accuracy): ceiling - audio = mapping + audio pitch error",
            "",
            "The ceiling comes from the multi-charter songs, the oracle from the pro songs: different song sets.",
            "",
            "| Part / mapper | Ceiling | Exact pitch | Audio pitch | Mapping gap (share) | Pitch gap (share) |",
            "|---|---|---|---|---|---|",
        ]
        for part, rows in res["gap"].items():
            for m, g in rows.items():
                share = lambda v: "-" if v is None else f"{v:.0%}"
                md.append(
                    f"| {part} / {m} | {g['ceiling']:.3f} | {g['exact']:.3f} | {g['audio']:.3f} | "
                    f"{g['mapping_gap']:+.3f} ({share(g['mapping_share'])}) | "
                    f"{g['pitch_gap']:+.3f} ({share(g['pitch_share'])}) |"
                )
        md.append("")
    md += [
        (
            "Notes: means over songs, bootstrap 95% interval. Audio pitch is basic-pitch on the chart folder's own "
            "stem, not a separated stem, so pitch error at inference is likely larger. The rule mapper is used "
            "without STRUM's dominant-voice filter; STRUM's learned guitar MLP is not one of the oracle baselines."
        ),
    ]
    return "\n".join(md) + "\n"


def write(out: Path, res: dict) -> None:
    res["verdict"] = verdict(res.get("inter_charter"), res["oracle"])
    res["gap"] = gap_split(res.get("inter_charter"), res["oracle"])
    out.mkdir(parents=True, exist_ok=True)
    for name, text in (("result.json", json.dumps(res, indent=1)), ("result.md", render(res))):
        tmp = out / (name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(out / name)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", type=Path, default=None, help="default <T2_DATA>/out/r31/stage0")
    ap.add_argument("--limit", type=int, default=None, help="smoke test: first N songs per step")
    ap.add_argument("--skip-r15", action="store_true", help="do not open the locked set")
    ap.add_argument("--skip-audio", action="store_true", help="exact pitch only (no basic-pitch)")
    ap.add_argument("--r15-report", type=Path, default=R15_REPORT)
    a = ap.parse_args(argv)
    out = a.out or config.data_root() / "out" / "r31" / "stage0"
    if a.limit and a.out is None:
        ap.error("--limit needs --out, so a smoke test cannot land in the result folder")
    sys.stdout.reconfigure(errors="replace")
    df = load_index()
    errors: list[str] = []
    res: dict = {
        "smoke": " ".join(
            x for x, on in ((f"limit={a.limit}", a.limit), ("skip-r15", a.skip_r15),
                            ("skip-audio", a.skip_audio)) if on
        ),
        "errors": errors, "oracle": {},
    }  # fmt: skip
    if not a.skip_r15:
        print("R15 re-score (aggregate only)", flush=True)
        res["r15"] = rescore_r15(a.r15_report, dict(zip(df.id, df.path, strict=True)))
        if res["r15"]["n_failed"]:
            errors.append(
                f"r15: {res['r15']['n_failed']} rows failed {res['r15']['failed_by_type']}"
            )
    print("inter-charter", flush=True)
    res["inter_charter"] = inter_charter(df, a.limit, errors)
    write(out, res)
    for part in PARTS:  # exact pitch first: minutes, and it decides the oracle stop rule
        res["oracle"][part] = oracle(df, part, a.limit, None, errors)
        write(out, res)
    if not a.skip_audio:
        for part in PARTS:
            new: list[str] = []  # repeats the exact pass, so merge without duplicates
            res["oracle"][part] = oracle(df, part, a.limit, out / "pitch-cache", new)
            errors.extend(e for e in new if e not in errors)
            write(out, res)
    write(out, res)
    for part, v in res["verdict"].items():
        print(f"VERDICT {part}: {v['verdict']}")
        for c in v["checks"]:
            print(f"  {c}")
    for e in errors:
        print("FAILED", e)
    print(f"wrote {out / 'result.md'}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
