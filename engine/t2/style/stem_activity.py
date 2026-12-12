"""S4c: stem activity, the third conditioning dimension of `bins.yaml` (CPU; audio decode and RMS only).

Per part, on that part's stem: `active_share` (frames between the song's first and last note within 30 dB of
the stem's 95th-percentile RMS; a stem whose 95th percentile is under -60 dBFS is silent, share 0) and
`section_db` (per section, mean RMS of active frames in dB relative to the song-wide median of active
frames). Which stem a part was measured on follows `features.parquet`: `aud_stem` where set (so bass on the
`rhythm` stem keeps S3's per-song check), else `audio_align.STEM_OF`.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from t2.style import audio_align

HOP = 512
FRAME = 2048
ACTIVE_WINDOW_DB = 30.0
SILENT_DBFS = -60.0


def rms_activity(
    rms: np.ndarray,
    fps: float,
    span: tuple[float, float],
    sections: list[tuple[int, float, float]],
) -> tuple[float, dict[int, float]]:
    """(active_share over `span` seconds, {section_idx: energy dB vs the active median})."""
    if not len(rms):
        return 0.0, {}
    p95 = float(np.percentile(rms, 95))
    if p95 <= 10 ** (SILENT_DBFS / 20):
        return 0.0, {}
    active = rms >= p95 * 10 ** (-ACTIVE_WINDOW_DB / 20)
    lo = max(int(span[0] * fps), 0)
    hi = min(int(np.ceil(span[1] * fps)) + 1, len(rms))
    share = float(active[lo:hi].mean()) if hi > lo else 0.0
    median = float(np.median(rms[active]))
    energy = {}
    for idx, start, end in sections:
        a, b = max(int(start * fps), 0), min(int(end * fps), len(rms))
        sel = rms[a:b][active[a:b]]
        if len(sel):
            energy[idx] = float(20 * np.log10(sel.mean() / median))
    return share, energy


def process_song(job: Mapping[str, Any]) -> dict[str, Any]:
    """`job`: id, path, stem_files (ch-index JSON), parts {part: stem or ""}, span, sections
    [(idx, start_s, end_s)] in chart time, offset (chart audio offset). Never raises."""
    try:
        import librosa

        folder = Path(job["path"])
        if not folder.is_dir():
            raise FileNotFoundError(f"song folder missing: {folder}")
        stems = json.loads(job.get("stem_files") or "{}")
        off = float(job["offset"])
        span = (job["span"][0] + off, job["span"][1] + off)
        sections = [(int(i), a + off, b + off) for i, a, b in job["sections"]]
        cache: dict[str, tuple[float, dict[int, float]] | None] = {}
        parts = {}
        for part, key in job["parts"].items():
            key = key or audio_align.STEM_OF.get(part, "")
            if key not in cache:
                files = audio_align.usable_stem_files(folder, key, stems) if key in stems else []
                if files:
                    y = audio_align.load_audio(files)
                    rms = librosa.feature.rms(y=y, frame_length=FRAME, hop_length=HOP)[0]
                    cache[key] = rms_activity(rms, audio_align.SR / HOP, span, sections)
                else:
                    cache[key] = None
            got = cache[key]
            if got is not None:
                parts[part] = {"stem": key, "active_share": got[0], "section_db": got[1]}
        return {"id": job["id"], "parts": parts}
    except Exception as e:  # noqa: BLE001 - one bad song must not stop the run
        return {"id": job["id"], "parts": {}, "error": f"{type(e).__name__}: {e}"[:300]}


def build_jobs(songs: list[dict[str, Any]], features, sections) -> list[dict[str, Any]]:
    """One job per song from S3's tables (no chart is re-read)."""
    feat = features[features.id.isin({s["id"] for s in songs})]
    song_rows = feat[feat.part == "_song"].set_index("id")
    track = feat[feat.part != "_song"]
    first = track.groupby("id").first_onset_s.min()
    last = track.groupby("id").last_onset_s.max()
    stem = track.dropna(subset=["aud_stem"]).groupby(["id", "part"]).aud_stem.first().to_dict()
    part_names = track.groupby("id").part.unique()
    sec = sections[sections.id.isin(set(first.index))].drop_duplicates(["id", "section_idx"])
    by_id = {
        i: [(int(r.section_idx), float(r.start_s), float(r.end_s)) for r in g.itertuples()]
        for i, g in sec.groupby("id")
    }
    jobs = []
    for s in songs:
        i = s["id"]
        if i not in part_names.index or not np.isfinite(first.get(i, np.nan)):
            continue
        jobs.append(
            {
                "id": i,
                "path": s["path"],
                "stem_files": s["stem_files"],
                "parts": {p: stem.get((i, p), "") for p in sorted(part_names[i])},
                "span": (float(first[i]), float(last[i])),
                "sections": sorted(by_id.get(i, [])),
                "offset": float(np.nan_to_num(song_rows.audio_offset_s.get(i, 0.0))),
            }
        )
    return jobs
