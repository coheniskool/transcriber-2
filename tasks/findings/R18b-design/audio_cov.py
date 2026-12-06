import sys

import numpy as np

sys.path.insert(0, "scripts")
import r18b_follow_spike as s  # noqa: E402

for song in ("Black Dog", "Gallows Pole"):
    cases = [c for c in s.CASES if c[0] == song]
    aud = {c[3]: s.Audio(s.load_audio(song, c[3]), pitched=c[1] != "drums") for c in cases}
    evs = {c[1]: s.tab_events(song, c[1], c[2])[0] for c in cases}
    warp = s.joint_warp([(evs[c[1]], aud[c[3]], c[1]) for c in cases])
    placed_all = []
    for c in cases:
        ev = evs[c[1]]
        a = aud[c[3]]
        m = s.match_events(ev, warp(ev.t), a, c[1])
        placed_all.append(a.onsets[m[m >= 0]])
    p = np.sort(np.concatenate(placed_all))
    dur = aud[cases[0][3]].dur
    gaps = [(round(x, 1), round(y, 1)) for x, y in zip(p[:-1], p[1:]) if y - x >= 8.0]
    t0 = min(e.t[0] for e in evs.values())
    t1 = max(e.t[-1] for e in evs.values())
    print(song, "audio", round(dur, 1), "tab", round(t0, 1), round(t1, 1), "->",
          round(float(warp(t0)), 1), round(float(warp(t1)), 1),
          "placed", round(p[0], 1), round(p[-1], 1), "gaps>=8s", gaps)
