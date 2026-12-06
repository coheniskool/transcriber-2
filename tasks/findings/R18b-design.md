# R18b-design: tempo-following alignment of user tabs (2026-12-05)

Branch `wave7/r18b-design` (from `t2/build`). Design only, plus a CPU spike: `engine/scripts/r18b_follow_spike.py` (not imported by `t2`, no production wiring). No GPU, nothing pushed. Spike outputs: `F:\transcriber-2\out\r18b-design\{real,synth}.json`, copied to `tasks/findings/R18b-design/` with the audio-coverage check `audio_cov.py`. The MIDIs stay on F: and are not committed.

Constraint (Aaron, verbatim in `plan.md` "R18b"): a tab supplies content (which notes, order, pitch/interval, local rhythm ratios), never absolute timing. Timing comes from the audio. No whole-song tempo comparison and no strict-ms note matching as quality measures.

**Every threshold below is DEV-TUNED on two songs (Black Dog, Gallows Pole: 6 real parts, 6 cross-song negatives, 4 synthetic cases).** Nothing was tuned on, or looked at in, R13's locked set. R18b-run must re-measure them on more files before anyone treats them as settled.

## 0. Decision in five lines

1. One **song-level warp** per tab file: subsequence DTW over all parts at once (mean of per-part costs; every track of a file shares one clock), with no global tempo or offset fit anywhere.
2. Two passes: coarse DTW at 93 ms over the whole song, then fine DTW at 23 ms in a +-0.35 s band around it. Steps (1,1) (1,2) (2,1) cap the local tempo ratio at [0.5, 2]. The audio axis is open at both ends.
3. Cost per part type: pitched parts use CQT chroma (0.6) plus onset strength (0.4); drums use three-band onset flux (low <150 Hz, mid 150 Hz to 4 kHz, high >4 kHz), mean absolute difference.
4. Per part, a monotonic one-to-one event DP puts each tab event on one audio onset near the warp's prediction. The onset is the detector's event time first, else a stem-envelope onset, and never the tab time. The score is content similarity minus a timing penalty scaled to the local note spacing.
5. Accept or refuse the file on audio-only, chance-corrected content agreement (kappa): song mean >= 0.30, each part >= 0.30. Matched events take content from the tab and time from the audio. Tab-only events are not emitted. Inside covered sections, audio-only events are dropped (and reported); outside them the detector output stays.

## 1. Method and parameters

### 1.1 Inputs
- `TabRef` for each requested part (`t2.overrides.tab.read_tab`; unchanged track choice, see section 7 for its defects). Score-time seconds are used only as a **relative clock** within the file.
- Stems: the part's own stem (`stems.<part>`), the same choice `apply._audio_for` makes. Mix only as a fallback, and then the part's kappa threshold applies unchanged.
- Detector output for the part (`parts.<part>`, `Detected[Track]`), drums from `detect.drums` v5 (hit `time` is the pre-snap V14 onset, R21e). It is used only for **event times and content to compare against**, never to build the warp (T10d rule kept: the warp comes from audio features).
- Beat map (R21i recommends `beatmap.baseline` + `clamp_beats`): **not used by the warp.** It is optional, used only to define sections when the tab has none (section 2.4). The spike did not use it.

### 1.2 Tab events
Notes of one part whose score onsets fall within 30 ms of the first note of the group form one **event** (a chord, or kick+cymbal). Content: drums carry the set of lanes (with the `cymbal` flags); pitched parts carry the set of MIDI pitches and the latest offset. Order and inter-onset ratios inside the tab are the content the method keeps.

### 1.3 Features (hop 512 at 22.05 kHz = 23.2 ms)
| Part type | Audio side | Tab side (rendered on the tab's own clock) | Frame cost |
|---|---|---|---|
| bass, guitar, rhythm, keys | CQT 72 bins from MIDI 24, log(1+100x), folded to 12-bin chroma, L2-normalised; onset strength normalised by its 95th percentile; silence = RMS < 5% of the 95th percentile | chroma roll of sounding notes (onset to offset), onset impulses smoothed [1, .5, .25] | 0.6 (1 - cos chroma) + 0.4 abs(onset difference). Both silent: 0; one silent: 0.5 for the chroma term |
| drums | log-mel flux in three bands, minus a 0.5 s moving mean, clipped at 0, divided by the 95th percentile, clipped to [0,1], smoothed [.5, 1, .5] | per-lane band weights: kick (1,0,0), snare (0,1,.6), yellow/blue (0,.4,1), green (.2,.5,1); smoothed [.5, 1, .5] | mean over bands of abs(tab - audio) |

Joint cost = mean of the layer costs of every part present in both the tab and the stems.

Spike finding that set the drum row: the first drum feature (raw flux, no moving-mean removal, sampled rather than pooled to the coarse rate) put the path on the slope limit. S1a recovered 0% of hits, against 87% after the change. The noise floor of raw flux makes the silent frames between tab hits expensive.

### 1.4 Song-level (joint) warp: decided, with evidence
Gallows Pole bass aligned alone pinned the path at the 0.5 slope limit (local ratio min/median 0.499/0.505, placement 0.17, kappa 0.002). The same MIDI's guitar aligned well. With the joint warp the bass reached placement 1.00, kappa 0.81 and section coverage 1.00, with no loss on the other parts (table in section 6). One warp per file is also what the constraint implies: the tab's clock is one clock.

A part that fails inside an accepted file is refused alone (section 3) and does not pull the warp, because the warp's cost is a mean over parts. Parts can be excluded from the warp by setting (`warp_parts`), with the default all parts.

### 1.5 DTW
- Coarse: features pooled over 4 frames (max for onset/flux rows, sum for chroma), full cost matrix, subsequence DTW (free start and end column, tab fully consumed).
- Fine: band of +-0.35 s (+-15 frames) around the coarse path interpolated to fine rows.
- Steps: (1,1) costs C[i,j]; (1,2) costs C[i,j-1] + C[i,j]; (2,1) costs C[i-1,j] + C[i,j]. The local ratio audio/tab therefore stays in [0.5, 2] over any stretch; no slope or band assumes a global tempo. The band follows the coarse path, not the diagonal.
- Implementation: row-vectorised numpy (each row depends on rows i-1 and i-2), no numba. Spike runtime: about 1 to 2 s per song for the warp, plus feature extraction (CQT dominates).
- Not in v1: jumps (repeats taken a different number of times, a missing verse). A structure mismatch shows up as a slope-pinned stretch, low section coverage there and an audio-only span; the part is not refused for it unless kappa fails. If R18b-run finds structure mismatches common, the follow-up is a JumpDTW variant (an open question, not a v1 task).
- Transposition (pitched): try chroma rotations {0, -1, +1, -2, +2} on the coarse pass, keep the lowest cost, and report the chosen shift. **Not spiked** (both MIDIs are in concert pitch); a non-zero choice is reported as a finding, never hidden.

### 1.6 Event matching (per part)
- Prediction: each tab event's score time through the fine path (median audio frame per tab frame, interpolated): `pred_i`.
- Audio events, in priority order: (1) detector events of the part (drum hits clustered at 30 ms, note onsets), (2) stem-envelope onsets (`align.audio_onsets` on `align.onset_envelope`, 2.9 ms hop) further than 30 ms from any detector event. The spike used (2) only (no cached detector output exists for these songs).
- Width: `sigma_i = clip(0.4 x local IOI_i, 30 ms, 150 ms)`, where local IOI is the smaller predicted gap to the neighbouring events. Candidates within +-2.5 sigma. This scales with the music, so it is not a fixed-ms rule.
- Score of pairing event i with onset j: `1 + 0.8 (sim_ij - 0.5) - 0.5 ((t_j - pred_i)/sigma_i)^2`; a pair is allowed only if the score is > 0; "unmatched" scores 0. `sim` is the cosine of the event's content vector with the onset's evidence: pitched = tab pitch classes vs onset chroma (CQT 23 to 160 ms after the onset); drums = expected band vector vs the onset's band peaks.
- DP over (event, onset) with monotonic one-to-one assignment (running-maximum form, O(events x onsets) numpy). Output per event: onset index or none.

### 1.7 Parameter table
| Name | Value | Status |
|---|---|---|
| hop / coarse factor / band | 512 (23.2 ms) / 4 (93 ms) / +-0.35 s | spike values, not swept |
| step set (local ratio range) | (1,1),(1,2),(2,1) -> [0.5, 2] | design choice |
| event cluster | 30 ms | same as existing drum clustering |
| sigma | 0.4 x local IOI, 30 to 150 ms; window 2.5 sigma | spike values, not swept |
| score weights | content 0.8, timing 0.5 | spike values, not swept |
| pitched cost mix | 0.6 chroma / 0.4 onset | spike values, not swept |
| refusal kappa (song mean, part) | 0.30 / 0.30 | **DEV-TUNED** (section 3) |
| section covered | placement >= 0.5 and content agreement >= 0.5 | **DEV-TUNED**, spike definition |
| rhythm-ratio tolerance | x1.25 | dev-chosen, not tuned |

## 2. Metrics (exact definitions)

Notation per part: E = tab events (n_E), M = matched events (each with a placed audio time `a_i`). Content source C = the evidence the metric compares with: **audio evidence** (always available: onset chroma for pitched parts, onset band for drums) and, when present, **detector content** (drum lanes from `detect.drums`, pitch from a pitched detector) or a **reference chart** (bench only).

1. **Placement** = |M| / n_E. Order is guaranteed by the monotonic DP, so placement measures how much of the tab found a place in order.
2. **Content agreement** (per content source) = share of matched events whose content agrees: pitched (audio) = argmax of onset chroma is one of the event's pitch classes; drums (audio) = the onset's strongest band equals the event's main band; drums (detector/chart) = every tab lane of the event is present among the source's hits within 35 ms of `a_i` (counted per hit as `lane_agreement_hits`). The 35 ms here pairs two events at the same audio onset; it is not a tab-timing test.
3. **Sequence agreement** = (matched and agreeing events) / n_E, i.e. placement x content agreement. This is the headline number.
4. **Chance and kappa**: chance = the same content test on 400 random (tab event, audio onset) pairs of the part (fixed seed). kappa = (content agreement - chance) / (1 - chance). It is used for refusal (section 3).
5. **Interval agreement** (pitched): over adjacent tab events i, i+1 both matched, with a pitch from the content source: share where the semitone step of the lowest tab pitch equals the source's step (`exact`), and equal mod 12 (`mod12`). Reported only with a pitch source; the CQT argmax is weak (section 6, S2 ceiling).
6. **Rhythm-ratio agreement** (all parts): over adjacent triples all matched: r_tab = IOI1/IOI2 in score time, r_aud the same in placed audio time. They agree when |log2(r_aud / r_tab)| <= log2(1.25). This is the "local rhythm ratios within a phrase" content; it does not separate songs (section 3) and is not used for refusal.
7. **Section coverage**: sections are the tab's own (MIDI marker / GP section text; else 4-bar blocks from the tab's time signatures; the spike used 16-beat blocks of the tab tempo). A section with >= 4 events is covered when its placement >= 0.5 and content agreement >= 0.5. Section coverage = covered / sections. Plus **audio-only spans**: stretches >= 8 s of the recording where the stem has onsets but no tab event was placed, from the audio side.
8. **Diagnostics only (never quality, never a gate):** local ratio of the warp over 8 s windows (min / median / max), the share of windows pinned at the slope limit (< 0.52 or > 1.9), median |a_i - pred_i|, and, on the bench, the share of placed events on a reference-chart onset within 35 ms.

**Reported per part**: placement, content agreement and sequence agreement (per content source, labelled), chance, kappa, interval agreement (pitched with a pitch source), rhythm-ratio agreement, section coverage with the list of uncovered sections, audio-only spans, the chosen transposition and the diagnostics block. **Per song**: mean kappa, accept/refuse and the reason.

**Not reported, by rule:** whole-song tempo or BPM comparison of tab against recording, onset F1 or any +-ms hit rate of the tab's own times, offset, drift spread.

## 3. Refusal rule

- **Song**: refuse the whole file when the mean of the per-part audio kappa (over parts with >= 32 events) is < **0.30**. Reason text: "tab content does not follow this recording (mean kappa K over parts ...)". The detector output stays untouched.
- **Part** (inside an accepted song): refuse the part when its audio kappa < **0.30**. The detector output stays and a review span says why.
- **Never** refuse for tempo: the constant-tempo tab vs a varying recording is the normal case.
- Statistic: audio-only kappa (onset chroma or onset band), so it works without a detector and does not inherit a detector's lane errors. Detector or chart agreement is reported beside it.

How 0.30 was chosen (dev, joint warp):

| | Black Dog drums | BD bass | BD guitar | Gallows Pole drums | GP bass | GP guitar | song mean |
|---|---|---|---|---|---|---|---|
| right song (BD) | 0.574 | 0.357 | 0.585 | | | | **0.505** |
| right song (GP) | | | | 0.419 | 0.812 | 0.568 | **0.600** |
| BD tab vs GP audio | 0.104 | 0.164 | 0.064 | | | | **0.111** |
| GP tab vs BD audio | | | | 0.150 | 0.134 | 0.258 | **0.181** |

Song mean: right 0.505 / 0.600, wrong 0.111 / 0.181. 0.30 sits near the middle of the gap (0.181 to 0.505), so either side has about 0.12 to 0.20 of margin. Part level: the lowest right part is 0.357 (BD bass) and the highest wrong part 0.258 (GP guitar vs BD), so the margin is 0.10 and thin. With per-part warps (no joint), one wrong part reached 0.360 (GP drums tab vs BD audio), which is a further reason the joint warp is required. Two songs is very little: R18b-run adds negatives (each tab against several other songs' stems, and decoy tracks) and must report this table again before the number stands.

Rhythm-ratio agreement does not separate songs (drums wrong 0.70 to 0.73 vs right 0.80), and neither does placement (wrong-song guitar 0.90 to 0.95); neither is used.

## 4. Merge into detector output

The tab says **which** notes and lanes/pitches; the audio says **when**. Per part, after acceptance:

| Event class | Inside a covered section | Uncovered section / outside the tab's span |
|---|---|---|
| **matched** (tab event with an audio event) | emit at the audio event's time (detector time first, else envelope onset). Drums: one hit per tab lane, lane and cymbal from the tab, velocity and confidence from the detector hit when there is one. Pitched: every tab pitch at that onset; offset = detector offset if it has one, else onset + tab duration x local warp ratio | same rule (a matched event is good evidence wherever it is) |
| **tab-only** (no audio event) | **not emitted** (default `tab_only="drop"`); counted, and a `tab_not_heard` review span per section with any | not emitted |
| **audio-only** (detector event, no tab event) | **dropped** from the part (default `audio_only="drop"`); kept in the follow report; a `not_in_tab` review span per section with any | **kept unchanged** (the detector output stays where the tab does not speak) |

- Nothing is ever moved onto the tab grid, and no event is emitted at a warped tab time. `emit_flagged` for tab-only events (at the predicted time, confidence 0) exists only as an opt-in setting for a later playtest and is off.
- Lanes for pitched parts: the tab gives pitch, a chart needs 5-fret lanes. A matched pitched event keeps the detector's lane when the detector event has as many notes as the tab event; otherwise the lane is `None` and pitch is set. No pitch-to-lane reducer exists in `t2` today (checked: `style/baselines.py` only reduces difficulty). That is an open question (section 8), not part of R18b-build.
- Provenance: `parts.<part>.by.source = "override"`, `by.detector = "override.follow"`, `by.settings` holds the part metrics, the counts (matched / tab-only / audio-only kept / audio-only dropped) and `follow_version`. The displaced detector output's comparison stays as a `Check`, as today. No schema change: per-event origin is counted in settings and listed in the report, not added as a new `NoteFlag` (that enum is source-encoding flags).
- Mode `check` (existing): no replacement; review spans `tab_disagrees` per uncovered section and the metrics as `Check`s.

## 5. Interface for R18b-build

Package `engine/t2/overrides/follow/` (new). The global-offset aligner (`overrides/align.py`) stays as it is for reference charts (CH charts are in recording time); **tabs (`kind="tab"`) switch to follow** in `apply._apply_one`. This is a decision that follows from the constraint (the offset path refuses every real tab by design); see open question 1.

```python
# follow/settings.py
@dataclass(frozen=True, slots=True)
class FollowSettings:
    sr: int = 22050; hop: int = 512; coarse: int = 4; band_s: float = 0.35
    cluster_s: float = 0.030
    sigma_frac: float = 0.4; sigma_min_s: float = 0.030; sigma_max_s: float = 0.150; window_sigmas: float = 2.5
    w_content: float = 0.8; w_time: float = 0.5; pitched_chroma_weight: float = 0.6
    transpositions: tuple[int, ...] = (0, -1, 1, -2, 2)
    min_kappa_song: float = 0.30; min_kappa_part: float = 0.30; min_part_events: int = 32  # DEV-TUNED
    section_min_placement: float = 0.5; section_min_agreement: float = 0.5               # DEV-TUNED
    rhythm_ratio_tol: float = 1.25
    tab_only: Literal["drop", "emit_flagged"] = "drop"
    audio_only: Literal["drop", "keep"] = "drop"   # inside covered sections only
    warp_parts: tuple[str, ...] | None = None       # None = every part present
FOLLOW_VERSION = "r18b-1"

# follow/events.py
@dataclass(frozen=True, slots=True)
class TabEvent:
    index: int; score_s: float; end_s: float
    lanes: tuple[int, ...] = (); cymbal: tuple[bool | None, ...] = (); pitches: tuple[int, ...] = ()
    velocity: int | None = None; section: int = 0
@dataclass(frozen=True, slots=True)
class AudioEvent:
    index: int; time_s: float; source: Literal["detector", "onset"]
    detector_index: int | None = None
    lanes: tuple[int, ...] = (); pitches: tuple[int, ...] = ()
def tab_events(track: Track, cluster_s: float = 0.030) -> list[TabEvent]
def tab_sections(ref: TabRef, events: list[TabEvent]) -> list[tuple[float, float, str]]  # score-time spans
def audio_events(detected: Track | None, onsets_s: np.ndarray, cluster_s: float = 0.030) -> list[AudioEvent]

# follow/features.py
@dataclass(slots=True)
class Layer:   # one part, both sides on their own frame grids
    part: str; tab: np.ndarray; audio: np.ndarray; audio_silent: np.ndarray
def audio_features(y: np.ndarray, part: str, s: FollowSettings) -> tuple[np.ndarray, np.ndarray]
def tab_features(events: list[TabEvent], part: str, n_frames: int, s: FollowSettings, shift: int = 0) -> np.ndarray
def frame_cost(tab: np.ndarray, audio: np.ndarray, audio_silent: np.ndarray, part: str) -> np.ndarray
def onset_evidence(y_feats, t: float, part: str) -> np.ndarray  # chroma(12) or bands(3)

# follow/dtw.py
@dataclass(slots=True)
class Warp:
    tab_s: np.ndarray; audio_s: np.ndarray          # monotone, fine path
    transposition: int = 0
    def __call__(self, score_s: np.ndarray) -> np.ndarray      # score -> predicted audio seconds
    def local_ratio(self, window_s: float = 8.0) -> np.ndarray # diagnostic only
def subsequence_dtw(cost: np.ndarray, lo: np.ndarray | None = None) -> np.ndarray  # (k, 2) path
def joint_warp(layers: list[Layer], s: FollowSettings) -> Warp

# follow/match.py
@dataclass(frozen=True, slots=True)
class Match:
    tab_index: int; audio_index: int | None; predicted_s: float; placed_s: float | None; score: float
def match_events(tab: list[TabEvent], audio: list[AudioEvent], warp: Warp, evidence, part: str,
                 s: FollowSettings) -> list[Match]

# follow/metrics.py
@dataclass(slots=True)
class SectionMetrics:
    label: str; score_start_s: float; score_end_s: float; events: int
    placement: float; agreement: float; covered: bool
@dataclass(slots=True)
class PartMetrics:
    part: str; events: int; placement: float
    agreement: dict[str, float]            # by content source: "audio", "detector", "chart"
    sequence_agreement: dict[str, float]
    chance: float; kappa: float
    interval_exact: float | None; interval_mod12: float | None; interval_pairs: int
    rhythm_ratio: float; section_coverage: float; sections: list[SectionMetrics]
    audio_only_spans: list[tuple[float, float]]
    diagnostics: dict[str, Any]            # local ratio min/med/max, pinned share, median |placed - predicted|
def part_metrics(tab, audio, matches, evidence, part, s, *, reference: Track | None = None) -> PartMetrics

# follow/merge.py
@dataclass(slots=True)
class MergeResult:
    track: Track; matched: int; tab_only: int; audio_only_kept: int; audio_only_dropped: int
    spans: list[ReviewSpan]
def merge_part(detected: Track | None, tab: list[TabEvent], audio: list[AudioEvent],
               matches: list[Match], metrics: PartMetrics, warp: Warp, s: FollowSettings) -> MergeResult

# follow/api.py
@dataclass(slots=True)
class PartFollow:
    part: str; metrics: PartMetrics; accepted: bool; reason: str; merge: MergeResult | None
@dataclass(slots=True)
class FollowResult:
    warp: Warp; parts: dict[str, PartFollow]; song_kappa: float; accepted: bool; reason: str
def follow_tab(refs: dict[str, TabRef], stems: dict[str, Path], detected: dict[str, Track | None],
               s: FollowSettings = FollowSettings()) -> FollowResult
```

Wiring (R18b-build): `apply._apply_one` groups the `kind="tab"` specs that share a file and calls `follow_tab` once per file. Each part gets an `OverrideReport` with `source="override.follow"`, `align` = the part's `PartMetrics` as a dict, and `aligned_within_20ms` left False and documented as not applicable to follow (no ms criterion).

## 6. Spike results (CPU, verified on the real files)

Content source for these numbers: audio evidence (`kappa`), plus the library chart for Black Dog drum lanes. No cached detector output exists for either song under `F:\transcriber-2\out` (searched), so the detector-content column could not be measured.

### Real MIDIs, joint warp (the design)
| Song / part (track) | events | placement | content agr. (audio) | seq. agreement | chance | **kappa** | interval exact / mod12 | rhythm ratio | section coverage | lane agr. vs chart (hits) |
|---|---|---|---|---|---|---|---|---|---|---|
| Black Dog drums [2] | 707 | 0.918 | 0.735 (band) | 0.675 | 0.378 | **0.574** | - | 0.802 | 0.773 | 0.739 |
| Black Dog bass [3] | 651 | 0.963 | 0.450 | 0.433 | 0.145 | **0.357** | 0.140 / 0.176 | 0.732 | 0.372 | - |
| Black Dog guitar 1 [4] | 687 | 0.994 | 0.720 | 0.716 | 0.325 | **0.585** | - | 0.720 | 0.907 | - |
| Gallows Pole drums [12] | 701 | 0.792 | 0.625 (band) | 0.495 | 0.355 | **0.419** | - | 0.800 | 1.000 | no drum chart |
| Gallows Pole bass [10] | 530 | 1.000 | 0.872 | 0.872 | 0.318 | **0.812** | 0.539 / 0.609 | 0.856 | 1.000 | - |
| Gallows Pole 12 string [7] | 895 | 0.999 | 0.732 | 0.731 | 0.380 | **0.568** | - | 0.718 | 0.913 | - |

Black Dog drums section coverage uses chart-lane agreement; Gallows Pole drums uses placement only (no chart), so its 1.000 is weaker evidence.

Diagnostics only: the warp's local ratio (audio/tab, 8 s windows) was 0.87 to 1.19 (median 0.92) on Black Dog and 0.77 to 1.05 (median 0.79 to 0.82) on Gallows Pole. Both are far from constant over the song, which is why the global aligner refused them. Audio-side coverage: Black Dog's tab maps to 16.9 to 290.7 s of a 291.5 s recording, with two audio-only spans of 11.7 s and 10.9 s (90.5 to 102.2 s, 207.5 to 218.4 s). Gallows Pole's tab maps to 3.2 to 227.4 s of a 306.1 s recording, so **the last 79 s of the recording are not in the MIDI** (or the warp compressed them). This was not checked by ear; R18b-run listens to it.

### Against the alternatives (same files)
| Part | per-part warp kappa | joint warp kappa | **one global tempo + offset** kappa (forbidden baseline) |
|---|---|---|---|
| BD drums (chart lanes / band) | 0.549 / 0.568 | 0.581 / 0.574 | 0.065 / 0.084 |
| BD bass | 0.384 | 0.357 | 0.069 |
| BD guitar | 0.542 | 0.585 | -0.055 |
| GP drums (band) | 0.465 | 0.419 | 0.136 |
| GP bass | **0.002** (path pinned at 0.5) | **0.812** | -0.032 |
| GP guitar | 0.560 | 0.568 | 0.148 |

The global linear fit is near chance on every part, which shows on the real files what Aaron's constraint says. Placement alone would hide this: the global fit still places 74 to 99% of events, because dense parts always find some onset.

### Synthetic (verified)
| Case | placement | content | rhythm ratio | diag: placed within 35 ms of truth |
|---|---|---|---|---|
| S1a: BD chart drums as a "tab", rubato swing +-12%, x1.06, lead-in, vs real drum stem | 0.954 | lanes 0.884 (chart), band kappa 0.612 | 0.773 | 0.869 |
| S1b: same, pure stretch x0.90 | 0.877 | lanes 0.817 | 0.759 | 0.646 |
| S1c: same, swing +-25% | 0.902 | lanes 0.838 | 0.741 | 0.602 |
| S2: synthetic bass line, rubato +-20%, x0.9, 1.2 s fermata, tab = score | 0.983 | 0.851 (kappa 0.836) | 0.979 | 0.983 |
| S3: a different random line vs S2's audio | 0.717 | 0.163 (kappa 0.077) | 0.459 | - |

What S1/S2 say about the metrics: on S2, placement is 98% right, yet CQT content agreement reads 0.85 and interval-exact 0.79. That is the **ceiling of the CQT-argmax evidence**, not alignment error (the window after an onset overlaps the next short note). Real interval numbers (BD bass 0.14) are mostly that estimator on a fast riff, so they say little about the tab. On S1, dense real drums give 60 to 87% within 35 ms of truth: the warp is right (lanes 0.82 to 0.88) but the event DP sometimes takes the neighbouring onset in 16th-note runs. R18b-build should target S1a >= 0.90 (hoped-for, not verified).

### Failures and limits, honestly
- Gallows Pole bass fails alone (kappa 0.002); fixed only by the joint warp. A tab with a single part therefore has no joint help: single-part files are the risky case.
- Black Dog bass is the weakest accepted part (kappa 0.357, section coverage 0.37), close to the threshold. Whether the fan bass line is wrong or the CQT evidence is weak on a fast riff is not known.
- S1b/S1c have the warp pinned at the slope limit in some windows (min ratio 0.50); recovery is lower there.
- Black Dog drum tab vs Gallows Pole audio has no lane source; refusal relies on band kappa (0.104).
- Nothing was listened to. The 79 s Gallows Pole tail is unexplained.

## 7. R18 small defects: interfaces for R18b-fix (not fixed here)

R18b-fix can run in parallel with R18b-build; they touch different modules (`tab.py`, `align.py` vs the new `follow/`).

1. **Pad-voice keys auto-pick** (`tab.choose_track`, Gallows Pole [3] "voice" program 95 chosen for `keys`). Rule: a program-only match from the synth/pad range 80 to 95 does not choose a track; the part must also match by name, else refuse with the candidates. Interface: `_program_matches(part, program, *, strong: bool)`, where 80 to 95 count only as `strong=False`, and `choose_track` refuses when the only surviving evidence is weak. Test: Gallows Pole `--tab keys` refuses and lists [3]; a track named "Synth Pad" with program 90 is still chosen.
2. **Mandolin counted as guitar** (program 24 used by a "mandolin" track). Rule: a name that names another instrument excludes the track from a part even when the program fits. Interface: `NAME_EXCLUDES: dict[str, tuple[str, ...]]` with `guitar`/`rhythm`: ("mandolin", "banjo", "ukulele", "uke", "sitar", "violin", "fiddle", "voice", "vocal", "bagpipe"); applied before the name/program narrowing. Test: Gallows Pole `guitar` candidates become [7] and [8] (still a tie -> still refused, which is correct).
3. **Tie-guitar case** (Black Dog [4] "Guitar 1" vs [5] "Guitar 2", same program). Keep refusing (never guess), but make the refusal usable: `UnsupportedTab` gains `candidates: list[Candidate]`, and with follow available, the CLI offers `--track guitar=auto-follow`, which runs the follow aligner on each tied candidate against the guitar stem and picks the highest part kappa only if it beats the next by >= 0.10 (else refuse with both kappas). Interface: `choose_by_audio(cands, score: Callable[[int], float], margin=0.10) -> Candidate`. This depends on R18b-build's `follow_tab`, so its wiring waits for build; the `candidates` field does not.
4. **Black Dog bass chart near-threshold refusal** (reference chart path, `align.estimate_offset`: ncc 0.241 < 0.25 with match 99.1%, gap 1.25 ms, spread 7.5 ms). Rule: a grey zone `0.20 <= ncc < min_ncc` is accepted when **all** of these hold: `peak_ratio >= 1.10`, `match_rate >= 0.95`, `method_gap_s <= 0.005`, `window_spread_s <= 0.010` and `residual_median_s <= 0.012`. Interface: `estimate_offset(..., grey_ncc: float = 0.20)`; `AlignResult.accepted_by: Literal["ncc", "corroborated", ""]`; bump `ALIGNER_VERSION`. These are DEV-TUNED from one case: Black Dog bass passes every test, and Track00019 (R16b) stays refused (it fails on peak ratio, an independent test). Test set for the fix: all R16b 79 Slakh stems and the R18 controls must show no new wrong acceptance. Tabs no longer reach this path (they use follow), so it only concerns reference charts.

## 8. Test plan

**Unit (R18b-build, CPU, synthetic, no files):**
- DTW: identity path on equal sequences; a known monotone warp (stretch x0.7, x1.4, sinusoidal +-25%) recovered within 1 frame; slope never outside [0.5, 2]; open ends (tab embedded at 10 s of longer audio).
- Event DP: monotonic, one-to-one; a tab event with no onset in its window is unmatched; content breaks a timing tie.
- Synthetic pitched audio (the spike's `synth_audio`): rubato +-20%, x0.9, a 1.2 s fermata -> placement >= 0.95 and placed within 35 ms of truth >= 0.95 (spike 0.983/0.983); a different line -> kappa < 0.30 (spike 0.077).
- Constant-tempo tab vs varying-tempo audio is **accepted** (regression for the constraint).
- Merge: matched takes the audio time and tab content; tab-only is not emitted; audio-only is dropped inside a covered section and kept outside; nothing lands on a tab-grid time (assert every emitted time is an audio event time).
- Metrics: hand-computed examples for each definition in section 2, including chance and kappa.
- Joint warp: a part whose own features are uninformative (silence in its stem for the first half) still gets placed from the other layer.

**Real (R18b-run, CPU, dev only):**
- Black Dog (D1) and Gallows Pole (D3), all three parts, joint warp: report the section 6 table again; must reproduce the spike within +-0.03 kappa or explain why.
- With detector output: run `t2 run` stems-input (GPU, a separate run task, not this one) or reuse it if cached; report detector-content agreement beside audio agreement.
- Negatives: each tab against at least 4 other songs' stems (same parts) plus the R18 decoy tracks (Vocal, voice/Pad, backing, mandolin, banjo) as a part -> re-derive the refusal table and say whether 0.30 still separates.
- Synthetic on real stems: S1a to S1c (spike cases) as a regression; target S1a placed-within-35 ms >= 0.90.
- Listen: the Gallows Pole 227 to 306 s span and the two Black Dog audio-only spans.

## 9. Build split (opus-task-splitting rule)

| Sub-task | Model | Depends on | Parallel |
|---|---|---|---|
| R18b-build-a: `follow/settings.py`, `events.py`, `features.py` + tests | Sonnet medium | this doc | yes, with b and fix |
| R18b-build-b: `follow/dtw.py` (banded subsequence DTW, joint warp, `Warp`) + synthetic warp tests | Sonnet medium | this doc (interfaces only) | yes, with a and fix |
| R18b-build-c: `follow/match.py`, `metrics.py` + tests | Sonnet medium | a, b | no |
| R18b-build-d: `follow/merge.py`, `api.py`, wiring in `apply._apply_one` for `kind="tab"`, CLI report + tests | Sonnet medium | c | no |
| R18b-fix (items 1, 2, 4 and the `candidates` field of 3) | Sonnet medium | this doc | yes, with build-a/b/c |
| R18b-fix-3b: `choose_by_audio` wiring | Sonnet medium | build-d, fix | no |
| R18b-run | Haiku run, Sonnet report | build-d, fix | no |

One commit per sub-task. The spike script is the reference for every number above; build re-implements it in `t2` and does not import it.

## 10. Open questions for Aaron

1. **Tabs default to follow**, and the global-offset path stays only for reference charts. OK? (The offset path refuses every real tab by design, so keeping it for tabs contradicts your constraint.)
2. **Audio-only events inside covered sections are dropped** (the tab decides which notes are emitted there). Drum ghost notes the fan tab left out disappear too. Drop (recommended, it is what "the tab guides which notes are emitted" means) or keep them flagged?
3. **Pitched lanes:** a tab gives pitch, a chart needs 5-fret lanes, and `t2` has no pitch-to-lane reducer. For now matched notes keep the detector's lane when the counts agree, else lane None. Do you want a contour-preserving pitch-to-lane mapper as its own task?
4. **Structure differences** (repeats, missing verses): v1 has no jumps; they show as uncovered sections and audio-only spans, and the detector output stays there. Build jumps only if R18b-run finds them common?
5. **Thresholds from two songs:** kappa 0.30 has a thin part-level margin (0.258 vs 0.357). Is it acceptable to ship it marked dev-tuned until R18b-run's extra negatives, or hold acceptance until then?

## Verified vs hoped-for

Verified (spike, CPU, real files and synthetic):
- The joint follow warp gives kappa 0.36 to 0.81 on all six real parts, where the global offset aligner refused all of them (R18) and a global tempo+offset fit gives -0.06 to 0.15.
- The cross-song negatives give a song-mean kappa of 0.11 and 0.18 against 0.51 and 0.60 for the right song.
- Synthetic rubato, stretch and fermata: placement 0.88 to 0.98; pitched synthetic placed 98% within 35 ms of truth.
- `pytest tests/unit -q -p no:cacheprovider`: 1325 passed, 3 skipped. `ruff check` (engine/): clean.

Hoped for, not verified:
- Detector-content agreement (no cached detector output for these songs).
- Interval agreement as a tab-quality measure (limited by the CQT estimator: S2 ceiling 0.79).
- Transposition search, jumps, beat-map sections, S1a >= 0.90 within 35 ms: designed, not spiked.
- Anything by ear.
