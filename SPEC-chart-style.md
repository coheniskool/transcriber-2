# Chart Style Analysis: Specification

Version 1.1 · 2026-11-30 · Status: **approved 2026-11-08** ("All. Begin spec"); **amendment A1 accepted 2026-11-30** (marked *A1*; from `docs/reports/design-review-2026-11-30.md`); tasks S1–S8 are in `tasks/plan.md` Phase 2.5
Parent spec: `SPEC.md` (Transcriber 2.0). Data: `docs/datasets.md` and plan task T4b (local CH library index).

---

## 1. Objective

Learn how the best human-made charts are built, and turn that into rules the chart writer follows.

The work measures professional and well-reviewed Clone Hero / Rock Band / Guitar Hero charts and produces four things Transcriber 2.0 uses when it writes a chart:

1. **A readable style guide** (`docs/chart-style-guide.md`): patterns, rules and guidelines per instrument and difficulty, each with numbers and an example from a real chart.
2. **Lint rules** (`engine/t2/charts/rules/*.yaml` + checks): machine checks run on every generated chart (plan T19).
3. **Statistical priors** (`priors.json`): measured distributions the generator and difficulty reducer tune toward (plan T17, T18).
4. **Per-charter style profiles:** how Harmonix, Neversoft and the strongest customs differ, so a style can be chosen.

**Why:** STRUM's charts are onset-accurate but not authored. Its own guitar F1 is 65%, and what makes a chart *good to play* (what to leave out, chord choice, fret movement, sustains, star power, difficulty steps) is a set of conventions, not a transcription problem. The best charts in Aaron's library encode those conventions.

**Decisions (2026-11-08):**
- **Gold set:** Tier 1 is Harmonix, Rock Band and Neversoft; reviewed customs are Tier 2. Fortnite Festival is excluded.
- **Default style:** pooled across all Tier 1 charts.
- **Outputs:** all four above.
- **Scope:** all instruments (guitar, bass, drums, keys, vocals) at every difficulty.
- **Conflicts:** published authoring rules win; mined patterns that conflict are flagged for Aaron.

---

## 2. Quality tiers (the gold set)

Tiers come from `song.ini` fields (`charter`, `icon`) after normalising colour tags (`<color=…>Neversoft</color>` → `neversoft`) and case.

| Tier | Who | How identified | Count in `M:\_Organized` (charter/icon counts, 2026-11-08) |
|---|---|---|---|
| **1 Official** | Harmonix, Rock Band, Neversoft (Aaron, 2026-11-08) | `charter` = harmonix or neversoft (after colour-tag removal); `icon` ∈ {rb1dlc, rb2dlc, rb3dlc} or another Rock Band disc/DLC icon | harmonix ≈1,900 (exact match) · rb1/2/3 DLC icons 1,701 · neversoft ≈187 |
| **2 Reviewed** | Rock Band Network (Harmonix-run peer review), C3 releases, Custom Songs Central | `icon` ∈ {rbn, ccc, csc}; C3 charter list | rbn 1,933 · ccc 311 · csc 188 |
| **3 Community** | Other named customs | everything else that passes the audio-match check | remainder |

Rules:
- Every song first passes T4b's audio-match check; failures, `[dupN]` and `_Organized_needs_review` are excluded.
- **Excluded from rule mining:**
  - Fortnite Festival charts (Aaron, 2026-11-08), identified by `charter`/`icon`/folder name containing "fortnite" or "festival";
  - 6-fret Guitar Hero Live charts (FreeStyleGames, `ghtv`), which use a different lane model;
  - charts missing the instrument being analysed;
  - auto-generated charts, including anything STRUM made.
- Tier 1 sets the rules. Tier 2 confirms them and widens genre coverage. Tier 3 is used only for priors on gaps, labelled as such.
- The tier lists live in `engine/t2/style/tiers.yaml`, so Aaron can move a charter between tiers.

---

## 3. What gets measured

Everything is measured per **instrument × difficulty × tier**, and where possible per game/era (RB1–RB4, GH, RBN) and per section type (verse, chorus, solo, from the chart's section events).

### 3.1 Common (all instruments)
- Note density (notes per second, per beat), overall and per section, with peak-to-mean ratio.
- Grid use: share of notes on 4th/8th/16th/32nd/triplet positions, against tempo.
- Tempo map style: tempo markers per minute, time-signature events.
- Star power / overdrive: phrases per song, phrase length, spacing, and where they fall (section starts, sustains).
- Section events: count and naming.
- **Difficulty reduction:** for each step (Expert→Hard→Medium→Easy):
  - share of notes kept;
  - which notes survive (beat strength, duration, pitch extremes);
  - how chords collapse;
  - how the grid coarsens.

### 3.2 Guitar and bass (5-fret)
- Chord rate and the shapes used per difficulty (e.g. G+O, 3-note chords).
- **Fret movement against pitch:** how often a higher pitch maps to a higher fret (contour agreement), typical jump size, and how often the whole range is used.
- Sustains: minimum length against tempo, release gaps, and the share of sustained notes.
- HOPO/tap use; forced vs natural HOPO and the threshold used.
- Open notes (bass, GH-style).
- Repeated-note and trill/tremolo markers; solo markers.

### 3.3 Drums
- Lane distribution (kick, snare, hi-hat, ride, crash, toms) and pro tom/cymbal markers.
- Hand limits: maximum simultaneous hand notes, plus kick.
- Kick patterns per difficulty (thinning rules), and 2x-kick use.
- Drum fills / overdrive activation lanes.
- Disco-flip sections.
- Roll/swell markers.

### 3.4 Keys
- 5-lane: range folding, chord rate, how wide piano parts compress into 5 lanes.
- Pro keys: range shifts and hand spans.

### 3.5 Vocals
- Phrase length and gaps, pitch range, talkies (non-pitched words), slides, harmonies (HARM1–3) and their use.

### 3.6 Chart against audio (songs with stems only)
This is the part that tells the generator what a charter *leaves out*. On the T4b subset with separate stems:
- Share of detected stem onsets that are charted, per difficulty and instrument.
- Which audio events get skipped: quiet, off-beat, fast runs, or masked by another instrument.
- Charted-note offset from audio onset (sync convention).
- Does density track stem loudness/energy?

---

## 4. From measurements to rules

Each output item has a source and a strength.

| Strength | Criterion (on Tier 1, train split) | Becomes |
|---|---|---|
| **Published rule** | Stated in an authoring reference (§4.1) | Lint **error** if it breaks gameplay; **warning** otherwise |
| **Mined rule** | ≥97% of charts comply, and it holds in every game/era with ≥30 charts. *A1:* at least 200 opportunities (places the rule could apply), the Wilson 95% lower bound of compliance ≥95%, and it holds separately in the Harmonix and the Neversoft lineage | Lint **warning**; style guide "rule" |
| **Guideline** | 80–97% comply. *A1:* at least 100 opportunities and Wilson lower bound ≥75% | Style guide "guideline"; a prior, not a lint check |
| **Pattern / prior** | Any measured distribution | `priors.json` only |

*A1, why:* a rule seen 30 times at 97% has a 95% interval of roughly 83–99.9%, so it can land in either band by chance. Compliance is counted per opportunity and per chart, both reported. A pattern that holds in one lineage only is recorded as a lineage convention (Rock Band or Guitar Hero), not a pooled rule; for writing, §4.2.6 (Clone Hero behaviour) decides. Rules mined only from charts that passed the chart-quality gate (AC-S13).

**Conflicts:** when a mined pattern contradicts a published rule (e.g. official charts often break a documented chord rule), the published rule stays in force. The conflict goes in `docs/chart-style-conflicts.md` with the evidence and example charts, for Aaron to decide.

Every rule records:
- `id`, `instrument`, `difficulty`, `statement`;
- the `check` (a measurable expression), `threshold` and `severity`;
- `source` (a published reference or "mined") and `support` (% compliance per tier/era);
- 2–3 example songs and timestamps.

### 4.1 Published references to ingest
These are to be fetched and verified while building; nothing below has been read yet.
- C3 / Rock Band Network authoring docs (`docs.c3universe.com/rbndocs`: guitar/bass, drums, keys, vocals, overdrive). STRUM already encodes part of the guitar/bass authoring rules in `vendor/strum/src/inference/c3_rules.py`.
- Clone Hero chart format documentation for `.chart` and `.mid` (e.g. the community "GuitarGame_ChartFormats" repo), which covers HOPO thresholds, tap/open markers and pro drums notes.
- Moonscraper and Editor on Fire documentation on chart conventions.
- STRUM's drum post-processing rules (`scripts/chart_postprocess.py`: hand caps, single tom per onset, backbeat, playability), treated as *claims to test* against the gold set, not as truth.
- *A1:* `scan-chart` (github.com/Geomitron/scan-chart): the issue checks Bridge and Chorus Encore run (`difficultyNotReduced`, `badSustainGap`, `babySustain`, `invalidChord` and others). Its checks become published rules where they apply.
- *A1, papers to read before S6b and S7a:* ChartGenEval (arXiv 2607.12857, metrics for generated charts: transition familiarity, n-gram typicality, density spikes, self-BLEU, corruption tests); An, Pruyne, Donahue, Jeong (arXiv 2610.14955, Clone Hero guitar chart generation, cross-game transfer); audio2chart (arXiv 2511.03337); STRUM (arXiv 2605.12135).

### 4.2 Six added requirements (Aaron, 2026-11-08)

1. **Tier 1 means an exact charter match.** A `charter` field naming Harmonix or Neversoft *with another name* (e.g. "capta1n_guitarhero, harmonix", about 30 charts) is a fan edit of an official chart and goes to Tier 2, tagged `edited-official`.
2. **Human agreement.** Songs charted by two or more charters are matched by audio fingerprint/duration and by artist/title. The two charts are scored against each other with T20's metric. That gives:
   - a human-agreement ceiling per instrument and difficulty, reported next to every accuracy number;
   - an agreement test for rules: a rule both charters follow is stronger evidence.
3. **Learned difficulty reduction.** The Tier 1 chart sets (Expert/Hard/Medium/Easy, all hand-authored) train a reducer model or rule set for each step. It is compared against STRUM's reducers and EasyChartGenerator on held-out Tier 1 songs, by note-level agreement with the human lower difficulties. The best becomes T18's default.
4. **Song-dependent targets.** Priors are conditional, not global. Density, chord rate, grid and sustain targets depend on tempo, genre (from metadata) and each stem's activity/energy. The default style stays pooled Tier 1; conditioning picks the matching slice.
5. **Balanced data.**
   - Count each song once; one song = one sample.
   - Cap songs per artist (default 10) when mining rules and priors.
   - Keep every version of the same song (Rock Band, RBN, custom) in the same train/val/test split.
6. **Clone Hero conventions decide the output.** Rules come from the charts, but the writer follows Clone Hero's format docs. Where Rock Band and Clone Hero differ (HOPO threshold, `song.ini` `hopo_frequency`/`eighthnote_hopo`, sustain cut-off), the chart is written for Clone Hero's behaviour. Rock Band-only parts (pro guitar/bass, real keys beyond CH support) are parsed for analysis but not written.

---

## 5. Acceptance criteria

- **AC-S1.** The analysis runs from one command over the T4b index and writes a report with per-tier counts. Excluded songs are listed with the reason for each.
- **AC-S2.** Rules mined on the train split hold on the held-out test split: each mined rule's compliance on Tier 1 test charts is within 3 percentage points of train, or the rule is demoted.
- **AC-S3.** Lint false-positive rate on Tier 1 test charts is ≤3% of charts per rule. Errors (gameplay-breaking) fire on 0 Tier 1 charts, or the rule is wrong.
- **AC-S4.** Mutation test: every lint rule catches its own deliberately broken chart (e.g. inserted G+O chord at Medium, a 3-hand drum hit).
- **AC-S5.** The style guide covers all 5 instruments × 4 difficulties. Each rule has numbers, its source, and at least one real example (song + timestamp).
- **AC-S6.** Priors make a measurable difference: on ≥10 test songs, STRUM charts post-processed with the priors are closer to the official charts than raw STRUM charts. The measure is a style distance (density, chord rate, grid and sustain distributions), plus T20 onset F1 that does not drop by more than 1 point.
  - *A1, song specificity:* a chart's distance to its own song's official chart must be smaller than its median distance to other test songs' official charts of similar tempo and genre, both raw and with priors. Priors that close the style gap by making every chart alike fail.
  - *A1, diversity:* self-similarity across generated charts (ChartGenEval-style self-BLEU over n-grams) does not exceed that of the official charts by more than the bootstrap noise.
  - *A1:* every difference is reported with a bootstrap interval over songs.
- **AC-S7.** Per-charter profiles exist for every charter with ≥30 charts in Tier 1–2, with the 5 features that most separate them.
- **AC-S8.** Every conflict between a mined pattern and a published rule is listed with evidence; none is resolved without Aaron.
- **AC-S9.** A human-agreement ceiling is reported for each instrument at Expert from ≥10 multi-charter songs, or reported as blocked with the count found.
- **AC-S10.** The learned reducer matches the human Hard/Medium/Easy charts better than both STRUM's reducer and EasyChartGenerator on held-out Tier 1 songs, or the better existing reducer stays the default.
  - *A1:* "better" is a bootstrap interval of the difference that excludes zero; otherwise the simpler reducer stays.
  - *A1:* each reduced chart's note density, chord rate and hand movement (lane changes per second) fall inside the 10th–90th percentile range of the human charts at that difficulty and tempo.
  - *A1:* one lower difficulty is included in SPEC.md AC14's blind playtest.
- **AC-S11.** No artist contributes more than the cap to mined statistics, and no song (in any version) appears in more than one split. Both are checked by a test.
- **AC-S12.** A generated chart loads in Clone Hero with HOPOs and sustains behaving as the `song.ini` settings say (playtest checklist item).
- **AC-S13 (*A1*).** Only charts that pass the chart-quality gate (`tasks/plan-checkpoint2-followups.md` §B, per instrument) feed mining, priors, profiles, the human ceiling and the reducer. Rejected charts are listed with reasons, and a sample of rejects is measured to show what the gate removes.
- **AC-S14 (*A1*).** Rule strength is reported with its opportunity count and Wilson interval (§4), per lineage; a rule without enough opportunities is reported as "insufficient data", not as a guideline.
- **AC-S15 (*A1*).** The human-agreement ceiling (AC-S9) uses the same metric set as SPEC.md F3.4 (fixed offset, tolerances, lane metrics) and reports its interval; pairs where one chart is an `edited-official` copy of the other are excluded.

---

## 6. Commands

```bash
uv run t2 style index            # build the gold set from T4b's index (tiers.yaml applied)
uv run t2 style measure          # parse charts, extract features -> F:\transcriber-2\style\features.parquet
uv run t2 style mine             # rules, guidelines, priors, profiles, conflicts
uv run t2 style validate         # AC-S2..S4 on the test split + mutation tests
uv run t2 style report           # writes docs/chart-style-guide.md and conflicts.md
uv run t2 lint <song-folder>     # run lint rules on any chart (generated or human)
```

---

## 7. Project structure

```
engine/t2/style/
  tiers.yaml          tier membership (editable)
  parse.py            .chart + .mid -> common event model (reuses STRUM parsers + CH tools parser)
  features/           common.py, guitar.py, drums.py, keys.py, vocals.py, audio_align.py
  mine.py             thresholds -> rules/guidelines/priors; conflict detection
  profiles.py         per-charter profiles
  report.py           style guide + conflicts markdown
engine/t2/charts/rules/   generated + published rule YAML; lint checks read these
engine/t2/charts/priors.json
docs/chart-style-guide.md, docs/chart-style-conflicts.md
F:\transcriber-2\style\   features.parquet, caches (never committed)
```

---

## 8. Testing strategy

- **Unit:**
  - parsers on tiny hand-written `.chart`/`.mid` fixtures covering every event type (HOPO, tap, open, pro drums markers, star power, sections, tempo changes);
  - each feature on a fixture with a known answer;
  - tier normalisation (colour tags, case).
- **Known-answer checks:** a chart compared with itself gives zero style distance; a chart with all notes doubled doubles the density feature.
- **Mutation tests** for every lint rule (AC-S4).
- **Held-out validation** (AC-S2, AC-S3), on the artist-disjoint split from T4b.
- **Real-data spot check:** 5 rules picked at random are checked by hand in Moonscraper against their cited examples.

---

## 9. Boundaries

**Always:**
- Read the library read-only.
- Cite real examples for every rule.
- Keep published and mined rules distinguishable.
- Report rules that failed validation instead of dropping them silently.

**Ask Aaron first:**
- Moving a charter between tiers.
- Resolving any conflict between a mined pattern and a published rule.
- Downloading extra charts (Chorus Encore, C3) to fill gaps.

**Never:**
- Write to `M:\`.
- Commit charts, audio or extracted note data from copyrighted songs (features and aggregate statistics only).
- Train on or mine from STRUM-generated charts.
- Let a mined rule overrule a published one automatically.

---

## 10. Where it fits in the plan

New **Phase 2.5 (Style analysis)** after Checkpoint 2 and before T17–T19. Dependencies:
- **Needs:** T4b (library index) and T8 (event model, shared with `analysis.json`).
- **Feeds:** T17 (chart writer uses priors), T18 (difficulty reduction uses the reduction statistics), T19 (lint runs these rules) and T20 (style distance next to onset F1).

Tasks are added to `tasks/plan.md` after this spec is approved.

## 11. Decisions on the open questions (Aaron, 2026-11-08)

1. **Tier 1** = Harmonix, Rock Band and Neversoft. (Aaron said "Insomniac" at first; he meant Neversoft.) Neversoft charts are Guitar Hero style, so per-game profiles keep Rock Band and Guitar Hero conventions visible inside the pooled default.
2. **Default style** = all Tier 1 charts pooled. Per-era and per-charter profiles still exist for comparison.
3. **`.chart` and `.mid`** are parsed into one event model that keeps the original encoding flags (forced HOPO, tap, open, natural-HOPO threshold), so nothing is lost. Decided by Claude as a default; Aaron may change it.
4. **Fortnite Festival** charts are excluded.
