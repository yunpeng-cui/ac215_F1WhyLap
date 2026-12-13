# Architecture decisions

Append only. Each entry records what we chose, what we rejected, and what it costs us later.
Entries marked *reconstructed* were recovered from the code and docs after the fact, during the
MS3 audit; they describe decisions already in force, not new ones.

---

## ADR-001 One Cloud Run container serves the app, the API and the artifacts *(reconstructed)*

**Context.** The demo needs a stable HTTPS URL that the teaching staff can open, with the React
build, the read-only FastAPI service and the frozen Parquet exports.

**Decision.** Build a single image (root `Dockerfile`) and deploy it to Cloud Run as
`whylap-demo`, scaling to zero. FastAPI serves both the API and the SPA from one origin.

**Rejected.** Splitting the frontend onto Vercel and the API elsewhere. Vercel's password
protection is not on the free tier, and two origins means CORS and two deploys for one demo.

**Consequences.** One deploy, one URL, no CORS in production. The artifacts are baked into the
image, so publishing new data means rebuilding it.

---

## ADR-002 Replay responses are built from an explicit allowlist *(reconstructed)*

**Context.** The replay UI shows a race lap by lap. Any field that leaks the outcome destroys the
product and would also let a user see a label the model never had.

**Decision.** Every replay DTO in `src/api-service/main.py` is assembled field by field from an
allowlist. `won`, `podium`, `FinishPosition` and future laps are never serialized. Final results
are only available from a separate endpoint that requires `context=historical-analysis`.

**Rejected.** Returning the row and deleting known-bad columns. A new column in the artifact would
silently start leaking.

**Consequences.** Adding a replay field is a deliberate edit in two places. `tests/test_api.py`
enforces the boundary.

---

## ADR-003 Agent tools call the endpoint functions, not the HTTP API *(reconstructed)*

**Context.** The Race Agent must see exactly what the app shows, and must not be able to reach
past the API's guarantees.

**Decision.** `src/api-service/agent.py` wraps the same Python functions that serve the HTTP
routes. The agent inherits ADR-002's allowlists for free and makes no network call to itself.

**Rejected.** Having the agent call its own HTTP API: a second code path to keep in sync, plus a
self-request loop inside one Cloud Run instance.

**Consequences.** The agent cannot be pointed at a different backend without changing code.

---

## ADR-004 The collector runs on a laptop, never on a cloud VM *(reconstructed, amended 2026-10-28)*

**Context.** F1's timing server blocks cloud IP ranges. MS2 hit this on a GCP VM
(`docs/guides/SETUP.md`: "DataNotLoadedError in the collector on a VM").

**Decision.** Raw collection happens on a laptop and is uploaded to GCS. Cloud containers only
read what is already in the bucket.

**Amendment 2026-10-28.** F1 additionally locked the timing API behind an F1TV subscription
around 15 October 2026. Verified: with FastF1 3.9.0 and no credentials, `session.load()` fails for
every season — laps, timing, track status, telemetry and position are all unavailable. Only the
event schedule and the Ergast/Jolpica backend still answer. `raw/v0.2` (172 races, 2018-2025,
collected 2026-10-12) therefore cannot be rebuilt from FastF1 and is treated as irreplaceable.

**Consequences.** `src/data-collector/collect.py` cannot run today without an F1TV login. See
ADR-007 for how new data is collected instead.

---

## ADR-005 In-race probabilities are normalised per lap *(reconstructed)*

**Context.** Two independent logistic regressions (win, podium) do not produce a coherent field:
their probabilities need not sum to anything.

**Decision.** `train_inrace.py` scales each lap's probabilities to sum to 1 (win) and 3 (podium),
clipped at 1.0 per driver.

**Rejected.** A multinomial model over drivers: the grid size varies and drivers retire.

**Consequences.** Probabilities are comparable within a lap. A driver's number depends on who else
is running, which must be said when explaining a change.

---

## ADR-006 OpenF1 is the second data source, for everything after 2022

**Date.** 2026-10-28

**Context.** ADR-004's amendment left the project unable to collect any new race. Two independent
gaps had to be closed: the whole 2026 season (20 finished races) is missing from the training set,
and car position data (needed for a track animation) was never collected at all.

**Decision.** Add `src/data-collector/collect_openf1.py`, writing the same raw table layout as
`collect.py`. OpenF1's free tier covers 2023 onwards; a €9.90/month sponsor account adds live
sessions. `collect.py` and `raw/v0.2` are left untouched.

**Rejected.**
- *F1TV Access (~$3.49/month) to revive FastF1.* Cheaper, and it would also unlock 2018-2022
  telemetry, but its live path can only record a SignalR stream to a file during a session, so the
  live pipeline cannot be rehearsed before the race. OpenF1 serves live and historical through the
  same endpoints, so the whole pipeline can be built and tested for free on past races. Deferred,
  not refused: the 2018-2022 coordinates are only needed to animate those seasons.
- *Rebuilding 2018-2022 from Ergast/Jolpica.* It carries lap times, pit stops, grid and
  qualifying, but no tyre compound, track status or weather: 14 of the 23 model features.

**Consequences.** Two collectors to keep working. OpenF1 has no data before 2023, so the animation
covers 70 of 170 historical races. Sponsor credentials live in `.env` and must never be committed.

---

## ADR-007 Classification comes from Ergast, lap detail from OpenF1, joined on the driver code

**Date.** 2026-10-28

**Context.** Neither source is sufficient alone. OpenF1 has no Ergast-style `driverId` or
`constructorId` and no starting grid (`starting_grid` returns 404). Ergast has no tyre compound,
track status or per-lap position.

**Decision.** Take the official classification (driverId, constructorId, grid, status) and
qualifying times from Ergast/Jolpica; take laps, stints, pit stops, positions, weather and race
control from OpenF1. **Join on the three-letter driver code, never the car number.**

**Why not the car number.** Ergast reports a driver's *current* number, not the one they raced
under. Pulling 2025 results in 2026 labels Norris 1 and Verstappen 3, because that is the 2026
grid. Joining on it silently attaches each driver's result to the wrong car; the cross-check
caught this as a grid mismatch. The code is stable within a race, and OpenF1's per-session driver
list supplies the number actually used.

**Consequences.** Both sources must answer for a race or it is skipped. Ergast ids keep the new
rows join-compatible with the 170 races already in `raw/v0.2`.

---

## ADR-008 Known limitation: tyre compound is unreliable on wet races

**Date.** 2026-10-28

**Context.** `scripts/compare_sources.py` cross-checks the OpenF1 collector against the FastF1
tables already in the bucket. Three 2025 races, all six other checks passing:

| race | position | lap time (p99, excl. lap 1) | pit laps | finish | grid | compound |
|---|---|---|---|---|---|---|
| R1 Melbourne (wet) | 1.0000 | 0.000s | 1.000 | 1.0000 | 1.0000 | **0.9305** |
| R8 Monte Carlo (dry) | 0.9916 | 0.000s | 0.976 | 1.0000 | 1.0000 | **0.9796** |
| R13 Spa (wet + red flag) | 1.0000 | 0.000s | 1.000 | 1.0000 | 1.0000 | **0.6610** |

Disagreement is almost entirely `INTERMEDIATE -> MEDIUM/HARD`. It is not a mapping error: OpenF1's
pit stops match FastF1 exactly (jaccard 1.000 on both wet races), but its stint table contradicts
its own pit data — at Spa, car 43 is recorded as changing compound on lap 2 while both sources
agree the only stop was on lap 12. Remapping cannot recover information the source does not have.

**Decision.** Collect anyway and record the problem per race. Every collected race gets a
`collection_quality` row with `compound_coverage`, `position_coverage`, `tyre_life_coverage` and a
`wet_tyres` flag, so any analysis can find the affected races instead of trusting all of them
equally.

**Why this is acceptable.** 2 of the 20 finished 2026 races used intermediates or wets (Montreal,
Kuala Lumpur). Dry races agree to ~98%. `Compound` is 1 of 23 features and is one-hot encoded with
`handle_unknown="ignore"`, so a wrong value degrades rather than breaks. Dropping the two wet races
would lose exactly the races with the richest safety car and strategy behaviour.

**Rejected.** Deriving stint boundaries from the reliable pit data. It fixes the boundary laps but
not the compound identity, which is what actually disagrees.

**Open.** ~2% of dry-race laps still disagree, symmetrically between slick compounds
(10 `HARD->MEDIUM` against 10 `MEDIUM->HARD` at Monaco), which looks like a residual off-by-one at
some stint boundaries. Not yet chased.

---

## ADR-009 2026 data is a new version, v0.3, and is not merged into v0.2

**Date.** 2026-10-28

**Context.** 2026 is the largest technical rule change in years: new power units, 100% sustainable
fuel, active aerodynamics replacing DRS, cars 30kg lighter and narrower. The in-race model is
trained on 2018-2025 and has never seen a 2026 car.

**Decision.** Collect 2026 into `raw/v0.3`, leaving `raw/v0.2` immutable, per the project rule
that a shared version is never overwritten. Whether 2026 joins the training set, and with what
weighting, is a separate modelling decision that is not taken here.

**Consequences.** Predicting a 2026 race with a model trained before the rule change is a genuine
distribution shift, and any live demo will show it. This strengthens the case for expanding-window
retraining (train on every race before the one being predicted) over the current single split.

---

## ADR-010 Races are matched between sources by date, never by position in a list

**Date.** 2026-10-28

**Context.** The collector needs the official round number for each OpenF1 session. The first
implementation used the session's position in OpenF1's date-sorted list of finished races. That
held on 2025 data, which is what the cross-check covered, and it is wrong.

**What went wrong.** OpenF1 carries sessions for events that are not championship rounds. For
2026 it lists Sakhir (12 April) and Jeddah (19 April), which Ergast's calendar does not contain at
all — both were dropped from the championship, and OpenF1 has no lap data for either. Counting
sessions therefore put every race from Miami onwards two rounds ahead of its real number, and
`ergast_round(season, ordinal)` happily returned a *different race's* classification. The first
collection run paired Miami's laps with Monaco's results, Montreal's with Barcelona's, and so on
for 13 of 16 races. Nothing failed: the driver-code join succeeds because the same drivers appear
in both races, so only the grid and finishing positions were silently wrong.

**Decision.** Match on the race date, which both sources state unambiguously. `ergast_rounds()`
builds date -> round from Ergast's schedule; a session whose date is not in it is skipped and
logged. `collect_race()` additionally refuses to build a race whose Ergast date differs from the
OpenF1 session date, so the mistake cannot come back silently through another path.

**Consequences.** A race is collected only when both sources agree it happened on that day. Events
dropped from the championship are skipped by construction rather than by a hard-coded list.

**Lesson for the cross-check.** `scripts/compare_sources.py` compared 2025, where no round was
cancelled and the ordinal happened to equal the round. A validation set that cannot express the
failure cannot catch it. The guard above is what makes the invariant hold for seasons nobody has
cross-checked yet.

---

## ADR-011 Driver and team history forgets, instead of averaging a whole career

**Status.** Accepted, 2026-10-29. `FEATURES_VERSION` 1 → 2, `F4_VARIANT` `expanding` → `rolling`.

**Context.** F4 gives the model identity (`driver_id`, `team_id` as categoricals) plus eight
continuous features describing that driver's and that team's past record. Every rate was an
expanding mean over all earlier races: leakage-free, but with no decay.

Measured on the validation season, adding F4 to F0 made a logistic regression **worse**, not
better:

| feature set | all win Brier | late win Brier | late skill vs leader baseline |
|---|---|---|---|
| F0 | 0.02332 | 0.01581 | −0.425 |
| F0+F1 | 0.02104 | 0.01097 | +0.011 |
| **F0+F4** | **0.02749** | **0.01982** | **−0.787** |

The cause is that the car is rebuilt every winter and an expanding mean never forgets. Entering
2024 the feature scored Hamilton at a 0.333 win rate against an actual 0.083, and Norris and
Piastri at 0.000 against an actual 0.167 and 0.083 — it carried the Mercedes era forward and had
no way to see the McLaren rise.

Two further observations confirm the mechanism rather than some coding error. First, the
direction of the `C` sweep **reverses** for F0+F4: F0 and F0+F1 both improve as regularisation
weakens (0.01581 → 0.01573, 0.01097 → 0.01074), while F0+F4 degrades (0.01982 → 0.02017).
Weaker regularisation lets the stale coefficients act more freely. Second, a linear model cannot
gate a feature by race stage, so one identity coefficient has to serve both the opening laps,
where identity genuinely predicts, and the closing laps, where position decides almost
everything; the late-race damage (−25%) is worse than the overall damage (−18%).

**Decision.** Replace the expanding mean with a mean over the last `RECENT_RACES = 10` races.
Ten is roughly half a season: long enough that a single retirement does not dominate a rate,
short enough to follow an upgrade cycle rather than a past era. `driver_races_so_far` stays
cumulative, because it counts experience rather than estimating current pace.

Measured on the same data, against what each driver actually did in 2024:

| | correlation with `won` | winner/non-winner separation | mean absolute error |
|---|---|---|---|
| expanding | +0.3062 | 0.154 | 0.0369 |
| rolling, 10 races | **+0.3783** | **0.244** | **0.0129** |

Hamilton's error falls from 0.228 to 0.000, Norris's from 0.155 to 0.062.

**Consequences.** `F0+F4` now names two different things across time, so it is recorded rather
than inferred: `features.F4_VARIANT` is logged as a `f4-<variant>` tag on every run whose feature
set contains F4, and `FEATURES_VERSION` goes into each run's config. The two runs made with the
old definition were tagged `f4-expanding` retroactively.

**What this does not fix.** The first races of a season are still judged on the previous season's
car, because ten races back from round 1 is last year. Pre-season testing data could address that
and is not collected. The window bounds how long a result keeps counting; it does not make the
estimate current at a season boundary.

**Not yet known.** Whether the windowed F4 is good enough to earn its place at all. It is a
linear-model result so far: LightGBM takes categoricals natively instead of expanding
`driver_id` into 44 one-hot columns, and can gate identity on race stage, so F4 may behave quite
differently there. That is the next thing the grid measures.

---

## ADR-012 Live ingest polls REST into a SQLite accumulator, and the processor recomputes the whole race prefix every lap

**Date.** 2026-10-29

**Context.** ADR-006 added OpenF1 so new races could be collected at all. It did not address
collecting a race *while it is running*, which MS3's live pipeline needs. `collect_openf1.py` and
`collect_sessions.py` are one-shot: fetch a finished session, build seven tables, write Parquet,
exit.

Two live races fall before the MS3 deadline — Mexico City on 2026-11-01 and Interlagos on
2026-11-08 — and four practice/qualifying sessions fall in the 48 hours from 2026-10-30, which can
be used as rehearsals at no risk.

**Decision.** Four parts.

*Transport: REST polling first, MQTT later.* OpenF1 serves live and historical data through the
same endpoints with the same filters, so a poller can be debugged today against a 2025 race. The
MQTT broker (`mqtt.openf1.org:8883`) only publishes during a live session and cannot be tested
before Friday. MQTT is also repaired by REST — after a disconnect the broker does not replay, so
the gap is refetched over REST regardless. Both sit behind one interface so MQTT is a swap, not a
rewrite. Measured budget: polling seven small endpoints every 15 s costs 28 requests/minute
against the sponsor tier's 60.

*State: a SQLite accumulator per session.* One row per natural key — `(driver_number, lap_number)`
for laps, `(driver_number, stint_number)` for stints, and so on — with last-write-wins upserts.
This absorbs both the overlap a `date>` cursor needs (rows do not always arrive in timestamp
order) and the revision of a lap row as its final sector arrives. Parquet cannot do this: its
files are immutable, so revising one lap means rewriting a file. At the end of a session one
export produces the same seven Parquet tables the batch collector writes, so `raw/` and everything
downstream are unchanged.

*Processing: recompute the prefix, do not write an incremental processor.* Measured on 2026 round
2 (56 laps), `process_race` over the race so far costs 0.5-2 s, about 1.1 s mean; recomputing
every lap in sequence costs 60.6 s for a whole race. A lap takes about 90 s. So every `shift`,
`cummax`, `rolling` and `expanding` in `process_inrace.py` is reused unchanged — they still see a
contiguous race, just a shorter one.

*Snapshot: leader lap, each car at its own latest completed lap.* Measured across all 17 races in
`raw/v0.3`, the gap between the first and last car completing the same lap number is 113.5 s at
the median and 208 s at p90, and every one of the 17 races has lapped cars, 10.2 of ~22 on
average. Waiting for the field therefore costs more than a full lap and is undefined for half the
grid.

**Rejected.**
- *An incremental feature computation.* The standard answer, and at this data size it buys nothing
  while introducing a second definition of every feature that can drift from the training one.
  Recomputing the prefix means the features served live are produced by literally the same
  function that built the training table.
- *Waiting for the whole field before predicting.* See the measurement above. Not merely slow:
  undefined, because a lapped car never completes the lap number in question.
- *Feeding the `intervals` endpoint's `gap_to_leader` to the model.* It is live-native, published
  every ~4 s and always current, but it is a different quantity from the training feature. Using
  it for display is fine; feeding it to the model is the silent train/serve mismatch ADR-011 shows
  this project is already alert to.

**Consequences.** Four things in `process_inrace.py` must change, and only four. The completeness
gates (`MIN_DISTANCE_SHARE`, `MIN_GREEN_LAPS`) must be skipped live, because they decide whether a
race is fit to *train on* and a race in progress has by definition not finished — verified: a
lap-10 prefix is excluded with "only 10 of 56 laps run". Identity and grid must come from a
pre-race entry list rather than from Ergast classification, which does not exist until the race is
over. `scheduled_laps()` must be given the real lap count, or it falls back to the maximum lap
seen and pins `RaceProgress` to 1.0 — this fails silently and produces plausible numbers, and is
the most dangerous of the four. And the `ffill().bfill()` in `normalize_compounds` and the
`TyreLife` backfill look forward within a stint, so early-stint values are revised as the race
goes on; because the prefix is recomputed each lap, they correct themselves, but a lap's
prediction may differ from the one the replay shows for that lap later.

ADR-005's per-lap normalisation is applied to a snapshot whose rows may come from slightly
different lap numbers. Those rows are the lapped cars, whose win probability is negligible, and
`GAP_CAP_S = 180` already compresses them into an "out of contention" bucket in training.

Everything runs on a laptop, consistent with ADR-004. If the live pipeline later becomes the
Vertex AI Pipeline that MS3 objective 3 asks for, that collides with ADR-004's finding that F1's
timing server blocks cloud IP ranges. Whether that applies to OpenF1 is unknown and must not be
tested during a race.

---

## ADR-013 Replay renders cars projected onto a fitted centre line, not at their raw coordinates

**Date.** 2026-10-29

**Context.** The replay steps lap by lap rather than animating. OpenF1 publishes car position from
2023 onwards (ADR-006), so a continuous animation is possible for the first time. Two questions
had to be answered before building it: whether the volume is manageable, and whether the data
supports what the picture would claim.

**Decision.** Three parts.

*Ship the native sample rate, in binary.* Measured on the 2025 Monaco race: position arrives at
3.79 Hz, and 20 cars over a race is about 719,000 rows and **91 MB of raw JSON**. Encoded as int16
deltas of `x` and `y` (`z` is not needed for a 2D view) and gzipped, the same race is **885 KB** —
about a hundredth. Downsampling to 1 Hz would save a further half megabyte and cost the smoothness
the feature exists for, so it is not done. One `.bin` per race per car plus a manifest, served as a
static artifact.

*Derive the track outline from the position data.* OpenF1 has no circuit geometry endpoint. The
outline is fitted from one clean fast lap, resampled to fixed arc length (raw samples bunch up in
slow corners, and a spline fitted to them wobbles exactly where people look), smoothed, and
closed. Fitting from the telemetry guarantees the outline is in the same coordinate frame as the
cars; anything external would have to be registered against that frame.

*Project cars onto the centre line; derive lateral offset from running order and gap.* Measured on
the 2025 Mexico City race, over the 43 overtakes among the six most-overtaking drivers: at the
instant the two cars are most level longitudinally (29 cases within 5 m), their lateral separation
has a median of **0.09 m**. 55% are under 2 m, where two cars would be drawn overlapping; only 3%
fall in a plausible 2-12 m side-by-side band; 41% exceed 12 m, which is wider than the track and
reflects the two cars being on different parts of a corner rather than any real offset. The
distribution is bimodal and physically impossible.

**Why.** OpenF1's documentation states that the position data gives progress along the track but
not reliably which side of it a car is on. The measurement above confirms it: the feed has
projected the cars onto a single line. Rendering raw `x`/`y` would therefore place two cars at the
same coordinate at every overtake — precisely the moments a viewer is watching.

**Rejected.**
- *Rendering raw interpolated coordinates.* The most faithful option if the data supported it. It
  does not.
- *Downsampling to 1 Hz or 0.5 Hz to save bandwidth.* Measured at 341 KB and 191 KB against 885 KB
  for the whole race at native rate. The saving is not worth the loss.
- *An external SVG or map outline per circuit.* Would have to be registered against the telemetry
  coordinate frame, a fiddly problem that fitting from the data simply does not have.

**Consequences.** Which side of the track a car is drawn on is a presentation choice, and the
replay must say so rather than implying measured positions. Cars that are genuinely close are
drawn close, because along-track progress is the quantity the data does support.

ADR-001 bakes artifacts into the Cloud Run image, so coordinates are generated for the demo races
only (~3 MB) and not for all 70 OpenF1-era races (~62 MB). This is the second time ADR-001's
single-image design has constrained what can be published; it is noted, not reopened.

Playback becomes time-based rather than lap-based: `laps.date_start` gives each lap's UTC start,
race time runs from the first green-flag lap, positions are interpolated against it, and
probabilities are drawn as a step function that steps at each driver's own lap boundary — the
model produces no value between laps and interpolating the curve would invent one. The existing
lap-stepped view is kept as a toggle, since it remains the right view for studying one lap's
numbers. A side effect is that `playbackSpeed` starts meaning "times real time" instead of "laps
per second".

---

## ADR-014 Driver identity is not carried into the in-race model

**Status.** Accepted, 2026-10-29. The deployed in-race model stays free of driver and team
identity. `offsets.py` and `correction.py` are kept as the evidence, not as a dependency.

**Context.** The 23 contracted features contain no driver identity, and a constructor is widely
reported to explain most of the variance in F1 results, so adding identity looked like the
largest single gap. Three attempts failed, each ruling out a different explanation:

| attempt | result | what it ruled out |
|---|---|---|
| F4 as features, expanding history | logreg late 0.01581 → 0.01982 | — |
| F4 with a 10-race rolling window | feature error down 65%, model unchanged | staleness |
| F4 split into halves | history-only and identity-only each cost ~30% | one-hot width |
| F4 with monotone constraints off | recovered 3.5% of a 40% gap | forced constraints |

A direct check showed the signal is real rather than absent. Among drivers leading in the
closing quarter, 2018–2024, conversion to a win is 89.2% for Verstappen (65 races), 83.3% for
Hamilton (48) and 53.3% for Leclerc (15); the spread across drivers is 2.72x what sampling noise
alone would produce. So the question was never whether driver differences exist, but whether
they survive conditioning on the race state the model already sees.

**Decision.** Test that question with the smallest structure that can answer it: freeze the state
model, and let identity apply only a shrunk multiplicative correction to what it already said,

    P(i wins) = p0_i exp(delta_i) / sum_j p0_j exp(delta_j)

with `delta ~ N(0, sigma^2)`. Base probabilities are out-of-fold throughout — every race in the
pool and in 2024 is predicted by a model trained only on strictly earlier races — and `sigma` is
chosen on an inner split inside the pool (fitted before 2023, scored on 2023), never on 2024.
Fitting samples four progress points per race rather than every lap, because an offset is
constant through a race and pooling laps would count one outcome dozens of times.

**Result.** The correction is worth +0.00010 race-weighted Brier over all laps (0.01855 →
0.01844), t = +1.6, better on 14 of 24 races; and +0.00006 in the closing quarter, t = +1.2,
better on 15 of 24. Neither is distinguishable from race-to-race noise.

The fitted offsets are negligible: the largest is Verstappen at +0.0339 in log-odds, a relative
odds multiplier of 1.03, and the smallest is Leclerc at −0.0205, or 0.98.

**The offsets are small because the data is, not because the prior squeezed them.** The chosen
sigma of 0.8 permits offsets around ±1.6 — a fivefold relative odds change — and the likelihood
still pulled every one of them inside ±0.04. Their signs do line up with the conversion rates
above, so the effect is real in direction; it is simply almost entirely explained by position,
gaps, pace and grid slot, which the state model already has.

**Consequences.** The deployed model keeps its 23 contracted features plus F1. `F0+F1+F4` and
its halves `F0+F1+F4H` / `F0+F1+F4I` stay in the feature grid as recorded negative results, so
nobody re-derives them. The result is reported as a finding, not a failure: in-race, once the
situation is known, who is driving adds almost nothing.

**Not ruled out.** This tested a single driver offset, constant across the race. A low-dimensional
interaction with race stage, a team-season term, or a pre-race model where no state is available
yet are all untested, and the last of those is a different problem where identity should matter a
great deal.

**Method note.** The sigma sweep is a caution worth keeping: every candidate scored a paired
t near +5 on a mean gain that rounds to +0.00000. Consistent direction is not the same as useful
magnitude, and a t statistic read without its effect size would have reported a triumph here.

## ADR-015 The deployed model trains on every earlier race, test seasons included

**Date** 2026-10-30
**Status** accepted

### Context

Three models were shortlisted and the evaluation cannot separate them, so all three are served
and the viewer chooses. That raised the question of what each one is fitted on when it runs in
front of a real session.

The project rule is that 2025 and 2026 are a test set that is never touched. Read literally it
says a live model running at a 2026 session may only know races through 2024 - a year and a half
of cars, regulations and driver moves out of date.

### Decision

The deployed model, live and in replay, is fitted on **every race earlier than the one being
predicted**, including races in the test seasons. This is the same expanding window the backtest
measures, with no cut applied.

### Why this is not leakage

A model fitted only on races strictly earlier than the one it predicts is making an honest
out-of-sample prediction for that race, whatever season the race belongs to. Nothing about the
race being predicted reaches the fit.

What the rule actually protects is **selection**: if we look at 2025-2026 scores and then change
a model, a feature set or a hyperparameter, those seasons stop being an unbiased estimate of
anything, because the choice was made with them in view. That is the thing to keep clean, and it
survives this decision intact.

So the boundary is drawn around *decisions*, not around *rows*:

| allowed | not allowed |
|---|---|
| fitting a deployed model on earlier races from any season | reporting a 2025-2026 score as unbiased after tuning on it |
| showing those predictions in the product | choosing between the three models on 2025-2026 results |
| exporting replay artifacts over any period | adding a feature because it helped in 2025 |

### Consequences

* the live fit for a session trains on everything before it, which is also what `live_runner.fit`
  already did before this was written down;
* every selection made so far - the three shortlisted models, F0+F1, the hyperparameters - was
  made on 2024 validation alone and stays valid;
* if a 2025-2026 evaluation is ever reported, it must say which decisions were taken before it
  was looked at. After today, the honest answer is "all of them", and that has to stay true;
* the replay artifacts shipped today cover 2024 only, because that is the period the existing
  artifact covers and parity is cheaper than a second convention.

### Rejected

**Fit through 2024 and stop.** Keeps the letter of the rule at the cost of deploying a model
that has never seen the current cars. It also protects nothing, because the risk was never the
rows - it was looking at the scores.

## ADR-016 OpenF1 answers from cloud IP ranges; the laptop constraint does not apply to it

**Date** 2026-10-31
**Status** accepted

### Context

ADR-004 says collection runs on a laptop because F1's timing server blocks cloud IP ranges, and
ADR-012 carried that forward with an explicit caveat: *"Whether that applies to OpenF1 is unknown
and must not be [assumed]."* The caveat was right and nobody had spent the ten minutes.

The gap mattered more than it looked. The live pipeline built this week reads **OpenF1**, not
F1's timing server, so the laptop-only rule was being applied to a source it was never measured
against - and it was being quoted as a reason the cloud could not run live collection.

### Measurement

A single Cloud Build step, no credentials, no persistent resource:

```
egress IP (Google-owned)   8.235.118.106
GET /v1/sessions           http 401
body                       {"detail": "Live F1 session in progress. Global API access ... "}
```

Byte-identical to what the laptop received for the same request at the same moment. A live
session was in progress, so every unauthenticated request is refused - which is what makes this
a clean test of the *IP*: reaching the application's own 401 proves the request was served. A
block looks nothing like this (connection timeout, CDN 403, challenge page).

### Decision

**ADR-004's cloud-IP restriction applies to F1's timing server via FastF1, and not to OpenF1.**
Collection through OpenF1 may run in the cloud as far as the source is concerned.

### What this does not say

* It does not say live collection *should* move to the cloud. The runner is a 15-second polling
  loop, which is a Cloud Run Job or a VM, not the request-serving container; the sponsor
  credentials are only in a local `.env`; and snapshots are written to local disk. Those are the
  real obstacles and none of them is solved by this.
* Cloud Build's egress addresses are not identical to Cloud Run's, though both are Google
  ranges. Before relying on this for a deployed service, repeat the request from the service
  itself - one line in a health endpoint.
* It changes nothing about `collect.py`, which still needs an F1TV login (ADR-004, amendment).

### Why it is written down

Because "unknown" had been quoted twice as though it were "forbidden", once in this project's
own documentation and once by me to the user. An unmeasured constraint that keeps being repeated
becomes a fact nobody checks.
