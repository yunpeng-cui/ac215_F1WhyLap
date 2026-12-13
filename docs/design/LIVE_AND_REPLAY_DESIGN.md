# Live ingest and replay coordinates — design

Status: **accepted 2026-10-29.** The decisions in §3 are settled and the load-bearing ones are
recorded as **ADR-012** (live ingest) and **ADR-013** (replay coordinates) in `DECISIONS.md`; this
document is the reasoning and the measurements behind them. Every number marked *(measured)* came
from a real call to OpenF1 or a real run of our own code on 2026-10-29.

Two pieces of work that share one data source:

1. **Live ingest** — pull a race from OpenF1 while it is running, process it, predict on it.
2. **Replay coordinates** — animate cars on a track outline instead of stepping lap by lap.

---

## 0. The calendar decides the schedule *(measured)*

This is the first thing to settle, because it constrains everything else.

| Session | UTC | Boston | What it is for |
|---|---|---|---|
| Mexico City FP1 | 2026-10-30 18:30 | Fri 14:30 EDT | **Free rehearsal.** Nothing depends on it |
| Mexico City FP2 / FP3 / Qualifying | 2026-10-30 → 10-31 | Fri–Sat | Three more rehearsals |
| **Mexico City Grand Prix** | **2026-11-01 20:00** | **Sun 15:00 EST** | First real race |
| **Brazilian Grand Prix (Interlagos)** | **2026-11-08 17:00** | **Sun 12:00 EST** | Second race, the one to demo |
| MS3 deadline | 2026-11-12 22:00 | Thu 17:00 EST | — |

Two live races land before the deadline, and four practice/qualifying sessions land in the next
48 hours. A practice session carries the same `laps`, `position`, `location` and `race_control`
tables as a race, so the ingest path can be rehearsed end to end tomorrow afternoon at no risk.

**What this means.** If the ingest skeleton exists by Friday afternoon, we get four free dress
rehearsals before the Mexico race, and a week to fix whatever breaks before Interlagos. If it does
not, the first time the live path ever runs is during a race that we only get one of.

The live window is open from 30 minutes before a session starts until 30 minutes after it ends.
Outside that window the same endpoints serve history, so **there is no code path that is only
exercised live** — see §1.3.

---

# Part 1 — Live ingest

## 1.1 What OpenF1 actually gives us *(measured)*

Measured against the 2025 Monaco race (`session_key=9979`, 78 laps, 20 cars, 1h46m of racing).
Sizes are raw JSON over the wire.

| Endpoint | Rows / race | Size | Updates | Role |
|---|---|---|---|---|
| `laps` | 78 per car, ~1560 | 0.7 MB | once per lap per car | **The increment.** One row per completed lap |
| `intervals` | ~975 per car, ~19.5k | 2.7 MB | ~every 4 s | Live gap to leader, independent of lap boundaries |
| `position` | 339 | 39 KB | on change only | Running order |
| `pit` | 40 | 7 KB | on stop | Includes `pit_duration` directly |
| `stints` | 59 | 9 KB | on stop | Compound, tyre age |
| `race_control` | 198 | 52 KB | on message | SC / VSC / red / yellow |
| `weather` | 160 | 34 KB | ~every minute | Track temp, rainfall |
| `drivers` | 20 | 8 KB | static | Number → three-letter code |
| `location` | ~719,000 | **~91 MB** | 3.79 Hz per car | Part 2 only. Not needed for prediction |
| `session_result` | 20 | 4 KB | after the session | Final classification |
| `overtakes` | 188 | 29 KB | on event | Not used today |

Everything the model needs, excluding `location`, is **about 3.5 MB for a whole race**. That is
the number that makes live ingest easy: the feature pipeline's entire input is small.

Two endpoints the current collector does not use and probably should, independently of this work:

- **`session_result`** gives final position, `dnf`, `dns`, `dsq` and points directly. ADR-007 takes
  classification from Ergast because OpenF1 had no equivalent. It now has one. This does not
  replace Ergast — `session_result` has no `driverId` or `constructorId`, which is what keeps new
  rows join-compatible with `raw/v0.2` — but it is a cross-check we are not doing.
- **`starting_grid`** still returns **HTTP 404** *(measured)*. ADR-007's finding holds unchanged.

## 1.2 Rate limits and what they allow *(measured from the published tiers)*

| Tier | Requests/s | Requests/min | Live? | Streaming |
|---|---|---|---|---|
| Community (free, anonymous) | 3 | 30 | no | no |
| **Sponsor (€9.90/mo — ours)** | **6** | **60** | **yes** | **10 concurrent MQTT/WebSocket** |

`openf1_client.py` already implements both limits with a 0.9 safety margin and token refresh, so
the client layer needs no change for live.

The budget is comfortable. Polling the seven small endpoints once every 10 seconds costs 42
requests/minute against a 60/minute ceiling — it fits, but with little headroom and no room for a
retry storm. Polling every 15 seconds costs 28/minute and leaves half the budget free.

## 1.3 Transport: MQTT or polling?

OpenF1 publishes live data two ways, and our tier includes both.

**REST polling.** Re-request each endpoint with a `date>` filter set to the newest timestamp we
already hold. Simple, and identical to how the collector already works.

**MQTT / WebSocket.** Broker `mqtt.openf1.org:8883` (TLS), or `wss://mqtt.openf1.org:8084/mqtt`.
Authenticate with the same OAuth token the REST client already fetches, passed as the MQTT
password. Topics mirror the REST paths: `v1/laps`, `v1/location`, `v1/race_control`. Each message
carries two extra fields that matter a great deal:

- `_id` — unique and ever-increasing. A resume cursor, for free.
- `_key` — identifies the underlying document. Two messages on one topic with the same `_key` are
  **updates to the same object**, not two objects.

`_key` is the important one. A lap row is published more than once: sector 1 arrives, then sector
2, then the completed lap with `lap_duration`. With `_key` the deduplication rule is a dictionary
assignment — last write wins per key — rather than a comparison of row contents.

### Recommendation: build the polling path first, add MQTT second

Not because polling is better. Because of what can be rehearsed:

> The REST path serves historical and live data through **the same endpoints with the same
> filters**. A poller can be tested today against the 2025 Monaco race by replaying its timestamps.
> The MQTT path has no historical equivalent — the broker only publishes during a live session.

So the polling path can be fully debugged before Friday, and the MQTT path can only be tested
during the Friday practice sessions. Building polling first means that if MQTT turns out to be
awkward on Friday, we still have a working live ingest for Sunday.

Both should sit behind one interface — something like `LiveSource.updates() -> Iterator[dict]` —
so that the accumulator, the processor and the predictor cannot tell which one is feeding them.
Then MQTT is a swap, not a rewrite.

**Decision point D1:** polling only for MS3, or polling now and MQTT if Friday goes well?

## 1.4 Incremental state

The current scripts are one-shot: fetch a whole session, build seven tables, write Parquet, exit.
Live needs something that survives across polls and across a crash. Three concerns:

**Where we got to.** One cursor per endpoint. For polling, the newest `date` we have seen; for
MQTT, the highest `_id`. Persisted to disk after every write, so a restart resumes rather than
refetches. Note that `date` cursors need a small overlap (re-request from `date > last - 5s`)
because rows are not guaranteed to arrive in timestamp order; `_id` does not have this problem.

**Deduplication.** A dictionary keyed by the natural key of each table, written to a single
`session_state.db` (SQLite) per `session_key`:

| Table | Natural key |
|---|---|
| `laps` | `(driver_number, lap_number)` |
| `pit` | `(driver_number, lap_number, date)` |
| `stints` | `(driver_number, stint_number)` |
| `position`, `intervals`, `weather`, `race_control` | `(date, driver_number)` |

Last write wins. This handles both the polling overlap above and the MQTT `_key` updates, and it
means a lap row that is revised when its final sector arrives simply overwrites the partial one.

**Reconnect.** On MQTT disconnect, the broker does not replay what was missed. The recovery is to
re-request the gap over REST using the last `date` we hold, then resume the stream. This is one
more reason to build the REST path first: it is also the MQTT path's repair mechanism.

**Why SQLite rather than appending Parquet.** Upserts. Parquet files are immutable, so revising a
lap row means rewriting a file; SQLite gives `INSERT OR REPLACE` and crash-safe writes, and it is
in the standard library. At the end of the session one export produces the same seven Parquet
tables the batch collector writes, so `raw/` layout and everything downstream is unchanged.

## 1.5 The processing chain — this is better news than expected

The concern in the brief was that `process_inrace.py` does things that need the whole race:
`shift`, `cummax`, expanding and rolling windows. So I measured what it actually costs to just
**run the existing processor on the race so far, from scratch, every lap.**

*(measured — `process_race` on 2026 round 2, 56 laps, 924 lap rows)*

| Input | Time |
|---|---|
| Full race | 1.9 s |
| Through lap 20 | 1.8 s |
| Through lap 30 | 1.9 s |
| Through lap 40 | 1.7 s |
| Through lap 50 | 0.6 s |
| Through lap 56 | 0.6 s |
| **Recomputing every lap 1→56, in sequence** | **60.6 s total, ~1.1 s mean per lap** |

(The timings are noisy — another session was running sweeps on this machine — so read them as
"between half a second and two seconds", not as a clean curve.)

**A lap takes about 90 seconds. Recomputing the entire race from lap 1 costs about 1 second.**

So the answer to "which parts can be reused incrementally and which must be rewritten" is:
**reuse all of it, and do not write an incremental version.** Recompute the prefix each lap. Every
`shift`, `cummax`, `rolling` and `expanding` keeps working unchanged because it still sees a whole
contiguous race, just a shorter one. There is no incremental state to get wrong, no divergence
between the live path and the training path, and — most valuable — the features served live are
computed by *literally the same function* that built the training table, which is the usual way
this class of system goes wrong.

This is worth being explicit about, because it is the single biggest simplification available:
incremental feature computation is a large, bug-prone piece of work, and at this data size it buys
nothing.

### What genuinely must change

Four things, and only four. None is a rewrite of the feature logic.

**(a) The quality gate must not run live.** *(measured: confirmed)* Processing a prefix through
lap 10 returns nothing, with `reason = "only 10 of 56 laps run"`. `process_race` currently applies
`MIN_DISTANCE_SHARE` and `MIN_GREEN_LAPS` to decide whether a race is fit to *train on*. Live, we
are not training, we are predicting, and a race in progress has by definition not finished.
Needs a `live=True` flag that skips the gates that test for completeness, while keeping the ones
that test for corruption (missing columns, no completed laps).

**(b) Identity and grid cannot come from the results table.** `add_results` supplies `DriverId`,
`TeamId`, `GridPosition`, `PitLaneStart` — *and* the labels `won` / `podium` — from Ergast's
classification, which does not exist until the race is over. The fix is to split it: a pre-race
**entry list** (driver code → `DriverId`, `TeamId`, `GridPosition`, `PitLaneStart`) built once
before lights-out, and a post-race label join that live never calls. The entry list is cheap to
build and can be frozen before the race starts.

But where does `GridPosition` come from? `starting_grid` is 404 *(measured)* and Ergast has no
results for a race that has not happened. Three options:

  1. **Ergast qualifying results** — available after Saturday. Misses grid penalties, which are
     common and sometimes large. Would need a manual override.
  2. **The `position` feed at lights-out** — the running order at the first timestamp of the race
     is the grid. Free, automatic, and reflects penalties because it is the actual grid. Needs
     care on pit lane starts.
  3. **Type it in by hand** before each race. Twenty numbers, five minutes, zero failure modes.

  Option 2 is the right long-term answer and option 3 is the right answer for 2026-11-01.
  **Decision point D2.**

**(c) `LapsRemaining` and `RaceProgress` need the scheduled lap count.** `scheduled_laps()` falls
back to `results["Laps"].max()` or the maximum lap seen — both of which, live, mean "the lap we
are on", making `RaceProgress` permanently 1.0 and `LapsRemaining` permanently 0. Since
`RaceProgress` is one of the stronger features, getting this wrong would quietly wreck every live
prediction. The scheduled distance is known before the race and must be supplied explicitly as
part of the entry list. **This is the most dangerous of the four**, because it fails silently and
produces plausible-looking numbers.

**(d) Early-lap values get revised.** Two places look forward within a stint:
`normalize_compounds` (`ffill().bfill()`) and the `TyreLife` backfill in `add_tyres_and_stops`.
Live, there is nothing ahead to fill from, so the first laps of a stint may carry a different
value than they will once the stint is complete. Because we recompute the prefix every lap, the
value *corrects itself* as the race goes on — which means a prediction for lap 12 may differ
slightly from the one the replay shows for lap 12 later. This is acceptable, but it has to be a
decision rather than a surprise: either accept the revision, or freeze each lap's prediction when
it is first made.

One thing that is **not** a problem, despite looking like one: the `shift(-1)` in the pit-lane-time
calculation. OpenF1 publishes `pit_duration` directly *(measured: present in the `pit` endpoint)*,
and the code already prefers the published figure over the derived one, so the forward shift never
fires on OpenF1 data.

### The one real modelling question: when is a lap "done"? *(measured — settled)*

The training table defines a lap as *"one row per driver per lap number, with gaps computed from
the time each car crossed the line at the end of the same lap number"*. That definition assumes
every car has completed lap N. Mid-race they have not.

I measured how badly, across all 17 races in `raw/v0.3` — the wall-clock gap between the **first**
and the **last** car to complete the same lap number:

| | seconds |
|---|---|
| Median across races | **113.5** |
| p90 across races | 208.0 |
| Worst single lap | 2160.5 |

| | |
|---|---|
| Races with at least one lapped car | **17 of 17** |
| Mean lapped cars per race | **10.2 of ~22** |

**Waiting for the whole field costs about 113 seconds — more than a full lap.** By the time every
car has completed lap N, the leader has finished lap N+1. And it is not merely slow, it is
undefined: roughly half the field gets lapped in every single race, and a lapped car never
completes lap N at all. **"Wait for the field" is not a viable option.** The data decides this.

So: **emit a snapshot keyed on the leader's lap, assembling each car's most recent completed-lap
row.**

The important thing I had wrong when I first wrote this section: *the features are not affected.*
Each car's row is still produced for that car's own completed lap, by the same grouping the batch
processor uses, so `GapToLeader` for car D at lap N−1 is computed exactly as in training. Nothing
is mixed. The only place the mixing shows up is **ADR-005's per-lap normalisation**, which scales
each lap's probabilities to sum to 1 — and in a live snapshot those rows come from slightly
different lap numbers.

That is a small and bounded error, not a feature mismatch: the cars at different lap numbers are
precisely the lapped ones, whose win probability is negligible. Worth stating in the UI, not worth
redesigning around. Note also that `GAP_CAP_S = 180` already caps gaps at 180 s, so lapped cars
are *already* compressed into an "out of contention" bucket in training — the live path inherits
that behaviour unchanged.

The **`intervals` endpoint** (`gap_to_leader` every ~4 s, independent of lap boundaries) remains
available and is tempting, but it is a different quantity from the training feature. Using it for
*display* is fine and makes the timing tower feel live between laps; feeding it to the model is
the kind of silent train/serve mismatch ADR-011 shows this project is already alert to.

**Decision point D3** is therefore much narrower than it looked: not *which lap definition*, but
*whether to show the uncertainty* that a snapshot mixes lap numbers for lapped cars.

## 1.6 End-to-end latency budget

From the leader crossing the line to a new number on the page:

| Step | Realistic | Notes |
|---|---|---|
| OpenF1 ingests and publishes | ~3 s | Their stated figure; faster than TV |
| Delivery to us | <1 s MQTT / 0–15 s polling | Polling adds up to one poll interval |
| Wait for enough of the field | 0–20 s | §1.5; zero if we go leader-lap |
| Recompute the prefix | 0.5–2 s | *(measured)* |
| Model inference | <50 ms | Logistic regression on ~20 rows |
| Write and serve | <100 ms | |
| Frontend picks it up | 0–5 s | Poll interval, or push |

**With MQTT: 5–10 seconds. With 15-second polling: 10–25 seconds.**

I would set the target at **15 seconds with polling, 10 seconds with MQTT**, and note that this is
comfortably ahead of a TV broadcast, which is itself several seconds behind the track. Chasing
below 5 seconds would mean giving up the recompute-the-prefix simplification for very little
visible gain — a human watching a 90-second lap cannot tell 8 seconds from 15.

**Decision point D4:** is 15 s the right target, or does the demo need to feel faster?

## 1.7 Shape of the work

Roughly, and deliberately not as code:

```
src/data-collector/
  live_session.py     poll or subscribe, upsert into session_state.db, expose "lap N closed"
  entry_list.py       freeze driver -> DriverId/TeamId/grid + scheduled laps, before the race
src/data-processor/
  process_inrace.py   + live=True flag: skip completeness gates, skip label join
src/api-service/
  (new endpoint)      latest live snapshot, same DTO allowlist as ADR-002
```

Note what is *not* in that list: no new feature code, no incremental processor, no second
definition of any feature.

**Deployment.** All of this runs on a laptop for MS3, consistent with ADR-004 and with the
instruction not to deploy. Nothing here requires Cloud Run, Vertex AI or a bucket. If the live
pipeline later becomes the Vertex AI Pipeline that STATUS.md identifies as objective 3, that is a
separate decision with separate approval — and it would collide with ADR-004, which says
collection does not run in the cloud because F1's timing server blocks cloud IPs. Worth checking
whether that applies to OpenF1 at all, but **not** by trying it during a race.

---

# Part 2 — Replay coordinates

## 2.1 The data *(all measured, 2025 Monaco)*

```
location: {date, driver_number, x, y, z, session_key, meeting_key}
```

| Property | Value |
|---|---|
| Sampling rate | **3.79 Hz** (one sample per 264 ms) |
| Rows, one car, full session | 35,958 |
| Size, one car, raw JSON | 4.57 MB |
| **Rows, 20 cars, one race** | **~719,000** |
| **Size, 20 cars, raw JSON** | **~91 MB** |
| `(0,0)` null rows, full session window | 2,098 (5.8%) |
| `(0,0)` null rows, **during the race itself** | **0 (0.0%)** |
| Coordinate range at Monaco | x ∈ [−7681, 0], y ∈ [−9773, 0] |

Two useful findings in that table.

**The dropouts are not a race problem.** All 2,098 null samples fall outside the race window — they
are the car sitting in the garage before the session. During the race proper, coverage was
complete. A filter is still needed (a red-flag stoppage would likely produce them), but this is
not the data-quality fight it looked like.

**The units are decimetres.** OpenF1's own documentation says the origin is arbitrary and gives no
units. But the Monaco span is 7681 × 9773 units, and Monaco's bounding box is roughly 770 m × 980 m
— so one unit is 1/10 m. This is worth stating in the code, because it is the difference between a
track that renders at the right scale and one that does not. The origin being arbitrary does not
matter: we normalise per circuit anyway.

## 2.2 Size: the problem dissolves under a binary encoding *(measured)*

The brief asks how to compress or downsample 91 MB of JSON. I encoded the real Monaco data as
int16 deltas (`x` and `y` only; `z` is not needed for a 2D track view) and gzipped it:

| Rate | Samples/car | int16 deltas | gzipped | **All 20 cars, gzipped** |
|---|---|---|---|---|
| 0.5 Hz | 2,967 | 12 KB | 10 KB | **191 KB** |
| 1 Hz | 5,560 | 22 KB | 17 KB | **341 KB** |
| 2 Hz | 9,864 | 39 KB | 29 KB | **573 KB** |
| **4 Hz (native)** | 15,893 | 62 KB | 44 KB | **885 KB** |

**A whole race, all twenty cars, at the full native sample rate, is 885 KB.** That is roughly a
hundredth of the JSON, and it is smaller than most of the images on a typical web page.

So the premise of the question — that the raw data is too big and must be downsampled — turns out
not to hold once it stops being JSON. We do not have to trade smoothness for size. **Ship native
rate.** Downsampling to 1 Hz saves half a megabyte and costs the thing the feature exists for.

The remaining size question is not per race but across races: ADR-001 bakes artifacts into the
Cloud Run image, so coordinates for all 70 OpenF1-era races would add ~62 MB to it. Coordinates
for three demo races add ~3 MB. **Decision point D5: which races get coordinates?** My
recommendation is the demo races only, until there is a reason for more — and to note that this
is a real consequence of ADR-001 that will come up again.

Format: one `.bin` per race per car plus a small JSON manifest (t0, sample interval, circuit
bounding box, driver list), served as a static artifact by the existing FastAPI. `fetch` →
`ArrayBuffer` → `Int16Array` is a few lines in the browser and needs no library. Gzip comes from
the HTTP layer, so the stored file is the 62 KB one and the wire carries 44 KB.

## 2.3 Where the track outline comes from

OpenF1 has **no circuit geometry endpoint** — I checked the endpoint list *(measured)*. The outline
has to be derived from the position data itself, which is fine, because that guarantees it is in
the same coordinate frame as the cars. Anything sourced externally (an SVG of the circuit, map
data) would have to be registered against the telemetry frame, which is a fiddly problem we can
simply not have.

The approach:

1. Take one clean, fast lap from one car — the fastest lap of the race, excluding in/out laps.
2. Resample it to fixed arc length (say every 5 m) so the spacing does not depend on speed. This
   matters: raw samples bunch up in slow corners and spread out on straights, and a spline fitted
   to them wobbles in exactly the places people look at.
3. Smooth it (a light Savitzky–Golay or a moving average over the resampled points).
4. Close the loop by averaging the start and end, since the car does not finish exactly where it
   started.
5. Store it once per circuit as a polyline.

Monaco is the hardest case in the calendar for this and it is a useful first test: it has a tunnel
(where GPS is interpolated and the trace may be visibly wrong) and the tightest corner in F1.

An improvement if the single-lap outline looks poor: average several laps from several cars after
arc-length resampling. More robust against one bad lap, at the cost of slightly cutting corners.

**Decision point D6:** derive the outline per race, or build a small checked-in library of circuit
outlines, one per track, that the frontend loads? The second is less computation and gives a
stable picture across races at the same circuit, at the cost of a new artifact to maintain.

## 2.4 Smoothing and whether the picture is honest

At 3.79 Hz a car at 250 km/h moves about 18 metres between samples. On a track rendered 1000 px
wide, that is a visible jump — so interpolation is required, not optional, for the animation to
look continuous. A Catmull-Rom spline through the samples, evaluated at the browser's frame rate,
is the standard answer and is cheap enough for 20 cars at 60 fps.

The honest part is harder, and it is now **settled by measurement**.

OpenF1's documentation says the position data gives progress along the track but not reliably
which side of the track a car is on. I tested it on the **2025 Mexico City race** — the same
circuit as this Sunday's — by pulling full-race coordinates for the six most-overtaking drivers
and, for each of the 43 overtakes among them, finding the instant the two cars were most level
longitudinally, then decomposing their separation along and across the overtaking car's heading.

*(measured: 29 overtakes where the cars were level within 5 m longitudinally)*

| Lateral separation at that instant | metres |
|---|---|
| min | 0.00 |
| p25 | 0.02 |
| **median** | **0.09** |
| p75 | 18.28 |
| max | 21.05 |

| Band | Share |
|---|---|
| Under 2 m — cars drawn overlapping | **55%** |
| 2–12 m — a plausible side-by-side | **3%** |
| Over 12 m — wider than the track | **41%** |

The distribution is bimodal and physically impossible. A median of **9 centimetres** means that at
the moment of an overtake the two cars are at *the same coordinate*: the feed has projected both
onto a single track line. The 41% above 12 m are not real either — those are cases where the two
cars are on different parts of a corner and my heading-based decomposition is picking up the
track's curvature, not a lateral offset. There is essentially **no usable lateral information**,
and only 3% of cases land anywhere near a plausible side-by-side geometry.

**This decides the rendering model.** Drawing raw x/y would place two cars on top of each other at
every overtake — precisely the moments a viewer is watching. So:

> Project each car onto the fitted centre line, which is the quantity the data actually supports,
> and derive lateral offset from running order and gap. Cars that are genuinely close are drawn
> close; which side they are on is an explicit presentation choice, not a false claim about the
> data.

This is less impressive than raw telemetry and far more defensible, which is the trade this
project's documentation consistently makes (ADR-002, ADR-008, ADR-010). **D7 no longer needs a
decision about which approach** — only about how to caption it (§2.4 below).

Either way, the replay should say which it is doing. A viewer who believes they are watching
measured positions when they are watching an inferred layout has been misled, and the distinction
costs one line of caption.

## 2.5 Aligning the timeline with the probability curve

This is a clean problem with a clean answer, and it is mostly about deciding what the master clock
is.

The two series are of different kinds:

- **Positions** are continuous, 3.79 Hz, timestamped in UTC.
- **Probabilities** are discrete: one value per driver per lap, changing only at lap boundaries.

Today the replay's x-axis is lap number, and playback is "advance one lap per tick" — which is why
it reads as a slideshow rather than an animation. The fix is to **make wall-clock time the master
clock** and express everything against it:

1. `laps.date_start` *(measured: present on every lap row)* gives the UTC time each lap began, per
   car. The leader's series is the race's lap timeline.
2. Define race time `t = 0` at the first green-flag lap start. All coordinates and all laps map
   onto it.
3. The scrubber becomes a time slider. Playback advances `t` by `Δt × speed` per animation frame.
4. Car positions are interpolated at `t`.
5. Probabilities are drawn as a **step function** of `t` — held flat across a lap and stepping at
   the lap boundary. This is the honest rendering: the model genuinely does not produce a value
   between laps, and smoothly interpolating the curve would invent one.
6. A playhead on the probability chart tracks `t`, so the curve and the cars are visibly the same
   moment.

The one subtlety: each car crosses the line at a different moment, so "lap 40" is not a single
instant. Step each driver's own curve at that driver's own lap boundary. The chart then shows
exactly what it should — a driver's probability changing when *they* complete a lap.

This also fixes something the current replay gets slightly wrong: `playbackSpeed` currently means
"laps per second", so playback speed is tied to how fast the cars happen to be lapping. With a time
master clock, 2× means twice real time, which is what a viewer expects.

**Decision point D8:** does the lap-stepped replay stay as an option alongside the continuous one?
It is simpler, it is what exists, and it is the right view for studying a single lap's numbers. My
recommendation is to keep both and let the page toggle.

---

## 3. Decision points, collected

**All decided 2026-10-29.** D1, D2, D3, D5 and D7 are recorded in ADR-012 and ADR-013; D4, D6 and
D8 are working defaults that were accepted without objection and are not weighty enough for an ADR
of their own.

Schedule, decided alongside them: **target Friday's Mexico City FP1 (2026-10-30 18:30 UTC) as the
first rehearsal**, which means the polling skeleton is built today.

| # | Question | Decision |
|---|---|---|
| **D1** | Polling only, or polling + MQTT? | **Polling first**, rehearsable today; MQTT after Friday's practice proves it. Both behind one interface (ADR-012) |
| **D2** | Where does `GridPosition` come from live? | **Hand-entered for Mexico**; derive from the `position` feed at lights-out afterwards. The scheduled lap count is entered with it, since `RaceProgress` fails silently without it |
| **D3** | When is a lap "done" mid-race? | **Settled by measurement**: leader lap + each car's latest completed lap. Waiting for the field costs 113 s and is undefined for the ~10 lapped cars every race has. Open sub-question: do we surface the mixed-lap caveat in the UI? |
| **D4** | Latency target? | **15 s polling / 10 s MQTT.** Below 5 s is not worth what it costs |
| **D5** | Coordinates for which races? | **Demo races only** (~3 MB), not all 70 (~62 MB), because ADR-001 bakes artifacts into the image (ADR-013) |
| **D6** | Track outline per race, or a checked-in library? | **Per race to start**; promote to a library if it looks unstable |
| **D7** | Raw x/y, or projection onto a fitted centre line? | **Settled by measurement**: centre line. Raw x/y puts cars at the same coordinate in 55% of overtakes (median lateral separation 9 cm) |
| **D8** | Keep the lap-stepped replay? | **Yes, as a toggle** |

## 4. What I'd check before writing any code

Four measurements, all cheap, each of which kills a design if it fails. **Two are now done**:

1. ~~Measure the lap-definition disagreement (D3).~~ **Done** — see §1.5. Waiting for the field
   costs 113 s median and is undefined for the ~10 lapped cars every race has.
2. ~~Test lateral fidelity (D7).~~ **Done** — see §2.4. Median lateral separation at an overtake
   is 9 cm; raw x/y cannot render side-by-side racing.
3. **Replay a past race through the poller** at wall-clock speed and confirm the features it
   produces at lap N match the batch pipeline's row for lap N. This is the single most valuable
   test in the whole plan: it verifies the live path against the training path directly. Still to
   do, and it needs the poller to exist first.
4. **Fit a Monaco outline** and look at it. If the tunnel breaks it, better to know now. Monaco is
   the hardest case; Mexico and Interlagos, the two races that matter, are both far easier.

## 5. Things I noticed that are outside this task

Not acted on, listed so they are not lost:

- `docs/PROJECT_CHARTER.md`, `CLAUDE.md` and `docs/AI_COLLABORATION.md` are referenced as the
  project's shared sources of truth but **do not exist in the repository**. `docs/STATUS.md` and
  `docs/design/DECISIONS.md` do, and are current. (`STATUS.md` was a dated snapshot and was
  removed at MS5; it is in the git history.)
- The frontend is at **`frontend/`**, not `src/frontend/`.
- `frontend/%USERPROFILE%/` is a 50-file npm cache directory committed by accident — the result of
  a shell that did not expand `%USERPROFILE%`. It is junk and should be deleted, but it belongs to
  the cleanup a teammate has in flight.
- `session_result` (§1.1) is a cross-check on Ergast classification that we are not using.
- `raw/v0.3` and `processed/v0.4` are still local only, as STATUS.md says. Unchanged by this work,
  but every day this is true is a day the project is one disk failure from losing 2026.
