# Live race runbook

What to run, in order, to follow a session. Everything runs on a laptop (ADR-004); nothing here
touches GCP. The design behind it is ADR-012; this is the operating procedure.

The next chances, with session keys read from OpenF1 on 2026-10-30 (not guessed):

| session | key | starts |
|---|---|---|
| Mexico City FP1 | 11397 | 2026-10-30 18:30 UTC |
| Mexico City FP2 | 11398 | 2026-10-30 22:00 UTC |
| Mexico City FP3 | 11399 | 2026-10-31 17:30 UTC |
| Mexico City Qualifying | 11400 | 2026-10-31 21:00 UTC |
| **Mexico City GP** | **11404** | **2026-11-01 20:00 UTC** |
| Interlagos GP | 11412 | 2026-11-08 17:00 UTC |

A practice session is a free rehearsal of the collector - nothing depends on it - but it has no
grid, so `entry_list.py` needs placeholder grid positions or the run is timing-only.

### Following a practice session: what has to be invented

Two required inputs do not exist for a practice session, and both change the numbers. Neither has
a correct answer, so the point is to pick defensibly and **say so on the page**.

- **`--grid`.** Qualifying has not run. Borrow the grid from the most recent race (read it with
  `grid_from_session` against that race's session key and pass it in explicitly). Do **not** pass
  zeros: `grid == 0` means a pit lane start, so a field of zeros sets `PitLaneStart` for all
  twenty-two cars and pushes every `GridPosition` to the back - a combination that barely occurs
  in training, and the output then looks like a broken model rather than an untrained one. A real
  grid from another weekend is still invented, but it is a plausible ordering in the normal range.
  `--grid-from-session` reads *this* session, so it cannot help here.
- **`--total-laps`.** A practice session is run to a clock, not a distance. Use the Grand Prix
  distance for the circuit, so `RaceProgress` and `LapsRemaining` land in the range the models
  saw in training. Leaving it out is worse: the runbook's warning above applies, and the features
  pin silently at 1.0 and 0.

On **2026-10-30 FP1** (key 11397) this was the United States Grand Prix grid and 71 laps. The
live page names both in its practice banner - that a grid column is showing and that it is
borrowed is exactly the sort of thing a screenshot carries away without the caveat.

**Stop a runner when its session ends.** Nothing stops it by itself: it keeps polling a finished
session for as long as the process lives. On 2026-10-30 the FP1 runner was still going two hours
after FP1 ended, while FP2 was being collected. The cost is not the idle process - it is that
**every runner shares one OpenF1 rate budget** (6 requests a second, 60 a minute for the sponsor
tier), so a forgotten collector is quietly taking requests away from the session you are actually
watching. Check with:

```powershell
Get-CimInstance Win32_Process -Filter "Name like '%python%'" | Where-Object { $_.CommandLine -like '*live_runner*' }
```

**Only one runner may follow a session.** Two processes publishing to
`data/artifacts/live/{session_key}/` interleave their writes to the same files. Check with
`Get-CimInstance Win32_Process -Filter "Name like '%python%'"` filtered on `live_runner` before
starting one, and remember that the entry list is read **at startup** - a runner keeps using the
entry file it loaded even after that file is rewritten.

---

## Race day without anyone here

For a Grand Prix none of the steps below has to be done by hand any more: a timer starts the
cloud runner, which builds the entry list, follows the race and stops itself after the flag. See
[LIVE_AUTOMATION.md](LIVE_AUTOMATION.md). Everything in this runbook still works, and is what to
fall back on - and on a laptop, `live_runner.py auto --session-key <key>` does the same unattended
race day without touching Google Cloud.

---

## When OpenF1 itself is down

On **2026-10-31** every endpoint failed with HTTP 502, including the token endpoint, and a raw
`curl -X POST https://api.openf1.org/token` returned 502 with no credentials involved at all.
Practice 3 produced **zero laps for its entire hour** — our store matched the source exactly the
whole time, which is the only reason it was obvious the fault was not ours.

Two things make this easy to misdiagnose, and both are now fixed:

- The runner polls with `verbose=True`, so a failing endpoint prints `[live] <endpoint>: ...`.
  Without it `poll()` swallows per-endpoint errors and the only symptom is a store that stops
  growing — which looks exactly like a quiet session.
- The token error used to say "check OPENF1_USERNAME / OPENF1_PASSWORD" for *any* non-200. On a
  502 that sends whoever is on call to re-issue a working password during someone else's
  outage. It now blames the credentials only on 400/401/403 and says plainly that a 5xx is a
  server error.

**How to tell in one command**, before touching anything:

```bash
curl -s -o /dev/null -w "%{http_code}\n" -X POST https://api.openf1.org/token
```

502/503 means wait; it is not something on this laptop.

## The credentials are not optional during a session

From **thirty minutes before a session starts until it ends**, OpenF1 restricts *everything* —
past sessions included — to authenticated callers:

```
{"detail":"Live F1 session in progress. Global API access (including past sessions)
 is restricted to authenticated users until the session ends."}
```

This is the nastiest failure mode in the whole pipeline, because anonymous access works
perfectly all week. Everything passes, every rehearsal succeeds, and then every request returns
401 at exactly the moment it is needed and never before.

`OPENF1_USERNAME` and `OPENF1_PASSWORD` live in `.env`, which is **never committed**.
`openf1_client.py` loads them on import, so the entry list, the live session, the replay track
builder, the runner and the API all authenticate without anything being exported by hand. It
takes only those keys and not the whole file, deliberately: `.env` also sets `DATA_ROOT=/data`,
and loading that would silently re-point every path on a Windows laptop.

The API authenticates too, through the same client. It reads only the **schedule** that way and
still takes no race data from OpenF1 (ADR-004) — but an unauthenticated schedule comes back empty
during a live window, so the page said "no session" through a live session until this was fixed.

If the page shows no session while one is obviously running, check this first.

## Lap rows are revised after they first appear

A lap row is published when the lap **starts**, carrying `date_start` and nothing else. The car is
still driving. `duration_sector_1` lands part way round, and `lap_duration` only when it crosses
the line - written back onto the *same* row, about eighty seconds after that row first appeared.

The collector pages through `laps` filtered on `date_start`, so the cursor has to be rewound far
enough to ask for a row again **after** it has been finished. `CURSOR_OVERLAP_S` is 30 s, which
covers rows that merely arrive out of order and is nowhere near a lap time. `laps` therefore has
its own window, `LAP_REVISION_S` (5 minutes), wide enough for a pit lap or a safety car lap.

Measured at Mexico FP1 on 2026-10-30, ten minutes into the session, with the 30 s window:

```
OpenF1 held   78 laps with lap_duration
our store held 0
```

Every lap had been fetched while it was still being driven, stored as a null, and never asked for
again. The model was never reached: `process_race` has nothing to score without a completed lap,
so the page sat on "a session is running, but WhyLap is not recording it" indefinitely. With the
5 minute window the same session gave 145 completed laps within a minute of restarting.

The store was always built for this - rows are keyed on `(driver_number, lap_number)` and the
newest version replaces the older, which is why this is SQLite and not appended Parquet. Only
the rewind was too short. The design was right and the constant was wrong.

**No rehearsal can catch this.** Replaying a finished session refetches rows that were completed
hours ago, so every row arrives final on its first read. It is the same shape of failure as the
401 above: correct against historical data, broken against a live feed, and only ever visible
during a session.

## A practice session may carry drivers the model has never heard of

Teams must run reserve drivers in FP1. At Mexico FP1 2026 the session carried **32 drivers**:
the 22 race entrants plus ten reserves, none of whom exist in Ergast. `entry_list.py` drops a
driver with no Ergast identity - it says so under `noErgastIdentity` - and their lap rows then
match nobody, so `process_race` excluded the whole session:

```
[tick] excluded: 43% of lap rows have no matching driver in results
```

That gate (`MAX_UNMATCHED_SHARE = 0.10`) exists to catch an identity mapping that has broken, and
43% is exactly what a broken mapping would look like. It cannot currently tell that apart from
cars we deliberately declined to model. **Do not widen it to make a session score** - that is the
one change which would hide a real break later. The honest fix is to let the processor distinguish
*unidentifiable* from *knowingly excluded*, using the list `entry_list.py` already records.

A race has no reserve drivers, so this does not affect the event the project is actually aimed at.

**Before following any practice session, run `entry_list.py` and read the warnings.** If
`noErgastIdentity` is non-empty, work out what share of the field it is: more than a tenth and
the session will not score.

Enumerating the drivers differently does **not** help, and it is worth knowing why before anyone
spends an afternoon on it. `ergast_identity()` reads `DriverId` and `TeamId` out of an earlier
race's classification in the same season, so a driver who has never started one has no row to
find - which is exactly a reserve driver, and which the function's own docstring already names as
the case it cannot cover. Measured: an entry list built while the `drivers` endpoint happened to
return all 32 still produced 22 entries and the same ten names under `noErgastIdentity`.

**The `drivers` endpoint is a point-in-time snapshot, not the session's roster.** At 18:54 it
returned 22 names of which ten were the reserves - the race drivers who had handed their cars
over, Verstappen and Norris and Russell among them, were simply absent. The accumulated `drivers`
table in SQLite held all 32. An entry list built from one call to the endpoint is therefore a
photograph of whoever happened to be in the car, and during a race with a mid-session driver
change it would be quietly wrong. Build it from the union held in the store instead.

## Before the weekend, once

```bash
# Train on every race before the one you will follow. Measured at 34 minutes on 2026-10-30
# (206,875 rows, 187 races); nearly all of it is the EBM, which is fitted twice. Start it well
# before a session, not during one.
src/model-trainer/.venv/Scripts/python.exe scripts/live_runner.py fit \
  --processed ../whylap-data/processed/v0.4 --before-season 2026 --before-round 19
```

Writes `data/artifacts/inrace-live/{model.joblib,models.joblib,manifest.json}`. The manifest
records how many races it saw, which feature sets and which model ids, so a prediction can always
be traced to a training cut.

`models.joblib` holds **all three candidates** — conditional logit, LightGBM and EBM — fitted on
the same rows and the same F0+F1 columns, for both targets. The backtest could not separate them
(every paired bootstrap interval contains zero), so the page shows all three rather than picking
one, and all three really are scored on every tick. Fitting takes a few minutes; the EBM is most
of it.

If `src/model-trainer/live_explain.py` is missing, or the bundle fails to fit or load, **the
runner says so on one line and serves the single logistic model as before**. That is a working
session with one curve, not a failed one. The payload always names the models it is actually
carrying, in `models`, and the page reads that rather than assuming three — so a one-model
session is labelled honestly instead of putting "EBM" over a logistic regression's number.

Everything below runs under `src/model-trainer/.venv`, because that is the only environment with
scikit-learn. It imports the collector and processor rather than copying them.

## After qualifying, before the race

Find the session key, then freeze the entry list.

**Round numbers differ between the two sources, and the wrong one is silent.** OpenF1 orders
its own session list; FastF1 numbers the championship rounds, and `collect.py` writes
`2026_<FastF1 RoundNumber>.parquet`, so **the processed table, the entry list and the fit all
use FastF1's numbering**. For the 2026 Mexico City Grand Prix that is **round 19**, while
counting OpenF1's race sessions gives 21. Check against the table rather than counting:

```bash
python -c "import pandas as pd; d=pd.read_parquet('../whylap-data/processed/v0.4/inrace.parquet', columns=['Season','Round','EventName']); print(d[d.Season==2026].groupby(['Round','EventName']).size().tail())"
```

**The grid no longer has to be typed by hand once qualifying has run.** `starting_grid` for
the *race* still 404s, because the race has not happened - but `session_result` for the
*qualifying* session returns the classification, and `drivers` maps the numbers to codes:

```bash
curl -s "https://api.openf1.org/v1/session_result?session_key=11400"
```

Read on 2026-10-31 for Mexico: HAM, RUS, LEC, VER, ANT, NOR, HAD, LIN, GAS, HUL, COL, PIA,
BOR, BEA, SAI, ALB, ALO, HIR, STR, PER, BOT - and LAW with no time and no position, which
means a grid of 0 (pit lane) unless the stewards say otherwise.

**Qualifying order is not the grid.** Penalties are applied after it and are not in this feed.
Check the official classification before lights out; this saves the typing, not the checking.

```bash
curl -s "https://api.openf1.org/v1/sessions?year=2026&session_name=Race&country_name=Mexico"
```

```bash
DATA_ROOT="$PWD/data" src/data-collector/.venv/Scripts/python.exe src/data-collector/entry_list.py \
  --session-key 11404 --season 2026 --round 19 --total-laps 71 \
  --event-name "Mexico City Grand Prix" \
  --grid "VER=1,NOR=2,LEC=3,..."     # 0 means a pit lane start
```

Check the output for warnings. `noErgastIdentity` means a driver has no `DriverId` and their rows
will be dropped; `noGridPosition` means a car has no grid and will score badly for the whole race.

**The scheduled lap count is not optional.** Without it `RaceProgress` sits at 1.0 and
`LapsRemaining` at 0 for the entire race — silently, with plausible-looking numbers.

**The entry list cannot be built the night before.** `entry_list.py` reads OpenF1's `drivers`
endpoint for the session it is given, and for a race that has not started that endpoint is empty:

```
openf1_client.OpenF1Error: session 11404 has no driver list yet
```

Measured 2026-11-01 at 02:40 UTC, about 17 hours before lights out. So this step belongs to race
day, close to the session - which puts it on the critical path, with OpenF1 as a dependency, at
the least convenient moment. Rehearse it against the **qualifying** session key, which is
populated, to prove the grid string and the identity resolution before the day:

```bash
DATA_ROOT="$PWD/data" src/data-collector/.venv/Scripts/python.exe src/data-collector/entry_list.py   --session-key 11400 --season 2026 --round 19 --total-laps 71   --event-name "Mexico City Grand Prix" --grid "HAM=1,RUS=2,..." --out /tmp/dryrun_entry.json
```

That dry run on 2026-11-01 gave **22 cars, 71 laps**, every car with a grid position, and one
warning:

```
WARNING noErgastIdentity: HIR
```

HIR (#50, Haas) has no `DriverId`, no `TeamId`, and therefore no `QualiGapPct` or `TeamForm3`.
His lap rows will match nobody and be dropped. That is **one car in twenty-two, 4.5%**, under
`MAX_UNMATCHED_SHARE` of 10%, so the race still scores - but it is the same mechanism that
excluded FP1 entirely at 43%, and it is worth knowing which car is missing before someone asks
why the tower shows 21.

LAW has no qualifying time, so his `QualiGapPct` is null too. He is entered here at grid 22
rather than 0: **0 means a pit lane start and that is a stewards' decision, not something to
assume from an empty qualifying row.** Check the official grid and regenerate - it takes seconds.


## During the session

```bash
src/model-trainer/.venv/Scripts/python.exe scripts/live_runner.py run \
  --entry data/live/11404_entry.json --interval 15
```

Each tick polls OpenF1, rebuilds the race so far, recomputes every feature from lap 1, scores it
with all three models and writes `data/artifacts/live/{session_key}/{snapshot,history}.json`. The
API serves those files; it never talks to OpenF1 for race data itself.

**The runner takes about 20 seconds to start** before its first tick — importing `interpret`, for
the EBM, is almost all of it. That is once per process, not once per tick. A tick itself was
measured at 2-3 s at full race length with three models (0.5-2 s with one), against a 90 s lap.
Start the runner a minute before you need it and the delay costs nothing.

Then, in two other terminals:

```bash
cd src/api-service && .venv/Scripts/python.exe -m uvicorn main:app --port 8000
```

```bash
npm --prefix frontend run dev
```

Open **http://localhost:5173/live** - but read Vite's own "Local:" line first. If something is
already holding 5173 it moves to 5174 without failing, and the page is then simply not where you
expect it.

## Reading the page

`/live` separates two claims that are easy to confuse: **a session is on the calendar**, and **we
are recording it**. The first comes from OpenF1's schedule, the second only from a snapshot
written in the last three minutes. If a race is running and nothing has been published, the page
says so and gives the command above rather than showing an empty tower.

Each car appears at its own most recent completed lap, so a lapped car is not dropped. Because
probabilities are normalised within a lap, a field spread across different laps sums to a little
over 1; the page reports the actual sum rather than hiding the discrepancy.

## Rehearsing without a live session

OpenF1 serves live and historical data through the same endpoints, which is the whole reason the
collector polls REST (ADR-012). Any finished session can be replayed through the entire pipeline:

```bash
src/model-trainer/.venv/Scripts/python.exe scripts/live_runner.py run \
  --entry data/live/9636_entry.json --replay --speed 20 --max-ticks 20
```

The page labels a snapshot produced this way as a **Rehearsal**, because the calendar shows
nothing live. Verified on 2024 São Paulo: at lap 32 it has Ocon leading at 67.8% and Verstappen
second at 16.4% from grid 17 — the race he went on to win from P17.

**Full-race rehearsal, 2026-10-30** (2024 Mexico, key 9625, from an empty store and no
artifacts): all 71 laps, 24,761 track samples, no failed tick and no retry. The model is fitted
up to 2024 round 20 *exclusive* and Mexico **is** round 20, so it had never seen this race. It
finished on Sainz 69.2% / Norris 30.5%, and its three highest podium probabilities - Sainz 97.8%,
Norris 97.3%, Leclerc 72.1% - are the actual podium in the actual order. Win probabilities summed
to 1.00 on every tick. The three retirements (Tsunoda and Albon on lap 1, Alonso on lap 15) each
left the timing tower at the right moment, so the tower carried 18 cars where the track carried 20.

**Three-model rehearsal, 2026-10-30** (same race, through the real run loop): all 71 laps with
conditional logit, LightGBM and EBM scored on every tick. Win probabilities sum to 1.00 on every
one of the 70 settled laps **for each of the three models separately**, and no car exceeds 99.2%.
The three disagree exactly as the backtest said they would and the page shows it: at lap 70 Sainz
is 81.2% (conditional logit), 92.5% (LightGBM) and 99.2% (EBM), and all three name Norris as the
threat.

**Re-measured 2026-10-31, after the merge with main.** Same race, same replay, from an empty
store: 71 laps, 24,761 track samples, no failed tick and no warning. Win probabilities sum to
1.000000 for each model separately, and **podium sums are now 3.000000 for all three**. The
figure recorded above, 2.90-2.97 for the two tree models, was ADR-005 clipping a car at 100%
and discarding the remainder; that clip has since been replaced by water-filling, which
redistributes it instead. `history.json` stores five decimals, so a sum recomputed from the
served file drifts by up to 3e-5 - transport rounding, not arithmetic.

Three minutes after the runner stopped, `/api/live/status` flipped `connected` to false by itself
and said so. That staleness rule is the one thing standing between a frozen page and a viewer who
believes it - worth re-checking whenever the page is touched.

## The probability curve

Every tick also writes `history.json`: each car's win and podium probability at every lap, served
at `/api/live/history` and drawn as a step chart on `/live`. It costs nothing to produce, because
`process_race` recomputes the whole race on every tick anyway — the earlier laps were already
scored and were simply being discarded.

The chart deliberately stops short of the current lap. A lap is only drawn once **90% of the cars
still running** have completed it, because the median gap between the first and last car over the
same line is 113 s — longer than a lap. Normalising a lap that only the leader has finished
divides him by himself and draws a 100% spike nobody drove. Expect the curve to trail the timing
tower by one or two laps; the page says so rather than hiding it.

## Three models, and why the page does not pick one

Every tick scores all three and publishes all three. The switch above the chart moves the
*emphasis*; it does not change what was computed, and the page says so in as many words. Hiding
two and calling the third "the model" would claim a result the backtest did not get.

In the chart each car is drawn once per model: the highlighted model solid, the other two thin
and faint in the same team colour. The band around a line **is** the disagreement between the
three, visible without having to switch to find it. "Compare models" narrows to one car and
redraws the three in model colours, which is the view to use when the question is about the
models rather than about the race.

Under the chart, `Why, according to each model` shows the three explanations side by side for the
car the models currently rate highest — chosen by averaging the three rather than following the
highlighted one, so switching models does not move the explanation to a different driver. The
sentences come from the trainer and are passed through verbatim; nothing in the frontend edits,
ranks or summarises them, because an explanation this page had rewritten would no longer be an
explanation of the model.

Three limits worth knowing before a demo:

- **The runner's console is not the page, and its numbers have none of the page's guards.** A
  tick line prints `COL 0.0%` where the page would print `<0.1%`, because on a console an exact
  0.0 is information for whoever is operating the collector. It stops being information the
  moment it is pasted somewhere else: screenshots and write-ups come from terminals, and `0.0%`
  next to a car that is still circulating is exactly the assertion the page refuses to make.
  Quote the page, or the payload, not the console. This project has already made the mistake
  once in the other direction - a verification script formatted 0.99998 as `1.0000` and the
  rounded value was then reported as evidence of a bug that did not exist.
- **A percentage at either end is shown as a bound, not rounded through.** At one decimal place
  0.99998 formats as "100.0%" and 0.000004 as "0.0%", and neither is what any model said. The
  page shows `>99.9%` and `<0.1%` instead. An exact 1.0 is kept as 100.0%, because ADR-005's
  normalisation deliberately caps a car there and a podium column has to visibly add to three;
  an exact 0.0 is *not* kept, because it is a softmax underflowing rather than an assertion —
  on São Paulo 2024 lap 69 the conditional logit and the EBM both reached exactly 0.0 for
  Colapinto and Hulkenberg while LightGBM had them at 0.0006, and all three cars were running.
  No model has earned the right to say a car still circulating cannot win.
- **Podium has three curves but no explanation, and that is permanent.** The win explanation
  rests on an identity — within a lap the scores go through a softmax, so a car's probability is
  a function of its score minus the field's, and that difference splits exactly into parts that
  add back up. Podium is not built that way: the conditional logit draws it by Gumbel top-k
  sampling from the same scores, the two tree models fit a separate classifier. Neither has the
  identity, so a split would produce parts that look right and do not add up. On the podium tab
  the explanation panel says this instead of showing the win explanation, which a reader would
  otherwise take for an explanation of the number in front of them.
- **A degraded run says so.** If the three-model bundle cannot be loaded the runner serves the
  single logistic model and sets `degraded` with a `degradedReason` in the snapshot; the page
  puts a warning above the tower naming the one model it is drawing. A silent fallback is worse
  than a crash — a crash gets looked at.
- **The replay draws every installed model at once**, for the selected driver, on one set of
  axes — the selected model filled, the rest thin, each in the colour it has on the live page.
  It reads per-model backtest artifacts from the `INRACE_MODELS` registry in
  `src/api-service/main.py`. Conditional logit and LightGBM are registered and installed; EBM is
  registered and shows as *not installed* until its per-race backtest is exported. `/api/races`
  skips a model it cannot load and `/api/models` reports `available`, so a missing artifact costs
  that one line and nothing else. The two logistic entries are also drawn, but they were measured
  on a different protocol and the caption says to read them as context, not as a fourth
  contender. Verified on São Paulo 2024, lap 41: the conditional logit has Verstappen near 50%
  while the deployed logistic baseline is at about 28% — the charge that won him the race, seen
  by one model well before the other.

Each of those three artifacts covers the 2024 validation season only, so selecting one on a 2025
or 2026 race moves the page to the newest race that model does cover, rather than showing an
error. That is existing behaviour, not something the new models introduced.

## A practice session is not a prediction

The models are fitted on races. `GapToLeader`, `RaceProgress` and `LapsRemaining` have no meaning
in a practice session, and a practice session has no finishing order for a win probability to be
about. Running the pipeline against one is a genuine test of the collector, the features, all
three models and the page end to end — and nothing more than that.

The live page detects this from the session name and puts a warning above the timing tower, so a
screenshot of a practice session cannot travel without that sentence attached to it.

## If something goes wrong mid-race

- **A tick fails.** It is caught and logged; the next tick recomputes from scratch, so a single
  bad poll costs nothing. Nothing is incremental, which is exactly why.
- **The collector dies.** Restart it with the same `--entry`. The SQLite store is on disk and the
  cursors resume, so only the gap while it was down is refetched — *except* car positions, which
  are refetched from the session start and the track file rewritten from scratch. That costs a
  few requests and takes a few seconds; it is not an error.
- **The page says stale.** The snapshot is older than three minutes — the runner is not ticking.
- **Probabilities look wrong from lap 1.** Check `RaceProgress` in the snapshot's `quality`
  block. If it is pinned at 1.0, the entry list was built without the right lap count.

## The track view

The live page animates the cars as well as timing them. Two things make that affordable:

**Positions cost one request, not twenty.** `location` returns the whole field for a time window
in a single call - 60 s of all twenty cars is 4,520 rows - so the runner pulls 120 s windows and
spends about 4 requests a minute on it. (Asked for *without* a window it answers with nothing,
which is why it is fetched explicitly rather than riding the generic cursor.)

**The circuit outline is not fitted live.** Fitting needs a clean fast lap, which does not exist
in the opening minutes - exactly when someone is watching. The outline is reused from a replay
artifact already built at the same circuit, matched on `circuit` in the manifest. Mexico City,
Interlagos and Miami are built. **If you follow a session at a circuit with no artifact, the
track view is simply unavailable and the timing tower carries the session on its own.** To add
one, build the replay artifact for any past race there:

```bash
src/data-collector/.venv/Scripts/python.exe src/data-processor/build_replay_track.py   --session-key <a past race at that circuit> --season 2024 --round <n>
```

The live projector was checked against the batch builder on Mexico 2024: over 16 minutes and
35 km of running, the two agree on distance travelled to **0.02% median, 0.93% worst**.

Pass `--no-track` to the runner to skip positions and serve timing only.
