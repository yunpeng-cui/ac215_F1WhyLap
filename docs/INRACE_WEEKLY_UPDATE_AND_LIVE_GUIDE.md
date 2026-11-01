# WhyLap In-Race Weekly Update and Mexico Live Guide

**Status date:** 31 October 2026  
**Tomorrow's event:** 2026 Mexico City Grand Prix, Sunday 1 November at 20:00 UTC / 15:00 ET  
**Race:** 71 laps, OpenF1 session key `11404`, project round `2026 R19`

Official timetable: [Formula 1 Mexico City Grand Prix 2026](https://www.formula1.com/en/latest/article/formula-1-gran-premio-de-la-ciudad-de-mexico-2026.14b3wTWzNNLJ5Wd8cG7HCQ.14b3wTWzNNLJ5Wd8cG7HCQ.14b3wTWzNNLJ5Wd8cG7HCQ). The Eastern Time conversion accounts for the end of US daylight saving time on 1 November.

This document describes the version that exists in the repository today and the version intended
for tomorrow's live rehearsal. Vertex AI work is still in progress and is deliberately excluded
from the claims below.

## What changed this week

### Data and evaluation

- Added OpenF1 collection for current-season data and merged it with the earlier FastF1 history.
- Built processed data version `v0.4`: 206,875 driver-lap rows from 187 races covering 2018–2026.
- Replaced one-off evaluation with a race-by-race expanding-window backtest. For every 2024
  validation race, the model is fitted using strictly earlier races only.
- Kept 2025–2026 sealed for model selection. The sequence study records
  `test_seasons_opened: []` and reads only `Season <= 2024` with Parquet predicate pushdown.
- Added race-weighted and row-weighted Brier scores, race-stage metrics, top-pick accuracy,
  calibration metrics, paired race bootstrap intervals, and per-race comparison counts.
- Added W&B streaming so each validation race appears during a run, while the same results remain
  reproducible from local `run.json` files.

### Models and model selection

The deployed comparison set now contains three models trained on the same F0+F1 feature contract:

1. Conditional logit / Plackett–Luce (`l2=1e-5`)
2. LightGBM (`100` trees, `31` leaves, `min_child_samples=1120`, `reg_lambda=1`)
3. Explainable Boosting Machine (`10` interactions, learning rate `0.10`, `200` rounds,
   `64` bins, one outer bag)

All three produce a within-lap win distribution that sums to one. Podium probabilities are
normalised to sum to three. No candidate has a statistically proven advantage over the others
across the 24 validation races, so the product exposes all three instead of naming a single
winner.

Additional experiments covered logistic regression, feature-augmented conditional logit and
LightGBM, LambdaMART, hierarchical driver/team effects, EBM, a history-window LightGBM, and five
small neural sequence variants. The detailed conclusions are in
`docs/INRACE_EXPERIMENTS_AND_SEQUENCE_RESEARCH.md`.

### Live pipeline

- Added an authenticated OpenF1 client and a persistent SQLite session store.
- Added a live runner that refetches revised OpenF1 rows, rebuilds all features from the start of
  the race, and scores all three models every 15 seconds.
- Added a live history artifact, model comparison curves, per-lap explanations, track animation,
  stale-session detection, and an explicit degraded mode if only one model can load.
- Added a race-day entry-list tool that freezes driver identity, grid position and scheduled lap
  count before scoring begins.
- Added time-bounded agent context so a replay or live question can be restricted to the current
  race and lap.
- Verified the complete three-model runner on the 2024 Mexico race: 71 laps, 24,761 track samples,
  no failed tick, win sums of `1.000000`, and podium sums of `3.000000` for each model.

## Tomorrow's version

Tomorrow's intended version is the **local live F0+F1 three-model pipeline**. It is not the
Vertex AI version and it does not depend on the Cloud Run demo to ingest live data.

The fitted bundle currently records:

| Item | Value |
|---|---|
| Data version | `v0.4` |
| Training rows / races | 206,875 / 187 |
| Models | Conditional logit, LightGBM, EBM |
| Feature set | F0+F1, 36 numeric + `Compound` |
| Live refresh | 15 seconds |
| Race source | OpenF1 REST API |
| Page | `/live` |

The bundle was created before the Mexico race data existed. Its manifest says “before round 20
exclusive”; the underlying `v0.4` table contains only the first 18 completed 2026 races, so the
Mexico race is not in the training rows.

## How to run and watch it

### Before race day

Confirm that `.env` contains valid `OPENF1_USERNAME` and `OPENF1_PASSWORD`. OpenF1 restricts all
endpoints, including historical ones, during a live-session window. Do not print or commit these
credentials.

The current model bundle is already fitted. If it must be rebuilt, start early; the EBM dominates
the fitting time:

```powershell
src/model-trainer/.venv/Scripts/python.exe scripts/live_runner.py fit `
  --processed ../whylap-data/processed/v0.4 `
  --before-season 2026 --before-round 19
```

### On race day, after the race roster becomes available

The race endpoint does not expose its driver list the night before. Build the final entry file
near the session start, after checking the official grid for penalties and pit-lane starts:

```powershell
$env:DATA_ROOT="$PWD/data"
src/data-collector/.venv/Scripts/python.exe src/data-collector/entry_list.py `
  --session-key 11404 --season 2026 --round 19 --total-laps 71 `
  --event-name "Mexico City Grand Prix" `
  --grid "HAM=1,RUS=2,LEC=3,VER=4,ANT=5,NOR=6,HAD=7,LIN=8,GAS=9,HUL=10,COL=11,PIA=12,BOR=13,BEA=14,SAI=15,ALB=16,ALO=17,HIR=18,STR=19,PER=20,BOT=21,LAW=22"
```

The grid above is the qualifying order observed on 31 October, not a guarantee of the final
starting grid. Replace it with the official grid immediately before generating the final entry
file. `0` means an actual pit-lane start and must not be inferred from a missing qualifying time.

Read the tool's warnings before continuing. The rehearsal currently identifies `HIR` as missing
from the historical identity mapping; without a mapping, his rows are dropped and the page will
show 21 rather than 22 scored cars.

### Start the live runner

First confirm that no other `live_runner` process is active. Two runners writing the same session
can interleave files and also consume the same OpenF1 request budget.

```powershell
src/model-trainer/.venv/Scripts/python.exe scripts/live_runner.py run `
  --entry data/live/11404_entry.json --interval 15
```

The runner does not stop automatically when the race ends. Stop it manually after the session.

### Start the API and frontend

In a second terminal:

```powershell
cd src/api-service
.venv/Scripts/python.exe -m uvicorn main:app --port 8000
```

In a third terminal, from the repository root:

```powershell
npm --prefix frontend run dev
```

Open the exact local URL printed by Vite, normally:

```text
http://localhost:5173/live
```

If port 5173 is occupied, Vite may move to 5174. The fixed Cloud Run demo URL should not be used
as proof of live ingestion unless the Vertex/cloud path has separately been merged and verified.
The current live artifacts are written on the operator's laptop. A teammate can watch remotely
only through an explicitly configured tunnel or a verified cloud live-data path.

## What viewers should expect

- The timing tower uses each car's latest completed lap.
- The probability chart waits until 90% of running cars have completed a lap, so it may trail the
  tower by one or two laps. This prevents a false 100% spike when only the leader has crossed.
- The model switch changes emphasis; all three models are computed on every settled lap.
- A stale warning appears if no new snapshot has been published for three minutes.
- A degraded warning appears if the three-model bundle cannot be loaded and the runner falls back
  to a single model.
- The 2026 regulation change is a material distribution shift. Probabilities should be described
  as model estimates, not calibrated guarantees.

## Race-day blockers to check first

| Risk | Current evidence | Required check |
|---|---|---|
| OpenF1 availability | All endpoints returned HTTP 502 during part of 31 October | Test token and a simple endpoint before starting |
| Authentication | Credentials are mandatory near a live session | Confirm `.env` without exposing values |
| Final grid | Qualifying order may change after penalties | Check the official grid before entry generation |
| Driver identity | `HIR` is currently unresolved | Add/verify a mapping or accept and disclose one dropped car |
| Race roster timing | Race driver endpoint is empty before the session | Generate the entry file on race day |
| Total laps | Missing value silently breaks progress features | Keep `--total-laps 71` |
| Duplicate runner | Competes for rate limit and output files | Confirm exactly one process |
| Shared viewing | Local artifacts do not automatically reach Cloud Run | Use local viewing, a tunnel, or a separately verified cloud path |

## Pending Vertex AI work

Vertex AI training/pipeline work is being developed separately. Once it is complete, append:

- pipeline components and orchestration graph;
- service accounts and artifact locations;
- trigger and schedule;
- exact training and evaluation outputs;
- deployment target and rollback path;
- evidence that the live page is reading the cloud-produced artifacts.

Until those checks pass, the live version described here remains the authoritative race-day path.

