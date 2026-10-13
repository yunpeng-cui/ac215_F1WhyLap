# WhyLap frontend data contract

The React app consumes only the read-only HTTP API. It never imports Parquet, model files, GCS clients, or raw training columns.

## Race and model identity

- raceId: YYYY_RR, with a zero-padded round.
- Pre-race model IDs: original (default) and expanded (experimental).
- In-race model ID: inrace-logreg-v0.2.
- Driver joins use driverId; three-letter code is display text only.

## Endpoints

| Endpoint | Purpose | Outcome/future boundary |
|---|---|---|
| GET /api/races | Union catalog and capability flags | Navigation metadata only |
| GET /api/models?task=... | Model registry | No predictions |
| GET /api/races/{raceId}/prerace?model_id=... | Historical pre-race prediction rows | Does not contain final result |
| GET /api/races/{raceId}/results?context=historical-analysis | Explicit historical outcome request | Called only after the actual-results switch |
| GET /api/races/{raceId}/laps | Available lap numbers | No future track state or outcome |
| GET /api/races/{raceId}/laps/{lap} | One allowlisted timing/probability snapshot | No target or final-result fields |
| GET /api/races/{raceId}/drivers/{driverId}/probs?through_lap=N | One driver's revealed probability history | through_lap is required; rows are <= N |
| GET /api/evaluation?... | Aggregate exported metrics | No race outcomes enter replay state |

## Pre-race driver DTO

driverId, code, team, grid, predictedFinish, winProbability, and podiumProbability.

predictedFinish is a continuous score and remains a decimal. Probability values are driver-level marginal probabilities and are not normalized in the browser.

## Replay driver DTO

driverId, code, team, position, gapToLeader, compound, tyreLife, stops, raceProgress, winProbability, and podiumProbability.

The API constructs this DTO with an allowlist. Fields such as won, target podium, FinishPosition, actual, finalPosition, winner, retirementLap, labels, and future events are never serialized.

## Missing data

Null values stay null. The frontend renders Unavailable, UNKNOWN, or an em dash; it never converts missing predictions to zero. An unavailable real API never falls back to mock data.

## Installed artifacts

Pre-race v0.2 is installed under data/artifacts/prerace-v02. In-race logreg v0.2 is installed under data/artifacts/inrace-logreg-v0.2 with predictions, metrics, processing metadata, race-quality report, and checksum manifest. Replay endpoints expose only the requested lap or history through the requested lap; final outcome columns are never returned.
