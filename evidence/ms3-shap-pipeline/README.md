# MS3 evidence: SHAP explainability and a full pipeline run

Run on 2026-11-10 by Kyle Wang on a MacBook, from `main` at `05cb637`
plus the changes in this branch (`kyle/shap-explain`). Everything ran locally; nothing was
written to shared bucket versions (raw `v0.2` was copied *from* the bucket into the local Docker
volume so the collector could skip the download, which F1's timing server now blocks).

| step | command | log | result |
|---|---|---|---|
| 1. collect → process → train | `docker compose up --build trainer-prerace trainer-inrace` | [01_pipeline_collect_process_train.log](01_pipeline_collect_process_train.log), [01b_collector_processor_container_logs.log](01b_collector_processor_container_logs.log) | all five containers exit 0. Collector: raw v0.2 present, skipped. Processors: 3,435 pre-race rows / 187,139 in-race rows from 172 races. Trainers: prerace-v0.2 (with SHAP), inrace-logreg-v0.2 |
| 2. explain (SHAP) | `make explain` (`scripts/regenerate_explanations.sh`) | [02_explain_shap_2024.log](02_explain_shap_2024.log) | 34 of 54 race×model packs rebuilt with SHAP and verified against the published probabilities to 1e-6 (condlogit 15/18, LightGBM 18/18, EBM 1/18); the others were refused by the check and keep their version-2 packs, summarised from their top inputs. Table below |
| 3. reproduction + pre-race SHAP | comparison script | [03_prerace_reproduction_and_shap.log](03_prerace_reproduction_and_shap.log) | the re-trained pre-race models reproduce the published `prerace-v0.2` predictions on all 3,435 rows (max difference 1.1e-11); reference + SHAP rebuilds every win probability (max error 3.3e-16) |
| 4. tests | pytest in every container, `npm run build` | [04_tests.log](04_tests.log) | collector 75, processor 63, trainer 328 of 329, api 43 passed; frontend builds. The one failure (`test_the_field_move_splits_into_three_named_pieces[ebm]`) also fails on `main` without these changes: it compares a float to exactly 0.0 and gets 1.4e-17 |
| 5. app + agent | uvicorn + Vite, real DeepSeek key | [05_api_server.log](05_api_server.log), [06_agent_shap_answers.log](06_agent_shap_answers.log) | real DeepSeek calls: every "why" answer calls `get_driver_explanation` (in-race) or reads the pre-race SHAP, and quotes its factors; asked about lap 60 during a lap-9 replay it declines |
| 6. browser | Playwright | [07_browser_check.log](07_browser_check.log), [screenshots/](screenshots/) | Settings default "Not familiar"; model chips read Simple / More complex / Complex, and Conditional logit / LightGBM / EBM when familiar; Why panel shows plain SHAP sentences and factor bars; commentary shows the model's SHAP view; pre-race "Why these favourites"; no console errors |

## What the SHAP layer produces

In-race, as the Why panel showed it (2024 Mexico City, Simple model, lap 9, from
[07_browser_check.log](07_browser_check.log)):

```
Sainz's chance of winning rose from 26.5% to 30.9% (+4.4 pts).
Mostly because of the other cars: Verstappen's chances dropped and Norris's chances dropped.
On Sainz's side, pushing it up: track position and gaps (+14.6 pts); pulling it down: tyres and pit stops (−19.2 pts), ...
Sainz is P1, on 9-lap-old medium tyres.
```

Pre-race (2024 Mexico City, Simple model):

```
The model gives Verstappen a 30.9% chance of winning, against 0.1% for an average entry.
Pushing it up: qualifying position (+15.0 pts), starting grid slot (+8.1 pts).
```

How it is computed and what is exact: `docs/INTERPRETABILITY_DESIGN.md`, section 8.

## Replay explanation packs rebuilt

| model | races written with SHAP | refused by the reproduction check | probabilities reproduced to 1e-6 |
|---|---|---|---|
| condlogit | 15 | 3 (R06, R09, R12) | 16,392 |
| lightgbm | 18 | 0 | 19,732 |
| ebm | 1 | 17 (R01, R02, R03, R04, R05, R06, R07, R09, R10, R11, R12, R13, R14, R16, R17, R20, R24) | 1,058 |

Why some were refused: `docs/INTERPRETABILITY_DESIGN.md` section 8.
