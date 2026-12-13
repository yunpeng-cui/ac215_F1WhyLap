# MS3 evidence: SHAP explainability and a full pipeline run

Run on 2026-11-10 by Kyle Wang on a MacBook, from `main` at `05cb637`
plus the changes in this branch (`kyle/shap-explain`). Everything ran locally; nothing was
written to shared bucket versions (raw `v0.2` was copied *from* the bucket into the local Docker
volume so the collector could skip the download, which F1's timing server now blocks).

| step | command | log | result |
|---|---|---|---|
| 1. collect → process → train | `docker compose up --build trainer-prerace trainer-inrace` | [01_pipeline_collect_process_train.log](01_pipeline_collect_process_train.log), [01b_collector_processor_container_logs.log](01b_collector_processor_container_logs.log) | all five containers exit 0. Collector: raw v0.2 present, skipped. Processors: 3,435 pre-race rows / 187,139 in-race rows from 172 races. Trainers: prerace-v0.2 (with SHAP), inrace-logreg-v0.2 |
| 2. explain (SHAP) | `make explain` (`scripts/regenerate_explanations.sh`) | [02_explain_shap_2024.log](02_explain_shap_2024.log) | 34 of 54 race×model packs rebuilt with SHAP and verified against the published probabilities to 1e-6 (condlogit 15/18, LightGBM 18/18, EBM 1/18); the others were refused by the check and keep their version-2 packs, summarised from their top inputs. Table below |
| 2b. explain the six races that had no packs | `ROUNDS="08 15 18 21 22 23" MODELS=lightgbm bash scripts/regenerate_explanations.sh` | [12_explain_lightgbm_missing_rounds.log](12_explain_lightgbm_missing_rounds.log), [13_monaco_browser_check.log](13_monaco_browser_check.log), [14_agent_monaco.log](14_agent_monaco.log) | all six verified (6,846 probabilities reproduced to 1e-6); every 2024 replay race now has a Why panel. The page and the agent use LightGBM's explanation there when the selected model has none, and say so. Conditional logit and EBM tried on the same six ([15_explain_condlogit_ebm_missing_rounds.log](15_explain_condlogit_ebm_missing_rounds.log)): condlogit reproduces R18 only, EBM R22 only; those two packs are added too, the other ten are refused (222-753 mismatches per race) |
| 3. reproduction + pre-race SHAP | comparison script | [03_prerace_reproduction_and_shap.log](03_prerace_reproduction_and_shap.log) | the re-trained pre-race models reproduce the published `prerace-v0.2` predictions on all 3,435 rows (max difference 1.1e-11); reference + SHAP rebuilds every win probability (max error 3.3e-16) |
| 4. tests | pytest in every container, `npm run build` | [04_tests.log](04_tests.log) | collector 75, processor 63, trainer 328 of 329, api 43 passed; frontend builds. The one failure (`test_the_field_move_splits_into_three_named_pieces[ebm]`) also fails on `main` without these changes: it compares a float to exactly 0.0 and gets 1.4e-17 |
| 5. app + agent | uvicorn + Vite, real DeepSeek key | [05_api_server.log](05_api_server.log), [06_agent_shap_answers.log](06_agent_shap_answers.log) | real DeepSeek calls: every "why" answer calls `get_driver_explanation` (in-race) or reads the pre-race SHAP, and quotes its factors; asked about lap 60 during a lap-9 replay it declines |
| 5b. agent wording | real DeepSeek, in-race and Agent-page questions | [11_agent_direct_wording.log](11_agent_direct_wording.log) | numbers stated directly ("Sainz has a 30.9% chance to win"), models compared as labels ("Simple: 30.9%"); no "the model thinks / predicts" in any answer. Answers that still use it are rewritten once (tested) |
| 6. browser | Playwright | [07_browser_check.log](07_browser_check.log), [08_concise_wording_check.log](08_concise_wording_check.log), [screenshots/](screenshots/) | Settings default "Not familiar"; model chips read Simple / More complex / Complex, and Conditional logit / LightGBM / EBM when familiar; Why panel shows plain SHAP sentences and factor bars; commentary is one line per lap (biggest change only); pre-race "Why these favourites"; no console errors |

## What the SHAP layer produces

In-race, as the Why panel shows it after the wording pass (2024 Mexico City, Simple model, lap 12,
from [08_concise_wording_check.log](08_concise_wording_check.log)):

```
Sainz: 43.3% → 41.8% chance to win (−1.5 pts).
Main reason: Verstappen's and Leclerc's chances rose.
Held back by tyres & pit stops (−1.3 pts) and weather (−0.3 pts); helped by recent pace (+5.0 pts).
Now: P1, 1.2s ahead, on 12-lap-old medium tyres.
Biggest rival: Leclerc (29.6%). Sainz is stronger on position & gaps; Leclerc on tyres & pit stops.
```

Commentary, one line per lap (the agent's lines are briefed with the lap's biggest change and the
first two SHAP lines):

```
L9   SAI is up to P1 ahead of VER, whose win chance dropped 13.7 points to 18.2%.
L10  Sainz's win chance jumped from 31% to 53% on lap 10 as Norris and Verstappen slipped back.
```

Pre-race (2024 Mexico City, Simple model):

```
Verstappen: 30.9% chance to win. Helped by qualifying position (+15.0 pts) and grid slot (+8.1 pts).
```

How it is computed and what is exact: `docs/design/INTERPRETABILITY_DESIGN.md`, section 8.

## Replay explanation packs rebuilt

| model | races written with SHAP | refused by the reproduction check | probabilities reproduced to 1e-6 |
|---|---|---|---|
| condlogit | 15 | 3 (R06, R09, R12) | 16,392 |
| lightgbm | 18 | 0 | 19,732 |
| ebm | 1 | 17 (R01, R02, R03, R04, R05, R06, R07, R09, R10, R11, R12, R13, R14, R16, R17, R20, R24) | 1,058 |

Why some were refused: `docs/design/INTERPRETABILITY_DESIGN.md` section 8.
