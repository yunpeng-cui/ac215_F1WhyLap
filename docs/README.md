# docs/

Start with the [README](../README.md). This folder holds the detail behind it, in four folders.

| Folder | What is in it |
|---|---|
| [guides/](#guides-run-deploy-test-operate) | how to run, deploy, test and operate the system |
| [design/](#design-how-it-is-built-and-why) | how it is built and why |
| [modeling/](#modeling-experiments-and-results) | model experiments and their results |
| [evidence/](evidence/README.md) | logs and screenshots of the running system, one folder per milestone and topic |

## guides: run, deploy, test, operate

| Doc | Covers |
|---|---|
| [SETUP.md](guides/SETUP.md) | tools, the GCP project, bucket, service account key, common problems |
| [deployment.md](guides/deployment.md) | Cloud Run, deploy on merge (GitHub Actions and Cloud Build), switching platforms |
| [kubernetes.md](guides/kubernetes.md) | the GKE cluster, its fixed HTTPS address, scaling by hand, limits |
| [TESTING.md](guides/TESTING.md) | every suite, the 70% coverage floor, what CI does, modules without tests |
| [monitoring.md](guides/monitoring.md) | what is logged, metrics, alerts, the dashboard |
| [data-versioning.md](guides/data-versioning.md) | DVC, version rules, lineage between containers |
| [training.md](guides/training.md) | training and release guide |
| [ml-workflow.md](guides/ml-workflow.md) | the production ML workflow on one page: what runs, what starts it, every metric and threshold before a model is deployed |
| [REPLAY_BACKFILL.md](guides/REPLAY_BACKFILL.md) | adding races to Race Replay |
| [LIVE_AUTOMATION.md](guides/LIVE_AUTOMATION.md) | race days without a person: the planner, timers, the live runner |
| [LIVE_RUNBOOK.md](guides/LIVE_RUNBOOK.md) | following a session by hand from a laptop |
| [demo.md](guides/demo.md) | the demo flow through the app |

The one-time cloud setup steps sit next to the code they configure: [deploy/README.md](../deploy/README.md)
(weekly retrain), [deploy/K8S_CD_SETUP.md](../deploy/K8S_CD_SETUP.md) (deploy workflow and GKE address),
[deploy/LIVE_AUTOMATION_SETUP.md](../deploy/LIVE_AUTOMATION_SETUP.md), [deploy/LIVE_CLOUD.md](../deploy/LIVE_CLOUD.md).
What each script does: [scripts/README.md](../scripts/README.md).

## design: how it is built and why

| Doc | Covers |
|---|---|
| [APPLICATION_DESIGN.md](design/APPLICATION_DESIGN.md) | screens, user flows, architecture, data flow, API contract, code organization |
| [frontend-data-contract.md](design/frontend-data-contract.md) | every endpoint and response shape the frontend relies on |
| [INTERPRETABILITY_DESIGN.md](design/INTERPRETABILITY_DESIGN.md) | how each probability is explained (SHAP, plain sentences) |
| [LIVE_AND_REPLAY_DESIGN.md](design/LIVE_AND_REPLAY_DESIGN.md) | live ingest and the replay time axis |
| [AUTO_RETRAIN.md](design/AUTO_RETRAIN.md) | the design record of the retrain loop: why the trigger, the settle check and the gate are what they are |
| [DECISIONS.md](design/DECISIONS.md) | architecture decision records (ADR-001 onwards) |

## modeling: experiments and results

| Doc | Covers |
|---|---|
| [EXPERIMENTS.md](modeling/EXPERIMENTS.md) | the full in-race experiment notebook |
| [MS3_LIVE_EXPERIMENT_RECORD.md](modeling/MS3_LIVE_EXPERIMENT_RECORD.md) | in-race model selection: protocol, sweeps, final comparison |
| [INRACE_EXPERIMENTS_AND_SEQUENCE_RESEARCH.md](modeling/INRACE_EXPERIMENTS_AND_SEQUENCE_RESEARCH.md) | in-race experiments and the sequence model research |
| [prerace-expanding.md](modeling/prerace-expanding.md) | the served pre-race models (`prerace-v0.5`) |
| [model-report.md](modeling/model-report.md) | pre-race model comparison |
| [prerace-rf-experiment.md](modeling/prerace-rf-experiment.md) | the Random Forest pre-race experiment |

Research code that is not part of the served pipeline has its own notes in [research/](../research/).
