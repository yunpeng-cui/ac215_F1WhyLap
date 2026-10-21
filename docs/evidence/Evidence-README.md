# Reproduction and serving evidence

This directory organizes the recorded verification into three components: original model reproduction, pre-race reproduction after DVC input migration, and DVC/GCS artifact serving through the API. Each component establishes a different part of the pipeline.

Start with the overview below, then follow the execution indexes to the individual logs, exit records, validation reports, and comparison summaries. Raw execution records remain separate from these explanations.

| Component | Main question | Primary records |
| --- | --- | --- |
| **1. Original A–F reproduction** | Can the frozen pre-race and in-race inputs regenerate the preserved model results? | [Original execution index](reproduction-20261020T040920Z/README.md) |
| **2. B′ → D′ → F′ DVC follow-up** | Does restoring the pre-race training input through DVC/GCS preserve the training results? | [Successful follow-up execution index](reproduction-20261020T204008Z/README.md) |
| **3. DVC → API verification** | Can versioned serving artifacts support prediction and evaluation responses? | [Pre-race evaluation response](original-test-evaluation-20261020_001648.json), [in-race evaluation response](inrace-test-evaluation-20261020_002004.json), and the separately indexed serving screenshots |

## 1. Original reproduction — A–F

**Execution ID:** `20261020T040920Z`  
**Recorded branch:** `MS2`

The original workflow validates frozen inputs, builds the trainer environments, trains both model stages, and compares regenerated outputs with the preserved references.

| Checkpoint | Work performed | Evidence purpose |
| --- | --- | --- |
| **A — Environment baseline** | Recorded branch/commit, working-tree state, tools, Docker availability, and resources. | Identifies the tested execution context. |
| **B — Frozen inputs** | Validated the original Git-tracked cleaned pre-race input and retrieved generation-pinned in-race processed inputs from GCS. | Establishes input identity, structure, labels, counts, and splits. |
| **C — Docker builds** | Built separate dependency-locked pre-race and in-race images. | Establishes successful construction of the training environments. |
| **D — Pre-race training** | Trained Original and Expanded pre-race variants and saved isolated outputs. | Establishes successful pre-race training and output generation. |
| **E — In-race training** | Trained win and podium models with 124 training races and 46 held-out test races. | Establishes successful in-race training with the expected split. |
| **F — Reference comparison** | Compared both stages against preserved references using keyed structural and numerical checks. | Establishes agreement within the declared tolerances. |

The successful original comparison reports PASS for pre-race Original/Expanded and in-race Win/Podium. Predictions use `rtol=1e-5, atol=1e-6`; metrics use `rtol=0, atol=1e-6`. Counts, identifiers, and split membership must match exactly. Parquet byte identity is reported separately and is not required for numerical equivalence. The in-race reference runtime was unrecorded, so runtime identity was not established.

**Records:** the [original execution README](reproduction-20261020T040920Z/README.md) links the individual checkpoint files. B's successful rerun is attempt 5; C–F records are grouped by checkpoint. Some statuses are embedded in terminal logs rather than separate `.exit` files.

## 2. Pre-race DVC migration — B′ → D′ → F′

**Successful execution ID:** `20261020T204008Z`  
**Recorded branch:** `MS2`

After the cleaned pre-race training input was published through the existing DVC/GCS remote, the affected pre-race steps were repeated. The prime symbol identifies those repeated steps; it does not rename the original B, D, or F executions.

| Checkpoint | Work performed | Evidence purpose |
| --- | --- | --- |
| **B′ — Restore and validate** | Restored the pre-race input through its DVC pointer into an isolated workspace with an initially empty cache; checked size, SHA-256, structure, and splits. | Establishes restoration of the expected training input without falling back to the original Git copy. |
| **D′ — Train from restored input** | Ran the established pre-race trainer with the exact B′-restored input, mounted read-only, using the existing image. | Establishes successful Original/Expanded training from the restored file. |
| **F′ — Compare pre-race results** | Compared D′ predictions and metrics with the preserved pre-race references. | Establishes that the migrated input route preserved the evaluated pre-race results. |

The restored file is 114,541 bytes, with SHA-256:

```text
2790318d7a71482752bf50c56d3b9bd9b78c759b9dd6c673c4603ef9b0974bba
```

F′ reports PASS for 3,435 rows across 172 races. Original and Expanded maximum absolute prediction differences are approximately `8.88e-15` and `1.01e-11`, with no prediction or metric values outside tolerance.

**Records:** the [successful follow-up README](reproduction-20261020T204008Z/README.md) links B′ restoration/validation, the successful D′ training attempt, and F′ comparison records. The earlier [execution 20261020T202038Z](reproduction-20261020T202038Z/README.md) remains a separate historical attempt, not the successful follow-up.

C's existing pre-race image was reused. E's in-race workflow was unaffected. Consequently, this follow-up contains no C′ or E′. Original B and F remain relevant to in-race input validation and reference comparison; F′ covers pre-race only.

## 3. Serving verification — DVC → API

This component concerns **serving prediction artifacts**, rather than the cleaned training input in component 2. Its purpose is to document restoration of saved prediction tables and successful requests to the API that exposes them to application clients.

The serving-artifact pointers are:

- [Pre-race predictions](../../data/artifacts/prerace-v02/features_and_predictions.parquet.dvc)
- [In-race predictions](../../data/artifacts/inrace-logreg-v0.2/predictions.parquet.dvc)

The reviewed historical screenshots show these checks:

| Check | Visible evidence | Claim supported |
| --- | --- | --- |
| **Serving-artifact restoration** | Historical `dvc pull` output reports two prediction files fetched and added. The original captures also contain authentication material and are excluded from the shareable screenshot package. | Historical restoration was observed; a clean restoration capture/log is not included in that package. |
| **Race catalog** | `/api/races` returns 172 races and capabilities for the selected race. | The catalog endpoint responds with the recorded race information. |
| **Pre-race predictions** | The Expanded model endpoint returns model metadata and driver predictions for race `2025_01`. | The tested pre-race prediction endpoint responds successfully. |
| **In-race snapshot and history** | Lap-10 predictions and Norris probability history through lap 10 are returned. | The tested replay-data endpoints respond successfully. |
| **Evaluation** | Pre-race and in-race endpoints return metrics, counts, and protocol information. | The tested evaluation endpoints expose the recorded evaluation results. |
| **Forwarded ports** | Ports 8000 and 8080 are listed in Codespace. | The ports are forwarded; this alone does not establish frontend functionality. |
| **GCS metadata inspection** | Metadata excerpts show version, features, categorical fields, and labels. | Supplementary lineage context from direct GCS reads, not DVC restoration. |

**Existing saved responses:** [pre-race evaluation JSON](original-test-evaluation-20261020_001648.json) and [in-race evaluation JSON](inrace-test-evaluation-20261020_002004.json). These files are response records; accompanying request commands, runtime identities, and exit statuses should be taken from linked execution evidence where available, rather than assumed from the JSON alone.

**Branch context:** the October 19 API/port screenshots show `main`; the GCS metadata screenshots show `MS2`. They must retain those identities and must not be presented as a fresh-clone verification of the current MS2 revision.

**Frontend boundary:** the selected screenshots do not show a frontend page rendering predictions or a successful frontend-to-API browser session. This component is therefore labeled DVC → API, rather than completed frontend integration. It also does not establish promotion of the later D′ outputs into serving directories or successful live AI-agent calls.

## Screenshot organization

The screenshots are organized into **two collections**, while the logs and explanation above retain the three evidence components:

| Screenshot collection | Contents | Related evidence components |
| --- | --- | --- |
| **A–F WITH PRIME** | Original A–F screenshots together with the B′, D′, and F′ redo screenshots. | Components 1 and 2 |
| **DVC → Front End** | Serving-artifact, API-response, runtime, and GCS metadata screenshots. | Component 3 |

Keep the existing screenshot folder names and locations. This table describes the collections; it does not require renaming or moving them. Link the individual images from the relevant execution index using their actual repository paths. Exclude duplicate/AppleDouble metadata entries and authentication captures containing verification codes. Preserve original image contents.

The collection title **DVC → Front End** describes the intended application path. The reviewed images establish API responses and supporting setup; the title alone does not establish frontend rendering or a successful browser-to-API session.

A screenshot showing `run-prerace.sh` belongs to original D. A screenshot showing `run-prerace-dprime.sh` belongs to D′. Original F covers both stages; F′ covers only the pre-race follow-up.

## Reading and interpreting the records

Read component 1 first for the complete frozen-data reproduction, component 2 for the changed pre-race input route, and component 3 for serving behavior.

Terminal logs record commands and output; exit records capture statuses; JSON reports carry validation/comparison details; screenshots provide readable excerpts. Wrapper scripts are optional execution/logging conveniences, not a requirement for proof. Input identities, actual commands, outputs, checks, and process/container statuses establish the evidence; wrapper statuses are supplementary.

Generated inputs, fitted models, and full training outputs belong under `data/reproduction-runs/`, outside this documentation directory. A saved record of a successful historical run does not by itself establish that all required files are committed/pushed or that a new environment can reproduce the full application.
