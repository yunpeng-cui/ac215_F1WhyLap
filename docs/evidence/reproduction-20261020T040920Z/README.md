 rozen-input training reproduction

## Run identity

Central index: [MS2 evidence index](../../../README.md#ms2-evidence-index).

- **Run ID:** `20261020T040920Z`
- **Run started (UTC):** `2026-10-20T04:09:20Z` (baseline capture)
- **Branch:** `MS2`
- **Starting commit:** `bcc11c7f09881b6da695efd2b059d746e005388e`
- **Current checkpoint:** A–F passed. G has not been run.

This run is intended to train from **frozen processed inputs**. It does not demonstrate fresh data collection, raw-data preprocessing, or working frontend/API integration.

## Working-tree changes for this run

The following run-specific files have been created or generated:

- `reproduction/validate_training_data.py` — retrieves the three approved in-race GCS objects by exact object generation, validates both workflows' training inputs, and writes provenance, missing-value, and split reports.
- `reproduction/tests/test_generation_pinned_download.py` — offline regression test proving object selection, metadata reload precondition, and download precondition use each object's own generation.
- `reproduction/prerace/pyproject.toml` and `reproduction/prerace/uv.lock` — isolated pre-race dependency specification and full lock for checkpoint C.
- `reproduction/inrace/pyproject.toml` and `reproduction/inrace/uv.lock` — isolated in-race dependency specification and full lock for checkpoint C.
- `reproduction/docker/Dockerfile.prerace` and `reproduction/docker/Dockerfile.inrace` — separate trainer images.
- `reproduction/build-images.sh` — build-only checkpoint C command with combined and per-stage modes and timestamped logs.
- `reproduction/run-prerace.sh` — checkpoint D execution wrapper; streams trainer output and records run metadata, exit status, container status, and output paths.
- `reproduction/run-inrace.sh` — checkpoint E execution wrapper; verifies the frozen-input hashes and expected train/test race counts.
- `reproduction/compare_results.py` — checkpoint F comparison engine for D/E outputs against preserved references.
- `reproduction/tests/test_compare_results.py` — offline checkpoint F regression tests for indexed-key alignment, non-key missingness, key validation, and structured failure reports.
- `reproduction/run-comparison.sh` — checkpoint F terminal wrapper; streams output to `.txt` and preserves the comparison exit status.
- `docs/evidence/reproduction-20261020T040920Z/README.md` — this run index.
- Attempt 1 failure evidence: `docs/evidence/reproduction-20261020T040920Z/input-provenance.json` and `checkpoint-B-20261020T055947Z.txt`.
- Attempt 3 failure evidence: `docs/evidence/reproduction-20261020T040920Z/attempt-03/`; no object metadata was retrieved and no input was downloaded.
- Attempt 4 failure evidence: `docs/evidence/reproduction-20261020T040920Z/attempt-04/`; a zero-byte partial file is preserved.

Checkpoint B inputs and reports are uncommitted files. Attempt 2 inputs are under:

- `data/reproduction-runs/20261020T040920Z/inputs/`
- `docs/evidence/reproduction-20261020T040920Z/`

Attempts 3 and 4 have their own input and evidence folders. Attempt 5 used separate `attempt-05/inputs/` and evidence paths, leaving all earlier evidence untouched.
No reference artifact, DVC pointer, dashboard file, app configuration/container, or existing evidence is an output destination. Nothing has been staged, committed, or pushed.

## Exact B command and prerequisites

For the next B rerun, use the attempt 5 command below in the VS Code integrated terminal from `/workspaces/ac215_F1WhyLap`. It keeps the run ID and uses attempt 2's exact GCS generations:

- Host `python3` with Pandas and PyArrow for local Parquet validation.
- `$HOME/.local/share/whylap-tools/dvc/bin/python` with `google-cloud-storage` and `google-auth` for ADC-backed GCS access only.
- Existing Application Default Credentials; no credential content is displayed.

The validator checks for its required packages before remote access. It does not install or modify Python environments. Attempt 5 refuses to overwrite any attempt-5 inputs, partial downloads, or reports. On a download failure it preserves any `.partial` file and provenance state.

```bash
(
  set -uo pipefail
  cd /workspaces/ac215_F1WhyLap || exit 1
  RUN_ID=20261020T040920Z
  EVIDENCE_DIR="docs/evidence/reproduction-${RUN_ID}/attempt-05"
  LOG="${EVIDENCE_DIR}/checkpoint-B-attempt-05-$(date -u +%Y%m%dT%H%M%SZ).txt"
  mkdir -p "$EVIDENCE_DIR"
  if [[ -e "$LOG" ]]; then
    printf 'Refusing to overwrite existing log: %s\n' "$LOG"
    exit 1
  fi
  python3 reproduction/validate_training_data.py \
    --project-root "$PWD" \
    --run-id "$RUN_ID" \
    --attempt 5 \
    --source-provenance "docs/evidence/reproduction-${RUN_ID}/attempt-02/input-provenance.json" \
    --dvc-python "$HOME/.local/share/whylap-tools/dvc/bin/python" \
    2>&1 | tee "$LOG"
  stage_status=${PIPESTATUS[0]}
  printf '\ncheckpoint_B_attempt_05_exit_code=%s\n' "$stage_status" | tee -a "$LOG"
  exit "$stage_status"
)
```

The subshell keeps shell options/local variables isolated from the terminal. The recorded exit code is from the validator (not `tee`). The stage reads only `processed/v0.2/inrace.parquet`, `_meta_inrace.json`, and `race_quality.parquet` from `gs://ac215-f1whylap-data`; it writes no GCS objects and does not access raw data. Attempt 5 downloads about 6.5 MiB to its own `attempt-05/inputs/`, leaving attempts 2–4 unchanged.

Attempt 5 reads generation IDs from attempt 2's successful provenance and requests those exact GCS object generations. If a generation is unavailable, the command stops with an error; it does not fall back to a newer object. Each download binds the generation precondition to that same object, checks expected object sizes, and uses the Cloud Storage client's automatic integrity check. Validation reports are written inside attempt 5, so the successful attempt-2 reports at the run root remain untouched.

The offline regression test was run with `python3 -m unittest reproduction.tests.test_generation_pinned_download` and passed (1 test). It uses distinct generation values for `inrace.parquet` and `race_quality.parquet`, and verifies that each generation is used for the selected Blob, `reload(if_generation_match=...)`, and `download_to_file(if_generation_match=...)`. It makes no GCS requests.

### Attempt 1 failure and preserved evidence

Attempt 1 exited with status `1` before any object metadata was recorded or input downloaded. It failed because the ADC-backed `google.cloud.storage.Client()` call was made without explicitly supplying the credentials/project returned by `google.auth.default()`; this environment did not provide a default project to the implicit client constructor. Evidence is preserved in [attempt 1 terminal log](./checkpoint-B-20261020T055947Z.txt) and [attempt 1 provenance](./input-provenance.json). The input directory remained empty.

A follow-up, read-only metadata diagnostic explicitly passed the ADC result to the client and successfully listed all three approved objects:

| GCS object | Size | Generation | MD5/CRC32C |
|---|---:|---:|---|
| `processed/v0.2/inrace.parquet` | 6,819,063 bytes | `1791843299594119` | available |
| `processed/v0.2/_meta_inrace.json` | 928 bytes | `1791843299128707` | available |
| `processed/v0.2/race_quality.parquet` | 19,277 bytes | `1791843299074933` | available |

These are read-only metadata observations; no object contents were downloaded in the diagnostic. Attempt 2 subsequently downloaded the objects using this explicit ADC client construction. Attempt 3 failed before its worker began because the worker dispatcher supplied two parameters where three were required; no GCS requests occurred. Attempt 4 successfully read pinned metadata but failed on its first download: the implementation reused a `Blob` object, applying `inrace.parquet`'s generation precondition while requesting `race_quality.parquet`, which produced HTTP 412. The zero-byte `inrace.parquet.partial` and all attempt-4 evidence are preserved. The download now uses `download_pinned_generation`, which constructs a Blob for the current object's generation, reloads with that same generation precondition, verifies the returned generation, and downloads with the same precondition. The offline regression test covers separate generations to prevent cross-object reuse. Attempt 5 uses separate input and report paths, under the same run ID, pinned to attempt 2's generations.

The attempt number is evidence organization only; the run remains `20261020T040920Z`. Attempt 5 will re-download the exact versions used in successful attempt 2, without overwriting prior inputs, reports, or logs.

## Input and validation results

### Checkpoint A — environment/revision baseline

**Status: Recorded.** The baseline capture records the environment, branch, and revision; it has no separate exit record.

- Saved initial baseline: [baseline.txt](./baseline.txt)
- Additional terminal baseline capture: [checkpoint-A-20261020T045134Z.txt](../checkpoint-A-20261020T045134Z.txt)
- Screenshot: pending upload.

### Checkpoint B — frozen-input provenance and validation

**Status: Passed on attempts 2 and 5** (validator exit `0` on both). Attempt 1 failed before object metadata was recorded, attempt 3 failed in the local dispatcher, and attempt 4 failed on an incorrect GCS generation precondition. All failure evidence is retained. Attempt 5 used attempt 2's recorded generations.

Evidence files:

- Attempt 1 failure log: [checkpoint-B-20261020T055947Z.txt](./checkpoint-B-20261020T055947Z.txt)
- Attempt 1 failure provenance: [input-provenance.json](./input-provenance.json)
- Attempt 3 failure log: [checkpoint-B-attempt-03-20261020T062228Z.txt](./attempt-03/checkpoint-B-attempt-03-20261020T062228Z.txt)
- Attempt 3 failure provenance: [input-provenance.json](./attempt-03/input-provenance.json)
- Attempt 4 failure log: [checkpoint-B-attempt-04-20261020T062855Z.txt](./attempt-04/checkpoint-B-attempt-04-20261020T062855Z.txt)
- Attempt 4 failure provenance: [input-provenance.json](./attempt-04/input-provenance.json)
- Attempt 4 zero-byte partial input is preserved at `data/reproduction-runs/20261020T040920Z/attempt-04/inputs/inrace.parquet.partial`.
- Attempt 2 GCS provenance, generations, sizes, and hashes: [attempt-02/input-provenance.json](./attempt-02/input-provenance.json)
- [pre-race-validation.json](./pre-race-validation.json) — tracked source identity, source commit, schema, keys, labels, row/race counts, and split counts.
- [in-race-validation.json](./in-race-validation.json) — metadata/schema/label/key checks, race counts, exclusions, and split counts.
- [split-membership.json](./split-membership.json) — exact race membership and split boundaries.
- [missing-values.json](./missing-values.json) — missing-feature summaries and trainer handling.
- Successful attempt 2 terminal log and exit code: [checkpoint-B-attempt-02-20261020T060237Z.txt](./attempt-02/checkpoint-B-attempt-02-20261020T060237Z.txt)
- Screenshot: pending upload.
- Attempt 5 successful log: [checkpoint-B-attempt-05-20261020T064009Z.txt](./attempt-05/checkpoint-B-attempt-05-20261020T064009Z.txt)
- Attempt 5 screenshot: pending upload.

Attempt 2 provenance and its command log are under `attempt-02/`; the validation reports are at the run root. Attempt 5 has its own provenance, reports, and command log under `attempt-05/`. Files have not been moved.

#### Verified B summary

- Pre-race input: `prerace-v02-With dashboard/prerace_v02_clean.parquet`, 114,541 bytes, SHA-256 `2790318d7a71482752bf50c56d3b9bd9b78c759b9dd6c673c4603ef9b0974bba`, source commit `01d8d8c4e412562ad46412e7465f3510d10cfc5e`. It has 3,435 rows / 172 races; train 2,038 / 102, validation 439 / 22, test 958 / 48. Race-driver keys are unique and training target classes are usable.
- In-race `inrace.parquet`: 6,819,063 bytes, generation `1791843299594119`, SHA-256 `42c36c9940deae9f59574894ea8fda79d51c7c9bf2ad443956172e9f4f749729`.
- In-race `_meta_inrace.json`: 928 bytes, generation `1791843299128707`, SHA-256 `c8595974ad91be2922fa6f809388f02b49dc3f7111fc5a25877ff13df2102174`.
- In-race `race_quality.parquet`: 19,277 bytes, generation `1791843299074933`, SHA-256 `c916826b846ff49d0136eb6ef124d3bf2ff19bae872dd34f64fd359378bdfc85`.
- In-race validation passed: 187,139 rows / 170 retained races / 10,255 lap snapshots; unique race-driver-lap keys; chronological train 136,033 / 124 races and test 51,106 / 46 races; 172 unique quality records; excluded 2021 round 12 and 2025 round 6 for their recorded reasons, absent from the input.
- The GCS warning noted end-user ADC credentials without a quota project. Metadata retrieval and generation-pinned downloads succeeded; the warning is retained in the terminal log as a limitation for future quota/API use.

### Checkpoint C — isolated Docker image builds

**Purpose:** Build one self-contained image for each training stage, using frozen inputs mounted only at runtime. The images do not use the production app Dockerfiles, app containers, reference model artifacts, or DVC pointers. The build command has no screenshot pauses; `all` builds pre-race then in-race, stopping on the first failure. `prerace` and `inrace` remain available for stage-level debugging.

**Status: Passed for both image builds.** Both recorded builds returned `0`, tagged the expected images, and completed local image unpacking. The feature tests are deferred and are not required for the pre-race training image.

The proposed environments are:

| Stage | Python/base | Locked dependencies | Reference-runtime comparison |
|---|---|---|---|
| Pre-race | `python:3.12.0-slim-bookworm` | `scikit-learn==1.5.2`, `pandas==2.3.3`, `numpy==2.5.3`, `scipy==1.18.1`, `joblib==1.4.2`, `pyarrow==26.0.0`; full transitive lock in `reproduction/prerace/uv.lock` | Matches the recorded Python/scientific runtime versions. `pyarrow` is pinned for Parquet input/output. Debian slim differs from the reference host OS, which was not recorded. |
| In-race | `python:3.12.0-slim-bookworm` | `scikit-learn==1.9.1`, `pandas==3.0.6`, `numpy==2.5.3`, `scipy==1.18.1` (transitive), `joblib==1.6.0`, `fsspec==2026.9.0`, `pyarrow==26.0.0`; full transitive lock in `reproduction/inrace/uv.lock` | Reference runtime versions were not recorded. This uses a separately pinned Python 3.12 stack based on the current model-trainer lock's package choices; it is not claimed to match the in-race reference runtime. |

Both images use the exact Python 3.12.0 patch tag and pinned `uv` 0.13.1. Image names are `whylap-repro-prerace:20261020T040920Z` and `whylap-repro-inrace:20261020T040920Z`; these do not overlap with production image names. Each build uses narrow BuildKit named contexts for its training script and lock project rather than the full repository.

Run from the repository root in the visible Bash terminal:

```bash
bash reproduction/build-images.sh all
```

For debugging a single stage, execute either command independently:

```bash
bash reproduction/build-images.sh prerace
```

```bash
bash reproduction/build-images.sh inrace
```

Each build writes complete, timestamped output to `docs/evidence/reproduction-20261020T040920Z/checkpoint-C/checkpoint-C-<stage>-build-<UTC timestamp>.txt`. The final log line records the actual `docker buildx build` exit code captured before `tee`; a failed stage returns that same code. Existing same-name logs are never overwritten. `all` does not pause for screenshots.

Recorded successful builds:

- [Pre-race image build; exit code 0](./checkpoint-C/checkpoint-C-prerace-build-20261020T144035Z.txt) — tagged `whylap-repro-prerace:20261020T040920Z`; BuildKit records local image unpacking.
- [In-race image build; exit code 0](./checkpoint-C/checkpoint-C-inrace-build-20261020T144308Z.txt) — tagged `whylap-repro-inrace:20261020T040920Z`; BuildKit records local image unpacking.

The feature tests are deferred and are not included in the training image. No rebuild is needed for checkpoint D; use the existing successful pre-race image above. Building did not start containers or execute either training entrypoint.

Screenshots: pending upload. The two build logs record their successful results and image tags.

### Checkpoint D — pre-race training

**Purpose:** Read the validated `prerace_v02_clean.parquet` without modifying it, engineer the established race-history features, and fit the existing Original and Expanded position/event models using the successful pre-race image. Outputs go to a unique directory under `data/reproduction-runs/20261020T040920Z/checkpoint-D/`, not to reference artifacts.

**Status: Passed.** The feature tests were deferred. The existing image was used without a rebuild. The trainer read the parquet input read-only and wrote only to the timestamped reproduction output directory.

```bash
bash reproduction/run-prerace.sh
```

The wrapper uses the previously built image by immutable image ID, mounts the parquet read-only, requests unbuffered Python output, and retains the stopped Docker container for status inspection. It streams the trainer's normal stdout/stderr to the terminal and to a unique log in `docs/evidence/reproduction-20261020T040920Z/checkpoint-D/`. The adjacent `.exit` file contains the actual `docker run` exit code; that code is also returned by the wrapper. The log records the input SHA-256, image tag and ID, exact training command, UTC start/end times, container status and exit code, and files generated in the isolated output directory. The existing trainer prints its final report after fitting; there may be no output during model fitting, which is expected. No algorithm, feature, split, or trainer logging changes were made.

Screenshot: pending upload. The training log and `.exit` file record the command inputs, outputs, and process/container statuses.

**Verified D results:**

- [Training log](./checkpoint-D/checkpoint-D-prerace-20261020T151551Z.txt) — input SHA-256 `2790318d7a71482752bf50c56d3b9bd9b78c759b9dd6c673c4603ef9b0974bba`; image ID `sha256:39dd8edc831879aaafc3f31f188f781a270b5cc6f6e7ef0c8889c37b6b7028c9`; trainer exit `0`; wrapper exit `0`; retained container exited with code `0`.
- [Exit-status record](./checkpoint-D/checkpoint-D-prerace-20261020T151551Z.exit): `0`.
- Output directory: `data/reproduction-runs/20261020T040920Z/checkpoint-D/prerace-output-20261020T151551Z/`. It contains six files: `dashboard-data.js`, `features_and_predictions.csv`, `features_and_predictions.parquet`, `historical_grid_rates.csv`, `metrics.json`, and `models.joblib`.
- Metrics report: Python `3.12.0`, scikit-learn `1.5.2`; the test split has 958 rows / 48 races. Original test MAE `3.1212`; Expanded test MAE `3.1475`. The full report and model checks are in the output `metrics.json`.

### Checkpoint E — in-race training

**Purpose:** Fit the existing win and podium models using the frozen attempt-05 in-race Parquet and metadata. The inputs are mounted read-only at the trainer's expected `/data/processed/v0.2/` path. The run sets `DATA_VERSION=v0.2` and `TEST_RACES=46`, then checks the written metrics report for 124 training races and 46 test races. Outputs go to a new timestamped directory under `data/reproduction-runs/20261020T040920Z/checkpoint-E/`, not to the reference artifact tree.

**Status: Passed.** The [E wrapper](../../../reproduction/run-inrace.sh) used the existing image by immutable ID and validated the frozen inputs against successful B evidence. It recorded inputs/hashes, parameters, command, UTC start/end times, complete unbuffered trainer output, actual Docker and race-count-verification statuses, retained container state, and output paths.

- [Training log](./checkpoint-E/checkpoint-E-inrace-20261020T152601Z.txt) — Docker run, race-count verification, checkpoint E, and wrapper exit codes are all `0`; retained container exited with code `0`.
- [Exit-status record](./checkpoint-E/checkpoint-E-inrace-20261020T152601Z.exit): Docker run `0`, race-count verification `0`, checkpoint E `0`, wrapper `0`.
- Image ID: `sha256:1e5c1d077decdbeaf3e0cd4aa4a8ddf97b19e72f200acd483b09183a74b55a8d`.
- Input hashes: `inrace.parquet` `42c36c9940deae9f59574894ea8fda79d51c7c9bf2ad443956172e9f4f749729`; `_meta_inrace.json` `c8595974ad91be2922fa6f809388f02b49dc3f7111fc5a25877ff13df2102174`.
- Output directory: `data/reproduction-runs/20261020T040920Z/checkpoint-E/run-20261020T152601Z/inrace-logreg-reproduction-20261020T152601Z/`. Both win and podium model outputs and metrics are recorded there. Training verified 124 train races and 46 test races.

The trainer's existing output reports 51,106 test rows, win Brier score `0.022508639425158843`, podium Brier score `0.05073086831168699`, and winner top-pick accuracy `0.7801009372746935`. The fit implementation and logging were not modified.

### Checkpoint F — reference comparison

**Purpose:** Compare the successful D pre-race Original/Expanded outputs and E in-race win/podium outputs against the preserved reference parquet and metrics. It checks required/actual schemas, rows, unique keys, race coverage, exact split membership, missing-value patterns, all requested prediction columns, shared numeric metrics, nonfinite predictions, and probability bounds. IDs/splits/counts must match exactly; prediction tolerance is `rtol=1e-5, atol=1e-6`; metric tolerance is absolute `1e-6` (`rtol=0`). It reports byte hashes separately; Parquet byte differences alone do not fail semantic equivalence.

**Status: Passed on the second attempt.** The first comparison attempt failed before producing semantic results because `compare_missing_patterns` aligned keys into the index, then tried to access `DriverId` as a data column. The [failed run log](./checkpoint-F/checkpoint-F-comparison-20261020T154231Z.log) and [structured diagnostic](./checkpoint-F/checkpoint-F-comparison-20261020T154231Z.json) are preserved (comparison and wrapper exit `1`; tee exit `0`). After the fix, the [successful run log](./checkpoint-F/checkpoint-F-comparison-20261020T154726Z.txt), [detailed JSON report](./checkpoint-F/checkpoint-F-comparison-20261020T154726Z.json), and [readable summary](./checkpoint-F/checkpoint-F-comparison-20261020T154726Z-summary.txt) record pre-race, in-race, and overall `PASS` (comparison and wrapper exit `0`; tee exit `0`). No training outputs, references, or tolerances were modified.

The [comparison engine](../../../reproduction/compare_results.py) now checks key nulls and duplicates independently, reports unmatched keys, and compares missing-value patterns only across shared non-key columns aligned on common keys. A focused offline regression test covers indexed-key alignment, non-key missing-value differences, unmatched records, and invalid key diagnostics. Comparison exceptions now save a structured JSON diagnostic where possible. Future run logs use `.txt` because `.log` files are ignored by the repository's existing `*.log` rule. The tool still locates exact D/E outputs from successful logs and records Git/source hashes; in-race reference runtime metadata remains unavailable.

From the repository root in the visible Codespace terminal, run:

```bash
bash /workspaces/ac215_F1WhyLap/reproduction/run-comparison.sh
```

The wrapper refuses timestamp collisions and writes a streamed `.txt` log, detailed JSON report, and concise summary under `docs/evidence/reproduction-20261020T040920Z/checkpoint-F/`. Exit `0` means all semantic checks passed. Exit `1` means the comparison found a mismatch or could not complete; read the saved log/report and do not interpret it as a pass. Unexpected comparison errors also produce a structured diagnostic JSON if the report path can be written.

Screenshot: pending upload. The successful comparison log, JSON report, summary, and exit statuses are retained; the earlier failed attempt remains in the same checkpoint directory.

## Checkpoint index

| Checkpoint | Purpose | Evidence | Status | Screenshot |
|---|---|---|---|---|
| A — environment/revision baseline | Record host, branch, source revision, and available Docker resources before reproduction. | [baseline.txt](./baseline.txt); [additional A capture](../checkpoint-A-20261020T045134Z.txt) | Recorded; no separate exit record | Pending upload |
| B — frozen-input provenance and validation | Validate original pre-race and in-race training inputs, schema, labels, splits, and hashes. | [Successful attempt-05 log](./attempt-05/checkpoint-B-attempt-05-20261020T064009Z.txt); [provenance](./attempt-05/input-provenance.json); [pre-race validation](./attempt-05/pre-race-validation.json); [in-race validation](./attempt-05/in-race-validation.json); [split membership](./attempt-05/split-membership.json); [missing values](./attempt-05/missing-values.json) | Passed; validator exit `0` recorded in log; no separate `.exit` file | Pending upload |
| C — reproduction image builds | Build and tag isolated pre-race and in-race training environments without running trainers. | [Pre-race build log](./checkpoint-C/checkpoint-C-prerace-build-20261020T144035Z.txt); [in-race build log](./checkpoint-C/checkpoint-C-inrace-build-20261020T144308Z.txt) | Both builds passed; each log records exit `0`; no separate `.exit` files | Pending upload |
| D — pre-race training | Train Original and Expanded models using the original cleaned pre-race input. | [Successful training log](./checkpoint-D/checkpoint-D-prerace-20261020T151551Z.txt); [exit record](./checkpoint-D/checkpoint-D-prerace-20261020T151551Z.exit) | Passed; trainer, wrapper, and container exits `0` | Pending upload |
| E — in-race training | Fit win and podium models from frozen inputs and verify chronological train/test race counts. | [Successful training log](./checkpoint-E/checkpoint-E-inrace-20261020T152601Z.txt); [exit record](./checkpoint-E/checkpoint-E-inrace-20261020T152601Z.exit) | Passed; Docker, race-count verification, checkpoint, wrapper, and container exits `0` | Pending upload |
| F — reference comparison | Compare D/E outputs against preserved pre-race and in-race references. | [Successful comparison log](./checkpoint-F/checkpoint-F-comparison-20261020T154726Z.txt); [JSON report](./checkpoint-F/checkpoint-F-comparison-20261020T154726Z.json); [summary](./checkpoint-F/checkpoint-F-comparison-20261020T154726Z-summary.txt) | Passed on successful attempt; both model stages `PASS`; comparison, wrapper, and tee exits `0` in log; no separate `.exit` file | Pending upload |
| G — container exit statuses | No execution record is present. | None | Not run | Pending upload |

## Known limitations and preservation notes

- The in-race reference runtime was not recorded. The in-race training image/runtime must be reported as the reproduction runtime, not claimed to be byte-for-byte or runtime-identical to the reference.
- The pre-race reference identifies Python 3.12.0, scikit-learn 1.5.2, Pandas 2.3.3, NumPy 2.5.3, SciPy 1.18.1, and joblib 1.4.2.
- `data/artifacts/prerace-v02/` and `data/artifacts/inrace-logreg-v0.2/` contain reference artifacts and tracked DVC pointers. They are comparison-only and must remain unchanged.
- The existing dashboard artifact's lap-10 `Stops` values are not uniform; this is a separate semantic-validation question and does not establish that an API sample is correct.
- Checkpoint C did not collect data or fit models. Checkpoint F's first attempt failed before semantic comparisons; the corrected second attempt passed. Frontend/API connectivity remains out of scope.
- No trainer code, fitting-progress logging, model algorithms, features, or split definitions were changed for checkpoints D or E. The execution wrappers stream each trainer's existing stdout/stderr and record metadata; fit calls may be quiet until the trainers print their reports.
