# Follow-up pre-race reproduction

## Execution identity and relationship

Central index: [MS2 evidence index](../../../README.md#ms2-evidence-index).

- **Execution ID:** `20261020T204008Z`
- **Original run:** [`20261020T040920Z`](../reproduction-20261020T040920Z/README.md), whose A–F workflow passed.
- **Scope:** B-prime restores and validates the newly published pre-race DVC input; D-prime retrains only the pre-race Original and Expanded models; F-prime will compare only the new pre-race results. No A, C, E, in-race training, or in-race comparison is in scope.
- **Claims boundary:** This run demonstrates retrieval of a cleaned input from GCS through DVC, Docker pre-race training, and (after F-prime) comparison against preserved pre-race reference outputs. It does not demonstrate raw preprocessing, fresh race-data collection, or frontend integration.

## B-prime — DVC restoration and input validation

**Status: Passed.** DVC pull, validation, and wrapper exit codes are all `0`.

- Input was restored from the existing GCS DVC remote into an isolated `dvc init --no-scm` workspace with an initially empty cache.
- Exact restored input path: `/tmp/whylap-dvc-restore-20261020T204008Z/data/training-inputs/prerace-v02/prerace_v02_clean.parquet`
- Verified input: 114,541 bytes; SHA-256 `2790318d7a71482752bf50c56d3b9bd9b78c759b9dd6c673c4603ef9b0974bba`.
- Validation passed: 3,435 rows / 172 races; train 2,038 / 102 races; validation 439 / 22 races; test 958 / 48 races. Required cleaned source columns, unique non-null Season/Round/DriverId keys, usable labels, and non-null TeamId were checked. Generated historical features were not required.
- The DVC pointer and active repository configuration were not changed. The DVC-restored file, not the Git-tracked input copy, is the training source.

Evidence:

- [B-prime terminal log](./checkpoint-B-prime/B-prime-dvc-restore.txt)
- [B-prime exit record](./checkpoint-B-prime/B-prime-dvc-restore.exit)
- [B-prime validation report](./checkpoint-B-prime/B-prime-validation.json)
- [Code/environment snapshot](./checkpoint-B-prime/code-environment-snapshot.json)
- Screenshot: pending upload.

## D-prime — pre-race training from the restored input

**Status: Passed.** The first D-prime launch stopped before training due to a runner path self-conflict; its evidence remains preserved. A subsequent attempt completed training and output validation with exit code `0`.

Runner: [`run-prerace-dprime.sh`](../../../reproduction/run-prerace-dprime.sh).

The runner verifies the successful B-prime records, the exact restored input path/size/SHA-256, branch `MS2`, and the existing image ID. It mounts the restored input read-only and runs the unchanged `train_models.py` from the existing image. It does not rebuild or pull an image, substitute the Git-tracked input, or run in-race training.

### Preserved pre-training attempt

The first launch, stamped `20261020T205148Z`, stopped before training because `tee` created its log before the runner's internal overwrite check inspected that same log path. The exact conflicting self-created path was `docs/evidence/reproduction-20261020T204008Z/checkpoint-D-prime/D-prime-prerace-20261020T205148Z.txt`. The matching `.exit` file records `training_exit_code=not_started`, `output_validation_exit_code=not_run`, and `wrapper_exit_code=1`. The data output root was empty; no output files or matching Docker container were created. The [failed launch log](./checkpoint-D-prime/D-prime-prerace-20261020T205148Z.txt) and [exit record](./checkpoint-D-prime/D-prime-prerace-20261020T205148Z.exit) are preserved unchanged.

The subsequent successful run used the unique attempt directory `attempt-20261020T205640Z-20531` under both evidence and output roots. Its [training log](./checkpoint-D-prime/attempt-20261020T205640Z-20531/D-prime-prerace-20261020T205640Z-20531.txt) and [exit record](./checkpoint-D-prime/attempt-20261020T205640Z-20531/D-prime-prerace-20261020T205640Z-20531.exit) record training, output validation, container, wrapper, and tee statuses as `0`. The log records the B-prime DVC-restored input path and expected SHA-256, the expected immutable image ID, metrics, and generated outputs.

Verified output directory: `data/reproduction-runs/20261020T204008Z/checkpoint-D-prime/attempt-20261020T205640Z-20531/prerace-output/`. It contains `metrics.json`, model artifacts, and pre-race predictions.

- Training started `2026-10-20T20:56:40Z` and ended `2026-10-20T20:57:15Z`.
- Training exit: `0`; output validation exit: `0`; retained container state: `exited`, container exit: `0`; wrapper exit: `0`; log tee exit: `0`.
- Original/Expanded test metrics and output paths are recorded in the linked log.
- Screenshot: pending upload.

The existing compatible image is `whylap-repro-prerace:20261020T040920Z`, immutable ID `sha256:39dd8edc831879aaafc3f31f188f781a270b5cc6f6e7ef0c8889c37b6b7028c9`. The separate feature tests are not claimed to have run.

## F-prime — comparison against preserved pre-race references

**Status: Passed.** F-prime completed with comparison, wrapper, and tee exit codes `0`.

Runner: [`run-prerace-fprime.sh`](../../../reproduction/run-prerace-fprime.sh), which invokes [`compare_prerace_fprime.py`](../../../reproduction/compare_prerace_fprime.py) and reuses the keyed structural/prediction/metric comparison helpers from the original comparison engine without changing the original F command.

The F-prime runner verifies B-prime success and the exact successful D-prime attempt `attempt-20261020T205640Z-20531`; it does not select a latest attempt. It compares only D-prime's pre-race predictions and metrics against the preserved `data/artifacts/prerace-v02/` reference files. It checks schemas, key uniqueness/nulls/membership, row and race counts, split membership, aligned missing-value patterns, Original/Expanded position and probability predictions, probability bounds, and shared numerical metrics. Predictions use `rtol=1e-5, atol=1e-6`; metrics use `rtol=0, atol=1e-6`; identifiers, counts, and splits must match exactly. The report separates hashes/byte identity from numerical equivalence and records maximum differences and out-of-tolerance counts by model.

From `/workspaces/ac215_F1WhyLap` in the visible Codespace terminal:

```bash
bash reproduction/run-prerace-fprime.sh
```

Completed attempt: `attempt-20261020T210615Z-25154`.

- [F-prime terminal log](./checkpoint-F-prime/attempt-20261020T210615Z-25154/F-prime-prerace-20261020T210615Z-25154.txt)
- [F-prime exit record](./checkpoint-F-prime/attempt-20261020T210615Z-25154/F-prime-prerace-20261020T210615Z-25154.exit)
- [Detailed JSON report](./checkpoint-F-prime/attempt-20261020T210615Z-25154/F-prime-prerace-20261020T210615Z-25154.json)
- [Readable summary](./checkpoint-F-prime/attempt-20261020T210615Z-25154/F-prime-prerace-20261020T210615Z-25154-summary.txt)

**Result: Overall PASS.** Structure passed: 3,435/3,435 rows, 172/172 races, all 3,435 keys compared, zero missing/extra columns or keys, zero missingness mismatches, and zero split-membership mismatches. Original and Expanded each passed structural and numerical checks and probability bounds. Prediction and metric values outside tolerance were both zero for both models. Maximum absolute prediction differences were `8.881784197001252e-15` (Original) and `1.0082934487343209e-11` (Expanded); maximum absolute metric differences were `1.3322676295501878e-15` and `2.0941026690479703e-12`, respectively. The DVC-restored input path/hash and the exact D-prime attempt are recorded in the report.

Prediction tolerance was `rtol=1e-5, atol=1e-6`; metric tolerance was `rtol=0, atol=1e-6`; identifiers, counts, and split membership matched exactly. Run/reference parquet and metrics SHA-256 hashes differ, which is reported separately from the numerical equivalence pass. F-prime logs, exit records, JSON reports, and summaries are stored in the timestamped attempt directory. Screenshot: pending upload. No training or DVC operations were performed by F-prime.

## Provenance, preserved artifacts, and limitations

- Preparation commit: `bcc11c7f09881b6da695efd2b059d746e005388e` on `MS2`.
- Existing GCS remote: `gs://ac215-f1whylap-data/dvc`; active DVC configuration remains unchanged.
- Original pre-race reference artifacts in `data/artifacts/prerace-v02/` and original run evidence `docs/evidence/reproduction-20261020T040920Z/` are preserved.
- No feature-test execution is claimed. Nothing is committed, pushed, or uploaded. No collector/API, app configuration, firewall, dashboard, reference artifact, or prediction pointer changes are made.
