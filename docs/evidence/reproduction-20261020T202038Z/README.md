# Follow-up pre-race reproduction

## Execution identity and relationship

Central index: [MS2 evidence index](../../../README.md#ms2-evidence-index).

- **Execution ID:** `20261020T202038Z`
- **Original run:** [`20261020T040920Z`](../reproduction-20261020T040920Z/README.md), whose A–F workflow passed.
- **Scope:** Repeat only pre-race B, D, and F using the newly published DVC input. A, C, E, all in-race work, and the original A–F evidence are out of scope.
- **Claims boundary:** This workflow demonstrates retrieval of a cleaned, pre-race training input from GCS through DVC, Docker training, and comparison with preserved results. It does not demonstrate raw preprocessing, fresh race-data collection, frontend integration, or in-race training/comparison.

## B-prime — DVC restoration and input validation

**Status: Failed validation attempt.** DVC pull exited `0`, validation was `not_run`, and the B-prime wrapper exited `1`; this execution is not a successful redo.

The runner is [`run-prerace-dvc-restore.sh`](../../../reproduction/run-prerace-dvc-restore.sh); it invokes [`validate_prerace_dvc.py`](../../../reproduction/validate_prerace_dvc.py).

- DVC initializes a new `--no-scm` workspace at `/tmp/whylap-dvc-restore-20261020T202038Z`; its cache begins empty and remains outside the active repository and evidence directory.
- Only the new pointer is copied into that workspace. The active DVC config is read-only; the isolated workspace uses the existing remote `gs://ac215-f1whylap-data/dvc`.
- Only `data/training-inputs/prerace-v02/prerace_v02_clean.parquet.dvc` is pulled.
- No Git-tracked input or local source parquet is used as a fallback.
- The restored input is retained at `/tmp/whylap-dvc-restore-20261020T202038Z/data/training-inputs/prerace-v02/prerace_v02_clean.parquet`. This exact path is reserved for D-prime; later stages must not select a “latest” directory.
- Expected input: 114,541 bytes; SHA-256 `2790318d7a71482752bf50c56d3b9bd9b78c759b9dd6c673c4603ef9b0974bba`.
- Expected validation: 3,435 rows / 172 races; train 2,038 / 102 races; validation 439 / 22 races; test 958 / 48 races. Required cleaned columns, unique non-null Season/Round/DriverId keys, usable FinishPosition labels, and non-null TeamId are checked. Generated historical features are not required.
- The runner creates `data/reproduction-runs/20261020T202038Z/checkpoint-D-prime/` as a separate, initially empty training-output directory.

### B-prime command

From `/workspaces/ac215_F1WhyLap` in a Bash terminal:

```bash
bash reproduction/run-prerace-dvc-restore.sh
```

### B-prime evidence

- Terminal log: `checkpoint-B-prime/B-prime-dvc-restore.txt`
- Exit record: `checkpoint-B-prime/B-prime-dvc-restore.exit`
- No validation report or code/environment snapshot was produced because validation did not run.
- Screenshot: pending upload.

The log records the pointer, remote, exact DVC command and exit status, initial cache state, restored path/size/SHA-256, and runner/tee exit codes. It does not contain a completed validation result.

## D-prime — training from the restored input

**Status: Not run.** No D-prime training log or exit record is present for this execution.

The execution has no D-prime output. Screenshot: pending upload.

## F-prime — compare against preserved pre-race reference

**Status: Not run.** No F-prime comparison log, exit record, report, or summary is present for this execution.

No F-prime result is claimed for this execution. Screenshot: pending upload.

## Provenance, identities, and preserved artifacts

- **Preparation commit:** `bcc11c7f09881b6da695efd2b059d746e005388e` on `MS2`.
- **DVC pointer:** `data/training-inputs/prerace-v02/prerace_v02_clean.parquet.dvc`; the pointer and its neighboring local parquet are preserved and not used as restoration sources.
- **GCS remote:** `gs://ac215-f1whylap-data/dvc`; active repository configuration is not modified.
- **Pre-race image:** `whylap-repro-prerace:20261020T040920Z`, expected immutable image ID `sha256:39dd8edc831879aaafc3f31f188f781a270b5cc6f6e7ef0c8889c37b6b7028c9`. B-prime records the actual inspected ID and stops if it differs.
- **Original pre-race reference outputs:** `data/artifacts/prerace-v02/` (comparison-only; not modified).
- **Original successful training output:** `data/reproduction-runs/20261020T040920Z/checkpoint-D/prerace-output-20261020T151551Z/` (preserved).
- **Original comparison evidence:** `docs/evidence/reproduction-20261020T040920Z/checkpoint-F/` (preserved).
- **Prior input-identity cross-check:** the existing tracked cleaned input has the expected SHA-256, but B-prime restores independently from the DVC pointer into an initially empty isolated cache.

## Scope and records

- This execution records the failed B-prime validation attempt only; D-prime and F-prime were not run.
- The later successful B-prime, D-prime, and F-prime execution is documented in the [20261020T204008Z execution README](../reproduction-20261020T204008Z/README.md).
- No DVC garbage collection, app/container/configuration, firewall, dashboard, reference artifact, or prediction-pointer changes are recorded for this execution.
- Screenshot: pending upload.
