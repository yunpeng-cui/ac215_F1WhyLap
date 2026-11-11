# Training and release guide

## Environment

The trainer uses Python 3.12 and the locked project at `src/model-trainer/`.

```text
uv sync --project src/model-trainer --frozen
```

This command restores the declared runtime and development dependencies from
`src/model-trainer/uv.lock`. It does not restore datasets.

## Pre-race reproduction

The repository-compatible entry point is:

```text
cd src/model-trainer
.venv/bin/python train.py
```

The entry point reads `DATA_ROOT` (default `/data`), `DATA_VERSION` (default `v0.2`), and writes
to `DATA_ROOT/models/<MODEL_VERSION>`. `MODEL_VERSION` takes precedence over the legacy
`PRERACE_MODEL_VERSION`; if `MODEL_VERSION` is empty, the legacy variable is used. The entry point
refuses to overwrite an existing version directory.

For a local data root:

```text
cd src/model-trainer && \
DATA_ROOT=/workspaces/ac215_F1WhyLap/data \
DATA_VERSION=v0.2 \
MODEL_VERSION=prerace-v0.3 \
.venv/bin/python train.py
```

For a GCS data root, authenticate with the project-approved Google identity and use:

```text
cd src/model-trainer && \
DATA_ROOT=gs://BUCKET \
DATA_VERSION=v0.2 \
MODEL_VERSION=prerace-v0.3 \
.venv/bin/python train.py
```

No GCS read was performed while preparing this document.

## Dataset restoration and lineage

The committed DVC pointer is `data/processed.dvc`, with directory identity
`6281fd0c019469d1b936debf629bd7bf.dir`. The configured remote is
`gs://ac215-f1whylap-data/dvc`, defined in `.dvc/config`.

Restore the DVC-tracked processed directory with:

```text
dvc pull data/processed.dvc
```

The completed local experiments used `data/processed/prerace_v02_clean.parquet` with SHA-256
`2790318d7a71482752bf50c56d3b9bd9b78c759b9dd6c673c4603ef9b0974bba`. The existing directory-level
DVC pointer does not establish that this cleaned parquet is the exact object represented by the
pointer. The entry point records this as an unverified lineage relationship rather than claiming a
DVC match.

## W&B tracking

Pre-race tracking is controlled by `PRERACE_WANDB_MODE`:

- `disabled` (default): no W&B import, initialization, or network activity.
- `offline`: initialize W&B in offline mode and retain local run files.
- `online`: initialize the configured project/entity and require `WANDB_API_KEY`.

Configuration variables are `WANDB_API_KEY`, `WANDB_PROJECT`, `WANDB_ENTITY`, and
`PRERACE_WANDB_MODE`. Never place credentials in `.env.example`, documentation, provenance, or
console logs.

The tracker logs resolved configuration, selected metrics, calibration-bin data, provenance, and
the model bundle as a W&B artifact. Existing LightGBM and Random Forest runs are not silently
retroactively logged; any future import must be labeled as historical results.

## Bundle and publication

`train.py` writes:

```text
DATA_ROOT/models/<MODEL_VERSION>/model.joblib
DATA_ROOT/models/<MODEL_VERSION>/features.json
DATA_ROOT/models/<MODEL_VERSION>/metrics.json
DATA_ROOT/models/<MODEL_VERSION>/features_and_predictions.parquet
DATA_ROOT/models/<MODEL_VERSION>/historical_grid_rates.csv
DATA_ROOT/models/<MODEL_VERSION>/provenance.json
```

Publish a new, non-existing version only after local checks pass:

```text
uv run python scripts/publish_artifacts.py --task prerace --no-dvc
```

The publishing script refuses an existing release directory. The `--no-dvc` form is a local
staging check only. DVC metadata changes and transfers require separate approval:

```text
uv run python scripts/publish_artifacts.py --task prerace
make data-push
```

Those commands were not run during this work. A published release must be verified by checking its
manifest hashes and, when applicable, the DVC pointer and remote object identity.

## CPU/GPU rationale

The pre-race models are small tabular scikit-learn pipelines over 3,435 driver-race rows and ten
numeric features. CPU execution is the reproducible default; Random Forest parallelism is bounded
by `n_jobs=4`. LightGBM is also configured for CPU-compatible execution. GPU setup would add
platform-specific drivers and a separate reproducibility surface without a demonstrated need for
this dataset size.

## Current limitations and unverified steps

- The exact cleaned-parquet-to-`data/processed.dvc` identity is not established locally.
- No GCS read, DVC pull/push, W&B initialization, or online tracking was performed here.
- No deployment release was promoted by this work.
- The existing completed experiment directories remain ignored local artifacts.
- Integrated `make pipeline` and application runs remain unverified.
