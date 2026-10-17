# Data and model versioning

WhyLap uses two complementary identifiers:

- `DATA_VERSION` and `MODEL_VERSION` in `.env` label every pipeline run and container.
- DVC pointer files record the exact content hash of the frozen Parquet exports used by the demo.

The default DVC remote is `gs://ac215-f1whylap-data/dvc`. Git stores only the small `.dvc` pointer files; GCS stores the file contents. No credentials are committed.

## First-time setup

```bash
pip install "dvc[gs]"
gcloud auth application-default login
dvc pull
```

`dvc pull` restores both frozen demo exports into their expected paths:

- `data/artifacts/prerace-v02/features_and_predictions.parquet`
- `data/artifacts/inrace-logreg-v0.2/predictions.parquet`

## Publishing a new artifact version

Never overwrite a shared version silently. Create a new version directory or bump the relevant version in `.env`, then run:

```bash
dvc add data/artifacts/<version>/<artifact>.parquet
dvc push
git add data/artifacts/<version>/<artifact>.parquet.dvc data/artifacts/<version>/.gitignore
```

Commit the DVC pointer, metadata/metrics, code, and version change together. A teammate can reproduce the exact files with `dvc pull`.

## Container lineage

| Container | Input | Output | Version source |
|---|---|---|---|
| `collector` | FastF1/Jolpica source data | `/data/raw/<DATA_VERSION>` | `DATA_VERSION` |
| `processor` | raw snapshot | `/data/processed/<DATA_VERSION>` | `DATA_VERSION` |
| `trainer` | processed snapshot | `/data/models/<MODEL_VERSION>` | `DATA_VERSION`, `MODEL_VERSION` |
| `api` | frozen DVC-restored artifacts | read-only JSON endpoints | artifact path + DVC hash |
| `frontend` | API responses | browser UI | deployed Git SHA |

Run the whole system with `docker compose up --build`, or only collection through training with `make pipeline`. `make verify` validates the resolved Compose configuration before a demo or review.
