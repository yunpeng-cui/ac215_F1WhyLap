# Infrastructure reference

For day to day work read the [README](../../README.md) first. This file records how the cloud pieces were built, so anyone can rebuild them.

## How the project fits together

```
collector -> processor-prerace -> trainer-prerace \
          -> processor-inrace  -> trainer-inrace  /  make publish -> data/artifacts -> api (:8000) -> frontend (:8080)
```

* Each step is its own container in `src/<name>/`: the scripts, `pyproject.toml`, `uv.lock`, `Dockerfile`. The processor and trainer images each run two scripts (compose sets the command).
* Pipeline steps pass data through one place, `DATA_ROOT` in `.env`: a local Docker volume (`/data`) or our bucket (`gs://...`).
* Every path includes a version (`raw/v0.2/...`, `models/prerace-v0.2/...`), so we always know which data each container used.
* The app does not read `DATA_ROOT`. It serves `data/artifacts/<version>/`, filled by `make data-pull` (DVC) or `make publish`.

Data layout (same locally and in the bucket):

```
raw/v0.2/results/2024_01.parquet   (also quali/, laps/, weather/, track_status/, race_control/, event/) + _meta.json
processed/v0.2/prerace.parquet, inrace.parquet, race_quality.parquet + _meta_prerace.json, _meta_inrace.json
models/prerace-v0.2/features_and_predictions.parquet, model.joblib, metrics.json, historical_grid_rates.csv
models/inrace-logreg-v0.2/predictions.parquet, model.joblib, metrics.json
```

## Step 1: install the tools

Mac:

```bash
brew install uv git
brew install --cask docker google-cloud-sdk
```

* Start Docker Desktop once (whale icon in the menu bar). It must be running for any `docker` or `make` command.
* `make` is already on most Macs. Check with `make --version`.
* Run `echo 'setopt interactivecomments' >> ~/.zshrc` so pasted commands with `# notes` work in zsh.

## Step 2: run everything locally (no cloud)

```bash
cp .env.example .env
make data-pull      # the frozen artifacts the app serves (needs bucket access, step 5)
make app            # the app only: same as docker compose up --build api frontend
make pipeline       # collect, process, train into DATA_ROOT
```

* Open http://localhost:8000/docs (API) and http://localhost:8080 (app).
* With `DATA_ROOT=/data` the pipeline downloads the seasons in `.env` from FastF1 (2018 to 2025 takes 2 to 3 hours, resumable). With the bucket it reuses `raw/v0.2`.
* `make run` does pipeline and app in one go and saves the log in `logs/`. `Ctrl+C` stops it.

## Step 3: work on one container with uv

```bash
cd src/model-trainer
uv sync                           # makes .venv from uv.lock
uv add lightgbm                   # add a package (updates pyproject.toml + uv.lock)
DATA_ROOT=~/whylap_data uv run python train_prerace.py
uv run pytest                     # the container's tests
```

* Commit `pyproject.toml` and `uv.lock` together. Never `pip install`.
* New step? Add a script to the right folder and a service to `docker-compose.yml` with `command: ["python", "<script>.py"]`.

## Step 4: GCP project, bucket and service account (Yunpeng, once)

In the console: redeem the course credits (50 USD), create project `ac215-f1whylap`, link billing (Billing > Account management > Projects > Change billing), set a budget with alerts at 20%, 50%, 90%.

Then in a terminal (change the names if you picked others):

```bash
gcloud auth login
gcloud config set project ac215-f1whylap
gcloud services enable storage.googleapis.com compute.googleapis.com

# private bucket that keeps old versions of every file
gcloud storage buckets create gs://ac215-f1whylap-data --location=us-east1 --uniform-bucket-level-access
gcloud storage buckets update gs://ac215-f1whylap-data --versioning

# service account that can only read and write this bucket
gcloud iam service-accounts create whylap-pipeline
gcloud storage buckets add-iam-policy-binding gs://ac215-f1whylap-data \
  --member=serviceAccount:whylap-pipeline@ac215-f1whylap.iam.gserviceaccount.com \
  --role=roles/storage.objectAdmin

# add each teammate (must be a Google account: g.harvard.edu or Gmail; hks.harvard.edu is not)
gcloud projects add-iam-policy-binding ac215-f1whylap --member=user:TEAMMATE@g.harvard.edu --role=roles/editor
```

Current members: ycui1@g.harvard.edu (owner), kylewang@g.harvard.edu, xsheng@g.harvard.edu (editors). Leo: pending a Google account.

## Step 5: get a key (everyone, once)

The key file lives in a `secrets` folder NEXT TO the repo, never inside it:

```
final_project/
  ac215_F1WhyLap/
  secrets/whylap-pipeline.json
```

```bash
mkdir -p ../secrets
gcloud iam service-accounts keys create ../secrets/whylap-pipeline.json \
  --iam-account=whylap-pipeline@ac215-f1whylap.iam.gserviceaccount.com
```

* Each person makes their own key. Don't send key files over Slack or email.
* If key creation is blocked by policy: run `gcloud auth application-default login` and in `docker-compose.yml` replace `../secrets:/secrets:ro` with `~/.config/gcloud:/root/.config/gcloud:ro`. Then delete the key line from `.env`.

## Step 6: switch to the bucket

In `.env` set `DATA_ROOT=gs://ac215-f1whylap-data`, then:

```bash
make run
gcloud storage ls -r gs://ac215-f1whylap-data/     # the files should be there
```

## Step 7: run it on a GCP VM

The VM used for the MS2 screenshots was deleted afterwards to save credits. Recreate it only when needed, and delete it when done.

Create the VM (it runs as the service account, so it needs no key file):

```bash
gcloud compute instances create whylap-vm --zone=us-east1-b --machine-type=e2-medium \
  --image-family=ubuntu-2404-lts-amd64 --image-project=ubuntu-os-cloud --boot-disk-size=50GB \
  --service-account=whylap-pipeline@ac215-f1whylap.iam.gserviceaccount.com --scopes=cloud-platform
gcloud compute ssh whylap-vm --zone=us-east1-b
```

On the VM:

```bash
curl -fsSL https://get.docker.com | sudo sh
sudo apt-get install -y make
sudo usermod -aG docker $USER && newgrp docker
git clone https://github.com/yunpeng-cui/ac215_F1WhyLap.git && cd ac215_F1WhyLap
cp .env.example .env
sed -i 's|^DATA_ROOT=.*|DATA_ROOT=gs://ac215-f1whylap-data|' .env
sed -i '/^GOOGLE_APPLICATION_CREDENTIALS=/d' .env
make run
```

* The raw data must already be in the bucket: F1's timing server blocks cloud machines, so the collector only downloads from a laptop. On the VM it prints "already exists, skipping download".
* Private repo: GitHub asks for a username and a personal access token (Settings > Developer settings > Tokens), not your password.
* First SSH asks for a key passphrase: press Enter twice.
* To see the app on your laptop, open a tunnel in a new terminal:
  `gcloud compute ssh whylap-vm --zone=us-east1-b -- -L 8080:localhost:8080 -L 8000:localhost:8000`
* Stop the VM when done: `gcloud compute instances stop whylap-vm --zone=us-east1-b`
* Delete it when the task is finished: `gcloud compute instances delete whylap-vm --zone=us-east1-b`

## Step 8: publish a new model version

```bash
make pipeline                     # writes models/<version> to DATA_ROOT
make publish                      # copies into data/artifacts/<version>, writes manifest.json, dvc add
make data-push                    # uploads the Parquet / joblib contents to the bucket
git add data/artifacts .env.example && git commit
```

Bump `PRERACE_MODEL_VERSION` or `INRACE_MODEL_VERSION` in `.env` and `.env.example` first when the model changed. The api serves whatever folder name matches the version in `.env`. Milestone evidence (MS2 reproduction logs and screenshots) is at git tag `ms2-evidence`.

## Common problems

* `Cannot connect to the Docker daemon`: start Docker Desktop.
* `service "collector" didn't complete successfully`: run `docker compose logs collector`. FastF1 sometimes rate limits; rerun, finished races are cached.
* `503 pre-race artifact unavailable` from the api: run `make data-pull` (or `make publish` after a pipeline run).
* `403` or credential errors with the bucket: check the key is at `../secrets/whylap-pipeline.json` and `DATA_ROOT` has the right bucket name.
* `DataNotLoadedError` in the collector on a VM: F1 blocks cloud IPs. Download from a laptop into the bucket instead.
* gcloud commands hang on Harvard Wi-Fi: `networksetup -setv6off Wi-Fi`, or use Cloud Shell in the console.
* `gcloud auth login` hangs after signing in: use `gcloud auth login --no-launch-browser`.
* On a Mac, `sed -i` needs an empty string: `sed -i '' 's|...|...|' .env`.
