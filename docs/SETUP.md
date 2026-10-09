# Setup guide (MS2 infrastructure)

## How the project fits together

```
collector  ->  processor  ->  trainer  ->  api (:8000)  ->  frontend (:8080)
FastF1         clean table    baseline     serves           React app
```

* Each step is its own container in `src/<name>/` with 4 files: the script, `pyproject.toml`, `uv.lock`, `Dockerfile`.
* Containers pass data through one place, `DATA_ROOT` in `.env`: a local Docker volume (`/data`) or our bucket (`gs://...`).
* Every path includes a version (`raw/v0.1/...`, `models/baseline-v0.1/...`), so we always know which data each container used.

Data layout (same locally and in the bucket):

```
raw/v0.1/results/2024_01.parquet   (also quali/, laps/, weather/) + _meta.json
processed/v0.1/prerace.parquet     + _meta.json
models/baseline-v0.1/model.joblib, metrics.json, predictions.parquet
```

## Step 1: install the tools

Mac:

```bash
brew install uv git
brew install --cask docker google-cloud-sdk
```

* Start Docker Desktop once (whale icon in the menu bar). It must be running for any `docker` or `make` command.
* `make` is already on most Macs. Check with `make --version`.

## Step 2: run everything locally (no cloud)

```bash
cp .env.example .env
make run            # same as: docker compose up --build
```

* First run downloads 6 races from FastF1, which takes a few minutes.
* Open http://localhost:8000/docs (API) and http://localhost:8080 (app).
* `Ctrl+C` stops it. The log is saved in `logs/`.

## Step 3: work on one container with uv

```bash
cd src/model-trainer
uv sync                           # makes .venv from uv.lock
uv add lightgbm                   # add a package (updates pyproject.toml + uv.lock)
DATA_ROOT=~/whylap_data uv run python train.py
```

* Commit `pyproject.toml` and `uv.lock` together. Never `pip install`.
* New container? Copy a folder in `src/`, change the script, then add it to `docker-compose.yml`.

## Step 4: GCP project, bucket and service account (Yunpeng, once)

In the console: redeem the course credits, create project `ac215-f1whylap`, link billing, set a budget alert.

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

# add each teammate
gcloud projects add-iam-policy-binding ac215-f1whylap --member=user:TEAMMATE@g.harvard.edu --role=roles/editor
```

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

Create the VM (it runs as the service account, so it needs no key file):

```bash
gcloud compute instances create whylap-vm --zone=us-east1-b --machine-type=e2-standard-4 \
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
cp .env.example .env     # set DATA_ROOT=gs://..., delete the GOOGLE_APPLICATION_CREDENTIALS line
make run
```

* Private repo: GitHub asks for a username and a personal access token.
* To see the app on your laptop, open a tunnel in a new terminal:
  `gcloud compute ssh whylap-vm --zone=us-east1-b -- -L 8080:localhost:8080 -L 8000:localhost:8000`
* Stop the VM when done: `gcloud compute instances stop whylap-vm --zone=us-east1-b`

## Step 8: evidence for the MS2 submission

* Screenshot: VM list in the GCP console, and `docker compose ps -a` on the VM.
* Log: copy `logs/run_<time>.log` to `docs/evidence/run_log.txt` (`.log` files are git ignored).
* Sample output: save `curl localhost:8000/api/races/2024_06/prerace` to `docs/evidence/`.
* Baseline results: `models/baseline-v0.1/metrics.json`.
* App: screenshot of http://localhost:8080.

## Common problems

* `Cannot connect to the Docker daemon`: start Docker Desktop.
* `service "collector" didn't complete successfully`: run `docker compose logs collector`. FastF1 sometimes rate limits; rerun, finished races are cached.
* `403` or credential errors with the bucket: check the key is at `../secrets/whylap-pipeline.json` and `DATA_ROOT` has the right bucket name.
