# F1 WhyLap

Who's winning, and why, every lap. AC215 project (Kyle Wang, Leo Li, Sia Sheng, Yunpeng Cui).

```
collector  ->  processor  ->  trainer  ->  api (:8000)  ->  frontend (:8080)
FastF1         clean table    baseline     FastAPI          React app
```

Each step is its own Docker container. One command runs them all in order: `make run`.

## Historical product quickstart

The frontend uses the read-only API and frozen pre-race v0.2 and in-race logreg v0.2 artifacts. Their DVC pointers are in Git and their exact file contents are in the team GCS bucket. From a clean checkout on Windows:

```powershell
pip install "dvc[gs]"
gcloud auth application-default login
dvc pull
$env:UV_CACHE_DIR = '..\work\uv-cache'
$env:UV_PYTHON_INSTALL_DIR = '..\work\uv-python'
uv sync --project src/api-service --python 3.12
cd frontend
npm ci
cd ..\src\api-service
uv run uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

In a second terminal:

```powershell
cd frontend
npm run dev
```

Open http://127.0.0.1:5173. See [the MS2 demo guide](docs/ms2-demo.md) and [frontend data contract](docs/frontend-data-contract.md).

Replay is backed by 187,139 exported driver-lap predictions across 170 historical races. No mock probabilities are substituted.

The product navigation contains Home, Pre-Race, Race Replay, Race Agent and Settings. Model evaluation, data lineage and limitations are separated into the Developer Center. For a stable password-protected team link, follow [the Cloud Run deployment guide](docs/deployment.md).

## First time setup (each person, once)

### 1. Tools

```bash
brew install uv git
brew install --cask docker google-cloud-sdk
echo 'setopt interactivecomments' >> ~/.zshrc && source ~/.zshrc
```

* Open Docker Desktop and leave it running (whale icon in the menu bar).
* The `setopt` line lets you paste commands that end with `# comments` in the Mac terminal.

### 2. Clone and create the Python envs

```bash
git clone https://github.com/yunpeng-cui/ac215_F1WhyLap.git
cd ac215_F1WhyLap
uv sync
uv run pre-commit install
```

* `uv sync` builds `.venv/` at the repo root (numpy, pandas, pyarrow, fastf1, gcsfs, plus ipykernel and pre-commit for development).
* `pre-commit install` turns on the style checks that run on every `git commit` (see Code style below).
* In VS Code pick `./.venv/bin/python` as the interpreter.

### 3. Run it locally (no cloud needed)

```bash
cp .env.example .env
make run
```

* First run takes 5 to 10 minutes (builds images, downloads 6 races).
* Open http://localhost:8000/docs and http://localhost:8080.
* `Ctrl+C`, then `make down` to stop.
* If VS Code offers to load `.env` into the terminal, click "Don't Show Again" (that file is for the containers, not your Mac).

### 4. Google Cloud access

Yunpeng adds your Google account to the project as Editor. Then:

```bash
gcloud auth login
gcloud config set project ac215-f1whylap
mkdir -p ../secrets
gcloud iam service-accounts keys create ../secrets/whylap-pipeline.json \
  --iam-account=whylap-pipeline@ac215-f1whylap.iam.gserviceaccount.com
```

Your folders should now look like this:

```
any_folder/
  ac215_F1WhyLap/      the repo
  secrets/
    whylap-pipeline.json   your own key, NEVER inside the repo, never shared
```

* If `gcloud auth login` hangs after you sign in, use `gcloud auth login --no-launch-browser`.
* If gcloud commands hang on Harvard Wi-Fi, try `networksetup -setv6off Wi-Fi` (undo with `-setv6automatic`).

### 5. Read the shared data in the bucket

```bash
gcloud storage ls -r gs://ac215-f1whylap-data/
GOOGLE_APPLICATION_CREDENTIALS=../secrets/whylap-pipeline.json uv run python -c \
"import pandas as pd; print(pd.read_parquet('gs://ac215-f1whylap-data/processed/v0.1/prerace.parquet').head())"
```

Or browse it at https://console.cloud.google.com/storage/browser/ac215-f1whylap-data

## Daily workflow

```bash
git checkout main && git pull
git checkout -b <your-name>/<what-you-do>     # for example kyle/lightgbm
```

* Edit only the container you own (table below).
* Add a package to that container: `cd src/model-trainer && uv add lightgbm`, then commit `pyproject.toml` and `uv.lock` together. Never `pip install`.
* Test the full pipeline with `make run` before opening a Pull Request.
* Open a Pull Request to the branch currently agreed by the team (currently `main`), ask one teammate to review it, then merge.

| Container | Folder | Owner | Writes |
|---|---|---|---|
| collector | `src/data-collector` | data lead | `raw/<DATA_VERSION>/` |
| processor | `src/data-processor` | data lead | `processed/<DATA_VERSION>/prerace.parquet` |
| trainer | `src/model-trainer` | modeling lead | `models/<MODEL_VERSION>/` |
| api | `src/api-service` | infra (Yunpeng) | REST on :8000 |
| frontend | `frontend/` | frontend lead | UI on :8080 |

## Code style (pre-commit)

Every `git commit` automatically runs these checks on the files you changed:

* **ruff**: lints Python and fixes what it can (import order, unused imports, common bugs), then formats the code. Settings: `[tool.ruff]` in `pyproject.toml` (line length 120).
* **File hygiene**: trailing spaces, missing final newline, valid YAML / TOML / JSON, no merge conflict markers.
* **Safety nets**: blocks private keys (a service account key) and files over 1 MB (data belongs in the bucket).

If a hook fixes something, the commit stops. Just `git add` the fixed files and commit again.

```bash
uv run pre-commit run --all-files     # check the whole repo by hand
```

## Where data goes

`DATA_ROOT` in your `.env` decides:

| `DATA_ROOT` | Use it for |
|---|---|
| `/data` (default) | Experiments. Data stays in a local Docker volume on your laptop |
| `gs://ac215-f1whylap-data` | Shared team data. Only when your change is ready |

## Data versioning rules

* Every path has a version: `raw/v0.1/`, `processed/v0.1/`, `models/baseline-v0.1/`. Each folder has a `_meta.json` saying what is inside.
* Frozen demo Parquet files are tracked by DVC. Run `dvc pull` after cloning and `dvc add` plus `dvc push` when publishing a new immutable artifact.
* **Never overwrite a shared version.** If you change the data or the code that makes it, bump the version in `.env` (`DATA_VERSION=v0.2`, `MODEL_VERSION=lgbm-v0.1`) and add a row to the table below.
* The collector skips downloading when `raw/<DATA_VERSION>` already exists.
* Run the collector **from a laptop**: F1's timing server blocks cloud machines (GCP VMs).
* The bucket keeps old copies of every file (object versioning), so mistakes are recoverable.

| Version | What | Made by | Used by |
|---|---|---|---|
| raw v0.1 | 2024 rounds 1 to 6 (results, quali, laps, weather) | Yunpeng | processor |
| processed v0.1 | one row per driver per race | Yunpeng | trainer |
| model baseline-v0.1 | linear regression on grid, quali, driver form | Yunpeng | api |

## Cloud costs (50 USD of credits for the whole team)

* The bucket costs almost nothing. VMs are what spend money.
* Don't create a VM without telling the team. If you do: use `e2-medium`, stop it right after use, delete it when the task is done.
* Check: `gcloud compute instances list` should show nothing running when nobody is working.

## Commands

| Command | Does |
|---|---|
| `make run` | everything: collect, process, train, then serve api + app |
| `make pipeline` | only collect, process, train |
| `make verify` | validate the multi-container Compose configuration |
| `make data-pull` | restore exact DVC-tracked artifacts from GCS |
| `make data-push` | publish newly tracked artifact content to GCS |
| `make down` | stop containers (data kept) |
| `make clean` | stop and delete the local data volume |

## Never commit

`.env`, `secrets/`, `.venv/`, `logs/`. They are in `.gitignore`; still check `git status` before `git add`.

## More

* GCP setup from scratch, the VM, MS2 evidence: [docs/SETUP.md](docs/SETUP.md)
* Frontend only: [frontend/README.md](frontend/README.md)
* Data and model lineage: [docs/data-versioning.md](docs/data-versioning.md)
