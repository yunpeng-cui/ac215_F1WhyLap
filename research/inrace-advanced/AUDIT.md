# Phase 0 audit (2026-12-09)

Scope: workspace state, instructions, dependencies, data schema and versions, the old frozen
protocol, the loader fix, label definitions, and leakage tests. Everything below was checked by
running code in this session; numbers are copied from that output.

## 1. Workspace

- Branch `sia/prerace-expanding-backfill`, HEAD `6cc3d18`. The working tree already had about 30
  modified/untracked files from the user (frontend, api-service, prerace trainer, artifacts,
  DVC pointers). **None of them were touched.** New work is confined to `research/inrace-advanced/`
  plus a loader fix and deviation note in `research/f1-sequence-model/race_dynamics_baseline.py`
  (the handoff required that fix).
- No `AGENTS.md`, `CLAUDE.md` or similar instruction files exist in the repository.
- Repository `.gitignore` already excludes `.venv/`, `logs/`, `*.log`, `wandb/`. A local
  `.gitignore` in this folder adds `results/**/predictions`, `checkpoints`, and parquet files.

## 2. Environment

- `src/model-trainer/.venv` (Python 3.12.14): numpy 2.5.3, pandas 3.0.6, pyarrow 26.0.0,
  scikit-learn 1.9.1, lightgbm 4.7.0, wandb 0.31.0, pytest 9.2.0, interpret 0.7.8. **No torch, no
  statsmodels.** It was not modified (the production lockfile is untouched).
- New isolated research env `research/inrace-advanced/.venv` (uv, Python 3.12): torch 2.15.0+cpu,
  numpy, pandas, pyarrow, scikit-learn, lightgbm, pytest, pyyaml, wandb.
- Hardware: Intel i5-1240P (16 logical cores), 16 GB RAM, Intel Iris Xe only — **no CUDA GPU**.
  All training is CPU; budgets below were sized to that. No paid cloud GPU was used (no budget
  authorisation).

## 3. Data

| item | value |
|---|---|
| source | `whylap-data/processed/v0.4/inrace.parquet`, sha256 `d68a247a…eba1` |
| rows / races / seasons (meta) | 206,875 / 187 / 2018–2026; built from raw v0.2 (FastF1) + v0.3 |
| **parquet layout** | **one row group spanning 2018–2026** |
| dev copy (≤2024) | `whylap-data/research/inrace-advanced/dev-v0.4/inrace_le2024.parquet`, sha256 `8dd918ee…e2cf` |
| dev rows / races | 161,482 / 147 (2018:20, 2019:21, 2020:17, 2021:21, 2022:22, 2023:22, 2024:24) |
| duplicate `(Season, Round, DriverId, LapNumber)` | 0 |
| within driver-race lap step ≠ 1 | 0 (rows only end at retirement; no internal gaps) |
| drivers per snapshot | 16–20 (mean 19.5) |
| raw seconds matched (`LapTimeSec`) | 98.44% of rows |

### Sealed-data isolation (protocol deviation and fix)

1. **Deviation (prior run, recorded):** `race_dynamics_baseline.py` read the table with a plain
   `pd.read_parquet(path)`, so 2025–2026 rows (including their labels) were materialised in a
   pandas frame. They were not used to fit or score (fit < 2024, score = 2024), but that run cannot
   claim the sealed seasons were unopened.
2. **Deviation (this session, recorded):** while auditing the production artifact format I loaded
   `data/artifacts/inrace-lightgbm-f0f1-v0.4/predictions.parquet` without a filter and printed its
   season row counts (2024: 26,578, 2025: 25,657, 2026: 26,684). No metric, label distribution or
   prediction of 2025–2026 was computed or looked at. All later reads of that file use
   `Season == 2024` filters.
3. **Finding about the old protocol's claim.** The old `load_history` uses
   `filters=[("Season", "<=", season)]` and the old PROTOCOL says sealed rows are "never
   materialised". Because the file is a single row group, Arrow must decode the group and then
   drop rows; sealed rows never reach a pandas frame, but they are decoded in Arrow memory. The
   accurate wording is "never reach Python/pandas objects or any model".
4. **Fix.** `wla.data.build_dev_snapshot` reads the processed table once with the `Season <= 2024`
   predicate, asserts no sealed season survived, joins raw seconds from per-race raw files whose
   season is parsed from the *file name before opening* (2025+ files are refused), and writes a
   physically separate dev copy plus `manifest.json` (hashes of the source, the dev copy, and each
   of the 294 raw files used). Every experiment loads only the dev copy through `load_dev`, which
   (a) rejects `max_season >= 2025`, (b) applies the predicate again, (c) asserts the frame.
   The fixed old script reproduces the earlier numbers exactly (132,504 / 26,113 pairs, persistence
   Position MAE 0.283499, ARX GapToLeader 2.421070 …), see `logs/rerun_race_dynamics_baseline_fixed_loader.json`.

## 4. Target and label definitions (verified in `src/data-processor/process_inrace.py`)

- `LapTimeRel` = clean lap time / median clean lap time of **the same lap number** over cars with a
  clean lap (≥5 needed). Clean = lap > 1, not in/out lap, no SC/VSC/red on that lap, accurate, time
  present. It is a ratio, not seconds, and is NaN on non-clean laps. The denominator uses other
  cars' lap-N times, which are known at the lap-aligned snapshot "end of lap N" but **not** at the
  wall-clock moment a given car crosses the line (a car can finish lap N before the others).
- `PaceRel3` = rolling mean of the last 3 clean `LapTimeRel` values of that driver (min 1), carried
  forward over non-clean laps. Causal (only laps ≤ t), but the same denominator caveat applies.
- `LapTimeSec` (new) = raw FastF1 `LapTime` in seconds from `raw/v0.2/laps`, same row filters
  as the processor (generated rows dropped, duplicates keep last). Quality flags kept:
  `RawIsAccurate`, `RawDeleted`. Includes pit/SC/red laps; reported by regime.
- Gaps: seconds between line crossings at the end of the same lap number, capped at 180 s. Capped
  target values are excluded (not treated as real gaps).
- `won` = FinishPosition == 1, `podium` = FinishPosition ≤ 3, from the official result
  (`results.Position`, classified order including R/D cars at the back). 147/147 races have one
  winner and three podium drivers.
- **Top 10 (audited, extension only):** `FinishPosition ≤ 10` gives exactly 10 drivers per race in
  all 147 races; 0 of the 1,470 have a non-numeric `ClassifiedPosition` and 0 scored zero points.
  So the label is derivable from the official result for 2018–2024. It is stored as `top10` in the
  dev copy; it was **not** part of the original label set and is treated as an extension.
- Winner absent from snapshot: exactly 1 snapshot (2018 R2, one lap). It is excluded from winner
  training/scoring and listed in every run log (`excluded_snapshots`); labels are never renormalised.

## 5. Lap-aligned vs live

The processed table has no wall-clock cutoff; the old raw audit found a median within-lap
completion spread of 85 s (P95 215 s). Every score in this study is a **retrospective lap-aligned**
score. Nothing here is claimed live-safe.

## 6. Leakage / invariant tests (`tests/test_contract.py`, 11 passed)

Duplicate keys rejected; sealed season refused (API and predicate on a mixed file); exact next-lap
join (a missing lap is never replaced by the next one; no target across race end); windows never
cross driver/race and break at gaps; changing future laps does not change past inputs; preprocessor
fitted on training races only, unseen categories map to "unknown"; forbidden inputs rejected;
padding invariance (LSTM, GRU, Transformer, flatten-MLP); winner softmax finite and sums to 1 with
padded slots at 0; GNN permutation equivariance; Kalman filter causal and learns a synthetic trend.
More tests (inference save/load, fallback) are added with the inference package.

## 7. Later data access (recorded as it happened)

- **2025 opened for Track B** (user request, 2026-12-09) after writing `configs/trackB_2025_freeze.json`;
  read through the freeze-gated loader; results in `results/B-test2025-frozen`.
- **2026 read for website inference only** (user request "确保逐圈结果能够覆盖所有比赛", 2026-12-09).
  `export_dynamics.py` reads the production processed data (repo `data/processed` v0.2 + v0.3) so every
  replayable race has next-lap forecasts. 2026 races are forecast by a model trained on 2018–2025;
  **no 2026 metric, coverage or label statistic is computed, printed or stored**, and 2026 intervals are
  not shown (unvalidated). The trend arrows use the same rule validated on 2025. 2026 therefore remains
  unused as an evaluation season; any future 2026 test would need its own freeze record first.
- The export switched from the old `whylap-data/processed/v0.4` snapshot (206,875 rows) to the current
  production data (214,825 rows; adds 2025 R6 Miami after its tyre repair, and 2026 R1–R23). The 2024 and
  2025 forecasts are still made by the validated (≤2023) and confirmed (≤2024) models.
