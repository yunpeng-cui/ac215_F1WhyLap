# WhyLap sequence-model feasibility study

This directory is independent from the production API, live runner, replay and frontend. It
tests narrow questions: **does causal within-race history add validated winner-prediction signal,
and does next-lap self-supervision (sequential or joint) improve the same encoder?** It does not
assume that a larger or generative model will be better. Results are in [RESULTS.md](RESULTS.md).

## What the model is

Each example contains the current driver state plus the previous three driver states
(history = 4) with explicit missing-history and missing-value masks. A permutation-invariant
summary (mean/std/min/max) of the current lap-aligned field supplies competition context. One
24-unit tanh encoder is shared by two heads:

- a winner head: masked softmax over the cars in the snapshot (probabilities sum to 1);
- a next-lap forecast head: deltas of Position, GapToLeader, PaceRel3, TyreLife, Stops, PitThisLap.

Training variants: winner-only from scratch; pretrain → fine-tune (encoder LR × 0.25);
pretrain → small encoder LR (× 0.02); pretrain → frozen encoder; and joint multitask
`L_win + λ·L_next`, with λ chosen inside each fold on its own latest training races. A LightGBM
on the identical history input, and the same LightGBM with history = 1, are tree references.
The NumPy encoder is a feasibility substitute for a causal TCN/GRU, not the final architecture.

## Reproduce

Run from the repository root with the model-trainer environment. Nothing writes to the data root.
`--rounds all` is the 24-fold expanding window; the default `1,12,24` is the engineering screen.

```powershell
$py = "src/model-trainer/.venv/Scripts/python.exe"
$data = "../whylap-data/processed/v0.4"
$r = "research/f1-sequence-model/results"

# Invariants (20 tests)
& $py -m pytest research/f1-sequence-model/tests -q

# Fixed baselines the repository has no row-level export for (EBM F0+F1, LightGBM F0+F1+F2)
& $py research/f1-sequence-model/export_fixed_baseline.py --preset ebm-f0f1 --data $data --rounds all --out $r/baselines/ebm-f0f1-2024
& $py research/f1-sequence-model/export_fixed_baseline.py --preset lightgbm-f0f1f2 --data $data --rounds all --out $r/baselines/lightgbm-f0f1f2-2024

# Optional: fit folds into the cache without scoring anything
& $py research/f1-sequence-model/run_experiment.py --data $data --rounds all --fit-only --out $r/fit-cache-2024

# Screen, then full validation, both logged to W&B
& $py research/f1-sequence-model/run_experiment.py --data $data --rounds 1,12,24 --stage engineering-screen `
  --fixed ebm=$r/baselines/ebm-f0f1-2024/predictions.parquet `
  --fixed lightgbm_f2=$r/baselines/lightgbm-f0f1f2-2024/predictions.parquet `
  --wandb --wandb-mode online --out $r/screen-2024-r01-r12-r24-v2
& $py research/f1-sequence-model/run_experiment.py --data $data --rounds all --stage full-validation `
  --fixed ebm=$r/baselines/ebm-f0f1-2024/predictions.parquet `
  --fixed lightgbm_f2=$r/baselines/lightgbm-f0f1f2-2024/predictions.parquet `
  --wandb --wandb-mode online --out $r/full-2024-24folds
```

Folds are cached under `results/fold-cache/<fingerprint>/`; the fingerprint covers the settings,
the data hash and the fitting code, and seeds are fixed, so a cached fold equals a refit.

## Experiment tracking (W&B)

`--wandb` records one `suite` run (per-fold metrics as steps, summary metrics, per-race and
paired-comparison tables, inner-λ table, and an artifact with `run.json`, both Parquet outputs,
this README, PROTOCOL, BASELINES and the code) plus one run per model tagged `variant:<name>`,
all in one W&B group. Tags: `sequence-feasibility`, the stage, `retrospective-lap-aligned`.
Config holds the settings, feature lists, data and baseline SHA256, git commit plus per-file
hashes of the (untracked) research code, and the snapshot semantics. With `--wandb-mode online`
an init failure falls back to offline; offline runs stay in `research/f1-sequence-model/wandb/`
and `wandb_runs.json` in the output directory gives the exact `wandb sync` command.

## Other tools

```powershell
# Lap-aligned snapshot timing audit
& $py research/f1-sequence-model/audit_snapshots.py --raw ../whylap-data/raw/v0.2 --out $r/snapshot-audit-v0.2.json
```

`export_selected_ebm.py` remains as a compatibility wrapper for `export_fixed_baseline.py --preset ebm-f0f1`.

## Interpretation boundary

Next-lap outputs are uncertain forecasts. They are not causal explanations of the current winner
probability, and they cannot promise an overtake at a particular place or lap. Snapshots are
built by equal `LapNumber` without wall-clock completion time, so every comparison here is a
lap-aligned retrospective comparison, not a live as-of evaluation.

See [PROTOCOL.md](PROTOCOL.md) for the split, leakage controls, metrics, pre-registered freeze
rule and go/no-go criteria, and [BASELINES.md](BASELINES.md) for the two meanings of "best
baseline".
