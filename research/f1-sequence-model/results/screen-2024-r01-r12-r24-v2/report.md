## Winner

| Model | Race-weighted Brier | Row Brier | Early (rw) | Middle (rw) | Late (rw) | Late (row) | Top pick |
|---|---:|---:|---:|---:|---:|---:|---:|
| `leader_rule` | 0.02519 | 0.02370 | 0.03509 | 0.03284 | 0.00000 | 0.00000 | 0.778 |
| `condlogit` | 0.01202 | 0.01184 | 0.02072 | 0.01317 | 0.00133 | 0.00120 | 0.904 |
| `lightgbm` | 0.01041 | 0.01004 | 0.01554 | 0.01299 | 0.00025 | 0.00026 | 0.832 |
| `ebm` | 0.01185 | 0.01204 | 0.02235 | 0.01230 | 0.00078 | 0.00092 | 0.886 |
| `lightgbm_f2` | 0.01024 | 0.00977 | 0.01662 | 0.01209 | 0.00025 | 0.00026 | 0.844 |
| `history1_lightgbm` | 0.00775 | 0.00750 | 0.01346 | 0.00877 | 0.00012 | 0.00012 | 0.838 |
| `history_lightgbm` | 0.00817 | 0.00789 | 0.01387 | 0.00935 | 0.00023 | 0.00023 | 0.862 |
| `scratch_winner` | 0.01038 | 0.01007 | 0.01653 | 0.01202 | 0.00118 | 0.00107 | 0.886 |
| `pretrain_finetune` | 0.01266 | 0.01215 | 0.01993 | 0.01483 | 0.00121 | 0.00112 | 0.784 |
| `pretrain_smalllr` | 0.01762 | 0.01692 | 0.02727 | 0.02073 | 0.00196 | 0.00184 | 0.778 |
| `pretrain_frozen` | 0.02492 | 0.02420 | 0.03451 | 0.02602 | 0.01349 | 0.01240 | 0.737 |
| `joint_multitask` | 0.01022 | 0.00993 | 0.01932 | 0.01045 | 0.00089 | 0.00081 | 0.862 |

### joint_multitask paired (race_weighted)

| `joint_multitask` minus | Mean Δ (race_weighted) | 95% CI | Candidate better in |
|---|---:|---|---:|
| `leader_rule` | -0.01497 | [-0.05223, +0.00499] | 1/3 |
| `condlogit` | -0.00179 | [-0.00661, +0.00225] | 2/3 |
| `lightgbm` | -0.00018 | [-0.00165, +0.00255] | 2/3 |
| `ebm` | -0.00162 | [-0.01420, +0.00481] | 1/3 |
| `lightgbm_f2` | -0.00002 | [-0.00362, +0.00387] | 2/3 |
| `history1_lightgbm` | +0.00247 | [+0.00120, +0.00446] | 0/3 |
| `history_lightgbm` | +0.00205 | [+0.00104, +0.00342] | 0/3 |
| `scratch_winner` | -0.00016 | [-0.00092, +0.00070] | 2/3 |

### joint_multitask paired (row)

| `joint_multitask` minus | Mean Δ (row) | 95% CI | Candidate better in |
|---|---:|---|---:|
| `leader_rule` | -0.01520 | [-0.05321, +0.00526] | 1/3 |
| `condlogit` | -0.00184 | [-0.00679, +0.00232] | 2/3 |
| `lightgbm` | -0.00009 | [-0.00153, +0.00271] | 2/3 |
| `ebm` | -0.00158 | [-0.01434, +0.00506] | 1/3 |
| `lightgbm_f2` | +0.00009 | [-0.00350, +0.00408] | 2/3 |
| `history1_lightgbm` | +0.00250 | [+0.00127, +0.00448] | 0/3 |
| `history_lightgbm` | +0.00209 | [+0.00112, +0.00343] | 0/3 |
| `scratch_winner` | -0.00017 | [-0.00096, +0.00070] | 2/3 |

### history_lightgbm paired (race_weighted)

| `history_lightgbm` minus | Mean Δ (race_weighted) | 95% CI | Candidate better in |
|---|---:|---|---:|
| `leader_rule` | -0.01702 | [-0.05564, +0.00395] | 1/3 |
| `condlogit` | -0.00385 | [-0.00765, -0.00117] | 3/3 |
| `lightgbm` | -0.00223 | [-0.00507, +0.00151] | 2/3 |
| `ebm` | -0.00367 | [-0.01590, +0.00376] | 1/3 |
| `lightgbm_f2` | -0.00207 | [-0.00703, +0.00282] | 2/3 |
| `history1_lightgbm` | +0.00042 | [+0.00006, +0.00104] | 0/3 |
| `scratch_winner` | -0.00221 | [-0.00367, -0.00100] | 3/3 |

### history_lightgbm paired (row)

| `history_lightgbm` minus | Mean Δ (row) | 95% CI | Candidate better in |
|---|---:|---|---:|
| `leader_rule` | -0.01728 | [-0.05664, +0.00414] | 1/3 |
| `condlogit` | -0.00392 | [-0.00791, -0.00111] | 3/3 |
| `lightgbm` | -0.00218 | [-0.00497, +0.00159] | 2/3 |
| `ebm` | -0.00366 | [-0.01605, +0.00394] | 1/3 |
| `lightgbm_f2` | -0.00200 | [-0.00693, +0.00296] | 2/3 |
| `history1_lightgbm` | +0.00042 | [+0.00006, +0.00104] | 0/3 |
| `scratch_winner` | -0.00226 | [-0.00369, -0.00100] | 3/3 |

## Forecast (pooled)

| Target | Metric | Persistence | Other baseline | `pretrain_only` | `pretrain_finetune` | `pretrain_smalllr` | `pretrain_frozen` | `joint_multitask` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Position | MAE | 0.281 | — | 0.332 | 0.703 | 0.366 | 0.332 | 0.340 |
| Position | RMSE | 0.886 | — | 0.647 | 0.937 | 0.660 | 0.647 | 0.668 |
| GapToLeader | MAE | 2.606 | trend: 2.975 | 2.394 | 5.016 | 2.845 | 2.394 | 2.052 |
| GapToLeader | RMSE | 5.894 | trend: 7.693 | 4.387 | 6.895 | 4.707 | 4.387 | 4.322 |
| PaceRel3 | MAE | 0.00205 | trend: 0.00237 | 0.00199 | 0.00581 | 0.00228 | 0.00199 | 0.00202 |
| PaceRel3 | RMSE | 0.00475 | trend: 0.00482 | 0.00450 | 0.00763 | 0.00474 | 0.00450 | 0.00469 |
| TyreLife | MAE | 1.548 | ageing: 0.622 | 0.569 | 3.826 | 0.877 | 0.569 | 0.900 |
| TyreLife | RMSE | 3.480 | ageing: 3.515 | 1.361 | 4.583 | 1.762 | 1.361 | 1.820 |
| StopIncrement | precision | — | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| StopIncrement | recall | — | 1.000 | 1.000 | 0.509 | 0.991 | 1.000 | 0.948 |
| StopIncrement | average_precision | — | 1.000 | 1.000 | 0.874 | 1.000 | 1.000 | 0.999 |
| PitEntry | precision | — | — | — | 0.309 | — | — | — |
| PitEntry | recall | — | — | 0.000 | 0.181 | 0.000 | 0.000 | 0.000 |
| PitEntry | average_precision | — | base rate 0.039 | 0.279 | 0.200 | 0.228 | 0.279 | 0.104 |

## Forecast race wins

| Races beating persistence | `pretrain_only` | `pretrain_finetune` | `pretrain_smalllr` | `pretrain_frozen` | `joint_multitask` |
|---|---:|---:|---:|---:|---:|
| Position MAE | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 |
| Position RMSE | 3/3 | 1/3 | 3/3 | 3/3 | 3/3 |
| GapToLeader MAE | 2/3 | 0/3 | 1/3 | 2/3 | 3/3 |
| GapToLeader RMSE | 3/3 | 0/3 | 3/3 | 3/3 | 3/3 |
| PaceRel3 MAE | 2/3 | 0/3 | 1/3 | 2/3 | 1/3 |
| PaceRel3 RMSE | 3/3 | 0/3 | 2/3 | 3/3 | 2/3 |
| TyreLife MAE | 3/3 | 0/3 | 3/3 | 3/3 | 3/3 |
| TyreLife RMSE | 3/3 | 0/3 | 3/3 | 3/3 | 3/3 |

## λ selected

λ=0.25: 1 folds, λ=1: 1 folds, λ=4: 1 folds
