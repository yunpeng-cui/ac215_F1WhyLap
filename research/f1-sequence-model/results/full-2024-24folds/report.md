## Winner

| Model | Race-weighted Brier | Row Brier | Early (rw) | Middle (rw) | Late (rw) | Late (row) | Top pick |
|---|---:|---:|---:|---:|---:|---:|---:|
| `leader_rule` | 0.02698 | 0.02799 | 0.04028 | 0.02914 | 0.01036 | 0.01110 | 0.742 |
| `condlogit` | 0.01853 | 0.01934 | 0.02879 | 0.01801 | 0.00985 | 0.01068 | 0.794 |
| `lightgbm` | 0.01925 | 0.01996 | 0.02669 | 0.02107 | 0.00878 | 0.00966 | 0.756 |
| `ebm` | 0.01819 | 0.01876 | 0.02672 | 0.01900 | 0.00867 | 0.00940 | 0.776 |
| `lightgbm_f2` | 0.01818 | 0.01899 | 0.02514 | 0.01937 | 0.00933 | 0.01020 | 0.770 |
| `history1_lightgbm` | 0.01960 | 0.02038 | 0.02722 | 0.02064 | 0.01047 | 0.01099 | 0.749 |
| `history_lightgbm` | 0.01831 | 0.01907 | 0.02551 | 0.01897 | 0.01033 | 0.01082 | 0.771 |
| `scratch_winner` | 0.01830 | 0.01930 | 0.02715 | 0.01899 | 0.00868 | 0.00966 | 0.789 |
| `pretrain_finetune` | 0.01902 | 0.02003 | 0.02851 | 0.01978 | 0.00864 | 0.00958 | 0.762 |
| `pretrain_smalllr` | 0.02134 | 0.02217 | 0.03123 | 0.02176 | 0.01122 | 0.01213 | 0.749 |
| `pretrain_frozen` | 0.02909 | 0.02944 | 0.03722 | 0.02938 | 0.02094 | 0.02083 | 0.708 |
| `joint_multitask` | 0.01844 | 0.01949 | 0.02771 | 0.01904 | 0.00856 | 0.00950 | 0.774 |

### joint_multitask paired (race_weighted)

| `joint_multitask` minus | Mean Δ (race_weighted) | 95% CI | Candidate better in |
|---|---:|---|---:|
| `leader_rule` | -0.00854 | [-0.01464, -0.00294] | 15/24 |
| `condlogit` | -0.00010 | [-0.00206, +0.00178] | 12/24 |
| `lightgbm` | -0.00082 | [-0.00245, +0.00077] | 13/24 |
| `ebm` | +0.00025 | [-0.00252, +0.00307] | 8/24 |
| `lightgbm_f2` | +0.00025 | [-0.00196, +0.00235] | 12/24 |
| `history1_lightgbm` | -0.00117 | [-0.00469, +0.00199] | 10/24 |
| `history_lightgbm` | +0.00012 | [-0.00269, +0.00262] | 6/24 |
| `scratch_winner` | +0.00014 | [-0.00059, +0.00086] | 12/24 |

### joint_multitask paired (row)

| `joint_multitask` minus | Mean Δ (row) | 95% CI | Candidate better in |
|---|---:|---|---:|
| `leader_rule` | -0.00874 | [-0.01495, -0.00301] | 15/24 |
| `condlogit` | -0.00007 | [-0.00201, +0.00179] | 12/24 |
| `lightgbm` | -0.00079 | [-0.00247, +0.00086] | 13/24 |
| `ebm` | +0.00030 | [-0.00254, +0.00321] | 8/24 |
| `lightgbm_f2` | +0.00032 | [-0.00191, +0.00247] | 12/24 |
| `history1_lightgbm` | -0.00115 | [-0.00469, +0.00204] | 10/24 |
| `history_lightgbm` | +0.00015 | [-0.00269, +0.00266] | 7/24 |
| `scratch_winner` | +0.00015 | [-0.00058, +0.00089] | 12/24 |

### scratch_winner paired (race_weighted)

| `scratch_winner` minus | Mean Δ (race_weighted) | 95% CI | Candidate better in |
|---|---:|---|---:|
| `leader_rule` | -0.00868 | [-0.01464, -0.00327] | 15/24 |
| `condlogit` | -0.00023 | [-0.00186, +0.00136] | 13/24 |
| `lightgbm` | -0.00095 | [-0.00250, +0.00053] | 13/24 |
| `ebm` | +0.00011 | [-0.00266, +0.00291] | 8/24 |
| `lightgbm_f2` | +0.00011 | [-0.00182, +0.00198] | 13/24 |
| `history1_lightgbm` | -0.00131 | [-0.00473, +0.00188] | 13/24 |
| `history_lightgbm` | -0.00001 | [-0.00277, +0.00252] | 6/24 |

### scratch_winner paired (row)

| `scratch_winner` minus | Mean Δ (row) | 95% CI | Candidate better in |
|---|---:|---|---:|
| `leader_rule` | -0.00889 | [-0.01500, -0.00337] | 15/24 |
| `condlogit` | -0.00022 | [-0.00183, +0.00137] | 12/24 |
| `lightgbm` | -0.00094 | [-0.00256, +0.00059] | 13/24 |
| `ebm` | +0.00015 | [-0.00271, +0.00307] | 7/24 |
| `lightgbm_f2` | +0.00017 | [-0.00181, +0.00207] | 13/24 |
| `history1_lightgbm` | -0.00130 | [-0.00474, +0.00192] | 13/24 |
| `history_lightgbm` | +0.00000 | [-0.00277, +0.00253] | 7/24 |

### history_lightgbm paired (race_weighted)

| `history_lightgbm` minus | Mean Δ (race_weighted) | 95% CI | Candidate better in |
|---|---:|---|---:|
| `leader_rule` | -0.00867 | [-0.01473, -0.00341] | 16/24 |
| `condlogit` | -0.00022 | [-0.00380, +0.00367] | 15/24 |
| `lightgbm` | -0.00094 | [-0.00340, +0.00159] | 16/24 |
| `ebm` | +0.00013 | [-0.00308, +0.00330] | 10/24 |
| `lightgbm_f2` | +0.00013 | [-0.00245, +0.00267] | 13/24 |
| `history1_lightgbm` | -0.00129 | [-0.00253, -0.00024] | 13/24 |
| `scratch_winner` | +0.00001 | [-0.00252, +0.00277] | 18/24 |

### history_lightgbm paired (row)

| `history_lightgbm` minus | Mean Δ (row) | 95% CI | Candidate better in |
|---|---:|---|---:|
| `leader_rule` | -0.00889 | [-0.01508, -0.00352] | 16/24 |
| `condlogit` | -0.00022 | [-0.00379, +0.00364] | 15/24 |
| `lightgbm` | -0.00094 | [-0.00342, +0.00161] | 15/24 |
| `ebm` | +0.00015 | [-0.00316, +0.00343] | 11/24 |
| `lightgbm_f2` | +0.00017 | [-0.00241, +0.00274] | 13/24 |
| `history1_lightgbm` | -0.00130 | [-0.00254, -0.00023] | 14/24 |
| `scratch_winner` | -0.00000 | [-0.00253, +0.00277] | 17/24 |

## Forecast (pooled)

| Target | Metric | Persistence | Other baseline | `pretrain_only` | `pretrain_finetune` | `pretrain_smalllr` | `pretrain_frozen` | `joint_multitask` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Position | MAE | 0.283 | — | 0.338 | 0.721 | 0.379 | 0.338 | 0.346 |
| Position | RMSE | 0.860 | — | 0.679 | 0.980 | 0.694 | 0.679 | 0.703 |
| GapToLeader | MAE | 2.539 | trend: 2.738 | 2.139 | 5.395 | 2.793 | 2.139 | 2.166 |
| GapToLeader | RMSE | 5.955 | trend: 7.714 | 4.651 | 7.540 | 5.110 | 4.651 | 4.915 |
| PaceRel3 | MAE | 0.00218 | trend: 0.00264 | 0.00204 | 0.00490 | 0.00222 | 0.00204 | 0.00217 |
| PaceRel3 | RMSE | 0.00399 | trend: 0.00478 | 0.00355 | 0.00637 | 0.00374 | 0.00355 | 0.00384 |
| TyreLife | MAE | 1.493 | ageing: 0.552 | 0.554 | 3.746 | 0.854 | 0.554 | 0.817 |
| TyreLife | RMSE | 3.627 | ageing: 3.641 | 1.537 | 4.836 | 1.801 | 1.537 | 1.952 |
| StopIncrement | precision | — | 0.938 | 0.999 | 0.947 | 0.999 | 0.999 | 1.000 |
| StopIncrement | recall | — | 1.000 | 0.977 | 0.573 | 0.983 | 0.977 | 0.959 |
| StopIncrement | average_precision | — | 0.932 | 1.000 | 0.776 | 1.000 | 1.000 | 1.000 |
| PitEntry | precision | — | — | — | 0.096 | — | — | — |
| PitEntry | recall | — | — | 0.000 | 0.090 | 0.000 | 0.000 | 0.000 |
| PitEntry | average_precision | — | base rate 0.030 | 0.162 | 0.057 | 0.123 | 0.162 | 0.071 |

## Forecast race wins

| Races beating persistence | `pretrain_only` | `pretrain_finetune` | `pretrain_smalllr` | `pretrain_frozen` | `joint_multitask` |
|---|---:|---:|---:|---:|---:|
| Position MAE | 3/24 | 0/24 | 1/24 | 3/24 | 1/24 |
| Position RMSE | 21/24 | 7/24 | 21/24 | 21/24 | 21/24 |
| GapToLeader MAE | 21/24 | 0/24 | 12/24 | 21/24 | 22/24 |
| GapToLeader RMSE | 23/24 | 3/24 | 20/24 | 23/24 | 23/24 |
| PaceRel3 MAE | 16/24 | 0/24 | 10/24 | 16/24 | 11/24 |
| PaceRel3 RMSE | 23/24 | 1/24 | 19/24 | 23/24 | 21/24 |
| TyreLife MAE | 24/24 | 0/24 | 24/24 | 24/24 | 24/24 |
| TyreLife RMSE | 24/24 | 3/24 | 24/24 | 24/24 | 24/24 |

## λ selected

λ=0.25: 15 folds, λ=1: 4 folds, λ=4: 5 folds
