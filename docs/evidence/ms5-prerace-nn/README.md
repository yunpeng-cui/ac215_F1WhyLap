# MS5 evidence: pre-race neural network experiment

Recorded on 2026-12-09, while the pre-race models were rebuilt for MS5 (`prerace-v0.5`). The question:
does a neural conditional logit beat the served pre-race models? It does not, so nothing was adopted.

| File | Shows |
|---|---|
| [nn_experiment.log](nn_experiment.log) | one line per configuration (hidden units, L2 penalty): win / podium Brier of the network alone and inside two ensembles |
| [nn_experiment.json](nn_experiment.json) | the same runs with every metric, the fitted temperature and the run time |

Produced by `src/model-trainer/run_prerace_nn_experiment.py`. The result table and the conclusion are in
[docs/modeling/prerace-expanding.md](../../modeling/prerace-expanding.md).
