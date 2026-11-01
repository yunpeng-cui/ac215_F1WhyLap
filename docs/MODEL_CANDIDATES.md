# Ten ways to model in-race win probability, ranked

2026-10-29. Ranked by expected gain per unit of work **for this project**, given what the first
experiment measured: features fixed the late-race failure, but a single global linear fit cannot
absorb more of them without diluting exactly the behaviour that matters at the end of a race.

Three findings from the literature shape the order:

1. **A race is a choice among competitors, not N independent coin flips.** The standard model for
   "who wins out of N" is the Plackett-Luce / rank-ordered logit family, and it has already been
   applied to F1 finishing positions. Our current pipeline fits an independent binary model per
   driver and then divides by the lap's sum — a post-hoc patch for a constraint a conditional
   logit enforces by construction.
2. **In F1, the car dominates the driver.** A multilevel rank-ordered logit of 2014-2021 results
   attributes roughly **88% of the variance in race results to the constructor**. Our model has
   `TeamForm3` and nothing else at the team level.
3. **Complexity is not guaranteed to pay.** `iWinRNFL`, an in-game NFL win probability model,
   is a logistic regression on ten variables, is well calibrated, and its authors report that
   *more complex non-linear models on the same features gave no significant improvement*. Our own
   paired test already showed four feature sets that are indistinguishable from each other.

---

## 1. Conditional logit (softmax over the drivers in a lap)

**What.** Replace "one binary model per driver, then normalise" with one model scoring every
driver on a lap and a softmax across that lap. `P(driver i wins) = exp(s_i) / Σ exp(s_j)`.
Trained with cross-entropy against the actual winner: this is the top-one case of Plackett-Luce,
also called the rank-ordered or exploded logit.

**Why first.** It is the correct likelihood for the question being asked, it enforces "exactly
one winner" by construction instead of by division, it uses the features we already have, and it
is a change of loss rather than a change of system. It also naturally handles a varying field
size, which matters when cars retire.

**Cost.** Low. Same features, same harness; a custom loss over lap groups.
**Risk.** The podium target is no longer a simple softmax (three winners, not one) and needs a
top-k formulation.
**Evidence.** [Plackett-Luce for F1 finishing positions](https://projecteuclid.org/journals/bayesian-analysis/volume-13/issue-2/A-Comparison-of-Truncated-and-Time-Weighted-PlackettLuce-Models-for/10.1214/17-BA1048.pdf),
[multilevel rank-ordered logit for F1](https://pmc.ncbi.nlm.nih.gov/articles/PMC10660124/).

---

## 2. Gradient boosting with monotonic constraints (LightGBM / XGBoost)

**What.** Trees learn `gap × safety car` and `gap × laps remaining` without being told. Monotonic
constraints encode the facts we are certain of (a better position never lowers win probability),
which both regularises and makes the model defensible.

**Why second.** It is the direct answer to the measured failure. The first experiment showed a
linear model running out of capacity; this is the cheapest model class that has the capacity.

**Cost.** Low-medium. One factory function in the existing harness, plus tuning.
**Risk.** `iWinRNFL` is a real counter-example: non-linear models gave it nothing. Treat "trees
beat logistic regression" as a hypothesis to test, not a conclusion.
**Evidence.** [nflfastR uses XGBoost for play-by-play win probability](https://arxiv.org/pdf/2301.04001);
[monotonic constraints trade ~2-3% accuracy for interpretability in credit risk](https://arxiv.org/pdf/2512.17945).

---

## 3. Explainable Boosting Machine

**What.** A GAM of shape functions: one plottable curve per feature, plus a controlled number of
pairwise interactions.

**Why third.** Interpretability is a stated goal of this project, not a nice-to-have. An EBM lets
the UI draw *win probability against gap to leader, everything else held fixed*, with the driver's
current position marked on it. That is the model itself, not a post-hoc approximation like SHAP.

**Cost.** Medium: slower to fit than LightGBM, which matters across ~46 retrains.
**Risk.** Fit time may force a coarser retrain cadence.
**Evidence.** [EBM chosen over boosting in soccer for explainability](https://arxiv.org/pdf/2105.13778);
[EBM best-calibrated in an insurance comparison](https://arxiv.org/pdf/2503.21321).

---

## 4. Hierarchical driver and constructor effects

**What.** Random effects for driver and for constructor-season, with partial pooling, on top of
the race-state features.

**Why fourth.** The strongest single empirical claim in the F1 literature is that the constructor
explains about 88% of result variance. Our model expresses team strength only through
`TeamForm3`, a three-race rolling mean. Partial pooling also solves a live problem: 2026 has
rookies (Bortoleto, Hadjar, Antonelli) with almost no history, and pooling gives them the team's
prior instead of an extreme estimate.

**Cost.** Medium. A mixed-effects fit, or team/driver embeddings inside another model.
**Risk.** Must not leak: an ability estimate for race *i* may only use races before *i*, which the
expanding window already enforces if the effects are fitted inside the loop.
**Evidence.** [88% constructor variance](https://pmc.ncbi.nlm.nih.gov/articles/PMC10660124/),
[Bayesian state-space driver/constructor abilities](https://arxiv.org/abs/2608.04629).

---

## 5. Listwise learning to rank (LambdaMART), then softmax

**What.** Train to order the field within each lap (`rank:ndcg`), then softmax the scores into
probabilities.

**Why fifth.** `top_pick` is a ranking metric and is one of our headline numbers; this optimises
it directly rather than as a by-product of per-driver probabilities.

**Cost.** Low-medium; XGBoost supports it natively.
**Risk.** Ranking losses are not calibrated losses. The softmax step needs its own calibration,
and nothing in the search validated this two-step route for sport.
**Evidence.** [LambdaMART for road cycling race rankings](https://www.frontiersin.org/journals/sports-and-active-living/articles/10.3389/fspor.2021.714107/full).

---

## 6. A calibration layer, measured rather than assumed

**What.** Fit isotonic, Platt or beta calibration on the validation period, apply to test, keep
only what improves Brier and ECE.

**Why sixth.** Our failure is a calibration failure: the late-race ordering was fine while the
numbers were wrong. But this is a correction, not a model, so it belongs after a model worth
calibrating.

**Cost.** Low.
**Risk.** Real. One published walk-forward audit **rejected** isotonic because it raised Brier by
0.0119. Multiclass isotonic is also not a straightforward generalisation of the binary case.
**Evidence.** [rolling isotonic in football](https://journals.sagepub.com/doi/10.1177/22150218261416681),
[normalization-aware isotonic for multiclass](https://icml.cc/virtual/2025/poster/45363),
[calibration survey](https://www.researchgate.net/publication/370808870_Classifier_calibration_a_survey_on_how_to_assess_and_improve_predicted_class_probabilities).

---

## 7. Stage-aware modelling

**What.** Either explicit interactions with `RaceProgress`, or separate models per race stage,
or `RaceProgress` as a monotone-constrained split feature.

**Why seventh.** It targets the measured defect most directly of anything here. It ranks below
trees only because a tree model gets this for free; it becomes attractive if logistic regression
turns out to be hard to beat.

**Cost.** Very low.
**Risk.** Separate models mean less data each and a discontinuity at the boundaries.

---

## 8. Discrete-time hazard with competing risks

**What.** Model, for each lap, the hazard of each terminal outcome — win, podium, retirement —
and read win probability off the cumulative incidence function. Retirement is a competing event,
not missing data.

**Why eighth.** It is the only entry that treats a DNF correctly. We currently drop retired cars
from later laps and let the normalisation absorb the difference. It also gives a natural "chance
of not finishing" output, which is a genuinely useful thing to show on screen.

**Cost.** High: a different target construction and a different evaluation.
**Risk.** Largest redesign of any entry outside the simulator.
**Evidence.** [competing risks benchmarking framework](https://arxiv.org/pdf/2608.00271),
[dynamic prediction from a landmark time](https://arxiv.org/pdf/2608.14127),
[competing risks for goal timing in football](https://www.frontiersin.org/journals/sports-and-active-living/articles/10.3389/fspor.2024.1323930/full).

---

## 9. Monte Carlo race simulation

**What.** Simulate the remaining laps N times from the current state, with sub-models for lap
time, pit loss, overtaking and safety cars; count wins.

**Why ninth.** The best interpretability of anything on this list — "in 2,000 simulations he won
1,412, and in the ones he lost it was because the undercut worked" — and the only approach that
answers counterfactuals such as *what if he pits now*. It is ninth only because it is a different
project, not a different model.

**Cost.** Very high: several sub-models, each needing its own validation.
**Evidence.** [Pitwall: calibrated real-time Monte Carlo for F1, held-out Brier 0.0745](https://arxiv.org/abs/2607.06495).

---

## 10. Sequence models (LSTM / Transformer over laps)

**What.** Feed the lap-by-lap sequence to a recurrent or attention model.

**Why last.** The one published attempt on a comparable problem reports that its deep sequence
model *"performs not well around pit stop"* — precisely where we are weakest. With 187 races it
is also the entry most likely to overfit, and it is the least interpretable thing available, which
works against a stated project goal.

**Cost.** High.
**Evidence.** [Rank position forecasting in car racing: DeepAR struggles at pit stops](https://arxiv.org/pdf/2010.01707).

---

## Suggested experiment grid

Models 1-4 against feature sets F0 and F0+F1, in the existing harness, on the validation period:

| | F0 | F0+F1 |
|---|---|---|
| logistic regression (baseline) | done | done |
| conditional logit | | |
| LightGBM + monotone | | |
| EBM | | |

Eight runs at roughly five to ten minutes each. Keep F2/F3 out until a model that can use them is
found: the paired test says they add nothing to a linear model and cost accuracy late.

Two things to hold on to while running it:

- **Differences need testing, not reading.** The race-to-race spread of win Brier within one
  configuration is 0.0149, against between-configuration differences of about 0.0005. Twenty-four
  validation races is a small sample.
- **The late-race block is the real target.** Overall Brier is dominated by early and mid-race
  rows. A model that improves the average while losing to "the leader wins" in the final quarter
  has not solved the problem we started with.
