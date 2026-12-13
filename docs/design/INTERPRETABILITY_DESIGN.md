# Explaining an in-race probability

Design only, written 2026-10-29 and revised the same evening after review. Nothing is
implemented. The output is a standalone artifact rather than an API change, because another
workstream is editing `src/api-service/` and `frontend/`; no LLM in the first version.

The organising principle, from the review: **one explanation service covers the whole
computation — field state, model output, normalisation, final probability — and the commentary
and the agent consume only what it publishes, under a time boundary.** They never reach past it
into the data.

Two things were wrong in the first draft and are corrected below, because both were load-bearing:

1. **The two models do not share a score space.** We normalise `q_i / sum_k q_k`. For the
   conditional logit `q_i = exp(w·x_i)` so `z_i = w·x_i`. For LightGBM `q_i = sigma(m_i)`, so
   `z_i = log sigma(m_i)` and **not** the raw margin. The same softmax decomposition cannot be
   applied to both models' raw outputs.
2. **"Relative to the field mean" explains the wrong quantity.** `w_j (x_ij - mean_j)` exactly
   explains `log p_i` minus the *geometric* mean of the others' log-probabilities, not the win
   probability. It also discards the shape of the competition: one strong rival and many weak
   ones can share a mean with a uniformly mediocre field and mean something quite different.

A consequence of (1) worth keeping: in the purely linear conditional logit a feature that takes
the same value for every car in a lap — a safety-car flag, track temperature, race progress —
cancels in the softmax and moves nobody. It can only act through interactions, through values
that differ between cars, or through non-linearity. **This does not transfer to LightGBM**,
where a common shift in `m` survives `log sigma`. The service should assert the cancellation
holds for the linear model rather than assume it.

---

## 1. What to decompose

Two objects are exact and both are worth publishing, for different questions.

**Against a named rival** — "why is Verstappen favoured over Norris":

    log(p_i / p_k) = z_i - z_k = sum_j w_j (x_ij - x_kj)        (conditional logit)

**Against the field** — the log-odds of the number actually on screen:

    logit(p_i) = z_i - log sum_{k != i} exp(z_k)

The second term is a log-sum-exp over the rivals, not an average. That is the correction: a
single very strong rival dominates it in a way a mean cannot express.

For LightGBM, TreeSHAP stays, but with its scope stated. It decomposes `q_i` — one car's binary
probability — under a chosen output, background and feature-dependence assumption. **It does not
decompose the normalisation we apply afterwards.** So it is kept for feature-level evidence and
debugging, and the field-level explanation is computed separately on `z` as above.

---

## 2. Explaining the change, exactly and in percentage points

The useful question is why the number moved, not why it is what it is. Hold the model version
and the eligible set fixed, and define

    a_t = log q_{i,t}                  b_t = log sum_{k != i} q_{k,t}
    p_{i,t} = sigma(a_t - b_t)

so

    delta logit(p_i) = delta a - delta b

exactly: what this driver's output did, and what the rest of the field's did. Note `a` already
contains relative features — gaps, field strategy — so it is **not** "purely his own doing", and
the sentence layer must not claim that.

For percentage points, treat `a` and `b` as two players in `F(a, b) = sigma(a - b)` and take the
Shapley value over the two orders of updating:

    C_driver = ½[ F(a1,b0) - F(a0,b0) + F(a1,b1) - F(a0,b1) ]
    C_field  = ½[ F(a0,b1) - F(a0,b0) + F(a1,b1) - F(a1,b0) ]
    C_driver + C_field = p1 - p0

Four evaluations of a sigmoid, exactly additive. The worked case to keep as a test: a driver
pits under a safety car while the leader stays out. Naive commentary credits the stop; the
decomposition should show much of the move sitting in `C_field`.

**Units.** A move from 62% to 47% is **15 percentage points**, not "a 15% fall". The sentence
templates enforce this, because it is the kind of error that reads fine and is simply wrong.

Going below the two blocks — "how much was the pit stop" — needs a path integral along
`s_k(alpha) = s_{k,0} + alpha * delta s_k`, in the spirit of integrated gradients, summing over
features to `delta p_i`. It is worth noting what that buys and what it does not: the interpolated
states are not states a car can be in, since tyre compound, position and the pit flag are not
continuous. It remains a decomposition of the model along a chosen path, not a physical account.
For LightGBM the same thing is better done as grouped Shapley over a handful of meaningful
blocks (position and gaps, pace, tyres and stops, race control) on the full model-plus-
normalisation function.

**Not allowed:** subtracting one lap's TreeSHAP values from another's and calling the difference
a contribution in probability points. That difference reconstructs a change in margin, not in
the normalised probability.

Three things leave this machinery and get their own channel, because interpolating them is
meaningless:

| event | handled as |
|---|---|
| retirement, reinstatement, any change of the eligible set | an eligibility change, stated plainly |
| a new model version | "same model, new data" and "same data, new model", computed separately |
| a corrected or late-arriving record | a data revision, never narrated as something that just happened on track |

---

## 3. Sentences: separate what may be said from what may be inferred

The pipeline is: predict and attribute, build structured evidence, choose which facts are
expressible, render by template, verify, publish — and fall back to the template if verification
fails.

The division that matters:

| kind | may say | may not derive |
|---|---|---|
| observation | "pitted on this lap, P1 to P4" | "that was a strategic error" |
| model attribution | "position and gap changes lowered the prediction" | "the stop cost 15 points of real win probability" |
| domain knowledge | "a stop generally costs time" | "this stop cost exactly N seconds" |

The second column of row two is the trap: **a decomposition of the model is not a causal effect
in the race.** Nothing in the attribution licenses a counterfactual.

No LLM in the first version, and that is an ordering rather than a placeholder: an attribution
that is wrong does not become right by being phrased fluently, it becomes harder to challenge.
When one is added, it should return `claim_id + template_id`, with the numbers and names filled
in by code. Free phrasing is allowed only if every sentence is checked against the evidence it
claims — **a citation attached is not a citation that supports the sentence.** Sign checking
alone is not enough either: a negative tyre contribution does not support "poor tyre management
ruined his race".

Measurable, which it has to be to improve:

```
numeric accuracy        numbers, signs, units, driver names, lap numbers
evidence support rate   每 atomic claim 是否有允许的证据
unsupported causal rate 因果断言占比
coverage                最大的正负贡献和集合变化有没有被漏掉
correct abstention      数据不足时有没有承认不知道
latency and repetition  跟得上更新吗，是不是每圈重复同一句
```

The atomic-fact decomposition idea is borrowed from FActScore, but the verification source is the
current evidence pack and nothing else.

---

## 4. The time boundary: `as_of`, not `lap <= current`

`lap <= current_lap` is not sufficient. Drivers are on different laps at the same moment, records
arrive late, and records get revised. The boundary is a server-assigned `snapshot_id` with an
`as_of` timestamp, and every record carries two times:

    event_time     when it happened on track
    available_at   when our system first held this version of it

A faithful replay of what was knowable at `T` requires **both** `event_time <= T` and
`available_at <= T`, and the version of the row that was current then. Otherwise a lap-30 record
corrected at lap 40 quietly appears in the lap-30 explanation. This is a point-in-time join.

Enforcement:

- the server binds race, snapshot and cutoff; the agent cannot widen its own scope;
- every tool obeys the same rule, including any search or document lookup;
- the agent process holds credentials for the restricted service only, never the full parquet;
- `won`, final classification, final retirements and whole-race summaries are **absent from the
  live schema**, not filtered out of it;
- cache keys include race, cutoff snapshot, model version and explanation version;
- stepping back in a replay isolates or rebuilds the conversation memory, so a summary written
  at lap 60 cannot return at lap 20;
- precomputed replay explanations are generated through the same restricted interface, snapshot
  by snapshot, so the two paths cannot diverge.

Two futures that are easy to miss:

1. **In the model and the background.** A model trained on the whole season, or a SHAP background
   drawn from future rows, is not a replay of what the system would have said. Fine as analysis,
   dishonest if presented as the live system.
2. **In the language model's own memory.** It may know who won a 2024 race from pretraining. No
   data isolation removes that. Restricting output to evidence-supported claims, template
   fallback, and — where it matters — rendering with anonymised entities that code substitutes
   back, all reduce it. None of them is a proof.

### The test that matters

**Prefix invariance.** Take two datasets identical before `T` and different after it — different
later laps, different winner, different retirements. Everything produced at `T` must be
byte-identical: predictions, evidence pack, tool returns, publishable claims. Compare the
deterministic artifacts, not free text, which varies with sampling.

Around it:

- canary strings planted in the future data, asserted absent from every tool return and answer;
- a prompt that asks the agent to look up the final result, asserted refused at the tool layer;
- visit lap 60, return to lap 20, check the cache and the memory;
- add a late revision to an old event, assert the earlier snapshot is unchanged;
- delete evidence and check the system abstains rather than filling the gap from memory.

These prove the implementation satisfies stated invariants. They do not prove free text is
untouched by a language model's prior knowledge. If that guarantee is needed, the published text
has to come from deterministic rendering of verified facts.

---

## 5. The EBM, reassessed

**The 38% figure this section was built on was wrong.** It came from a single-fold probe. Under
the expanding window the EBM scores 0.01996 over all laps and 0.01062 in the closing quarter,
against the conditional logit's 0.01934 and 0.01068 — and paired race by race the difference is
t = -0.51 and t = -0.11, with both bootstrap intervals containing zero. On the closing quarter
it is **better on 16 of 24 races**. It is not measurably worse than the best model we have.

It carried a handicap while scoring that: it was refitted every fourth race rather than every
race, because one fit costs 59s. **That run has since landed** (2026-10-30 01:10), and the
handicap was real: refitted at every race the EBM scores 0.01876 over all laps and 0.00940 in
the closing quarter, which makes it the best configuration on the board rather than the fourth.

This is the third time a single-fold probe exaggerated a difference tonight — F4's damage read
18-40% on one fold and 7-13% in the expanding window, and this read 38% against 1.7%. The
pattern is consistent enough to state as a rule: **a single fold is for finding parameter ranges
and ruling out disasters, not for sizing the gap between two models.**

So the choice is no longer "readable but 38% worse". It is between an inherently additive model
and post-hoc attribution on a tree model, at a cost in accuracy that has not been shown to
exist. That tilts it, and the review's reasoning — "not worth that loss for readability" —
was answered on a premise that turned out to be false.

One caution survives, and it is the reason this is not yet a decision: **its additivity lives in
score space too.**

    s_i = beta_0 + sum_j f_j(x_ij)

Once we normalise over the field, it faces exactly the same competition dependence as everything
else, and still does not hand out "this feature was worth N percentage points". Being readable
is not the same as being an explanation of the number on screen.

What a viewer actually needs is none of those things:

- the explanation describes the model that is deployed and the probability that is displayed;
- the rivals' movements are included;
- the numbers can be rechecked;
- the reference point and method are fixed;
- a small change does not produce a dramatic sentence;
- when the data is thin it says so.

LightGBM plus TreeSHAP can be part of that, but **stable and reproducible is not sufficient — it
has to be faithful to the whole pipeline.** An explanation that reliably omits the normalisation
is reliably misleading. And this is where the EBM's advantage is real rather than aesthetic:
there is no gap between the model and its explanation to bridge, because the shape functions
*are* the model. The normalisation still has to be handled, but only once, rather than once for
the model and again for the attribution method layered over it.

**Both pending items are now closed, and they close in the EBM's favour.** Paired race by race
against the best LightGBM (F0+F1+F2, 100 trees), over the 24 validation races:

| | LightGBM | EBM | paired difference | t | EBM better on |
|---|---|---|---|---|---|
| all laps | 0.01818 | 0.01819 | -0.00000 | -0.00 | 15/24 |
| closing quarter | 0.00933 | 0.00867 | +0.00066 | +0.60 | 16/24 |

Both bootstrap intervals contain zero in both stages, so the honest statement is **no measurable
difference in either direction** — not that the EBM wins. But that is the statement the choice
needed: the accuracy cost of the inherently additive model is zero as far as 24 races can see,
so the first version should be built on the EBM, and the question in this document becomes much
smaller — normalisation only, with no post-hoc attribution to validate.

One caveat to carry forward, since it is the same caveat as everywhere else tonight: in the
closing quarter 56% of the total movement sits in three races, and the largest single one is
2024 round 14, the Belgian GP that was decided in scrutineering. The difference is not just
small, it is concentrated.

---

## First version, scoped

1. Decompose the change in final probability between adjacent snapshots of one model version,
   with eligibility changes and data revisions on their own channels.
2. Roll fine-grained attributions up into a few defensible state groups.
3. Publish deterministic templates; add verified LLM phrasing afterwards.
4. One time-gated evidence service behind all three products, with the prefix-invariance test in
   CI.

That answers "why did the model change its mind this lap" reliably. "What if he had not pitted"
is explicitly out of scope: it needs assumptions and a state simulator, and belongs to
counterfactual analysis rather than to explanation.

---

## 6. What is implemented (2026-10-30)

All three of the shortlisted models are covered, in `src/model-trainer/explain/`:

```
scores.py     one adapter per model: the additive score and the parts it is made of
decompose.py  the exact arithmetic of the normalisation, shared by all three
pack.py       the two publishable objects, and the evidence pack
render.py     deterministic sentences, built from a pack and nothing else
```

`scripts/explain_race.py` runs the whole thing over one race, fitting on strictly earlier races
through the backtest's own factories, walking the race forwards one lap at a time.

### The device that made all three exact

Section 2 forbids subtracting one lap's TreeSHAP values from another's and calling the
difference a contribution in probability points. That prohibition stands, and the implementation
does not violate it - but it turned out there is an exact route to the same place, which the
design did not have.

Write the model's additive score as `m` (the linear score, the tree margin, the sum of shape
functions) and `z = log q` as before. `z` is a function of `m` alone, so for any two states

    delta z = c * delta m          with     c = (z1 - z0) / (m1 - m0)

and `c` is a single scalar per driver, computable in closed form. The whole non-linearity of the
link collapses into it. Because every model's `delta m` splits exactly into per-feature parts -
`w_j delta x_j`, `delta phi_j` from TreeSHAP, `delta f_j(x_j)` from the shape functions - the
rescaled parts `c * delta phi_j` still sum to `delta z` exactly. The difference is taken in
margin space, where it is exact, and only then carried into score space.

The same device works across *drivers* rather than across time, which is what makes the pairwise
margin against a named rival decompose exactly for the two models with a link function:
`c_ik = (z_i - z_k) / (m_i - m_k)`.

So the exact chain, end to end and for all three models:

| step | what guarantees it |
|---|---|
| `delta p = C_driver + C_field` | two-player Shapley on `sigmoid(a - b)`, four evaluations |
| `C_field` into departures / movement / arrivals | a telescoping sum over the eligible set |
| movement across rivals | integrated gradients on a log-sum-exp, then rescaled to the exact total |
| `delta a` and each rival's `delta z` into features | additivity of the score, carried by `c` |

One step is **not** a value but an allocation, and is labelled as such in every pack
(`"allocation": "proportional-within-block"`): turning a feature's share of `delta a` into
percentage points divides `C_driver` in proportion to it. There is no division of the points
that is both exact per feature and additive, because `sigmoid` is not linear. The block totals
are exact; the split inside a block is proportional. When the parts largely cancel, the
proportions are meaningless and `Allocation.cancelled` is set, the points are zeroed, and the
sentence layer says so instead of printing a large number.

### What the three cost, in practice

This is the clearest form the EBM-versus-LightGBM argument has taken:

| model | where the parts come from | needs a method validating |
|---|---|---|
| conditional logit | `w_j * x_ij`, off the coefficients | no |
| EBM | `f_j(x_ij)`, off the shape functions | no |
| LightGBM | TreeSHAP over the fitted trees | yes |

Only the third has a step that could be wrong while the model is right. It is cheap - LightGBM
computes exact tree SHAP itself, so no extra dependency and no sampling - but it is still a
layer with its own assumptions sitting between the model and the sentence.

### Tests

`tests/test_explain_decompose.py` (18) holds the arithmetic to floating point, including the
worked safety-car case from section 2 and the check that the field term is a log-sum-exp rather
than a mean. `tests/test_explain_models.py` (28) runs the same assertions through all three
fitted models. `tests/test_explain_render.py` (19) guards the three mistakes that read well and
are false: the wrong unit, a causal claim, and a confident sentence built on cancelled parts.
`tests/test_explain_boundary.py` (4) is prefix invariance: two futures that agree before the
cutoff produce byte-identical packs for every snapshot at or before it, with a canary name
planted in the future and asserted absent.

### Not implemented

The point-in-time join on `event_time` and `available_at` (section 4) is not here. This package
is deterministic given its inputs, which is the property that makes the join worth doing, but
the join itself belongs to whatever feeds snapshots in and is still to be built. Nor is there a
language model, by the ordering in section 3.

---

## 7. Evidence pack v2 (2026-10-30, afternoon)

The first version answered "which features moved the number". Read on a real race it turned out
to answer only that, and a reader cannot check it: nobody can verify "position and gap were the
largest negative contributions". They can verify "P2 to P5, gap 2.1s to 18.4s".

So a pack now carries four layers, and the sentence layer renders them in this order:

| layer | answers | source |
|---|---|---|
| observed | what the raw inputs did | `observed`: before, after, delta, missing |
| model response | what this model's displayed probability did | `probability`, `blocks` |
| main signals | which inputs carried it | `driver_features`, `rival_features` |
| what to watch | which named variable to follow | derived from the signals, never generated |

**Output is English by default.** Not a frontend choice: the agent's context, the cached packs
and the downloaded results all read the same strings, so translating in the page would leave
three other surfaces in another language.

### What v2 fixed that v1 got wrong

**A rival's share is not his win probability.** A driver on 70% with a rival on 20% gives that
rival a 67% share of the probability the leader does not hold. Published alone it reads as "he
has a 67% chance" - wrong by a factor of three. Both numbers are now in the pack
(`threats[].share` and `threats[].probability`) and the sentence says which is which, with the
qualifier stated once rather than repeated after every rival.

**"His own situation" was not accurate.** That block contains gaps to other cars and the field's
strategy, so it is not purely his own doing. It is now "changes in this driver's own input
signals".

**A truncated list that still adds up is a lie of omission.** Five features shown out of
thirty-seven, summing to the block total, reads as though those five are the move.
`driver_features.other` carries the remainder and the sentence states it.

**A small net change is not a quiet lap.** v1 returned early below half a point, which hid the
most interesting lap of a race: a pit stop and a safety car cancelling out. The pack now carries
`offsetting` - the sum of the absolute signal moves - and a lap with a near-zero net move but a
large gross one is explained rather than reported as steady.

**`verify()` passed NaN.** It compared a reconstruction error against a tolerance, and
`nan > tolerance` is False, so a model that produced nothing at all was certified correct. The
first sign would have been a blank number on screen. Finiteness is now checked first.

**The observed line is ordered by the model's ranking, not by raw size.** Raw sizes are not
comparable across units: a tyre twenty-three laps younger is a bigger number than a gap sixteen
seconds wider, and says much less about the move.

### Same model, shown rather than claimed

The replay explanations are regenerated by refitting with the same configuration and training
cut - `backtest.py` does not persist its per-race models, so there is no file to reuse. That
would be "same configuration", which is not checkable. So `explain_race.py --verify-against`
compares every regenerated probability against the published artifact and **refuses to write**
on any mismatch:

```
2024 round 20, condlogit   1213 of 1213 probabilities reproduced to 1e-6
2024 round 20, lightgbm    1213 of 1213 probabilities reproduced to 1e-6
```

This is an empirical check, not a provenance guarantee, and the page should say so in those
words. True provenance needs the backtest to save each race's model; that is a re-run of all
three backtests and is not done.

`data/artifacts/release.json` is the one list of what is published: feature set, hyperparameters,
seed, training cut, data version, a sha256 for every published file, whether a replay artifact
exists at all, and the verification counts above. It exists because "which three models" had
been living in four places at once - and within a day they disagreed, with the registry offering
an EBM that had no artifact to draw.

---

## 8. SHAP factors and plain language (2026-11-10)

The packs answered "which inputs moved the number" for someone who can read thirty-eight input
names. A viewer cannot, and neither the commentary nor the agent could see the replay
explanations at all - the agent had no tool for them. This section adds one layer on top of the
exact chain in section 6, changes nothing underneath it, and makes every reader consume it.

**What is computed.** `explain.pack.shap_summary` runs inside the same lap-by-lap walk and sums
*every* input's part, not the five largest the pack keeps:

| block | what it is | exact? |
|---|---|---|
| `driver.points`, `field.points` | the two-player Shapley split of the change in the displayed probability | yes |
| `driver.factors` | the driver's points over every input, by its SHAP value of the score (TreeSHAP for LightGBM; for the conditional logit and the EBM the SHAP values are the coefficient and shape-function parts themselves), summed into factors | the block total is; the split inside it is the proportional allocation of section 6, labelled as such |
| `field.rivals` | each rival's share of the field block, with its own factors | yes, as in `explain_change` |
| `versus` | the gap to the main rival in score space, split over factors | yes - it sums to `z_i - z_k` |

**Factors.** `explain/shap_view.py` maps every input to one of seven: place on track & gaps to
other cars, recent lap times, tyre age & pit stops, safety car / flags, laps left, starting spot &
team form, weather & track temperature. An EBM
interaction is split evenly between its two inputs' factors,
the usual convention for SHAP interaction values. A test fails if any labelled input has no
factor, because an input in "other" can never be named as a reason.

**Plain sentences.** `shap_view.plain` writes two to five sentences from the summary: the change
in percentage points, whether the driver or the other cars moved it, the factors that pushed it
up and down, what a viewer can check on the timing screen (position, gap, tyre and age, a stop,
the safety car), and the biggest rival with the factor on which each is stronger. The rules
of section 3 carry over and are tested: points not percent, no causal verbs, and a cancelled
block is said to have cancelled instead of being given a size. The wording is short and direct
after viewer feedback: the number first (`Sainz: 26.5% → 30.9% chance to win (+4.4 pts).`), then
`Main reason:`, `Helped by ...`, `Held back by ...`, `Now:` and `Biggest rival:`, never "the model
rates / gives / predicts" - the panel already says whose number it is. A factor is said as what
happened on track ("moving up from P2 to P1", "tyres a lap older") only when that event's
direction agrees with the effect: a factor bundles many inputs and its net effect can run against
the one a viewer notices, and "held back by closing the gap" reads as nonsense. Otherwise the
factor is named with the car's numbers ("place on track & gaps to other cars - P3, 1.1s behind
the leader"). The rival comparison quotes both cars ("ahead on the road (P1 vs P3)"). Standard library only, so the API
loads it by file exactly like `render.py`.

**Who reads it.** The explanation endpoint returns `plain`, `factors` and `shap` beside the
technical `lines`; live snapshots get the same. The Why panel shows the plain sentences and a
factor bar chart to everyone, and the technical lines under a fold to viewers who chose
"familiar" in Settings. The commentary is one line per lap - the lap's biggest change only, at
most 20 words - and waits up to four seconds for the lap's explanation so that line can say what
it did to the win chance; the explanation itself stays in the Why panel. The panel's bars are the driver's own factors
and, beneath them, the other cars (the two rivals who moved this driver's number most and the rest
of the field), with the total underneath: drawing only the driver's own part left a headline of
+2.4 pts over bars summing to +0.6, and viewers asked where the rest went. The agent has a new
tool, `get_driver_explanation`, gated at the viewer's lap like the snapshot tools, and its prompt
says to answer every "why" from it.

**Pre-race.** The pre-race win probability is a softmax over three classes, so the coefficients
are not SHAP values of it. With three or ten inputs nothing needs approximating:
`prerace_shap.win_shap` evaluates every coalition (at most 1,024) and computes the Shapley values
exactly, in probability, against an average training entry. `train_prerace.py` checks that the
reference plus the values rebuilds every row's probability and writes `shap.parquet`.

**Regenerated, and where it could not be.** The packs were rebuilt with
`scripts/regenerate_explanations.sh` (`make explain`), which refuses to write any race whose
refit does not reproduce the published probabilities to 1e-6:

| model | races written with SHAP | refused by the reproduction check | probabilities reproduced to 1e-6 |
|---|---|---|---|
| condlogit | 15 | 3 (R06, R09, R12) | 16,392 |
| lightgbm | 18 | 0 | 19,732 |
| ebm | 1 | 17 (R01, R02, R03, R04, R05, R06, R07, R09, R10, R11, R12, R13, R14, R16, R17, R20, R24) | 1,058 |

The refusals are the check working, not noise to be tolerated. The EBM refit on this machine does
not reproduce the published EBM probabilities (one race of eighteen does); the likeliest reason is
that the published artifacts were fitted on another platform, which has not been confirmed. Three
conditional-logit refits land between 1e-5 and 3e-3 away from the published numbers. Those races keep
their version-2 packs, and `shap_view.summary` derives the factors from the five largest inputs
each kept, reporting the remainder as "other inputs". Coarser, still the model's own numbers, and
marked `derived` in the response.

The six 2024 races that had no packs at all (rounds 8, 15, 18, 21, 22, 23; `docs/guides/REPLAY_BACKFILL.md`)
had only ever been tried with the conditional logit. LightGBM reproduces all six (6,846 probabilities
to 1e-6), so they now have LightGBM packs and every 2024 replay race can be explained. Run on the same six,
the conditional logit reproduces round 18 only and the EBM round 22 only; those two packs are added
as well. Where the
selected model has no pack, the Why panel and the agent show LightGBM's and say whose it is.
