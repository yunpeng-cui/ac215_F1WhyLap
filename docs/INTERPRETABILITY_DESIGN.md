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
race, because one fit costs 59s. A run at every race is queued; until it lands, the comparison
above understates it rather than flattering it.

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

Pending: the EBM refitted at every race, and a paired comparison of it against LightGBM rather
than only against the conditional logit. If it holds up, the first version should be built on
the EBM and the question in this document becomes much smaller — normalisation only, with no
post-hoc attribution to validate.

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
