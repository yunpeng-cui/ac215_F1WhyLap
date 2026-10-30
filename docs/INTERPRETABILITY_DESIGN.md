# Explaining an in-race probability

Design only, written 2026-10-29. Nothing here is implemented. Scope for tonight was settled as
design and thinking; the explanation output is to be a standalone artifact rather than an API
change, because another workstream is editing `src/api-service/` and `frontend/` at the same
time, and no LLM is in the first version.

Three products need explanations, and they are not the same problem:

| | when | constraint |
|---|---|---|
| replay | the race finished long ago | everything can be precomputed |
| live | the race is running | incremental, and the future does not exist yet |
| agent | a viewer asks a question | must not answer with anything after the current lap |

---

## 1. What we can attribute exactly, and what we cannot

Both candidate models give an exact decomposition of a driver's **score**. Neither gives one of
the **probability**, and the gap between those two sentences is the whole design problem.

### The conditional logit is exactly linear

    score_i = w . x_i          contribution of feature j to driver i is  w_j * x_ij

No approximation, no sampling, no extra dependency. The weights are refitted per race by the
expanding window, so the contributions are the ones that model actually used for that lap.

### LightGBM is exact too, through TreeSHAP

LightGBM computes it natively with `predict(..., pred_contrib=True)`. For a tree ensemble
TreeSHAP is exact rather than sampled, so **no `shap` package is needed**. It returns one
contribution per feature plus a base value, summing to the raw margin.

### The part that is not exact for either

We do not report a score. We report

    P_i = softmax over the drivers running in that lap

so `P_i` depends on **every other car as well**. "Verstappen is at 70%" has at least two causes:
he is in a strong position, *and* nobody else is close. An attribution of his own score answers
the first and is silent on the second, while the number on screen contains both.

**Proposed resolution.** Report contributions relative to the field in that lap:

    relative_ij = w_j * (x_ij - mean_j over the drivers in that lap)

Because a softmax is invariant to adding a constant to every score, a feature that shifts every
car equally - track temperature, laps remaining, a safety car - contributes exactly zero to the
*relative* standing, which is the right answer and the one a viewer would agree with. "Everyone
slowed for the safety car" should not appear as a reason anyone's chances changed.

This is the first thing to ask the reviewer about, because it is a modelling choice dressed as a
presentation choice, and the same question applies to TreeSHAP's margin contributions.

---

## 2. Explaining the change is more useful than explaining the level

What a viewer wants after a pit stop is not "why is he at 12%" but "why did he fall from 31%".
For the conditional logit the score part is again exact:

    delta_score_i = w . (x_i,t - x_i,t-1)

but the probability change is not only that:

    delta_log P_i = delta_score_i - delta_log( sum_j exp(score_j) )
                    ^^^ his own doing      ^^^ what everyone else did

The second term is shared by every driver on that lap. **"He lost 15 points because he pitted"
is only true to the extent of the first term**; the rest is that the others did not pit. Both
numbers exist and both should be carried, because a commentary layer that reports only the first
will state a cause that is partly someone else's.

A worked case to keep in the tests: a driver pits under a safety car while the leader does not.
His own term is small - a pit stop costs little when the field is slowed - while the shared term
is large. A naive explanation credits his stop; the decomposition says most of it was the
leader's choice not to stop.

---

## 3. Sentences, without an LLM for now

The first version maps numbers to text by rule. This is not a placeholder for a language model;
it is the order the work has to happen in. **An attribution that is wrong does not become right
by being phrased fluently** - it becomes harder to challenge, because a confident paragraph
invites less scrutiny than a suspicious number.

Shape of the rule layer:

```
for each driver, each lap:
    take the k largest relative contributions, and the k largest changes since the last lap
    drop anything below a threshold in log-odds, so nothing is reported as a reason
        when it moved the answer less than the noise between races
    fill a sentence frame per feature family
        position / gaps      "has pulled four seconds clear of the car behind"
        tyre                 "is twelve laps into a set of mediums"
        pit                  "has stopped; the cars ahead have not"
        safety car           "the field has been neutralised"
```

Each frame names the feature family rather than the column, and carries the sign explicitly so a
rule can check that the sentence agrees with the number it came from. The check is worth having:
the failure mode of a template system is a sign flip that reads perfectly well.

The per-lap commentary the brief calls optional is the same machinery with the field-level view
instead of the per-driver one: what changed in this lap for anyone, ranked.

**What an LLM would add later**, once the numbers are trusted: variety of phrasing, and
combining several facts into one readable sentence. It should be given the structured
attributions and forbidden to introduce a fact that is not among them. That is checkable after
generation by matching entities and signs, which is the only part of "did it hallucinate" that
can be tested automatically.

---

## 4. The agent, and where the time boundary belongs

The agent must not reveal anything after the lap being viewed. There are two places to enforce
it and only one of them is a guarantee.

**In the prompt** - "do not mention future events" - is a request. It fails under a determined
question, a long context, or a paraphrase, and the failure is invisible.

**In the data layer** - the agent's tools cannot return a row after the current lap - is a
property. The agent cannot disclose what it was never given.

So: every tool the agent has takes the viewing position as a parameter, and filters before
returning. The existing Race Agent is a useful reference for the tool-calling shape, but its
tools read whole races, so they cannot be reused unchanged.

**Testing it.** The honest test is not to ask the agent nicely. Replay a finished race, position
the agent at lap 20, and assert that no string it emits contains anything only derivable after
lap 20 - the eventual winner's name where the leader differs, the final classification, a
retirement that has not happened yet. That can be generated automatically for every race in the
validation set, which turns "we told it not to" into a number.

An agent built this way can still be wrong about the present, which is a separate problem: it
should answer from the stored attributions rather than from its own reading of the data, so that
what it says and what the page shows cannot drift apart.

---

## 5. What this costs and what is still open

The attribution step is cheap for both models: a dot product per row for the linear one, a native
call for the trees. It can be computed once for every row of a finished race and stored beside
the predictions, which is what makes replay a lookup.

Open, in the order they matter:

1. **Is the relative-to-field framing the right one**, or is there a standard attribution for a
   competitive softmax that this is reinventing badly?
2. **How should the shared normalisation term be presented?** It is real, it is often large, and
   it has no natural sentence.
3. **TreeSHAP explains the margin, not the normalised probability.** Is the relative framing
   enough to bridge that, or does the tree model need a different treatment from the linear one?
4. **Is there a measurable definition of commentary quality**, or does it stay a human read?
5. **Does an explanation have to come from the deployed model?** The EBM is readable by
   construction and 38% worse. If post-hoc attribution on a better model is acceptable, that
   settles the EBM's role as a documented comparison rather than a candidate.
