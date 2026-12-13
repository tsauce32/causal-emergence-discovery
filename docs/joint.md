# Two conditions, six explanations

Use `ced theorize --joint` when two conditions might matter together, including
when each looks uninformative in isolation. This experiment learns two binary
rules from baseline measurements. It compares predictions about a numeric
outcome and checks whether each baseline condition predicts the other at
follow-up. Each rule uses one or two columns. The pair must use disjoint inputs.

## Run the example

```bash
python -m pip install -e .
python examples/generate_joint_panel.py joint-demo
ced theorize joint-demo/panel.csv joint-demo/study.json --joint --intervention assigned --randomized --output joint.json
```

The same search is available in Python.

```python
from causal_emergence_discovery import TheoryConfig, load_spec, run_joint
from causal_emergence_discovery.panel import load_panel_csv

spec = load_spec("joint-demo/study.json")
data = load_panel_csv("joint-demo/panel.csv", spec)
config = TheoryConfig(intervention="assigned", randomized=True)
report = run_joint(data, spec, config, width=80)
print(report["narrative"])
```

For an observational panel, omit `--randomized`. Without a study spec,
supply `--id-column`, `--time-column` and `--outcome`. Without an intervention
the search predicts mean follow-up levels. With a binary intervention it
compares mean change in arm 1 with mean change in arm 0. The [single-rule
guide](theorize.md) describes baseline timing, required input quality,
exclusions, group sizes and design assumptions shared by both modes.
Keep all candidate inputs pre-treatment and ensure arithmetic expressions
have meaningful units. Review any missing-data patterns and post-treatment
attrition. The program cannot establish that an intervention was randomized.

## What the simulated study found

The seed-42 demonstration assigns 3,200 entities at random. The analysis
uses 2,400 for development and reserves 800. Of 940 eligible pairs of rules
it selects A (`support > 0`) and B (`demand > capacity`). The estimated
assignment effect across the reserved cohort is −0.17 points.

| Baseline state | Arm 0 | Arm 1 | Estimated assignment effect |
| --- | ---: | ---: | ---: |
| Neither | 94 | 108 | −2.55 |
| A only | 103 | 96 | −1.46 |
| B only | 110 | 104 | −0.35 |
| Both | 95 | 90 | +4.30 |

The gap associated with A is +1.09 points without B and +4.65 with B.
The difference between these gaps is +3.56 points, with an approximate
simultaneous interval of +2.66 to +4.46. The additive account predicts
zero for that contrast. All five restricted accounts contradict at least
one observed contrast. The unrestricted model makes no structural zero
predictions. Its four frozen numeric forecasts fall within their respective
holdout intervals.

B also predicts a 78.6 percentage point higher probability of A at follow-up
after equal weighting across initial A and assignment strata. The reverse
comparison is inconclusive. Neither condition was experimentally manipulated.
A shared cause could lead to the same temporal pattern. This analysis does
not identify mediation, a causal graph, latent traits or CE 2.0 emergence.

## What is selected before the holdout

1. Fix the baseline and follow-up observation by entity and lag. Reserve
   entire entities before learning any rule. Keep the same validation folds
   and training-only cutpoints and medians as the single-rule workflow.
2. Form zero and training-median splits for single numeric predictors,
   differences, products and sums. Each candidate must meet minimum cell
   counts on both sides of every development fold. No positive individual
   gain is required. The expression cap is 1,024 by default and follows
   input column order. The joint shortlist has a separate cap of 80 splits
   (`--joint-width` from 2 through 256). If exceeded, keep half by individual
   gain, rounded down, and sample the rest without replacement from the
   remaining eligible splits with the configured seed. This limits runtime
   while allowing weak individual predictors into the search.
3. Cross every disjoint pair on the shortlist. All four states must have
   at least `--min-cell` observations per arm in each training and validation
   fold. Compare forecasts of the four state means or arm differences with
   a single pooled forecast. Rank by mean reduction in squared error,
   weighted by validation cell size within each fold. Require positive
   improvement. Ties follow enumeration order. Freeze the winner on the full
   development cohort. Search limits and counts appear in `search`.
4. For each of six models, project the four training-fold estimates onto
   its allowed contrasts and an intercept using equal state weights.
   Compare with validation estimates using observed state frequencies.
   Prefer the smallest penalized loss. The heuristic cost per non-intercept
   term is the mean of the four development cell squared standard errors
   times ln(development sample size) divided by four. This discourages
   extra terms that only fit noise. It is a ranking heuristic, without
   a model-probability interpretation. Refit all six numeric forecasts
   on development data, and freeze the preference before testing.

## What could falsify each account

For cell values in order 00, 01, 10, 11, the A contrast averages the two
true-minus-false gaps for A, equally weighting the levels of B. The B
contrast is symmetric. Interaction equals 11 − 10 − 01 + 00, using cell
values. The interaction-only model permits a common intercept and a gap
between matching and opposing states, as in an XOR relationship.

| Model | Contrasts required to be zero |
| --- | --- |
| Pooled | A, B and interaction |
| A only | B and interaction |
| B only | A and interaction |
| Interaction only | A and B |
| Additive | Interaction |
| Full | None |

The report separates three questions.

- **Joint support.** Both main contrasts, or the interaction, must replicate
  their development directions past the prespecified `--min-contrast`
  margin. A positive search score alone is insufficient.
- **Structural contradiction.** A required zero contrast outside its held-out
  interval contradicts that restriction. A model that survives remains
  possible. The full model is structurally unrestricted.
- **Forecast accuracy.** A frozen numeric prediction outside its held-out
  cell interval is logged as a forecast miss. This checks the fixed number,
  without claiming the underlying model family is false.

Joint support can coexist with a failed preferred explanation. The procedure
never substitutes a rival or a different rule after observing the holdout.
If no pair qualifies, it returns `no_rule`. Insufficient held-out cell
support, incomplete targets or invalid assignments produce `not_evaluable`.

## Temporal checks and uncertainty

Apply the same locked rules to the reserved entities at the selected follow-up.
For each target, compare its probability across levels of the other baseline
rule, equally weighting strata of the target's own baseline and, when used,
assignment. Also compare arms after equal standardization over the four
baseline states. The arm contrast can be interpreted as an assignment effect
only under the stated trial assumptions. An explicit `allowed_as_effect: false`
or missing follow-up inputs suppress the affected transition check. They
never change the selected outcome model.

Use approximate simultaneous 95% coverage with a fixed Bonferroni family of
23 bounds. These cover four outcome cells, three outcome contrasts and up to
16 follow-up event probabilities. Outcome bounds use independent cell sample
variances with normal critical values. Transition bounds use Wilson intervals
combined conservatively by endpoint subtraction. The JSON also contains
pointwise `approximate_95` fields for descriptive estimates. They do not
determine joint support. The approximation can be unreliable for small,
clustered, highly skewed or dependent samples. The correction does not cover
reusing the holdout after changing specifications.

## Reproduce the controls

```bash
python examples/check_joint_controls.py --replicates 50 --start-seed 24000
```

Each case uses the same 50 seeds. The generator always includes a temporal
link from demand exceeding capacity to later support. The labels below
refer to the assignment effect on score change. The planted expressions
are in the search space and the signals are strong.

| Simulated effect | Joint support | Interaction excluded zero |
| --- | ---: | ---: |
| Two main effects plus interaction | 50/50 | 50/50 |
| Two additive effects | 50/50 | 0/50 |
| Pure interaction | 50/50 | 50/50 |
| One condition only | 1/50 | 0/50 |
| Zero effect | 0/50 | 0/50 |

All 150 two-condition cases recovered the planted expressions and supported
the forward temporal association. None supported the reverse. In the
single-condition case at seed 24005, development preferred A alone. A
chance difference in the held-out cohort also supported B, a spurious rule
combining support and noise. The report records the disagreement. This is
a false positive and a reason to replicate on new data before acting.
These controls do not establish performance in other populations.
