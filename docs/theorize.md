# Discover one testable rule

A high predictive score can coexist with an average treatment effect near
zero and large effects in opposite directions. The experimental `theorize`
command searches for a two-group rule that might reveal such a pattern.
It also works with an outcome alone. It uses the package's panel ordering,
feature roles and entity splits. It leaves the predictive ranking used by
`discover` intact.

## Choose the question before looking at the results

| Command options | Quantity estimated in each group | Interpretation |
| --- | --- | --- |
| Outcome alone | Mean follow-up outcome | Predictive association |
| `--intervention assigned` | Difference in mean change, arm 1 minus arm 0 | Unadjusted observational comparison |
| `--intervention assigned --randomized` | Same contrast, by original assignment | Estimated assignment effect under the declared design assumptions |

Each row in the source panel describes one entity at one time. Use a numeric
outcome, distinct ID and time columns, and unique entity times. Keep only
variables available before assignment as candidate inputs. In response mode,
the initial outcome must also be pre-treatment. Use one complete binary
assignment variable coded 0 or 1 at baseline. The response analysis rejects
a declared adjustment set or multiple interventions. It does not fit a
propensity model, adjust for confounders or infer random assignment.

Reserve randomized mode for independent entities individually assigned with
a common probability, consistent treatments, no interference and unbiased
follow-up. A randomized group, site or phased rollout needs a different
analysis. Switching the flag changes interpretation only. If the design is
uncertain, use the observational wording.

With no JSON spec, provide `--id-column`, `--time-column`, `--outcome` and
optionally `--intervention`. All remaining numeric columns are candidates.
Review for identifiers, leakage and implausible arithmetic. A study spec
allows exclusions and explicit types. The selected outcome's baseline is
eligible unless its role disallows use as a cause. Exclude other outcomes
measured after assignment. Arithmetic uses original units, so compare
differences and sums only where the scales are meaningful.

## Example

From a checkout with the package installed, run the following commands.

```bash
python examples/generate_theory_panel.py demo
ced theorize demo/panel.csv demo/study.json --intervention assigned --randomized --output evidence.json
```

Or use Python.

```python
from causal_emergence_discovery import TheoryConfig, load_spec, run_theory
from causal_emergence_discovery.panel import load_panel_csv

spec = load_spec("demo/study.json")
frame = load_panel_csv("demo/panel.csv", spec)
config = TheoryConfig(intervention="assigned", randomized=True)
report = run_theory(frame, spec, config)
print(report["narrative"])
print(report["locked_rule"], report["holdout"])
```

In the simulated seed-42 example, the selected rule is `demand > capacity`.
Of 500 reserved entities, 248 meet it and 252 do not. The estimated
difference between the two assignment effects is 4.09 points with an
approximate 95% interval of 3.74 to 4.44. The overall estimate is −0.005.
The example shows why the subgroup question is useful. It leaves open why
an effect varies. The search never reads the generator's mechanism metadata.

## How the evidence is produced

1. Take the first observation and the one `--lag` observations later per
   entity. The default lag is one. Later observations are ignored. Report
   entities without that visit separately. Never skip a missing label in
   favor of another visit. Reserve 25% of eligible entities by default.
2. Resolve numeric features on development data. Try each feature, then
   each pair's difference, product and sum in input order. Split each
   expression at zero and at its training median using strict greater-than.
   Each fold estimates imputation medians and cutpoints on training data
   only. Nonfinite and invalid numeric predictor values count as missing.
   All-missing training inputs cannot support a rule. Use `--univariate` for
   singles only. The default cap is 1,024 expressions including all singles.
   Increase `--max-expressions` to cover a wider table. Truncation favors
   earlier columns and is flagged in both outputs.
3. For each of three development folds, learn a pooled estimate and one
   estimate per group on training entities. On validation entities compute
   the observed quantity for each group. The gain is the average of
   `(observed - pooled)^2 - (observed - group_prediction)^2` weighted by
   validation group size. In response mode this scores differences in arm
   means of change, so high accuracy in predicting baseline levels cannot
   win on its own. Require `--min-cell` entities (default 20) per group and
   arm on both sides of every fold. Rank by mean fold gain, breaking ties in
   generation order. The top five are exploratory.
4. Require positive mean gain. Refit the winner on all development entities
   and freeze its input medians, threshold and predicted direction. Evaluate
   that rule once on the reserved entities. The reported difference is the
   true-group estimate minus the false-group estimate. Counts and means in
   the JSON are ordered by arm 0, then arm 1, or a single value for prediction.
5. Form approximate normal intervals with 1.96 standard errors. For the
   contrast, add independent cell sample variances divided by their cell
   counts, then take the square root. This is a large-sample approximation.
   Require the whole contrast interval to clear `--min-contrast` in the
   predicted direction. Set the margin in outcome units before analysis.
   The default margin is zero. Repeated exploration of the same holdout
   invalidates its role as an independent check. Use a fresh cohort for a
   new search.

## Reading an evidence report

`--json` prints the report. `--output PATH` saves it alongside the default
text display. The report includes the search budget, development alternatives,
the frozen rule, held-out counts, estimates, uncertainty and split positions.
Outer positions index the baseline cohort after ordering and lag selection.
Inner positions index its development subset.

| Status | Meaning |
| --- | --- |
| `supported` | The held-out difference cleared the prespecified margin in the predicted direction. |
| `not_supported` | The direction or magnitude did not survive the independent check. |
| `no_rule` | No eligible split improved on the pooled estimate or the selected rule failed refitting. |
| `not_evaluable` | The reserved sample could not support the calculation. No replacement rule or cohort was tried. |

Missing outcomes or invalid assignments in development stop the analysis.
The same errors in the holdout give `not_evaluable`. Data loss, limited
support, imputation and sensitivity to the candidate set can all affect
interpretation. Lack of support for a rule does not establish equal effects.
This workflow does not estimate causal graphs, latent mechanisms, CP or
emergent complexity. The narrative renders the recorded evidence directly.

## Repeat the simulation checks

```bash
python examples/check_theory_controls.py --replicates 100 --start-seed 10000
```

The three cases reuse the same seeds. Each has 2,000 entities and eight
noise features alongside baseline score, demand and capacity. Assignment
effects are +2 or −2 depending on the demand-capacity comparison, +2 for
everyone, or zero for everyone. The output counts every run and reports
which rules passed. These deliberately simple controls check recovery and
spurious subgroup claims for this particular design. They do not measure
power or error rates across arbitrary datasets.
