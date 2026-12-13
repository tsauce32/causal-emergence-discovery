# Challenge a discovered graph

Which predictions survive a new environment? Does the sign of a selected
link replicate? Could the same observations arise from a hidden common cause?
The report answers those questions separately for each linked pair.

## Run a blind comparison

From a checkout, generate a panel and reserve the fourth site's full trajectory
for validation. Only the simulator's observed trial panel is used for testing.
The latent values, true relationships, treatment assignment and outcome play
no role in fitting or comparing construct forecasts.

```bash
python -m pip install -e .
python -m benchmarks.hard_panel.generate challenge --seed 771
ced constructs challenge/inputs/panel.csv challenge/inputs/study.json --graph --falsify --validation challenge/key/trial.csv --output theories.json
```

Use the [graph input requirements](graph.md). Validation needs the same numeric
wave grid, disjoint entity IDs and complete grouped indicators. The baseline-only
target CSV cannot test transitions. Use a fresh validation cohort if prior
choices depended on seeing the test data.

Omit `--validation` to reserve a quarter of the entities within each environment
before discovering groups or arrows (seed 17, rounded down with a minimum of
one). This tests new people in familiar environments. For an unseen site,
supply a separate panel. A site with fewer than 30 validation entities is
marked insufficient. Without an environment column there is one validation
group. The optional score export covers the input panel only.

The Python API is `falsify_graph(df, spec, validation=other_df)`. Omitting
validation uses the internal split. The result retains the development graph
and adds a `falsification` section. The original edges remain visible even if
their predictions fail. A rerun from a full dataset using the internal split
can produce a different development graph.

## Read a pair

For each selected pair A and B, the program fits four linear forecasts on
development data. Each predicts both next-wave scores using the current
scores, including own history, the other constructs outside the pair and
an intercept for each transition. Only the two cross-terms differ.

| Forecast | A predicts later B | B predicts later A |
|---|---|---|
| neither | No | No |
| forward | Yes | No |
| reverse | No | Yes |
| feedback | Yes | Yes |

These are local alternatives. They do not enumerate whole causal graphs.
The first selected direction defines forward. A feedback model may fit
a reverse coefficient near zero, so its survival alone gives little evidence
of feedback. The coefficients in `forecast_weights` follow `forecast_columns`.

For each validation environment, read the following results together.

* **Relative error.** Six paired comparisons use the difference in mean
  squared errors across the two endpoints and all transitions. Each entity
  contributes once. A positive interval for left minus right rules against
  the left forecast. The `outperformed` list collects those losing a comparison.
* **Systematic error.** For each of four endpoint regressions, multiply its
  residual by the current partner score and average within entity. A conditional
  mean forecast implies zero expectation. An interval excluding zero flags
  every forecast using that equation under `failed_calibration`. This checks
  one implication of calibration. A distribution or measurement shift can
  also break it.
* **Survival.** A forecast must pass both checks. All four may fail.
  `survivors_across_assessed_sites` is the intersection across tested sites.
  Check the status for skipped sites. No surviving forecast means the
  frozen alternatives failed to generalize, even if refitting could help.
* **Sign replication.** A separate graph estimate on each validation site
  reuses the development grouping, weights and proxy membership. Site
  centering, standardization and instrumental-variable estimation are local.
  A validation interval fully on the development side of zero replicates
  the sign. An interval wholly on the opposite side contradicts it. An
  interval spanning zero or weak instruments leaves it unresolved. This
  checks direction of change, not equality of effect magnitudes.

The normal intervals use an approximate 95% family level with a Bonferroni
adjustment for ten checks per pair plus one per selected arrow, multiplied
by the number of validation environments. They assume independent entities
and condition on the development fit. The [graph assumptions](graph.md)
also apply to sign replication. The method can have low power.

## Why a surviving theory can still be wrong

Suppose U, E and V are independent standard normal shocks. The delayed
common cause model gives X today as U + E and Y tomorrow as U + V.
The exact same Y equals 0.5 X + (U − E)/2 + V. The latter residual is
independent of X. A direct-effect model with that residual and a common
cause model therefore give the same observational distribution.

Under a targeted intervention increasing X by one unit while other pathways
stay fixed, the direct model predicts a 0.5 increase in Y. The common cause
model predicts no change. The report keeps this rival open and proposes
interventions in both directions. A real intervention must move the underlying
construct without an independent path to the target. Changing an indicator
alone may not do so.

## Reproduce the simulations

```bash
python -m benchmarks.hard_panel.falsify_check
```

Across seeds 121000–121029, 106 linked pairs reached the held-out fourth site
of the coupled benchmark. The development fit used 3,000 entities and validation
used 1,000. Both forward and feedback survived for 90 pairs, feedback alone
for eight, forward alone for three and no forecast for five. The independent
sign check replicated 13 arrows, left 13 intervals spanning zero and withheld
80 decisions for weak instruments. The site's randomized assignment targets
the outcome, so it supplies no intervention on the hidden constructs.

Separate two-construct controls used 2,000 people per site. A forward model
was learned in one site, then tested in five independent sites in each run.

| Validation mechanism | Result in all 30 runs |
|---|---|
| Stable | Forward and feedback forecasts survived. The sign replicated. |
| Link removed | Neither and reverse forecasts survived. The sign was unresolved. |
| Opposite sign | All forecasts failed and the sign was contradicted. |
| Direction reversed | All forecasts failed. The original sign was unresolved. |
| Feedback added | All forecasts failed, including the frozen feedback model. |

The reverse and feedback coefficients were learned before those mechanisms
appeared. Their failure illustrates why the report evaluates fixed predictions.
In a separate delayed-shock control the misleading forward sign replicated
in all 30 runs. The shared-cause alternative stayed open in every run.
