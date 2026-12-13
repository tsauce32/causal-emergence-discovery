# causal-emergence-discovery

`causal-emergence-discovery` is an experimental toolkit for ranking candidate
macro representations of longitudinal tabular data.

Given a dataset with an entity ID, a time column, and user-described variables,
the library searches for higher-level representations using predictive fit,
validation specificity, score dispersion, and compression preferences.

The library does **not** establish causal emergence or identify causal truth
from arbitrary observational data. Its ranking score is a heuristic preference
over candidate representations. Predictive R² comparisons are descriptive and
are not causal effects or formal causal-emergence evidence.

## Discover constructs from measurements

[Group numeric indicators](docs/constructs.md) without specifying the number
of groups. Save the fitted weights and score each entity at every wave.

```bash
python -m pip install -e .
python -m benchmarks.hard_panel.generate construct-demo
ced constructs construct-demo/inputs/panel.csv construct-demo/inputs/study.json --output groups.json --scores scores.csv
```

Add [`--graph`](docs/graph.md) to screen directed one-wave links on a balanced
panel with at least four waves. A delayed common cause can mimic a direct link.
The guide includes the positive and negative controls and failure cases.

Use [`--graph --falsify`](docs/falsification.md) to compare four competing
forecasts for each linked pair. The report separates held-out prediction,
sign replication and the possibility of a delayed common cause.

```bash
ced constructs construct-demo/inputs/panel.csv construct-demo/inputs/study.json --graph --falsify --validation construct-demo/key/trial.csv --output theories.json
```

## Discover two conditions together

`ced theorize --joint` learns two binary macrovariables, checks both temporal
directions between them and compares six explanations on a reserved cohort.
It can recover a pair whose members have no signal on their own.

```bash
python -m pip install -e .
python examples/generate_joint_panel.py joint-demo
ced theorize joint-demo/panel.csv joint-demo/study.json --joint --intervention assigned --randomized --output joint.json
```

In the simulated example the overall estimated assignment effect is −0.17
points. It rises to +4.30 where both conditions hold. The interaction is
+3.56 points, which contradicts a purely additive account. The two measured
conditions were not randomized. Their temporal association does not establish
which one causes the other.

See the [joint search guide](docs/joint.md) for the four groups, competing
predictions, assumptions, controls and one false positive in the simulations.

## Test discovery on a harder panel

The [five-construct benchmark](benchmarks/hard_panel/README.md) generates
200 noisy measurements across four sites and four waves. It scores construct
membership, directed relationships and predicted treatment effects separately.

```bash
python -m benchmarks.hard_panel.generate challenge --seed 42
```

## From a panel to one testable hypothesis

Use `ced theorize` to search for a short baseline rule, freeze it and check
its prediction on separate entities. The command prints a narrative and can
save a JSON evidence report. The existing `ced discover` workflow is unchanged.

Try a simulated randomized study from this checkout.

```bash
python -m pip install -e .
python examples/generate_theory_panel.py demo
ced theorize demo/panel.csv demo/study.json --intervention assigned --randomized --output evidence.json
```

In the seeded demo the overall difference in score change is close to zero.
Where demand exceeds capacity the estimated assignment effect is +2.03
points. Elsewhere it is −2.06. The demo plants this pattern in the data.

For your own observational CSV, supply column names or a study spec.
Omit `--intervention` to search for differences in follow-up levels.
Use `--randomized` only for known individual randomization with eligible
pre-treatment measurements. A binary column alone cannot establish this.

```bash
ced theorize panel.csv --id-column entity --time-column time --outcome score --intervention assigned
```

This experiment uses one baseline and one follow-up per entity. It searches
for subgroup contrasts. It cannot establish a mechanism or a CE 2.0 result.
See [theory discovery](docs/theorize.md) for assumptions, validation, controls
and the Python API.

## Input Shape

The MVP expects one CSV row per entity-time observation:

```text
entity_id,time,...open-ended columns...
```

The study spec is a small JSON file:

```json
{
  "dataset": {
    "id_column": "entity_id",
    "time_column": "time"
  },
  "outcomes": ["reading_score"],
  "interventions": ["program_hours"],
  "environments": ["site"],
  "columns": {
    "reading_score": {"role": "outcome", "type": "numeric"},
    "program_hours": {"role": "intervention", "type": "numeric"},
    "site": {"role": "environment", "type": "categorical"},
    "attendance": {"role": "measurement", "type": "numeric"},
    "stress": {"role": "context", "type": "numeric"}
  }
}
```

The roles are domain-agnostic. The same contract can describe children,
patients, schools, customers, machines, regions, sensors, or other longitudinal
entities.

## What The MVP Does

1. Validates the panel structure.
2. Builds lagged modeling rows, such as `variables_t -> outcome_t+1`.
3. Generates candidate macro variables with quantiles, composites, and
   deterministic k-means over numeric state/context features.
4. Runs branching greedy state-merge search over candidate macrostates.
5. Ranks candidates with a weighted heuristic: 0.45 times positive-clipped
   macro R², 0.25 times validation specificity, 0.20 times fold stability, and
   0.10 times compression. Separately, it reports raw macro and micro R² values
   and their signed mean paired-fold difference (`macro R² - micro R²`).
6. Locks the selected macro and evaluates it on a reserved outer holdout.
7. Reports exploratory intervention coefficients using an explicit adjustment
   declaration and compares them with macro-only adjustment on development rows.

## Validation and adjustment

Discovery defaults to `entity_holdout`: the outer holdout and inner folds keep
all modeling observations of each entity together. This estimates transfer to
new entities. Choose `forward_time` to estimate prediction in future periods
with expanding training windows, or `within_entity_interpolation` for interior
time blocks from already observed entities. These modes answer different
questions; their R² values should not be treated as interchangeable estimates.

```bash
ced discover panel.csv study.json --validation-mode entity_holdout --folds 3 --holdout-fraction 0.2 --seed 0 --output result.json
ced discover panel.csv study.json --validation-mode forward_time --folds 3 --output future-result.json
```

Quantile cutpoints, missing-value medians, composite scaling, k-means centers,
and regression categories are fitted on each inner training fold. State merges
are candidate recipes evaluated with those fitted transforms. Validation
specificity is the mean positive-clipped held-out R² of state-only predictions
whose state means were learned on each training fold. This named quantity is
the specificity input to the discovery ranking. The full-development
between-state outcome variance share is separately reported as descriptive
`outcome_specificity`; it is not a validation estimate. Search and
outcome-dependent ranking use development data only. The chosen recipe is
refitted on development data, frozen, and evaluated once on the outer holdout.
Merge labels identify rank positions in the fitted recipe; they do not certify
that clusters represent the same populations after refitting. A refit that
cannot support a requested merge is marked unsupported. Quantile merge IDs are
ordered bin ranks; k-means merge IDs are canonical lexicographic centroid
ranks. Merged recipes require all requested occupied states in the source fit
and every development fold. Scores include the requested and observed topology
for each fold. If any required fold fails, the candidate receives no score or
partial average and is listed among rejected candidates, outside rankings and
paths. Algorithm version 2 changes k-means initialization and label ordering,
so earlier k-means scores and rankings may change. Older merged recipes without
the required topology evidence can still be applied with their saved encoder
but cannot be refit.

`ranking_score` is a heuristic preference. Its components and weights are
reported with the result. `predictive_r2_difference` is the signed mean paired
fold gap between macro and micro models, with their raw R² values and fold
values retained. A positive difference does not assess emergence. Each
macro score reports `emergence_evidence_status: "not_assessed"`; the former
`emergence_delta` field is removed.

`top_macros` and `searches` are development selection results, which can be
optimistic after searching many candidates. `outer_evaluation` reports the
selected macro's untouched holdout R² and the micro reference on the same rows
when enough reserved target labels are available. Otherwise it reports
`not_evaluable`, a reason, null metrics, and reserved-versus-eligible target
support without replacing the reserved cohort. It does not calculate holdout
specificity or rank other macros. Negative R² is preserved in the predictive
comparison and fold-dispersion calculation. The ranking formula is
experimental; predictive performance is separate from causal identification.

`validation` records the exact row positions, their source frame, entity and
time coverage, and purged/excluded rows. Forward splits purge training leads
that reach the first test predictor time. Interpolation purges overlapping
predictor-to-target windows in both directions. Lag counts observations within
an entity, not calendar intervals. Too few entities, usable timestamps, rows,
or nonconstant finite targets raises an error; folds are never silently reduced.
Rows contribute equally to R² within each split, and development fold R² values
are averaged equally; entity holdout keeps sampling units whole but does not
make a long trajectory and a short trajectory carry equal metric weight.

Column roles describe variables; they do not determine a valid adjustment set.
For example, a declared pre-treatment common cause can be included explicitly:

```json
"adjustment": {
  "columns": ["u"],
  "rationale": "u is a measured pre-treatment common cause of treatment and outcome",
  "include_macro": false
}
```

Without this declaration, pathway models use only the declared treatments under
the selected estimand; no additional covariates are inferred.
`include_macro: true` adds the selected discrete macro while retaining all
declared covariates. Context/environment roles never automatically add
covariates. `adjustment.estimand` controls how multiple declared interventions
enter each pathway regression. It defaults to `joint_conditional`, which fits
all declared interventions together with the declared adjustment columns (and
the macro when requested); each reported coefficient is conditional on the
other declared interventions in that same model. `marginal` fits a separate
model for each intervention, conditional on the declared adjustment columns,
while leaving the other interventions out. These are different linear
associations. The default changes results for existing specs with multiple
interventions; set `estimand: "marginal"` to retain separate-model behavior.
Conditioning on co-treatments does not automatically identify a causal direct
effect: the user's adjustment rationale must address mediator, collider,
timing, and confounding risks. The library adds no variables beyond the
declaration.

The `adjustment` report compares macro-only and declared adjustment, and flags
declared covariates omitted or coarsened by the macro. Rank and term diagnostics
identify when a requested coefficient is aliased and cannot be estimated from
the observed design; a pseudoinverse allocation does not identify the term.
Categorical variables use indicator contrasts against a reference level, so a
categorical intervention is reported as level contrasts rather than one numeric
slope. Missing numeric predictors are imputed from training medians, and
non-finite numeric values are treated as missing. Categorical missing values
receive a distinct level, including when a literal category is named
`__missing__`. Regression encoding infers numeric versus categorical handling
from declared `ColumnSpec.type` when present, otherwise from training values
only; a value in the outer holdout cannot change a feature's kind. CSV workflows
load the study spec before the panel and preserve declared categorical tokens as
strings, so labels such as `"01"` and `"1"` remain distinct. Frozen feature
schemas report each kind, whether it came from a declaration or training-only
inference, and outer missing, invalid numeric, and unknown category counts.
Insufficient finite outcomes or non-estimable terms are reported without a
coefficient. Saturated designs with zero residual degrees of freedom have no
standard errors. Non-finite estimates or R² values fail clearly; uncertainty
is reported unavailable with a status when it is non-finite.

All reported coefficients are observational associations; the API does not
certify causal effects. Causal interpretation requires a justified
pre-treatment adjustment set and assumptions the software cannot verify.
Standard errors use an IID row model and do not support inference for repeated
entities. Fold score dispersion is descriptive, not an uncertainty interval.

See [validation design](docs/validation.md) for contracts and control
experiments. Standalone `score_macro()` calls without explicit validation
splits use the helper's row-fold evaluation and descriptive in-sample
specificity; they do not reserve a final holdout. `run_discovery()` supplies
nested training-only folds and performs the selected-model outer evaluation.

## Quick Start

```bash
python -m pip install -e ".[dev]"
python examples/generate_synthetic_panel.py
ced validate examples/synthetic_panel.generated.csv examples/synthetic_study.generated.json
ced discover examples/synthetic_panel.generated.csv examples/synthetic_study.generated.json --outcome reading_score
python -m pytest --ignore=tests/test_package_acceptance.py
```

For installed-distribution acceptance on Windows, run
`./packaging/run_acceptance.ps1` in PowerShell. The runner builds a wheel and
source distribution, installs the wheel in a workspace-local virtual environment
and the source distribution in an isolated target directory, and checks the
installed API and CLI. Its `-Python` and `-DependencyRoot`
parameters select the runtime and build-tool dependencies.

Or from Python:

```python
import pandas as pd

from causal_emergence_discovery import DiscoveryConfig, StudySpec, run_discovery

df = pd.read_csv("examples/synthetic_panel.generated.csv")
spec = StudySpec.from_dict({
    "dataset": {"id_column": "entity_id", "time_column": "time"},
    "outcomes": ["reading_score"],
    "interventions": ["program_hours"],
    "environments": ["site"]
})
result = run_discovery(df, spec, DiscoveryConfig(outcome="reading_score", lag=1))
print(result["top_macros"][0])
```

## Interpretation

The output should be read as:

```text
Under the declared validation design, this macro representation receives a
higher heuristic ranking for the selected predictive and descriptive criteria.
```

It should not be read as:

```text
The library detected causal emergence or proved the true causal graph.
```

Useful follow-up work includes sensitivity analysis, stronger causal discovery
backends, learned latent-state models, invariance checks across environments,
and prespecified tests of causal-emergence definitions.
