# Discover measurement groups

From the repository root, install the package and generate a fresh panel.

```bash
python -m pip install -e .
python -m benchmarks.hard_panel.generate challenge --seed 771
ced constructs challenge/inputs/panel.csv challenge/inputs/study.json --output groups.json --scores scores.csv
python -m benchmarks.hard_panel.score challenge/key/truth.json groups.json
```

Read the membership metrics only. The structure scorer also evaluates an empty
edge list for compatibility. The discovery report marks edges as unassessed.
The group names C1, C2, etc. have no semantic meaning.

For a new dataset, specify entity and time keys, mark numeric indicators with
the measurement role and optionally list environments. Use chronologically
sortable times, unique entity-time keys and at least 50 entities. The method
requires complete numeric measurements at baseline. Declared categoricals,
excluded columns, IDs, time, environments, outcomes and interventions are
ineligible. The optional score export requires complete grouped measurements
at all scored waves.

## Apply fixed scores to another site

```python
import json
from pathlib import Path
import pandas as pd
from causal_emergence_discovery import score_constructs

fit = json.loads(Path("groups.json").read_text())
target = pd.read_csv("challenge/inputs/target.csv")
scores = score_constructs(target, fit)
```

The equivalent fit call is `discover_constructs(df, spec)`. Split by entity
before fitting when evaluating generalization. Neither fitting nor projection
requires an outcome or treatment column.

## Method

1. Take each entity's earliest row. Center each measurement within combinations
   of environment values and compute a pooled within-environment correlation matrix.
2. Compare each pair's correlation profiles against all other items, omitting
   the pair itself. Link items with absolute correlation at least 0.15 and
   cosine similarity of at least 0.80 after aligning their signs.
3. Recursively discard items with fewer than three remaining neighbors. Each
   connected component is a candidate. This filters isolated correlated pairs.
4. When a component's second eigenvalue exceeds 1.5, orient indicators by
   their first principal component and split by the signs of their second
   component after orientation. Recurse if both halves have at least four
   items. No target count, group sizes or item identities are supplied.
5. Save the leading component for each final group. For scoring, subtract
   the global training means and apply the stored weights in membership order.
   Scale is set by pooled within-site baseline variance. The largest absolute
   component coefficient is oriented positive. The direction is arbitrary.

These thresholds are heuristics. A construct with fewer than four indicators
cannot be recovered. Cross-loadings, strongly related factors, correlated
method errors and changing measurement scales may all mislead this procedure.
Similar correlation profiles do not establish a common cause.

## Reproduce the checks

```bash
python -m benchmarks.hard_panel.recover
python -m benchmarks.hard_panel.recover --per-site 250
python -m benchmarks.hard_panel.recover --per-site 100
python -m benchmarks.hard_panel.separation
```

After exploratory testing, the final algorithm was evaluated on seeds
82000–82029 of the [coupled simulation](../benchmarks/hard_panel/README.md).
Only keys, site and baseline measurements from sites 0–2 enter discovery.
The evaluator projects site 3 before comparing groups or scores with the key.
The other benchmark cases share the same baseline for a given seed.

| Development entities | Five groups found | All memberships exact | Mean membership F1 | Mean absolute target correlation |
|---:|---:|---:|---:|---:|
| 3,000 | 30/30 | 30/30 | 1.0000 | 0.949 |
| 750 | 30/30 | 30/30 | 1.0000 | 0.948 |
| 300 | 30/30 | 26/30 | 0.9994 | 0.948 |

Exact recovery requires all 120 indicators assigned correctly and all 80
distractors rejected. Target correlations compare frozen scores with the
simulated variable for exactly recovered groups only (150, 150 and 146 groups).
Independent column permutations within sites yielded zero groups in all
90 controls. The simulator uses strong, separate indicator blocks and the
algorithm was designed with knowledge of that design. Fresh seeds test
repeatability within this family. They do not establish real-world validity.

A separate simulation uses two factors with 12 indicators each, unit loadings
and independent unit Gaussian errors, 3,000 observations and seeds 92000–92029.
The method separated both factors in all 30 runs at each tested correlation
of 0, 0.3, 0.4, 0.5, 0.6 and 0.8. It merged them in every run at 0.9 and 0.95.
This boundary depends on the measurement design.
