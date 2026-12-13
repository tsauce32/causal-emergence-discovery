# Explore directed relationships between discovered constructs

Run from a repository checkout. Supply the observational panel and its study
specification. Keep the simulator key separate until evaluation.

```bash
python -m pip install -e .
python -m benchmarks.hard_panel.generate graph-demo --seed 771
ced constructs graph-demo/inputs/panel.csv graph-demo/inputs/study.json --graph --output graph.json
python -m benchmarks.hard_panel.score graph-demo/key/truth.json graph.json
```

The Python entry point is `discover_graph(df, spec)`. It fits the
[measurement groups](constructs.md) internally. Only entity, time, environments
and declared numeric measurements enter estimation. Group names and orientations
are arbitrary. A link C1 → C2 means that the model selected C1 at one wave
as a predictor of C2 one wave later, conditional on the other constructs
and C2's own history. The sign depends on the indicators' orientation.

**Do not interpret the graph alone as identifying an intervention.** A hidden
shock that affects one group now and another later can produce exactly this
pattern. The simulation below demonstrates the failure.

## Input and output

Use a balanced panel with at least four regularly spaced numeric waves,
one complete record per entity and wave, and stable environment labels.
Scoring uses the same measurement model at every wave. The optional
`--scores` file contains full-group scores. The graph estimator uses two
separate scores per group internally.

* `edges` lists selected ordered pairs. Persistence is estimated but omitted.
* `graph.contrasts` provides coefficients, approximate simultaneous intervals
  and decisions for each tested directed pair. An interval covering zero
  leaves the link unresolved.
* `graph.status` is `assessed`, `partial`, `insufficient_groups` or
  `weak_instruments`. For partial graphs, `unassessed_sources` identifies
  groups whose outgoing arrows were withheld. The general benchmark scorer
  omits full graph metrics for incomplete assessments.
* `edges_assessed` means at least one source was assessed. Check the status
  before treating an empty list as a negative result.

## Assumptions and estimator

The working model is a stable linear one-wave transition with an additive
entity effect, a site-by-wave intercept and innovations unpredictable from
current and past states. Entities are assumed independent. Cross-loadings,
changing loadings, time-varying common causes or shared measurement errors
across proxy sets can invalidate the interpretation.

1. Rank items within each group by absolute fitted weight times baseline
   standard deviation. Alternate items between two disjoint proxies. Center
   each within site and wave, then divide by its baseline standard deviation.
2. For each transition except the last, subtract the average of the later
   transitions from both sides and multiply by the square root of m/(m+1),
   with m later transitions. These forward orthogonal deviations remove
   constant additive entity effects.
3. Predict the transformed regressors from the other proxy set at the
   current and, when available, previous wave. Swap sets and pool. Each
   entity's two rows are excluded from its own first-stage regression.
   The measurement fit and centering still use the development sample.
4. Estimate all transition coefficients jointly by instrumental variables.
   For transformed predictors X and fitted instruments Z, the columns of
   Z times the transpose of the inverse of Z'X isolate individual sources.
   Screen each source using the absolute correlation r of its instrument
   with its predictor. Withhold it when the entity count times r² is below
   10. This heuristic is neither a formal weak-instrument test nor evidence
   for the exclusion restriction.
5. Cluster the moment contributions by entity across proxy swaps and waves.
   Screen using normal intervals with a 5% Bonferroni family level over all
   ordered cross-group pairs. Intervals are exploratory and conditional on
   the fitted measurement model. They omit grouping and first-stage selection
   uncertainty. Weak identification can compromise their coverage.

## Reproduce the checks

```bash
python -m benchmarks.hard_panel.graph_check
python -m benchmarks.hard_panel.graph_check --per-site 250
```

Final simulations use seeds 102000–102029, with the same seeds paired across
cases. They exclude the fourth site and all assignments and outcomes.
The comparison fits ordinary pooled regression on all lagged group scores
including each target's own lag, with site-wave centering, entity clustering
and the same multiplicity correction. The treatment-null case has identical
construct dynamics to the coupled case and adds no independent graph test.

| 3,000 development entities | True arrows selected | Extra arrows | Exact complete graphs |
|---|---:|---:|---:|
| Coupled, proposed method | 99/150 | 0 | 6/30 |
| Coupled, pooled regression | 150/150 | 308 | 0/30 |
| Disconnected, proposed method | 0 available | 1 | 29/30 |
| Disconnected, pooled regression | 0 available | 357 | 0/30 |

All full-size runs recovered the groups exactly. Among coupled panels, 27
graphs were fully assessed, two partially assessed and one withheld entirely.
The method tested 572 of 600 possible ordered pairs. The recovery denominator
includes every planted arrow, even when withheld. The evaluator uses the key
only after fitting to translate C labels into simulated names.

| Planted one-wave link | Runs selected out of 30 |
|---|---:|
| Engagement → resilience | 29 |
| Strain → engagement | 23 |
| Support → engagement | 22 |
| Resources → strain | 14 |
| Strain → resilience | 11 |

With 750 development entities, the method recovered only 10 of 150 planted
arrows. It withheld 20 entire graphs and seven were partial. Measurement
recovery alone gives little assurance that relationships can be recovered.

**Delayed common cause control.** A separate simulation uses independent
shocks U at every wave. X at wave t measures U at t plus noise, and Y at
wave t+1 measures the same shock plus independent noise. There is no direct
X → Y effect. With 3,000 entities the method reported at least one false
arrow in all 30 runs. A delayed shared cause can be observationally
indistinguishable from a direct effect. Distinguishing the two requires
additional information such as a measured shock or an intervention on X.
