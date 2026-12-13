# Five hidden constructs in 200 measurements

Can a method recover groups of noisy measurements, distinguish direct lagged
effects from shared causes, and predict who benefits at a new site? This
source-checkout benchmark scores these tasks separately. The existing two-rule
search does not attempt full graph recovery.

## Run from the repository root

```bash
python -m pip install -e .
python -m benchmarks.hard_panel.generate challenge --seed 42
python -m benchmarks.hard_panel.check --start 42 --runs 10
```

Use a fresh directory for each run. Defaults produce about 67 MiB of CSV and
JSON for 4,000 entities over four waves. Use `--per-site 100` for a smoke test.
Repeat with `--case disconnected` and `--case null` using the same seeds.
They preserve the baseline samples, measurement map and random draws.

Give discovery code **only** the contents of `inputs/`.

| File | Contents |
|---|---|
| panel.csv | 3,000 entities in observational sites 0–2, waves 0–3 |
| study.json | StudySpec with identical metadata for all 200 measurements |
| target.csv | Site 3 baseline, including baseline score, with assignment withheld |

The panel has 200 candidate measurements plus entity, time, site, assigned
and score. Assignment is recorded once per person and repeated across rows.
Wave 0 is pre-treatment. Never declare the development data randomized.
Fit transformations on development sites and freeze the model before predicting
on target rows. For blind evaluation, use fresh seeds hidden from model developers,
keep the generator and key outside the fitting process, and avoid tuning on
evaluation scores. The directory split alone cannot enforce blinding.

## Score frozen submissions

Submit a JSON object with up to five nonempty disjoint groups of measurements
and directed edges from wave t to t+1. Omit persistence edges and leave
unassigned features out. This example illustrates the format only.

```json
{"groups":{"A":["x001","x003"],"B":["x005"]},"edges":[["A","B"]]}
```

Submit a CSV with columns `entity,prediction`, one row per target entity.
Predict the wave 1 score under assignment minus the score without assignment
for that same entity. Both potential outcomes are available to the simulator.

```bash
python -m benchmarks.hard_panel.score challenge/key/truth.json submission.json
python -m benchmarks.hard_panel.effects challenge/key/latent.csv predictions.csv
```

* Membership precision, recall and F1 use a one-to-one matching maximizing
  total shared measurements. Ties use sorted memberships, independent of names.
* Edge precision, recall and F1 use that same matching. Reversed or unmatched
  edges are errors. Two empty edge sets score 1. Report membership alongside
  edges since even a small overlap can identify an endpoint.
* Effect RMSE measures individual errors. Signed average effect error is
  prediction minus truth. Noisy proxies limit attainable individual accuracy.
  Report results by case and seed. A near-zero average can conceal large errors.

## Simulation answer key

The key contains the measurement map and transition matrix in `truth.json`,
latent trajectories and potential outcomes in `latent.csv`, and the complete
randomized evaluation site in `trial.csv`. See [generate.py](generate.py)
for the exact equations. All names describe synthetic variables.

Each construct has 24 randomly positioned indicators with signed loadings of
magnitude 0.5–1.1. Forty distractors share errors in pairs and 40 are independent
noise. Measurement error SD increases across sites from 0.8 to 1.4. The site
also shifts starting conditions, assignment odds in observational sites and
untreated outcomes. A persistent unobserved common cause influences several
constructs, assignment at sites 0–2 and subsequent scores. Site 3 uses an
independent fair coin.

In the coupled case, resources reduce later strain. Strain reduces later
engagement and resilience. Support raises later engagement, which raises
later resilience. All five constructs also persist. The disconnected control
removes all five cross-construct arrows while retaining persistence and
confounding. The null control retains those arrows and sets treatment effects
to zero.

In the two active cases, assignment changes follow-up scores by +3 for positive
baseline strain and positive support, −1 for positive strain with nonpositive
support, and zero otherwise. In the seed 42 target sample, 179 benefit,
502 lose a point and 319 see no change. The average is just +0.035.

## Baseline check

The check command averages ten paired runs (seeds 42–51) at default size.
The first two columns compare mean score changes for assigned versus
unassigned people from baseline to wave 1. RMSE applies the pooled observational
contrast to every target entity.

| Case | Observational | Randomized | True target mean | Effect RMSE |
|---|---:|---:|---:|---:|
| Coupled | 1.693 | 0.003 | 0.027 | 2.205 |
| Disconnected | 1.763 | 0.004 | 0.027 | 2.259 |
| Null | 1.184 | −0.014 | 0 | 1.184 |

Differences across sites reflect population shifts as well as selection.
The null case isolates a false treatment association because nobody benefits
or loses anywhere. Randomization tests the assignment contrast only. It
cannot establish the latent graph. Graph recovery is a simulation diagnostic
and the observational data need not uniquely identify the planted mechanism.
