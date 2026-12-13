"""Generate a four-wave panel and a separate simulation answer key."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from causal_emergence_discovery.spec import StudySpec

FEATURES = [f"x{i:03d}" for i in range(1, 201)]
NAMES = ["resources", "strain", "support", "engagement", "resilience"]
CASES = ("coupled", "disconnected", "null")
# Rows are recipient constructs, columns are sources one wave earlier.
DYNAMICS = np.array(
    [
        [0.55, 0, 0, 0, 0],
        [-0.45, 0.45, 0, 0, 0],
        [0, 0, 0.55, 0, 0],
        [0, -0.40, 0.50, 0.40, 0],
        [0, -0.30, 0, 0.55, 0.45],
    ]
)
SHIFTS = [-0.6, 0.0, 0.6, 1.0]
ERROR_SCALE = [0.8, 1.0, 1.2, 1.4]


def study():
    columns = {x: {"role": "measurement", "type": "numeric"} for x in FEATURES}
    for name, role in [
        ("entity", "individual"),
        ("time", "unknown"),
        ("site", "environment"),
        ("assigned", "intervention"),
        ("score", "outcome"),
    ]:
        columns[name] = {
            "role": role,
            "type": "numeric",
            "allowed_as_cause": name == "assigned",
        }
    return {
        "dataset": {"id_column": "entity", "time_column": "time"},
        "outcomes": ["score"],
        "interventions": ["assigned"],
        "environments": ["site"],
        "columns": columns,
    }


def simulate(seed=42, per_site=1000, case="coupled"):
    """Return observed panel, private trajectories and structural parameters."""
    if case not in CASES or per_site < 1:
        raise ValueError("Expected a known case and positive per_site")
    design, rng, errors = [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)
    ]
    order = design.permutation(200)
    loadings = np.zeros((5, 200))
    groups = {}
    for i, name in enumerate(NAMES):
        indices = order[24 * i : 24 * (i + 1)]
        groups[name] = sorted(FEATURES[k] for k in indices)
        loadings[i, indices] = design.choice([-1.0, 1.0], 24) * design.uniform(
            0.5, 1.1, 24
        )
    # Paired nuisance errors create local correlations among distractors.
    pairs = order[120:160].reshape(20, 2)
    transition = DYNAMICS.copy()
    if case == "disconnected":
        transition = np.diag(transition.diagonal())
    edges = [[NAMES[j], NAMES[i]] for i, j in zip(*transition.nonzero()) if i != j]
    truth = {
        "version": 1,
        "seed": seed,
        "per_site": per_site,
        "case": case,
        "groups": groups,
        "edges": edges,
        "constructs": NAMES,
        "transition": transition.tolist(),
        "features": FEATURES,
        "loadings": loadings.tolist(),
        "nuisance_pairs": [[FEATURES[a], FEATURES[b]] for a, b in pairs],
        "site_shifts": SHIFTS,
        "error_scale": ERROR_SCALE,
    }
    n = 4 * per_site
    site = rng.permutation(np.repeat(np.arange(4), per_site))
    shift = np.array(SHIFTS)[site]
    scale = np.array(ERROR_SCALE)[site, None]
    u = rng.normal(size=n)
    common = u[:, None] * np.array([0.45, -0.35, 0.5, 0.0, 0.35])
    z = rng.normal(size=(n, 5)) + common + shift[:, None] * [1.0, 0.5, -0.6, 0.0, 0.3]
    logits = 1.1 * u + 0.55 * z[:, 1] + shift
    propensity = np.where(site == 3, 0.5, 1 / (1 + np.exp(-logits)))
    assigned = rng.binomial(1, propensity)
    baseline = 0.6 * z[:, 4] + rng.normal(size=n)
    # Frozen baseline modifiers. Treatment changes only the observed outcome.
    effect = np.where(z[:, 1] > 0, np.where(z[:, 2] > 0, 3.0, -1.0), 0.0)
    if case == "null":
        effect = np.zeros(n)
    observed, hidden = [], []
    for time in range(4):
        if time:
            z = z @ transition.T + 0.5 * common + rng.normal(0, 0.75, (n, 5))
        x = z @ loadings + scale * errors.normal(size=(n, 200))
        x[:, pairs.ravel()] += np.repeat(errors.normal(size=(n, 20)), 2, axis=1)
        y0 = (
            baseline
            if not time
            else (
                baseline
                + 1.2 * u
                + 0.7 * z[:, 4]
                + 0.4 * z[:, 3]
                + shift
                + rng.normal(size=n)
            )
        )
        tau = effect if time else np.zeros(n)
        keys = {"entity": np.arange(n), "time": time, "site": site}
        frame = pd.DataFrame(dict(**keys, assigned=assigned, score=y0 + assigned * tau))
        observed.append(pd.concat([frame, pd.DataFrame(x, columns=FEATURES)], axis=1))
        hidden.append(
            pd.DataFrame(
                dict(
                    **keys,
                    u=u,
                    propensity=propensity,
                    y0=y0,
                    y1=y0 + tau,
                    effect=tau,
                    **dict(zip(NAMES, z.T)),
                )
            )
        )
    return (
        pd.concat(observed, ignore_index=True),
        pd.concat(hidden, ignore_index=True),
        truth,
    )


def generate(output: Path, seed=42, per_site=1000, case="coupled"):
    spec = study()
    StudySpec.from_dict(spec)
    panel, hidden, truth = simulate(seed, per_site, case)
    public, private = output / "inputs", output / "key"
    output.mkdir(parents=True, exist_ok=False)
    public.mkdir()
    private.mkdir()
    trial = panel.site == 3
    panel[~trial].to_csv(public / "panel.csv", index=False)
    panel[trial & (panel.time == 0)].drop(columns="assigned").to_csv(
        public / "target.csv", index=False
    )
    panel[trial].to_csv(private / "trial.csv", index=False)
    hidden.to_csv(private / "latent.csv", index=False)
    for path, data in [(public / "study.json", spec), (private / "truth.json", truth)]:
        path.write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--case", choices=CASES, default="coupled")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--per-site", type=int, default=1000)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    if args.seed < 0 or args.per_site < 1:
        parser.error("Use a nonnegative seed and positive --per-site")
    generate(**vars(args))


if __name__ == "__main__":
    main()
