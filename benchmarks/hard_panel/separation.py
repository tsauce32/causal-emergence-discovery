"""Stress-test two distinct factors as their population correlation increases."""

import numpy as np
import pandas as pd

from causal_emergence_discovery import StudySpec, discover_constructs


def separation(rho, seed):
    rng = np.random.default_rng(seed)
    a, noise = rng.normal(size=(2, 3000))
    b = rho * a + np.sqrt(1 - rho**2) * noise
    columns = [f"item{i}" for i in range(24)]
    x = np.repeat(np.column_stack([a, b]), 12, axis=1)
    data = pd.DataFrame(x + rng.normal(size=x.shape), columns=columns)
    data["entity"] = np.arange(len(a))
    data["time"] = 0
    spec = StudySpec.from_dict(
        {
            "id_column": "entity",
            "time_column": "time",
            "columns": dict.fromkeys(columns, "measurement"),
        }
    )
    groups = discover_constructs(data, spec)["groups"]
    actual = {frozenset(columns[:12]), frozenset(columns[12:])}
    return {frozenset(g) for g in groups.values()} == actual, len(groups) == 1


if __name__ == "__main__":
    for rho in (0.0, 0.3, 0.4, 0.5, 0.6, 0.8, 0.9, 0.95):
        results = [separation(rho, seed) for seed in range(92000, 92030)]
        exact, single = np.sum(results, axis=0)
        print(f"r={rho:.2f} exact={exact}/30 single_group={single}/30")
