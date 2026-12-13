"""Out-of-site graph challenges and an observationally equivalent causal pair."""

import argparse
import json
from collections import Counter

import numpy as np
import pandas as pd

from causal_emergence_discovery import StudySpec, falsify_graph

from .generate import FEATURES, simulate, study


def synthetic(seed, kind, offset, n=2000):
    rng = np.random.default_rng(seed)
    u, e, v = rng.normal(size=(3, n, 5))
    x = u + e
    if kind == "shock":
        y = u[:, :-1] + v[:, 1:]
        # Independent Gaussian residual makes the same observations under
        # a direct effect of 0.5. do(X+1) would separate the two stories.
        residual = (u[:, :-1] - e[:, :-1]) / 2 + v[:, 1:]
        np.testing.assert_allclose(y, 0.5 * x[:, :-1] + residual, atol=1e-12)
        x = x[:, 1:]
    else:
        x = x[:, 1:].copy()
        y = v[:, 1:].copy()
        slopes = {
            "stable": 0.65,
            "absent": 0.0,
            "opposite": -0.65,
            "reverse": 0.0,
            "feedback": 0.65,
        }
        for t in range(1, 4):
            x[:, t] += 0.35 * x[:, t - 1] + (
                0.5 * y[:, t - 1] if kind in ("reverse", "feedback") else 0.0
            )
            y[:, t] += 0.35 * y[:, t - 1] + slopes[kind] * x[:, t - 1]
    items = {
        f"{prefix}{j}": (a + rng.normal(scale=0.35, size=a.shape)).ravel()
        for prefix, a in [("x", x), ("y", y)]
        for j in range(8)
    }
    panel = pd.DataFrame(items)
    panel["entity"] = np.repeat(np.arange(n) + offset, 4)
    panel["time"] = np.tile(np.arange(4), n)
    panel["site"] = kind
    spec = StudySpec.from_dict(
        {
            "id_column": "entity",
            "time_column": "time",
            "environments": ["site"],
            "columns": dict.fromkeys(items, "measurement"),
        }
    )
    return panel, spec


def challenge(seed):
    data, _, _ = simulate(seed=seed)
    cols = ["entity", "time", "site", *FEATURES]
    report = falsify_graph(
        data.loc[data.site != 3, cols],
        StudySpec.from_dict(study()),
        validation=data.loc[data.site == 3, cols],
    )
    return report["falsification"]["pairs"]


def controls(seed):
    kinds = ["stable", "absent", "opposite", "reverse", "feedback"]
    dev, spec = synthetic(seed, "stable", 0)
    target = pd.concat(
        [
            synthetic(seed + 1000 + i, kind, 10000 * (i + 1))[0]
            for i, kind in enumerate(kinds)
        ]
    )
    result = falsify_graph(dev, spec, validation=target)
    shock, spec = synthetic(seed, "shock", 0)
    other, _ = synthetic(seed + 2000, "shock", 10000)
    equivalent = falsify_graph(shock, spec, validation=other)
    return result["falsification"]["pairs"] + equivalent["falsification"]["pairs"]


def check(start=121000, runs=30):
    if runs < 1:
        raise ValueError("runs must be positive")
    counts = {}
    for seed in range(start, start + runs):
        for pair in challenge(seed) + controls(seed):
            for env in pair["environments"]:
                key = env["environment"]["site"]
                bucket = counts.setdefault(key, Counter())
                bucket["pairs"] += 1
                bucket[
                    "survive_" + ("_".join(env["surviving_forecasts"]) or "none")
                ] += 1
                for link in env["directions"]:
                    bucket[link["status"]] += 1
                if (
                    pair["delayed_common_cause"]["status"]
                    == "observationally_unresolved"
                ):
                    bucket["shock_open"] += 1
    return {"start": start, "runs": runs, "environments": counts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=121000)
    parser.add_argument("--runs", type=int, default=30)
    print(json.dumps(check(**vars(parser.parse_args())), indent=2))
