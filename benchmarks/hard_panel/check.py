"""Run paired simulation controls with an intentionally naive predictor."""

import argparse
import json

import pandas as pd

from .effects import naive, score_effects
from .generate import CASES, simulate


def check(start=42, runs=10, per_site=1000):
    if runs < 1:
        raise ValueError("runs must be positive")
    rows = []
    for seed in range(start, start + runs):
        for case in CASES:
            panel, latent, _ = simulate(seed, per_site, case)
            development = panel[panel.site != 3]
            trial = panel[panel.site == 3]
            baseline = trial[trial.time == 0].drop(columns="assigned")
            predicted = naive(development, baseline)
            result = score_effects(latent, predicted)
            rows.append(
                dict(
                    case=case,
                    seed=seed,
                    observational=predicted.prediction.iloc[0],
                    randomized=naive(trial, baseline).prediction.iloc[0],
                    **result,
                )
            )
    frame = pd.DataFrame(rows)
    metrics = ["observational", "randomized", "true_ate", "effect_rmse"]
    return frame.groupby("case")[metrics].mean().to_dict("index")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--start", type=int, default=42)
    parser.add_argument("--per-site", type=int, default=1000)
    print(json.dumps(check(**vars(parser.parse_args())), indent=2))
