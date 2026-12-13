"""Evaluate frozen predictions against the simulated treatment contrast."""

import argparse
import json

import numpy as np
import pandas as pd


def score_effects(latent, predictions):
    target = latent.loc[(latent.site == 3) & (latent.time == 1), ["entity", "effect"]]
    if set(predictions) != {"entity", "prediction"}:
        raise ValueError("Expected entity,prediction columns")
    aligned = target.merge(
        predictions, how="outer", validate="one_to_one", indicator=True
    )
    if aligned.empty or not aligned["_merge"].eq("both").all():
        raise ValueError("Predict once for each target entity and no others")
    predicted = aligned.prediction.to_numpy(dtype=float)
    if not np.isfinite(predicted).all():
        raise ValueError("Predictions must be finite")
    error = predicted - aligned.effect.to_numpy()
    return {
        "n": len(error),
        "effect_rmse": float(np.sqrt(np.mean(error**2))),
        "ate_error": float(error.mean()),
        "true_ate": float(aligned.effect.mean()),
    }


def naive(panel, target):
    """One unadjusted development contrast, applied to every target row."""
    change = panel.pivot(index="entity", columns="time", values="score")
    assignment = panel[panel.time == 0].set_index("entity").assigned
    means = (change[1] - change[0]).groupby(assignment).mean()
    return pd.DataFrame({"entity": target.entity, "prediction": means[1] - means[0]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("latent", help="key/latent.csv")
    parser.add_argument("predictions", help="Frozen CSV with entity,prediction")
    args = parser.parse_args()
    print(
        json.dumps(
            score_effects(pd.read_csv(args.latent), pd.read_csv(args.predictions)),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
