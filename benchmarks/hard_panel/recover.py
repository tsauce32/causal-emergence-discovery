"""Evaluate baseline measurement recovery independently of edge and effect tasks."""

import argparse
import json

import numpy as np

from causal_emergence_discovery import StudySpec, discover_constructs, score_constructs

from .generate import FEATURES, simulate, study
from .score import score_structure


def evaluate(seed, per_site=1000):
    panel, hidden, truth = simulate(seed=seed, per_site=per_site)
    spec = StudySpec.from_dict(study())
    baseline = panel.loc[panel.time == 0, ["entity", "time", "site", *FEATURES]]
    dev = baseline.loc[baseline.site != 3]
    target = baseline.loc[baseline.site == 3]
    # Freeze grouping and out-of-site scores before any oracle comparison.
    fit = discover_constructs(dev, spec)
    scores = score_constructs(target, fit)
    shuffled = dev.copy()
    rng = np.random.default_rng(seed + 100000)
    for _, block in dev.groupby("site"):
        shuffled.loc[block.index, FEATURES] = rng.permuted(
            block[FEATURES].to_numpy(), axis=0
        )
    control = discover_constructs(shuffled, spec)
    groups = fit["groups"]
    actual = {frozenset(v): k for k, v in truth["groups"].items()}
    exact = {
        k: actual[frozenset(v)] for k, v in groups.items() if frozenset(v) in actual
    }
    oracle = hidden.loc[(hidden.site == 3) & (hidden.time == 0)].set_index("entity")
    aligned = scores.set_index("entity")
    correlations = {v: abs(aligned[k].corr(oracle[v])) for k, v in exact.items()}
    # The original benchmark only accepts up to five groups. Preserve
    # overproduction as an explicit failure instead of trimming predictions.
    metrics = (
        score_structure(truth, fit)["membership"]
        if len(groups) <= len(actual)
        else None
    )
    return {
        "seed": seed,
        "groups": len(groups),
        "exact_groups": len(exact),
        "perfect": len(exact) == len(actual) == len(groups),
        "unassigned": len(fit["unassigned"]),
        "membership": metrics,
        "shuffled_groups": len(control["groups"]),
        "target_abs_r": correlations,
    }


def check(start=82000, runs=30, per_site=1000):
    if runs < 1 or per_site < 17:
        raise ValueError("Use positive runs and at least 17 entities per site.")
    rows = [evaluate(seed, per_site) for seed in range(start, start + runs)]
    r = [v for row in rows for v in row["target_abs_r"].values()]
    f = [row["membership"]["f1"] for row in rows if row["membership"] is not None]
    return {
        "per_site": per_site,
        "runs": runs,
        "perfect_runs": sum(row["perfect"] for row in rows),
        "overproduced": runs - len(f),
        "mean_f1_scorable": float(np.mean(f)) if f else None,
        "shuffled_groups": sum(row["shuffled_groups"] for row in rows),
        "exact_groups": len(r),
        "mean_target_abs_r_exact": float(np.mean(r)) if r else None,
        "trials": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=82000)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--per-site", type=int, default=1000)
    print(json.dumps(check(**vars(parser.parse_args())), indent=2, allow_nan=False))
