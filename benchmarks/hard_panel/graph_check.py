"""Compare graph recovery against pooled lagged regression on identical panels."""

import argparse
import json
from collections import Counter
from statistics import NormalDist

import numpy as np
import pandas as pd

from causal_emergence_discovery import StudySpec, discover_graph, score_constructs

from .generate import FEATURES, simulate, study
from .score import score_structure


def pooled(panel, fit):
    """All past levels, including own lag, with site-wave centering."""
    names = list(fit["groups"])
    p = len(names)
    if p < 2:
        return []
    data = panel.sort_values(["entity", "time"])
    scores = score_constructs(data, fit)[names]
    centered = scores - scores.groupby([data.site, data.time]).transform("mean")
    levels = centered.to_numpy().reshape(-1, 4, p)
    x, y = levels[:, :-1], levels[:, 1:]
    xx = x.transpose(0, 2, 1) @ x
    xy = x.transpose(0, 2, 1) @ y
    inverse = np.linalg.inv(xx.sum(axis=0))
    beta = inverse @ xy.sum(axis=0)
    influence = inverse @ (xy - xx @ beta)
    se = np.sqrt((influence**2).sum(axis=0) * len(levels) / (len(levels) - 1))
    threshold = NormalDist().inv_cdf(1 - 0.025 / (p * (p - 1)))
    return [
        [names[i], names[j]]
        for i, j in zip(*np.where(abs(beta) > threshold * se))
        if i != j
    ]


def trial(seed, case, per_site):
    df, _, truth = simulate(seed=seed, per_site=per_site, case=case)
    panel = df.loc[df.site != 3, ["entity", "time", "site", *FEATURES]]
    fit = discover_graph(panel, StudySpec.from_dict(study()))
    baseline = pooled(panel, fit)
    # Only the evaluation below uses the simulator's assignment of indicators.
    lookup = {frozenset(v): k for k, v in truth["groups"].items()}
    matched = {k: lookup.get(frozenset(v)) for k, v in fit["groups"].items()}
    row = {
        "seed": seed,
        "status": fit["graph"]["status"],
        "groups": len(matched),
        "tested": len(fit["graph"]["contrasts"]),
        "exact_membership": set(matched.values()) == set(truth["groups"]),
    }
    for name, edges in [("graph", fit["edges"]), ("pooled", baseline)]:
        if (name == "graph" and not fit["edges_assessed"]) or len(matched) > 5:
            row[name] = None
            continue
        result = score_structure(truth, {"groups": fit["groups"], "edges": edges})[
            "edges"
        ]
        result["complete"] = name == "pooled" or row["status"] == "assessed"
        result["predicted"] = len(edges)
        result["correct"] = round(len(edges) * result["precision"])
        result["named_links"] = (
            [f"{matched[u]} -> {matched[v]}" for u, v in edges]
            if row["exact_membership"]
            else []
        )
        row[name] = result
    return row


def hidden_shock(seed, n=3000):
    """Independent shock at t affects X immediately and Y one wave later."""
    rng = np.random.default_rng(seed)
    u = rng.normal(size=(n, 5))
    x = u[:, 1:] + rng.normal(size=(n, 4))
    y = u[:, :-1] + rng.normal(size=(n, 4))
    items = {
        f"{prefix}{j}": (factor + rng.normal(scale=0.5, size=factor.shape)).ravel()
        for prefix, factor in [("x", x), ("y", y)]
        for j in range(8)
    }
    data = pd.DataFrame(items)
    data["entity"] = np.repeat(np.arange(n), 4)
    data["time"] = np.tile(np.arange(4), n)
    spec = StudySpec.from_dict(
        {
            "id_column": "entity",
            "time_column": "time",
            "columns": dict.fromkeys(items, "measurement"),
        }
    )
    fit = discover_graph(data, spec)
    return {"assessed": fit["edges_assessed"], "any_edge": bool(fit["edges"])}


def check(start=102000, runs=30, per_site=1000):
    if runs < 1 or per_site < 17:
        raise ValueError("Use positive runs and at least 17 entities per site.")
    report = {}
    for case in ("coupled", "disconnected"):
        trials = [trial(seed, case, per_site) for seed in range(start, start + runs)]
        summary = {
            "statuses": dict(Counter(r["status"] for r in trials)),
            "tested": sum(r["tested"] for r in trials),
            "exact_membership": sum(r["exact_membership"] for r in trials),
        }
        for method in ("graph", "pooled"):
            scored = [r[method] for r in trials if r[method] is not None]
            tp = sum(r["correct"] for r in scored)
            fp = sum(r["predicted"] - r["correct"] for r in scored)
            summary[method] = {
                "assessed": len(scored),
                "exact_graphs": sum(r["complete"] and r["f1"] == 1 for r in scored),
                "true_positives": tp,
                "false_positives": fp,
                "runs_with_false_positives": sum(
                    r["predicted"] > r["correct"] for r in scored
                ),
                "links_on_exact_groups": dict(
                    Counter(e for r in scored for e in r["named_links"])
                ),
            }
        report[case] = {"summary": summary, "trials": trials}
    stress = [hidden_shock(seed, 3 * per_site) for seed in range(start, start + runs)]
    report["hidden_shock"] = {
        "assessed": sum(r["assessed"] for r in stress),
        "runs_with_false_positives": sum(r["any_edge"] for r in stress),
    }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--start", type=int, default=102000)
    parser.add_argument("--per-site", type=int, default=1000)
    print(json.dumps(check(**vars(parser.parse_args())), indent=2, allow_nan=False))
